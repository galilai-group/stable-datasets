"""``BaseDatasetBuilder``, the base class every dataset builder subclasses, and the download helpers builders use.

A builder resolves the recipe for a split, downloads its sources, builds the canonical Lance cache once, and returns an
ordinary or lazy ``StableDataset``. The cache and download locations come from ``STABLE_DATASETS_CACHE_DIR`` and the
processed-cache helpers in this module.
"""

import hashlib
import os
import time
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import MappingProxyType
from urllib.parse import urlparse

import numpy as np
import requests
from filelock import FileLock
from loguru import logger as logging
from tqdm import tqdm

from ..storage.base import Storage, storage_of
from . import _uri
from .cache import (
    read_split_manifest,
    split_manifest_name,
)
from .dataset import StableDatasetDict
from .materialize import materialize_builder
from .quarantine import ErrorPolicy
from .recipe import BuilderRecipe
from .schema import BuilderConfig, DatasetSource, DownloadInfo, Version
from .splits import Split, SplitGenerator


DEFAULT_CACHE_DIR = "~/.stable-datasets/"

CACHE_DIR_ENV_VAR = "STABLE_DATASETS_CACHE_DIR"


def _get_cache_dir() -> str:
    """Return the base cache directory, respecting the environment variable."""
    return os.environ.get(CACHE_DIR_ENV_VAR, DEFAULT_CACHE_DIR)


def _default_dest_folder() -> Path:
    """Default folder where files are saved."""
    return Path(os.path.expanduser(_get_cache_dir())) / "downloads"


def _default_processed_cache_dir() -> Path:
    """Default folder where processed datasets are cached."""
    return Path(os.path.expanduser(_get_cache_dir())) / "processed"


class BaseDatasetBuilder:
    """
    Base class for stable-datasets builders.

    Handles downloading, Lance caching, and split generation. Subclasses
    implement ``_info``, ``_split_generators``, and ``_iter_examples``.
    """

    # Subclasses must define:
    # - VERSION: schema.Version
    #
    # For dataset source metadata and downloads, subclasses can either:
    # - define a class attribute SOURCE (static), or
    # - override _source(self) to compute it at runtime (e.g. from self.config)
    VERSION: Version
    SOURCE: DatasetSource

    # Optional: multi-variant datasets define BUILDER_CONFIGS and optionally DEFAULT_CONFIG_NAME.
    BUILDER_CONFIGS: list = []
    DEFAULT_CONFIG_NAME: str | None = None

    # Optional: how the dataset is stored when built (a stable_datasets.storage.Storage or one of its aliases,
    # e.g. "mp4"); None keeps the storage the features declare. The storage= load argument overrides it.
    STORAGE = None

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)

        # Don't validate the base class itself
        if cls is BaseDatasetBuilder:
            return

        # VERSION must exist and be a schema.Version
        if not hasattr(cls, "VERSION"):
            raise TypeError(f"{cls.__name__} must define a class attribute VERSION = Version('x.y.z').")
        if not isinstance(getattr(cls, "VERSION"), Version):
            raise TypeError(f"{cls.__name__}.VERSION must be a Version instance.")

        # Enforce that a source is provided either statically (SOURCE) or dynamically (_source override).
        has_static_source = hasattr(cls, "SOURCE")
        has_dynamic_source = cls._source is not BaseDatasetBuilder._source  # overridden
        if not (has_static_source or has_dynamic_source):
            raise TypeError(
                f"{cls.__name__} must define SOURCE = {{...}} or override _source(self) to compute it at runtime."
            )

        if has_static_source and not isinstance(cls.SOURCE, DatasetSource):
            raise TypeError(f"{cls.__name__}.SOURCE must be a DatasetSource, got {type(cls.SOURCE).__name__}.")

    def __init__(self, config_name: str | None = None, **kwargs):
        """Initialize builder, selecting a BuilderConfig if applicable."""
        if self.BUILDER_CONFIGS:
            if config_name is None:
                config_name = self.DEFAULT_CONFIG_NAME or self.BUILDER_CONFIGS[0].name
            matched = [c for c in self.BUILDER_CONFIGS if c.name == config_name]
            if not matched:
                available = [c.name for c in self.BUILDER_CONFIGS]
                raise ValueError(f"Unknown config '{config_name}'. Available: {available}")
            self.config = matched[0]
        else:
            self.config = BuilderConfig(name=config_name or "default")

        # Populate self.info / self._dataset_info so _iter_examples can use it
        self._dataset_info = self._info()
        self._dataset_info.config_name = self.config.name

    @property
    def info(self):
        return self._dataset_info

    def _source(self) -> DatasetSource:
        """
        Return dataset provenance / download configuration.

        Default: the class attribute SOURCE.
        Override in subclasses when the source depends on runtime config (e.g. self.config.variant).
        """
        if not hasattr(self.__class__, "SOURCE"):
            raise TypeError(f"{self.__class__.__name__} does not define SOURCE and did not override _source().")
        return self.__class__.SOURCE

    @staticmethod
    def _validate_source(source: DatasetSource) -> None:
        if not isinstance(source, DatasetSource):
            raise TypeError(f"SOURCE must be a DatasetSource, got {type(source).__name__}.")
        for asset_name, spec in source.assets.items():
            BaseDatasetBuilder._normalize_download_info(spec, asset_name=asset_name)

    @staticmethod
    def _normalize_download_info(asset_spec, *, asset_name: str | None = None) -> DownloadInfo:
        """Normalize a source asset spec to a DownloadInfo instance."""
        if isinstance(asset_spec, str):
            return DownloadInfo(url=asset_spec)
        if isinstance(asset_spec, DownloadInfo):
            return asset_spec
        if asset_name is None:
            raise TypeError("Asset spec must be a URL string or DownloadInfo.")
        raise TypeError(
            f"SOURCE['assets']['{asset_name}'] must be a URL string or DownloadInfo, got {type(asset_spec).__name__}."
        )

    def _split_generators(self):
        """
        Default split generator implementation.

        Most stable-datasets follow the pattern "one downloadable file per split", expressed
        via `SOURCE["assets"]`. Datasets with different layouts can override this method.
        """
        assets = self._source().assets
        if len(assets) == 0:
            raise ValueError(f"{self.__class__.__name__}.SOURCE['assets'] is empty; cannot infer splits.")

        split_names = list(assets)
        infos = [self._normalize_download_info(assets[name], asset_name=name) for name in split_names]
        download_dir = getattr(self, "_raw_download_dir", None) or _default_dest_folder()

        def key(info):
            return info.url, tuple(info.fallbacks), info.checksum, info.filename

        unique = {key(info): info for info in infos}  # shared mirrors download once
        paths = dict(zip(unique, bulk_download(list(unique.values()), dest_folder=download_dir)))
        split_to_path = {name: paths[key(info)] for name, info in zip(split_names, infos)}

        return [
            SplitGenerator(
                name=self._SPLIT_NAMES.get(split_name, split_name),
                gen_kwargs={"data_path": split_to_path[split_name], "split": split_name},
            )
            for split_name in split_names
        ]

    _SPLIT_NAMES = MappingProxyType({"train": Split.TRAIN, "test": Split.TEST, "val": Split.VALIDATION})

    def _candidate_splits(self) -> list:
        """The split names the default ``_split_generators`` yields, read from ``SOURCE["assets"]`` without any
        download."""
        return [self._SPLIT_NAMES.get(name, name) for name in self._source()["assets"]]

    def _info(self):
        """Return a DatasetInfo describing this dataset's schema. Must be overridden."""
        raise NotImplementedError

    def _iter_examples(self, **kwargs):
        """Yield (key, example_dict) pairs. Must be overridden."""
        raise NotImplementedError

    def __new__(
        cls,
        *args,
        split=None,
        processed_cache_dir=None,
        download_dir=None,
        backend_kwargs=None,
        storage_options=None,
        decode_video=None,
        storage=None,
        materialize=None,
        path=None,
        overwrite=False,
        workers=None,
        on_error="raise",
        max_corrupt_ratio=None,
        **kwargs,
    ):
        """
        Automatically download, prepare, and return the dataset for the specified split.

        Args:
            split: Dataset split to load (e.g., "train", "test", "validation"). If None,
                loads all available splits and returns a StableDatasetDict.
            processed_cache_dir: Cache directory for processed datasets. If None,
                defaults to ~/.stable_datasets/processed/. A URI such as
                ``s3://bucket/prefix`` is valid. Caches are Lance datasets.
            download_dir: Directory for raw downloads (ZIP/NPZ/etc). If None, defaults to
                ~/.stable_datasets/downloads/.
            backend_kwargs: Keyword arguments for the storage backend.
            storage_options: Object store options for Lance caches and for
                the cache metadata files of a remote ``processed_cache_dir``.
            storage: How to store the dataset (a stable_datasets.storage.Storage such as VideoStorage, or an alias
                such as "mp4", "jpeg" or "frames"; default: the builder's STORAGE, else what the features declare).
                Part of the cache fingerprint.
            materialize: Load a lossy, task-specific copy instead of the canonical dataset: the codec prep options
                (``{"max_side": 128}`` for a dataset with one media column, else ``{"image": {...}}``). The copy
                is made once from the canonical cache (or streamed from the download when there is none) and reused;
                see :mod:`stable_datasets.core.materialize`. None (default): the canonical, lossless dataset.
            path: Where the materialized copy is stored (a directory per split when ``split`` is None). Default: next
                to the canonical cache.
            overwrite: Replace a materialized store at ``path`` that holds different options instead of raising.
            workers: Converter threads for ``materialize`` (default: up to 8, by CPUs).
            on_error: What an item that fails to build or materialize does: ``"raise"`` (default) aborts, ``"skip"``
                drops it, ``"quarantine"`` drops it and records it (retryable or permanent) in ``quarantine.jsonl``
                next to the store; see :mod:`stable_datasets.core.quarantine`.
            max_corrupt_ratio: With ``"skip"`` / ``"quarantine"``, abort with ``CorruptRatioExceeded`` when more than
                this fraction of the items failed.
            decode_video: Optional read-time video decode config or mapping.
                This is applied after cache open/build and is not part of the
                cache fingerprint.
            **kwargs: Additional arguments passed to the dataset builder (e.g. config_name).

        Returns:
            Union[StableDataset, StableDatasetDict]: The loaded dataset (single split)
                or a StableDatasetDict (all splits).
        """
        backend_kwargs = dict(backend_kwargs or {})

        instance = object.__new__(cls)

        # 1) Decide cache locations
        if processed_cache_dir is None:
            processed_cache_dir = str(_default_processed_cache_dir())
        instance._processed_cache_dir = os.fspath(processed_cache_dir)

        if download_dir is None:
            download_dir = str(_default_dest_folder())
        instance._raw_download_dir = Path(download_dir)

        # 2) Initialize builder (handles config selection, calls _info())
        instance.__init__(*args, **kwargs)

        # 3) Validate dataset SOURCE contract early.
        source = instance._source()
        cls._validate_source(source)

        features = instance._dataset_info.features
        requested = storage if storage is not None else cls.STORAGE
        if isinstance(requested, Storage) and requested.layout == "resized-images":
            if materialize is not None:
                raise TypeError("storage=ResizedImageStorage(...) is a materialize: pass one or the other")
            materialize, requested = requested.spec(features), None
        ErrorPolicy(on_error, max_corrupt_ratio)  # a bad argument fails before any download
        if materialize is None and (path is not None or overwrite or workers is not None):
            raise TypeError("path, overwrite and workers are materialize options: pass materialize=")
        if requested is None:
            layout = storage_of(features)
        else:  # the features declare the storage's settings, so they are part of the cache key
            layout = Storage.coerce(requested)
            features = layout.apply(features)
            instance._dataset_info.features = features

        # 4) Read the split manifest. A split that is on disk opens bound to its store; one that is not is a lazy
        #    dataset that builds it on first access (``materialize=`` is the eager spelling: it converts now).
        recipe = BuilderRecipe(
            instance,
            features,
            layout,
            explicit_layout=requested is not None,
            manifest_path=_uri.join(
                instance._processed_cache_dir,
                split_manifest_name(cls.__name__, str(cls.VERSION), instance.config.name),
            ),
            backend_kwargs=backend_kwargs,
            storage_options=storage_options,
            on_error=on_error,
            max_corrupt_ratio=max_corrupt_ratio,
        )
        split_names = read_split_manifest(recipe.manifest_path, storage_options)
        if split is not None and split_names is not None and split not in split_names:
            raise ValueError(
                f"Split '{split}' not found. Available: {split_names}. "
                f"If the builder has new splits, delete {recipe.manifest_path}."
            )
        wanted = split_names if split is None or split_names is None else [split]

        if materialize is not None:
            splits_data = materialize_builder(
                instance=instance,
                features=features,
                split=split,
                split_names=split_names,
                opts=materialize,
                path=path,
                overwrite=overwrite,
                workers=workers,
                shard_dir=recipe.shard_dir,
                is_built=recipe.is_built,
                open_split=recipe.open,
                generators=recipe.generators,
                on_error=on_error,
                max_corrupt_ratio=max_corrupt_ratio,
            )
        elif split is not None:
            splits_data = {split: recipe.dataset(split)}
        elif wanted is not None:
            splits_data = {name: recipe.dataset(name) for name in wanted}
        else:
            # The splits are not known without the download, so a call for all of them builds them now.
            for sg in recipe.generators():
                recipe.build(sg.name)
            splits_data = {sg.name: recipe.open(sg.name) for sg in recipe.generators()}

        # 6) Return single split or dict
        result = splits_data[split] if split is not None else StableDatasetDict(splits_data)

        if decode_video is not None:
            result = result.set_video_decode(decode_video)

        # Expose cache locations on the returned dataset object for convenience.
        try:
            processed_dir = _uri.local_path(instance._processed_cache_dir) or instance._processed_cache_dir
            setattr(result, "_stable_datasets_processed_cache_dir", processed_dir)
        except Exception:
            pass
        try:
            setattr(result, "_stable_datasets_download_dir", instance._raw_download_dir)
        except Exception:
            pass
        return result


class HostUnreachableError(RuntimeError):
    """Every candidate URL failed with a network error: a timeout, DNS failure, refused connection or 5xx/429 reply.

    Unlike a 404 or a checksum mismatch, this usually means the host is down, not that the
    dataset's URL or code is wrong.
    """


def _is_network_error(error: Exception) -> bool:
    """Whether *error* means the host couldn't be reached, not that the URL or file is wrong."""
    if isinstance(error, requests.HTTPError):
        status = error.response.status_code if error.response is not None else None
        return status is not None and (status >= 500 or status == 429)
    return isinstance(error, requests.ConnectionError | requests.Timeout | requests.exceptions.ChunkedEncodingError)


def bulk_download(urls: Iterable[str | DownloadInfo], dest_folder: str | Path) -> list[Path]:
    """Download several files concurrently, with one progress bar, and return their local paths in the order of ``urls``."""
    infos = [BaseDatasetBuilder._normalize_download_info(spec) for spec in urls]
    if not infos:
        return []
    dest_folder = Path(dest_folder)
    dest_folder.mkdir(parents=True, exist_ok=True)
    with (
        tqdm(total=0, desc="Downloading", unit="B", unit_scale=True, unit_divisor=1024) as bar,
        ThreadPoolExecutor(max_workers=min(len(infos), os.cpu_count() or 4, 8)) as pool,
    ):
        futures = [pool.submit(download, info, dest_folder, bar=bar) for info in infos]
        return [future.result() for future in futures]


def download(
    url: str | DownloadInfo,
    dest_folder: str | Path | None = None,
    progress_bar: bool = True,
    checksum: str | None = None,
    fallbacks: list[str] | None = None,
    filename: str | None = None,
    *,
    bar: tqdm | None = None,
) -> Path:
    """Download a file to *dest_folder*, returning the local path.

    Supports resumable downloads: if a ``.tmp`` file exists from a
    previous interrupted attempt, an HTTP ``Range`` header is sent.
    The server may respond with 206 (append) or 200 (start over). A 416
    response means that the ``.tmp`` file is complete, unless its
    ``Content-Range`` total is a different size. Then the download starts
    again from byte 0. The checksum validates a complete ``.tmp`` file.

    Each URL gets up to ``_DOWNLOAD_ATTEMPTS`` attempts with exponential
    backoff for connection errors, timeouts, 5xx and 429 responses, and
    truncated bodies.

    *checksum*, when provided, is an ``"algorithm:hex"`` string (e.g.
    ``"sha256:a3f8..."``).  The downloaded file is verified after
    completion and deleted on mismatch.

    ``bar`` is a byte-count tqdm bar to report to (``bulk_download`` shares one among its threads); without one,
    ``progress_bar`` makes a bar for this file.
    """
    info = BaseDatasetBuilder._normalize_download_info(url)
    if checksum is None:
        checksum = info.checksum
    if fallbacks is None:
        fallbacks = list(info.fallbacks)
    if filename is None:
        filename = info.filename
    url = info.url

    if dest_folder is None:
        dest_folder = _default_dest_folder()
    dest_folder = Path(dest_folder)
    dest_folder.mkdir(parents=True, exist_ok=True)

    candidate_urls = [url, *fallbacks]
    p = Path(filename or os.path.basename(urlparse(url).path))
    h = hashlib.sha256(url.encode("utf-8")).hexdigest()[:10]
    # Keep original extension at the end: e.g. cars196_test.0275d128da.zip
    dest = dest_folder / f"{p.stem}.{h}{p.suffix}"
    lock = dest.with_suffix(dest.suffix + ".lock")
    tmp = dest.with_suffix(dest.suffix + ".tmp")

    with FileLock(lock):
        # Existing completed downloads are treated as cache hits.
        if dest.exists():
            return dest

        if bar is None and progress_bar:
            bar = tqdm(desc=dest.name, total=0, unit="B", unit_scale=True, unit_divisor=1024)
            own_bar = bar
        else:
            own_bar = None
        try:
            errors = []
            for candidate_url in candidate_urls:
                try:
                    _fetch_with_retries(candidate_url, tmp, bar=bar)
                    break
                except Exception as candidate_error:
                    errors.append((candidate_url, candidate_error))
                    continue
            else:
                attempted = ", ".join(url for url, _ in errors)
                # Network errors on every URL mean the host is down, not that a URL or file is wrong.
                error_type = HostUnreachableError if all(_is_network_error(e) for _, e in errors) else RuntimeError
                raise error_type(f"Failed to download from all candidate URLs: {attempted}") from errors[-1][1]

            # Validate checksum if provided
            if checksum:
                algo, expected = checksum.split(":", 1)
                h_check = hashlib.new(algo)
                with open(tmp, "rb") as f:
                    while True:
                        block = f.read(65536)
                        if not block:
                            break
                        h_check.update(block)
                if h_check.hexdigest() != expected:
                    tmp.unlink()
                    raise ValueError(f"Checksum mismatch for {url}: expected {expected}, got {h_check.hexdigest()}")

            tmp.replace(dest)  # atomic rename
            logging.info(f"Download finished: {dest}")
            return dest

        except Exception as e:
            # Keep .tmp for resumable errors (network, timeout, incomplete).
            # Only delete on checksum/validation failure (ValueError) where
            # the data is known to be corrupt and cannot be resumed.
            if isinstance(e, ValueError):
                try:
                    if tmp.exists():
                        tmp.unlink()
                except Exception:
                    pass
            logging.error(f"Error downloading {url}: {e}")
            raise
        finally:
            if own_bar is not None:
                own_bar.close()


_DOWNLOAD_ATTEMPTS = 3
_RETRY_BACKOFF_SECONDS = 1.0


class _IncompleteDownloadError(RuntimeError):
    """The server sent fewer bytes than expected. A retry can resume."""


def _is_transient(error: Exception) -> bool:
    """Return True if a new attempt can succeed after ``error``."""
    return _is_network_error(error) or isinstance(error, _IncompleteDownloadError)


def _content_range_total(headers) -> int | None:
    """Return the total size in a ``Content-Range`` header, or None."""
    total = (headers.get("content-range") or "").rsplit("/", 1)[-1]
    return int(total) if total.isdigit() else None


def _fetch_with_retries(url: str, tmp: Path, *, bar: tqdm | None) -> None:
    """Call ``_fetch`` until it succeeds, with exponential backoff for transient errors."""
    for attempt in range(_DOWNLOAD_ATTEMPTS):
        try:
            _fetch(url, tmp, bar=bar)
            return
        except Exception as error:
            if attempt + 1 == _DOWNLOAD_ATTEMPTS or not _is_transient(error):
                raise
            delay = _RETRY_BACKOFF_SECONDS * 2**attempt
            logging.warning(f"Download attempt {attempt + 1} failed for {url}: {error}. Retry in {delay:.0f} s.")
            time.sleep(delay)


def _fetch(url: str, tmp: Path, *, bar: tqdm | None) -> None:
    """Fetch ``url`` into ``tmp``. Resume after the bytes that ``tmp`` already holds."""
    existing_size = tmp.stat().st_size if tmp.exists() else 0
    req_headers = {}
    if existing_size > 0:
        req_headers["Range"] = f"bytes={existing_size}-"
        logging.info(f"Resuming download from byte {existing_size}: {url}")
    else:
        logging.info(f"Downloading: {url}")

    with requests.Session() as session:
        # Ask for the file as stored, so hosts that compress on the fly send plain bytes.
        session.headers.update({"User-Agent": "stable-datasets", "Accept-Encoding": "identity"})
        with session.get(
            url,
            stream=True,
            allow_redirects=True,
            timeout=(10, 300),
            headers=req_headers,
        ) as response:
            content_range_total = _content_range_total(response.headers)
            if existing_size > 0 and (
                content_range_total == existing_size or (response.status_code == 416 and content_range_total is None)
            ):
                # The server has no bytes after the end of tmp. The caller validates tmp.
                logging.info(f"Partial file already holds all {existing_size} bytes: {url}")
                return
            if response.status_code == 416:
                tmp.unlink()
                raise _IncompleteDownloadError(f"Server rejected the resume of {url} at byte {existing_size}.")
            response.raise_for_status()

            if response.status_code == 206:
                mode = "ab"
                remaining = int(response.headers.get("content-length", 0) or 0)
                total_size = content_range_total or existing_size + remaining
            else:
                mode = "wb"
                existing_size = 0
                total_size = int(response.headers.get("content-length", 0) or 0)

            logging.info(f"Total size: {total_size} bytes")
            if bar is not None:
                bar.total = (bar.total or 0) + total_size
                bar.update(existing_size)

            with open(tmp, mode) as f:
                # Save the bytes as sent: some hosts label a .tgz "Content-Encoding: gzip",
                # and decoding it would store a .tar that fails the size check.
                for chunk in response.raw.stream(8192, decode_content=False):
                    if chunk:
                        f.write(chunk)
                        if bar is not None:
                            bar.update(len(chunk))

    if total_size and tmp.stat().st_size != total_size:
        raise _IncompleteDownloadError(
            f"Download incomplete for {url}: got {tmp.stat().st_size} of {total_size} bytes"
        )


def load_from_tsfile_to_dataframe(path):
    """Read an equal- or variable-length UEA ``.ts`` file (``@timestamps false``, with class labels).

    Returns ``(X, y)``: a DataFrame with a ``dim_<i>`` column per channel and one ``pandas.Series`` per case in each
    cell (empty channels give empty series), and the class labels as a numpy array. The file is lower-cased, labels
    included, and ``?`` is read as NaN.
    """
    import pandas as pd

    classes, cases, labels, in_data = None, [], [], False
    with open(path, encoding="utf-8") as f:
        for line in (raw.strip().lower() for raw in f):
            if not line:
                continue
            if in_data:
                *channels, label = line.replace("?", "nan").split(":")
                cases.append(
                    [
                        pd.Series([float(v) for v in c.split(",")]) if c.strip() else pd.Series(dtype="float64")
                        for c in channels
                    ]
                )
                labels.append(label.strip())
            elif line == "@data":
                in_data = True
            elif line.startswith("@timestamps") and line.split()[-1] != "false":
                raise OSError(f"{path}: timestamped series are not supported")
            elif line.startswith("@classlabel"):
                classes = line.split()[2:] if line.split()[1] == "true" else None
    if not in_data or not cases:
        raise OSError(f"{path}: no @data section with cases")
    if classes is None:
        raise OSError(f"{path}: expected '@classLabel true <labels>'")
    if unknown := sorted(set(labels) - set(classes)):
        raise OSError(f"{path}: class values {unknown} are not in the @classLabel list")
    if len({len(case) for case in cases}) != 1:
        raise OSError(f"{path}: cases have different numbers of channels")
    data = pd.DataFrame()
    for i in range(len(cases[0])):
        data[f"dim_{i}"] = [case[i] for case in cases]
    return data, np.asarray(labels)
