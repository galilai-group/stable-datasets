import contextlib
import hashlib
import multiprocessing
import os
import time
from collections.abc import Iterable, Mapping
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import MappingProxyType
from urllib.parse import urlparse

import numpy as np
import requests
import rich.progress
from filelock import FileLock
from loguru import logger as logging
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    TextColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
)
from tqdm import tqdm

from . import _uri
from .cache import (
    cache_fingerprint,
    open_cache,
    read_split_manifest,
    split_manifest_name,
    write_split_manifest,
)
from .dataset import StableDataset, StableDatasetDict
from .materialize import materialize_builder
from .quarantine import ErrorPolicy, screen
from .schema import BuilderConfig, DatasetSource, DownloadInfo, Version
from .splits import Split, SplitGenerator
from .storage.base import Storage, storage_of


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
    SOURCE: DatasetSource | Mapping

    # Optional: multi-variant datasets define BUILDER_CONFIGS and optionally DEFAULT_CONFIG_NAME.
    BUILDER_CONFIGS: list = []
    DEFAULT_CONFIG_NAME: str | None = None

    # Optional: how the dataset is stored when built (a stable_datasets.storage.Storage or one of its aliases,
    # e.g. "mp4"); None keeps the storage the features declare. The storage= load argument overrides it.
    STORAGE = None

    @staticmethod
    def _freeze(obj):
        """
        Recursively freeze basic Python containers to make SOURCE effectively immutable.

        - dict / Mapping -> MappingProxyType(dict(...)) (shallowly immutable mapping)
        - list / tuple -> tuple(...)
        - set -> frozenset(...)
        """
        if isinstance(obj, MappingProxyType):
            return obj
        if isinstance(obj, DatasetSource):
            return obj
        if isinstance(obj, DownloadInfo):
            return DownloadInfo(
                url=obj.url,
                fallbacks=list(obj.fallbacks),
                checksum=obj.checksum,
                filename=obj.filename,
            )
        if isinstance(obj, Mapping):
            # Create a fresh dict so callers can't retain a handle to the mutable original.
            return MappingProxyType({k: BaseDatasetBuilder._freeze(v) for k, v in dict(obj).items()})
        if isinstance(obj, list | tuple):
            return tuple(BaseDatasetBuilder._freeze(v) for v in obj)
        if isinstance(obj, set):
            return frozenset(BaseDatasetBuilder._freeze(v) for v in obj)
        return obj

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)

        # Don't validate the base class itself
        if cls is BaseDatasetBuilder:
            return

        # Allow tests / internal helpers to opt out if needed
        if getattr(cls, "_SKIP_SOURCE_VALIDATION", False):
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

        # Freeze static SOURCE at class creation time.
        if has_static_source:
            cls.SOURCE = cls._normalize_dataset_source(getattr(cls, "SOURCE"))

        # If subclass overrides _source(), wrap it so the returned mapping is frozen/immutable.
        if has_dynamic_source and not getattr(cls._source, "_stable_datasets_freezes_source", False):
            original = cls._source

            def _wrapped_source(self):
                source = original(self)
                return BaseDatasetBuilder._normalize_dataset_source(source)

            _wrapped_source._stable_datasets_freezes_source = True  # type: ignore[attr-defined]
            cls._source = _wrapped_source  # type: ignore[method-assign]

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

        Default: uses a class attribute SOURCE (frozen into an immutable Mapping).
        Override in subclasses when the source depends on runtime config (e.g. self.config.variant).
        """
        if not hasattr(self.__class__, "SOURCE"):
            raise TypeError(f"{self.__class__.__name__} does not define SOURCE and did not override _source().")
        return self._normalize_dataset_source(getattr(self.__class__, "SOURCE"))

    @staticmethod
    def _normalize_dataset_source(source) -> DatasetSource:
        """Normalize a builder source object to DatasetSource."""
        if isinstance(source, DatasetSource):
            return source
        if isinstance(source, Mapping):
            homepage = source.get("homepage")
            citation = source.get("citation")
            license = source.get("license", "")
            assets = source.get("assets")
            checksums = source.get("checksums")
            return DatasetSource(
                homepage=homepage,
                assets=assets,
                citation=citation,
                license=license,
                checksums=checksums,
            )
        raise TypeError(f"SOURCE must be a DatasetSource or mapping, got {type(source).__name__}.")

    @staticmethod
    def _validate_source(source: DatasetSource | Mapping) -> None:
        source = BaseDatasetBuilder._normalize_dataset_source(source)
        for asset_name, spec in source["assets"].items():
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
        source = self._source()
        self._validate_source(source)

        assets = source["assets"]
        if len(assets) == 0:
            raise ValueError(f"{self.__class__.__name__}.SOURCE['assets'] is empty; cannot infer splits.")

        split_names = list(assets.keys())
        download_infos = {
            split_name: self._normalize_download_info(assets[split_name], asset_name=split_name)
            for split_name in split_names
        }

        # Build primary URL -> checksum mapping from SOURCE["checksums"] if present
        checksums_by_split = source.get("checksums") or {}
        download_specs = []
        for split_name in split_names:
            cs = checksums_by_split.get(split_name) if checksums_by_split else None
            info = download_infos[split_name]
            if cs and info.checksum is None:
                info = DownloadInfo(
                    url=info.url,
                    fallbacks=list(info.fallbacks),
                    checksum=cs,
                    filename=info.filename,
                )
            download_specs.append(info)

        # Deduplicate assets by their full candidate URL set so shared mirrors only download once.
        unique_specs = list(
            dict.fromkeys((info.url, tuple(info.fallbacks), info.checksum, info.filename) for info in download_specs)
        )
        download_dir = getattr(self, "_raw_download_dir", None)
        if download_dir is None:
            download_dir = _default_dest_folder()
        unique_paths = bulk_download(
            [
                DownloadInfo(
                    url=primary,
                    fallbacks=list(fallbacks),
                    checksum=checksum,
                    filename=filename,
                )
                for primary, fallbacks, checksum, filename in unique_specs
            ],
            dest_folder=download_dir,
        )
        spec_to_path = dict(zip(unique_specs, unique_paths))
        local_paths = [
            spec_to_path[(info.url, tuple(info.fallbacks), info.checksum, info.filename)] for info in download_specs
        ]

        split_to_path = dict(zip(split_names, local_paths))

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
                see :mod:`stable_datasets.materialize`. None (default): the canonical, lossless dataset.
            path: Where the materialized copy is stored (a directory per split when ``split`` is None). Default: next
                to the canonical cache.
            overwrite: Replace a materialized store at ``path`` that holds different options instead of raising.
            workers: Converter threads for ``materialize`` (default: up to 8, by CPUs).
            on_error: What an item that fails to build or materialize does: ``"raise"`` (default) aborts, ``"skip"``
                drops it, ``"quarantine"`` drops it and records it (retryable or permanent) in ``quarantine.jsonl``
                next to the store; see :mod:`stable_datasets.quarantine`.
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
        if "storage_format" in kwargs:
            raise TypeError("storage_format was removed: every cache is a Lance dataset")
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

        # 4) Read the split manifest. When every wanted split is cached, do not download.
        def _shard_dir(split_name) -> str:
            name = cache_fingerprint(
                cls.__name__,
                str(cls.VERSION),
                instance.config.name,
                split_name,
                features=features,
            )
            return _uri.join(instance._processed_cache_dir, name)

        def _is_built(split_name) -> bool:
            return _uri.exists(_uri.join(_shard_dir(split_name), "_metadata.json"), storage_options)

        def _open_split(split_name) -> StableDataset:
            opened = open_cache(
                _shard_dir(split_name),
                features,
                backend_kwargs=backend_kwargs,
                storage_options=storage_options,
            )
            return StableDataset(
                features=features,
                info=instance._dataset_info,
                backend=opened.backend,
                num_rows=opened.num_rows,
                storage=opened.storage,
            )

        manifest_path = _uri.join(
            instance._processed_cache_dir,
            split_manifest_name(cls.__name__, str(cls.VERSION), instance.config.name),
        )
        split_names = read_split_manifest(manifest_path, storage_options)
        if split is not None and split_names is not None and split not in split_names:
            raise ValueError(
                f"Split '{split}' not found. Available: {split_names}. "
                f"If the builder has new splits, delete {manifest_path}."
            )
        wanted = split_names if split is None or split_names is None else [split]

        def _generators() -> list:
            generated = instance._split_generators()
            names = [sg.name for sg in generated]
            write_split_manifest(manifest_path, names, storage_options)
            if split is not None and split not in names:
                raise ValueError(f"Split '{split}' not found. Available: {names}")
            return generated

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
                shard_dir=_shard_dir,
                is_built=_is_built,
                open_split=_open_split,
                generators=_generators,
                on_error=on_error,
                max_corrupt_ratio=max_corrupt_ratio,
            )
        elif wanted is not None and all(_is_built(name) for name in wanted):
            splits_data = {name: _open_split(name) for name in wanted}
        else:
            # 5) Cache miss: download raw files and build the wanted splits.
            split_generators = _generators()

            splits_data = {}
            for sg in split_generators:
                if split is not None and sg.name != split:
                    continue
                shard_dir = _shard_dir(sg.name)

                # Per-shard FileLock so concurrent workers (e.g. multiple SLURM
                # jobs sharing the same scratch cache) don't all race to write
                # the same cache. The first into the lock builds the
                # cache; the rest wait and find _metadata.json present. A remote
                # URI has no lock: each Lance commit replaces the dataset atomically.
                local_dir = _uri.local_path(shard_dir)
                if local_dir is None:
                    build_lock = contextlib.nullcontext()
                else:
                    local_dir.parent.mkdir(parents=True, exist_ok=True)
                    build_lock = FileLock(str(local_dir.parent / (local_dir.name + ".build.lock")))

                with build_lock:
                    if not _is_built(sg.name):
                        generator = instance._iter_examples(**sg.gen_kwargs)
                        policy = ErrorPolicy(on_error, max_corrupt_ratio)
                        generator = screen(generator, features, policy, images=layout.screens_images)
                        try:
                            layout.write(generator, features, shard_dir, storage_options=storage_options)
                        except BaseException as error:
                            if policy.tripped is not None and error is not policy.tripped:
                                raise policy.tripped from error
                            raise
                        finally:
                            if policy.active:
                                policy.flush(shard_dir, storage_options)

                splits_data[sg.name] = _open_split(sg.name)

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
    """Every candidate URL failed with a network error: a timeout, DNS failure, refused connection or 403/429/5xx reply.

    Unlike a 404 or a checksum mismatch, this usually means the host is down or is turning automated
    downloads away, not that the dataset's URL or code is wrong.
    """


def _is_network_error(error: Exception) -> bool:
    """Whether *error* means the host couldn't be reached or refused the download, not that the URL or file is wrong."""
    if isinstance(error, requests.HTTPError):
        status = error.response.status_code if error.response is not None else None
        # Hosts often answer automated downloads they don't allow (bot protection, rate limits) with a 403.
        return status is not None and (status >= 500 or status in (403, 429))
    return isinstance(error, (requests.ConnectionError, requests.Timeout, requests.exceptions.ChunkedEncodingError))


def bulk_download(
    urls: Iterable[str | DownloadInfo],
    dest_folder: str | Path,
    checksums: dict[str, str] | None = None,
) -> list[Path]:
    """
    Download multiple files concurrently and return their local paths.

    Args:
        urls: Iterable of URL strings or DownloadInfo specs to download.
        dest_folder: Destination folder for downloads.
        checksums: Optional dict mapping primary URL -> checksum string.

    Returns:
        list[Path]: Local file paths in the same order as the input URLs.
    """
    checksums = checksums or {}
    download_infos = []
    for asset_spec in urls:
        info = BaseDatasetBuilder._normalize_download_info(asset_spec)
        if info.checksum is None and checksums.get(info.url):
            info = DownloadInfo(
                url=info.url,
                fallbacks=list(info.fallbacks),
                checksum=checksums[info.url],
                filename=info.filename,
            )
        download_infos.append(info)
    num_workers = min(len(download_infos), os.cpu_count() or 4, 8)
    if num_workers == 0:
        return []

    dest_folder = Path(dest_folder)
    dest_folder.mkdir(parents=True, exist_ok=True)

    filenames = [
        info.filename or os.path.basename(urlparse(info.url).path) or f"download_{idx}"
        for idx, info in enumerate(download_infos)
    ]
    results: list[Path] = [None] * len(download_infos)

    with rich.progress.Progress(
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        MofNCompleteColumn(),
        TextColumn("•"),
        TimeElapsedColumn(),
        TextColumn("•"),
        TimeRemainingColumn(),
        refresh_per_second=5,
    ) as progress:
        futures = []
        with multiprocessing.Manager() as manager:
            _progress = manager.dict()  # shared between worker processes

            with ProcessPoolExecutor(max_workers=num_workers) as executor:
                # submit one download task per URL
                for i in range(len(download_infos)):
                    task_id = f"{i}:{filenames[i]}"
                    info = download_infos[i]
                    future = executor.submit(
                        download,
                        info.url,
                        dest_folder,
                        False,  # disable per-file tqdm; Rich handles progress
                        _progress,
                        task_id,
                        info.checksum,
                        info.fallbacks,
                        info.filename,
                        info.url,
                    )
                    futures.append((i, future))

                rich_tasks = {}

                # update Rich progress while downloads are running
                while not all(future.done() for _, future in futures):
                    for task_id, prog in list(_progress.items()):
                        if task_id not in rich_tasks:
                            rich_tasks[task_id] = progress.add_task(
                                f"[green]{task_id}",
                                total=prog["total"],
                                visible=True,
                            )
                        progress.update(
                            rich_tasks[task_id],
                            completed=prog["progress"],
                        )
                    time.sleep(0.01)

            # collect results in the same order as urls
            for i, future in futures:
                results[i] = future.result()

    return results


def download(
    url: str | DownloadInfo,
    dest_folder: str | Path | None = None,
    progress_bar: bool = True,
    _progress_dict=None,
    _task_id=None,
    checksum: str | None = None,
    fallbacks: list[str] | None = None,
    filename: str | None = None,
    cache_key_url: str | None = None,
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
    """
    info = BaseDatasetBuilder._normalize_download_info(url)
    if checksum is None:
        checksum = info.checksum
    if fallbacks is None:
        fallbacks = list(info.fallbacks)
    if filename is None:
        filename = info.filename
    if cache_key_url is None:
        cache_key_url = info.url
    url = info.url

    if dest_folder is None:
        dest_folder = _default_dest_folder()
    dest_folder = Path(dest_folder)
    dest_folder.mkdir(parents=True, exist_ok=True)

    source_url = cache_key_url or url
    candidate_urls = [url, *(fallbacks or [])]
    resolved_filename = filename or os.path.basename(urlparse(source_url).path)
    p = Path(resolved_filename)
    h = hashlib.sha256(source_url.encode("utf-8")).hexdigest()[:10]
    # Keep original extension at the end: e.g. cars196_test.0275d128da.zip
    dest = dest_folder / f"{p.stem}.{h}{p.suffix}"
    lock = dest.with_suffix(dest.suffix + ".lock")
    tmp = dest.with_suffix(dest.suffix + ".tmp")

    with FileLock(lock):
        # Existing completed downloads are treated as cache hits.
        if dest.exists():
            return dest

        try:
            errors = []
            for candidate_url in candidate_urls:
                try:
                    _fetch_with_retries(
                        candidate_url,
                        tmp,
                        desc=dest.name,
                        progress_bar=progress_bar,
                        progress_dict=_progress_dict,
                        task_id=_task_id,
                    )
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


_DOWNLOAD_ATTEMPTS = 3
_RETRY_BACKOFF_SECONDS = 1.0


class _IncompleteDownloadError(RuntimeError):
    """The server sent fewer bytes than expected. A retry can resume."""


def _is_transient(error: Exception) -> bool:
    """Return True if a new attempt can succeed after ``error``."""
    if isinstance(error, requests.HTTPError):
        status = error.response.status_code if error.response is not None else None
        return status is not None and (status >= 500 or status == 429)
    return isinstance(
        error,
        requests.ConnectionError
        | requests.Timeout
        | requests.exceptions.ChunkedEncodingError
        | _IncompleteDownloadError,
    )


def _content_range_total(headers) -> int | None:
    """Return the total size in a ``Content-Range`` header, or None."""
    total = (headers.get("content-range") or "").rsplit("/", 1)[-1]
    return int(total) if total.isdigit() else None


def _fetch_with_retries(url: str, tmp: Path, **kwargs) -> None:
    """Call ``_fetch`` until it succeeds, with exponential backoff for transient errors."""
    for attempt in range(_DOWNLOAD_ATTEMPTS):
        try:
            _fetch(url, tmp, **kwargs)
            return
        except Exception as error:
            if attempt + 1 == _DOWNLOAD_ATTEMPTS or not _is_transient(error):
                raise
            delay = _RETRY_BACKOFF_SECONDS * 2**attempt
            logging.warning(f"Download attempt {attempt + 1} failed for {url}: {error}. Retry in {delay:.0f} s.")
            time.sleep(delay)


def _fetch(url: str, tmp: Path, *, desc: str, progress_bar: bool, progress_dict, task_id) -> None:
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

            downloaded = existing_size
            with (
                open(tmp, mode) as f,
                tqdm(
                    desc=desc,
                    total=total_size or None,
                    initial=existing_size,
                    unit="B",
                    unit_scale=True,
                    unit_divisor=1024,
                    disable=not progress_bar,
                ) as bar,
            ):
                # Save the bytes as sent: some hosts label a .tgz "Content-Encoding: gzip",
                # and decoding it would store a .tar that fails the size check.
                for chunk in response.raw.stream(8192, decode_content=False):
                    if not chunk:
                        continue
                    f.write(chunk)
                    downloaded += len(chunk)
                    bar.update(len(chunk))

                    if progress_dict is not None and task_id is not None:
                        progress_dict[task_id] = {
                            "progress": downloaded,
                            "total": total_size,
                        }

    if total_size and tmp.stat().st_size != total_size:
        raise _IncompleteDownloadError(
            f"Download incomplete for {url}: got {tmp.stat().st_size} of {total_size} bytes"
        )


def load_from_tsfile_to_dataframe(
    full_file_path_and_name,
    return_separate_X_and_y=True,
    replace_missing_vals_with="NaN",
):
    """Load data from a .ts file into a Pandas DataFrame.

    Credit to https://github.com/sktime/sktime/blob/7d572796ec519c35d30f482f2020c3e0256dd451/sktime/datasets/_data_io.py#L379

    Parameters
    ----------
    full_file_path_and_name : str
        The full pathname of the .ts file to read.
    return_separate_X_and_y : bool
        True to return the time series (a DataFrame, X) and the class values
        (a numpy array, y) separately, False to return them in one DataFrame.
        Only relevant when the file has class labels.
    replace_missing_vals_with : str
        The value that missing values in the text file should be replaced
        with prior to parsing.

    Returns
    -------
    tuple of (DataFrame, ndarray), or DataFrame
        If the file has class labels and *return_separate_X_and_y* is True, a
        DataFrame of the time series and a numpy array of the class values.
        Otherwise a single DataFrame of all time series, with a "class_vals"
        column holding the class values if the file has them.
    """
    import pandas as pd

    # Initialize flags and variables used when parsing the file
    metadata_started = False
    data_started = False

    has_problem_name_tag = False
    has_timestamps_tag = False
    has_univariate_tag = False
    has_class_labels_tag = False
    has_data_tag = False

    previous_timestamp_was_int = None
    prev_timestamp_was_timestamp = None
    num_dimensions = None
    is_first_case = True
    instance_list = []
    class_val_list = []
    line_num = 0
    # Parse the file
    with open(full_file_path_and_name, encoding="utf-8") as file:
        for line in file:
            # Strip white space from start/end of line and change to
            # lowercase for use below
            line = line.strip().lower()
            # Empty lines are valid at any point in a file
            if line:
                # Check if this line contains metadata
                # Please note that even though metadata is stored in this
                # function it is not currently published externally
                if line.startswith("@problemname"):
                    # Check that the data has not started
                    if data_started:
                        raise OSError("metadata must come before data")
                    # Check that the associated value is valid
                    tokens = line.split(" ")
                    token_len = len(tokens)
                    if token_len == 1:
                        raise OSError("problemname tag requires an associated value")
                    # problem_name = line[len("@problemname") + 1:]
                    has_problem_name_tag = True
                    metadata_started = True
                elif line.startswith("@timestamps"):
                    # Check that the data has not started
                    if data_started:
                        raise OSError("metadata must come before data")
                    # Check that the associated value is valid
                    tokens = line.split(" ")
                    token_len = len(tokens)
                    if token_len != 2:
                        raise OSError("timestamps tag requires an associated Boolean value")
                    elif tokens[1] == "true":
                        timestamps = True
                    elif tokens[1] == "false":
                        timestamps = False
                    else:
                        raise OSError("invalid timestamps value")
                    has_timestamps_tag = True
                    metadata_started = True
                elif line.startswith("@univariate"):
                    # Check that the data has not started
                    if data_started:
                        raise OSError("metadata must come before data")
                    # Check that the associated value is valid
                    tokens = line.split(" ")
                    token_len = len(tokens)
                    if token_len != 2:
                        raise OSError("univariate tag requires an associated Boolean  value")
                    elif tokens[1] == "true":
                        # univariate = True
                        pass
                    elif tokens[1] == "false":
                        # univariate = False
                        pass
                    else:
                        raise OSError("invalid univariate value")
                    has_univariate_tag = True
                    metadata_started = True
                elif line.startswith("@classlabel"):
                    # Check that the data has not started
                    if data_started:
                        raise OSError("metadata must come before data")
                    # Check that the associated value is valid
                    tokens = line.split(" ")
                    token_len = len(tokens)
                    if token_len == 1:
                        raise OSError("classlabel tag requires an associated Boolean  value")
                    if tokens[1] == "true":
                        class_labels = True
                    elif tokens[1] == "false":
                        class_labels = False
                    else:
                        raise OSError("invalid classLabel value")
                    # Check if we have any associated class values
                    if token_len == 2 and class_labels:
                        raise OSError("if the classlabel tag is true then class values must be supplied")
                    has_class_labels_tag = True
                    class_label_list = [token.strip() for token in tokens[2:]]
                    metadata_started = True
                elif line.startswith("@targetlabel"):
                    if data_started:
                        raise OSError("metadata must come before data")
                    tokens = line.split(" ")
                    token_len = len(tokens)
                    if token_len == 1:
                        raise OSError("targetlabel tag requires an associated Boolean value")
                    if tokens[1] == "true":
                        class_labels = True
                    elif tokens[1] == "false":
                        class_labels = False
                    else:
                        raise OSError("invalid targetlabel value")
                    if token_len > 2:
                        raise OSError(
                            "targetlabel tag should not be accompanied with info "
                            "apart from true/false, but found "
                            f"{tokens}"
                        )
                    has_class_labels_tag = True
                    metadata_started = True
                # Check if this line contains the start of data
                elif line.startswith("@data"):
                    if line != "@data":
                        raise OSError("data tag should not have an associated value")
                    if data_started and not metadata_started:
                        raise OSError("metadata must come before data")
                    else:
                        has_data_tag = True
                        data_started = True
                # If the 'data tag has been found then metadata has been
                # parsed and data can be loaded
                elif data_started:
                    # Check that a full set of metadata has been provided
                    if (
                        not has_problem_name_tag
                        or not has_timestamps_tag
                        or not has_univariate_tag
                        or not has_class_labels_tag
                        or not has_data_tag
                    ):
                        raise OSError("a full set of metadata has not been provided before the data")
                    # Replace any missing values with the value specified
                    line = line.replace("?", replace_missing_vals_with)
                    # Check if we are dealing with data that has timestamps
                    if timestamps:
                        # We're dealing with timestamps so cannot just split
                        # line on ':' as timestamps may contain one
                        has_another_value = False
                        has_another_dimension = False
                        timestamp_for_dim = []
                        values_for_dimension = []
                        this_line_num_dim = 0
                        line_len = len(line)
                        char_num = 0
                        while char_num < line_len:
                            # Move through any spaces
                            while char_num < line_len and str.isspace(line[char_num]):
                                char_num += 1
                            # See if there is any more data to read in or if
                            # we should validate that read thus far
                            if char_num < line_len:
                                # See if we have an empty dimension (i.e. no
                                # values)
                                if line[char_num] == ":":
                                    if len(instance_list) < (this_line_num_dim + 1):
                                        instance_list.append([])
                                    instance_list[this_line_num_dim].append(pd.Series(dtype="object"))
                                    this_line_num_dim += 1
                                    has_another_value = False
                                    has_another_dimension = True
                                    timestamp_for_dim = []
                                    values_for_dimension = []
                                    char_num += 1
                                else:
                                    # Check if we have reached a class label
                                    if line[char_num] != "(" and class_labels:
                                        class_val = line[char_num:].strip()
                                        if class_val not in class_label_list:
                                            raise OSError(
                                                "the class value '"
                                                + class_val
                                                + "' on line "
                                                + str(line_num + 1)
                                                + " is not "
                                                "valid"
                                            )
                                        class_val_list.append(class_val)
                                        char_num = line_len
                                        has_another_value = False
                                        has_another_dimension = False
                                        timestamp_for_dim = []
                                        values_for_dimension = []
                                    else:
                                        # Read in the data contained within
                                        # the next tuple
                                        if line[char_num] != "(" and not class_labels:
                                            raise OSError(
                                                "dimension "
                                                + str(this_line_num_dim + 1)
                                                + " on line "
                                                + str(line_num + 1)
                                                + " does "
                                                "not "
                                                "start "
                                                "with a "
                                                "'('"
                                            )
                                        char_num += 1
                                        tuple_data = ""
                                        while char_num < line_len and line[char_num] != ")":
                                            tuple_data += line[char_num]
                                            char_num += 1
                                        if char_num >= line_len or line[char_num] != ")":
                                            raise OSError(
                                                "dimension "
                                                + str(this_line_num_dim + 1)
                                                + " on line "
                                                + str(line_num + 1)
                                                + " does "
                                                "not end"
                                                " with a "
                                                "')'"
                                            )
                                        # Read in any spaces immediately
                                        # after the current tuple
                                        char_num += 1
                                        while char_num < line_len and str.isspace(line[char_num]):
                                            char_num += 1

                                        # Check if there is another value or
                                        # dimension to process after this tuple
                                        if char_num >= line_len:
                                            has_another_value = False
                                            has_another_dimension = False
                                        elif line[char_num] == ",":
                                            has_another_value = True
                                            has_another_dimension = False
                                        elif line[char_num] == ":":
                                            has_another_value = False
                                            has_another_dimension = True
                                        char_num += 1
                                        # Get the numeric value for the
                                        # tuple by reading from the end of
                                        # the tuple data backwards to the
                                        # last comma
                                        last_comma_index = tuple_data.rfind(",")
                                        if last_comma_index == -1:
                                            raise OSError(
                                                "dimension "
                                                + str(this_line_num_dim + 1)
                                                + " on line "
                                                + str(line_num + 1)
                                                + " contains a tuple that has "
                                                "no comma inside of it"
                                            )
                                        try:
                                            value = tuple_data[last_comma_index + 1 :]
                                            value = float(value)
                                        except ValueError:
                                            raise OSError(
                                                "dimension "
                                                + str(this_line_num_dim + 1)
                                                + " on line "
                                                + str(line_num + 1)
                                                + " contains a tuple that does "
                                                "not have a valid numeric "
                                                "value"
                                            )
                                        # Check the type of timestamp that
                                        # we have
                                        timestamp = tuple_data[0:last_comma_index]
                                        try:
                                            timestamp = int(timestamp)
                                            timestamp_is_int = True
                                            timestamp_is_timestamp = False
                                        except ValueError:
                                            timestamp_is_int = False
                                        if not timestamp_is_int:
                                            try:
                                                timestamp = timestamp.strip()
                                                timestamp_is_timestamp = True
                                            except ValueError:
                                                timestamp_is_timestamp = False
                                        # Make sure that the timestamps in
                                        # the file (not just this dimension
                                        # or case) are consistent
                                        if not timestamp_is_timestamp and not timestamp_is_int:
                                            raise OSError(
                                                "dimension "
                                                + str(this_line_num_dim + 1)
                                                + " on line "
                                                + str(line_num + 1)
                                                + " contains a tuple that "
                                                "has an invalid timestamp '" + timestamp + "'"
                                            )
                                        if (
                                            previous_timestamp_was_int is not None
                                            and previous_timestamp_was_int
                                            and not timestamp_is_int
                                        ):
                                            raise OSError(
                                                "dimension "
                                                + str(this_line_num_dim + 1)
                                                + " on line "
                                                + str(line_num + 1)
                                                + " contains tuples where the "
                                                "timestamp format is "
                                                "inconsistent"
                                            )
                                        if (
                                            prev_timestamp_was_timestamp is not None
                                            and prev_timestamp_was_timestamp
                                            and not timestamp_is_timestamp
                                        ):
                                            raise OSError(
                                                "dimension "
                                                + str(this_line_num_dim + 1)
                                                + " on line "
                                                + str(line_num + 1)
                                                + " contains tuples where the "
                                                "timestamp format is "
                                                "inconsistent"
                                            )
                                        # Store the values
                                        timestamp_for_dim += [timestamp]
                                        values_for_dimension += [value]
                                        #  If this was our first tuple then
                                        #  we store the type of timestamp we
                                        #  had
                                        if prev_timestamp_was_timestamp is None and timestamp_is_timestamp:
                                            prev_timestamp_was_timestamp = True
                                            previous_timestamp_was_int = False

                                        if previous_timestamp_was_int is None and timestamp_is_int:
                                            prev_timestamp_was_timestamp = False
                                            previous_timestamp_was_int = True
                                        # See if we should add the data for
                                        # this dimension
                                        if not has_another_value:
                                            if len(instance_list) < (this_line_num_dim + 1):
                                                instance_list.append([])

                                            if timestamp_is_timestamp:
                                                timestamp_for_dim = pd.DatetimeIndex(timestamp_for_dim)

                                            instance_list[this_line_num_dim].append(
                                                pd.Series(
                                                    index=timestamp_for_dim,
                                                    data=values_for_dimension,
                                                )
                                            )
                                            this_line_num_dim += 1
                                            timestamp_for_dim = []
                                            values_for_dimension = []
                            elif has_another_value:
                                raise OSError(
                                    "dimension " + str(this_line_num_dim + 1) + " on "
                                    "line " + str(line_num + 1) + " ends with a ',' that "
                                    "is not followed by "
                                    "another tuple"
                                )
                            elif has_another_dimension and class_labels:
                                raise OSError(
                                    "dimension " + str(this_line_num_dim + 1) + " on "
                                    "line " + str(line_num + 1) + " ends with a ':' while "
                                    "it should list a class "
                                    "value"
                                )
                            elif has_another_dimension and not class_labels:
                                if len(instance_list) < (this_line_num_dim + 1):
                                    instance_list.append([])
                                instance_list[this_line_num_dim].append(pd.Series(dtype=np.float32))
                                this_line_num_dim += 1
                                num_dimensions = this_line_num_dim
                            # If this is the 1st line of data we have seen
                            # then note the dimensions
                            if not has_another_value and not has_another_dimension:
                                if num_dimensions is None:
                                    num_dimensions = this_line_num_dim
                                if num_dimensions != this_line_num_dim:
                                    raise OSError(
                                        "line " + str(line_num + 1) + " does not have the "
                                        "same number of "
                                        "dimensions as the "
                                        "previous line of "
                                        "data"
                                    )
                        # Check that we are not expecting some more data,
                        # and if not, store that processed above
                        if has_another_value:
                            raise OSError(
                                "dimension "
                                + str(this_line_num_dim + 1)
                                + " on line "
                                + str(line_num + 1)
                                + " ends with a ',' that is "
                                "not followed by another "
                                "tuple"
                            )
                        elif has_another_dimension and class_labels:
                            raise OSError(
                                "dimension "
                                + str(this_line_num_dim + 1)
                                + " on line "
                                + str(line_num + 1)
                                + " ends with a ':' while it "
                                "should list a class value"
                            )
                        elif has_another_dimension and not class_labels:
                            if len(instance_list) < (this_line_num_dim + 1):
                                instance_list.append([])
                            instance_list[this_line_num_dim].append(pd.Series(dtype="object"))
                            this_line_num_dim += 1
                            num_dimensions = this_line_num_dim
                        # If this is the 1st line of data we have seen then
                        # note the dimensions
                        if not has_another_value and num_dimensions != this_line_num_dim:
                            raise OSError(
                                "line " + str(line_num + 1) + " does not have the same "
                                "number of dimensions as the "
                                "previous line of data"
                            )
                        # Check if we should have class values, and if so
                        # that they are contained in those listed in the
                        # metadata
                        if class_labels and len(class_val_list) == 0:
                            raise OSError("the cases have no associated class values")
                    else:
                        dimensions = line.split(":")
                        # If first row then note the number of dimensions (
                        # that must be the same for all cases)
                        if is_first_case:
                            num_dimensions = len(dimensions)
                            if class_labels:
                                num_dimensions -= 1
                            for _dim in range(0, num_dimensions):
                                instance_list.append([])
                            is_first_case = False
                        # See how many dimensions that the case whose data
                        # in represented in this line has
                        this_line_num_dim = len(dimensions)
                        if class_labels:
                            this_line_num_dim -= 1
                        # All dimensions should be included for all series,
                        # even if they are empty
                        if this_line_num_dim != num_dimensions:
                            raise OSError(
                                "inconsistent number of dimensions. "
                                "Expecting " + str(num_dimensions) + " but have read " + str(this_line_num_dim)
                            )
                        # Process the data for each dimension
                        for dim in range(0, num_dimensions):
                            dimension = dimensions[dim].strip()

                            if dimension:
                                data_series = dimension.split(",")
                                data_series = [float(i) for i in data_series]
                                instance_list[dim].append(pd.Series(data_series))
                            else:
                                instance_list[dim].append(pd.Series(dtype="object"))
                        if class_labels:
                            class_val_list.append(dimensions[num_dimensions].strip())
            line_num += 1
    # Check that the file was not empty
    if line_num:
        # Check that the file contained both metadata and data
        if metadata_started and not (
            has_problem_name_tag
            and has_timestamps_tag
            and has_univariate_tag
            and has_class_labels_tag
            and has_data_tag
        ):
            raise OSError("metadata incomplete")

        elif metadata_started and not data_started:
            raise OSError("file contained metadata but no data")

        elif metadata_started and data_started and len(instance_list) == 0:
            raise OSError("file contained metadata but no data")
        # Create a DataFrame from the data parsed above
        data = pd.DataFrame(dtype=np.float32)
        for dim in range(0, num_dimensions):
            data["dim_" + str(dim)] = instance_list[dim]
        # Check if we should return any associated class labels separately
        if class_labels:
            if return_separate_X_and_y:
                return data, np.asarray(class_val_list)
            else:
                data["class_vals"] = pd.Series(class_val_list)
                return data
        else:
            return data
    else:
        raise OSError("empty file")
