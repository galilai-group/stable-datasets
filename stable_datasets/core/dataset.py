"""Map-style dataset built on a pluggable storage backend.

Provides :class:`StableDataset` (single split) and
:class:`StableDatasetDict` (multi-split), exposing ``__len__``,
``__getitem__``, ``__getitems__``, ``__iter__``, ``.features``, and
``.train_test_split()``.

Architecture: three roles (backend, formatter, dataset) with strict boundaries::

    StorageBackend  -> row access, iteration, pickling (returns Columns: column -> Python values)
        |
    Formatter       -> stored value -> user type (PIL / torch / numpy / raw)
        |
    StableDataset   -> orchestrates backend + formatter + indices + transform

:class:`StableDataset` depends only on the :class:`StorageBackend`
protocol, never on a concrete implementation or on-disk layout. Arrow stays
inside the backends: nothing here imports pyarrow.
"""

from __future__ import annotations

import operator
import tempfile
from collections.abc import Callable, Mapping
from dataclasses import replace
from pathlib import Path
from typing import Literal

import numpy as np

from ..storage.backends.protocol import StorageBackend
from ..storage.backends.table import TableBackend
from ..storage.base import Storage, storage_of
from .features.video import decode_frame_blobs, decode_store_window
from .formatting import get_formatter
from .quarantine import QuarantineReport
from .quarantine import report as quarantine_report
from .quarantine import retry as retry_quarantined
from .schema import (
    DatasetInfo,
    Features,
    Value,
    Video,
    VideoDecodeConfig,
    VideoRef,
)


# Rows per batched take when a view or a per-row operation reads rows in order.
_ROW_CHUNK_SIZE = 1024


class StableDataset:
    """A single-split dataset over a storage backend.

    Users interact with rows, columns, and transforms — never with files or
    fragments.  All storage details are delegated to the backend.

    Construction:

    1. **Cached** (typical) — pass the backend of a Lance cache (``open_cache``).
    2. **In-memory** — :meth:`from_dict` (columns of Python or numpy values).
    3. **Indexed view** — pass ``_indices=array`` to create a virtual view
       sharing the same backend.  Zero data copying.
    """

    # A dataset whose store is not on disk yet holds the recipe that builds it here (see stable_datasets.core.lazy).
    _binding = None

    def __init__(
        self,
        features: Features,
        info: DatasetInfo,
        *,
        # Storage backend
        backend: StorageBackend | None = None,
        num_rows: int | None = None,
        storage: Storage | None = None,
        # Index indirection
        _indices: np.ndarray | None = None,
        # Format control
        _format_type: str | None = None,
        _decode_images: bool = True,
        _video_decode_config: VideoDecodeConfig | None = None,
        _transform: Callable | None = None,
        _cache_dir: Path | None = None,
    ):
        self._features = features
        self._info = info
        self._storage = storage

        if backend is None:
            raise ValueError("Must provide a StorageBackend via backend=... (or use StableDataset.from_dict)")
        self._backend: StorageBackend = backend

        # Index indirection
        self._indices = np.asarray(_indices, dtype=np.int64) if _indices is not None else None

        # Format and transform
        self._format_type = _format_type
        self._decode_images = _decode_images
        self._video_decode_config = _video_decode_config
        self._transform = _transform
        self._cache_dir = Path(_cache_dir) if _cache_dir is not None else self._infer_cache_dir()
        self._formatter = get_formatter(
            _format_type,
            features,
            decode_images=_decode_images,
            cache_dir=self._cache_dir,
        )

        # Cache row count
        if self._indices is not None:
            self._num_rows = len(self._indices)
        elif num_rows is not None:
            self._num_rows = num_rows
        else:
            self._num_rows = self._backend.num_rows

    # -- Pickle / DataLoader compatibility ------------------------------------

    def __getstate__(self):
        return {
            "features": self._features,
            "info": self._info,
            "backend": self._backend,
            "num_rows": self._num_rows,
            "storage": self._storage,
            "_indices": self._indices,
            "_format_type": self._format_type,
            "_decode_images": self._decode_images,
            "_video_decode_config": self._video_decode_config,
            "_transform": self._transform,
            "_cache_dir": self._cache_dir,
        }

    def __setstate__(self, state):
        self.__init__(
            features=state["features"],
            info=state["info"],
            backend=state["backend"],
            num_rows=state["num_rows"],
            storage=state.get("storage"),
            _indices=state.get("_indices"),
            _format_type=state.get("_format_type"),
            _decode_images=state.get("_decode_images", True),
            _video_decode_config=state.get("_video_decode_config"),
            _transform=state.get("_transform"),
            _cache_dir=state.get("_cache_dir"),
        )

    # -- Public API -----------------------------------------------------------

    @property
    def storage(self) -> Storage:
        """The storage layout of the cache this dataset reads (stable_datasets.storage)."""
        return self._storage if self._storage is not None else storage_of(self._features)

    @property
    def features(self) -> Features:
        return self._features

    @property
    def info(self) -> DatasetInfo:
        return self._info

    @property
    def column_names(self) -> list[str]:
        return list(self._features.keys())

    @property
    def num_rows(self) -> int:
        return len(self)

    @classmethod
    def from_dict(cls, data: Mapping, features: Features, info: DatasetInfo | None = None) -> StableDataset:
        """An in-memory dataset from columns: name -> list or numpy array of stored values, typed by ``features``."""
        return cls(features, info or DatasetInfo(features=features), backend=TableBackend.from_columns(data, features))

    def column(self, name: str) -> np.ndarray | list:
        """One column's stored values, undecoded, in this view's row order: a numpy array for numbers and
        booleans (without nulls), else a list (bytes for images, dicts for video references)."""
        if name not in self._features:
            raise KeyError(name)
        return self._backend.column(name, self._indices)

    def __len__(self) -> int:
        if self._num_rows is not None:
            return self._num_rows
        return self._backend.num_rows

    def __getitem__(self, idx):
        """Return a decoded row dict (int index) or a new indexed view (slice)."""
        if isinstance(idx, slice):
            indices = np.arange(*idx.indices(len(self)), dtype=np.int64)
            if self._indices is not None:
                indices = self._indices[indices]
            return self._view_with_indices(indices)
        try:
            idx = self._normalize_index(operator.index(idx))
        except TypeError:
            raise TypeError(f"Unsupported index type: {type(idx)}") from None
        physical = int(self._indices[idx]) if self._indices is not None else idx
        row = self.storage.read_row(self, physical)
        row = self.storage.format_row(self, row, sample_index=idx)
        if self._transform is not None:
            row = self._transform(row)
        return row

    def __getitems__(self, indices: list[int]) -> list[dict]:
        """Batched sample loading via ``self.storage``."""
        idx_array = np.asarray(indices, dtype=np.int64)
        sample_indices = [self._normalize_index(int(idx)) for idx in idx_array.tolist()]
        if self._indices is not None:
            idx_array = self._indices[np.asarray(sample_indices, dtype=np.int64)]
        else:
            idx_array = np.asarray(sample_indices, dtype=np.int64)

        return self._format_table(self.storage.read_rows(self, idx_array), sample_indices)

    def __iter__(self):
        """Iterate over all rows, yielding decoded dicts."""
        if self._backend.is_file_backed and self._indices is None:
            yield from self._iter_batches_formatted(self._backend.iter_batches())
        else:
            yield from self._iter_positions(range(len(self)))

    def iter_epoch(self, *, shuffle_shards: bool = True, seed: int | None = None):
        """Iterate with optional shard-level shuffling."""
        if self._indices is not None:
            yield from self._iter_positions(range(len(self)))
        elif self._backend.is_file_backed:
            yield from self._iter_batches_formatted(self._backend.iter_batches(shuffle=shuffle_shards, seed=seed))
        else:
            yield from self

    def _iter_batches_formatted(self, batch_iter):
        """Format batches of columns in bulk and yield individual rows."""
        sample_offset = 0
        for batch in batch_iter:
            sample_indices = list(range(sample_offset, sample_offset + batch.num_rows))
            sample_offset += batch.num_rows
            yield from self._format_table(batch, sample_indices)

    def _iter_positions(self, positions, chunk_size: int = _ROW_CHUNK_SIZE):
        """Yield the rows at the logical ``positions`` via ``self.storage``."""
        positions = np.asarray(positions, dtype=np.int64)
        for start in range(0, len(positions), chunk_size):
            chunk = positions[start : start + chunk_size]
            physical = self._indices[chunk] if self._indices is not None else chunk
            yield from self._format_table(self.storage.read_rows(self, physical), chunk.tolist())

    def _format_table(self, columns, sample_indices: list[int]) -> list[dict]:
        """Format, decode and transform a batch of rows (backend :class:`Columns`)."""
        rows = self.storage.format_columns(self, columns, sample_indices)
        if self._transform is not None:
            rows = [self._transform(row) for row in rows]
        return rows

    # -- Selection / shuffling / filtering ------------------------------------

    def select(self, indices) -> StableDataset:
        """Return a view containing only the specified row indices."""
        indices = np.asarray(indices, dtype=np.int64)
        if self._indices is not None:
            indices = self._indices[indices]
        return self._view_with_indices(indices)

    def shuffle(self, seed: int = 42) -> StableDataset:
        """Return a shuffled view."""
        perm = np.random.default_rng(seed).permutation(len(self))
        return self.select(perm)

    def filter(
        self,
        fn: Callable,
        *,
        batched: bool = False,
        batch_size: int = 1000,
    ) -> StableDataset:
        """Return a view containing rows where ``fn`` returns True.

        Non-batched (default): ``fn(row_dict) -> bool``, applied per row.
        Batched: ``fn(dict_of_lists) -> list[bool]``, applied per batch
        using sequential scan for better performance on large datasets.

        Returns an indexed view — no data is materialized.
        """
        if not batched:
            matching = [i for i, row in enumerate(self._iter_positions(range(len(self)))) if fn(row)]
        elif self._backend.is_file_backed and self._indices is None:
            # Sequential scan via iter_batches — avoids take() overhead
            matching = []
            row_offset = 0
            for batch in self._backend.iter_batches():
                mask = fn(dict(batch))
                for i, keep in enumerate(mask):
                    if keep:
                        matching.append(row_offset + i)
                row_offset += batch.num_rows
        else:
            # Indexed or in-memory: gather batches via take()
            matching = []
            for start in range(0, len(self), batch_size):
                end = min(start + batch_size, len(self))
                idx_array = np.arange(start, end, dtype=np.int64)
                if self._indices is not None:
                    idx_array = self._indices[idx_array]
                mask = fn(dict(self._backend.take(idx_array)))
                for i, keep in enumerate(mask):
                    if keep:
                        matching.append(start + i)
        return self.select(matching)

    def train_test_split(self, test_size: float = 0.1, seed: int = 42) -> dict[str, StableDataset]:
        """Random split via index indirection. No data materialization."""
        rng = np.random.RandomState(seed)
        perm = rng.permutation(len(self))
        split_idx = int(len(self) * (1 - test_size))
        return {
            "train": self.select(perm[:split_idx]),
            "test": self.select(perm[split_idx:]),
        }

    # -- Materializing transformations ----------------------------------------

    def map(
        self,
        fn: Callable,
        *,
        batched: bool = False,
        batch_size: int = 1000,
        with_indices: bool = False,
        remove_columns: list[str] | None = None,
        features: Features | None = None,
        cache_dir: Path | str | None = None,
    ) -> StableDataset:
        """Apply a function to every row/batch and return a new dataset.

        This is a **materializing operation** — output is written
        incrementally to a Lance cache,
        so memory usage stays bounded regardless of dataset size.
        Use ``with_transform`` for lazy per-row transforms during iteration.

        Non-batched: ``fn(row_dict) -> row_dict`` (or ``fn(row_dict, idx)``
        if ``with_indices=True``).
        Batched: ``fn(dict_of_lists) -> dict_of_lists`` (or
        ``fn(dict_of_lists, list_of_indices)``).

        Parameters
        ----------
        features : Features, optional
            Output schema. If None, columns matching input features keep
            their types; new columns are inferred from Arrow types.
            Provide explicitly when the output schema is ambiguous.
        cache_dir : str or pathlib.Path, optional
            Where to write the output cache. If None, uses a temp directory.
        """
        from ..storage.rows import write_lance_cache
        from .cache import open_cache

        remove_set = set(remove_columns) if remove_columns else set()

        # Infer output features from a probe example if not provided
        if features is None:
            probe = self._backend.get_row(int(self._indices[0]) if self._indices is not None else 0)
            if batched:
                probe_batch = {k: [v] for k, v in probe.items()}
                probe_out = fn(probe_batch, [0]) if with_indices else fn(probe_batch)
                probe_row = {k: v[0] for k, v in probe_out.items()}
            else:
                probe_row = fn(probe, 0) if with_indices else fn(probe)

            features = Features()
            for col_name in probe_row:
                if col_name in remove_set:
                    continue
                if col_name in self._features:
                    features[col_name] = self._features[col_name]
                else:
                    # Infer from the probe value
                    val = probe_row[col_name]
                    if isinstance(val, int):
                        features[col_name] = Value("int64")
                    elif isinstance(val, float):
                        features[col_name] = Value("float64")
                    elif isinstance(val, str):
                        features[col_name] = Value("string")
                    else:
                        features[col_name] = Value("binary")

        # Build output generator that feeds write_lance_cache
        def _map_gen():
            out_idx = 0
            if not batched:
                for start in range(0, len(self), _ROW_CHUNK_SIZE):
                    positions = np.arange(start, min(start + _ROW_CHUNK_SIZE, len(self)), dtype=np.int64)
                    physical = self._indices[positions] if self._indices is not None else positions
                    for i, row in zip(positions.tolist(), self._backend.take(physical).rows()):
                        out = fn(row, i) if with_indices else fn(row)
                        if remove_set:
                            out = {k: v for k, v in out.items() if k not in remove_set}
                        yield out_idx, out
                        out_idx += 1
            else:
                for start in range(0, len(self), batch_size):
                    end = min(start + batch_size, len(self))
                    idx_array = np.arange(start, end, dtype=np.int64)
                    if self._indices is not None:
                        idx_array = self._indices[idx_array]
                    batch_dict = dict(self._backend.take(idx_array))
                    if with_indices:
                        out = fn(batch_dict, list(range(start, end)))
                    else:
                        out = fn(batch_dict)
                    if remove_set:
                        out = {k: v for k, v in out.items() if k not in remove_set}
                    # Expand batch output into individual rows
                    n_out = len(next(iter(out.values())))
                    for i in range(n_out):
                        yield out_idx, {k: v[i] for k, v in out.items()}
                        out_idx += 1

        if cache_dir is None:
            cache_dir = Path(tempfile.mkdtemp(prefix=".map_"))
        else:
            cache_dir = Path(cache_dir)

        write_lance_cache(
            _map_gen(),
            features,
            cache_dir,
            batch_size=batch_size,
            lineage={
                "operation": "map",
                "batched": batched,
                "with_indices": with_indices,
                "remove_columns": remove_columns,
                "source_num_rows": len(self),
            },
        )

        opened = open_cache(cache_dir, features)
        return StableDataset(
            features=features,
            info=self._info,
            backend=opened.backend,
            num_rows=opened.num_rows,
            _format_type=self._format_type,
            _decode_images=self._decode_images,
            _video_decode_config=self._video_decode_config,
            _transform=self._transform,
            _cache_dir=self._cache_dir,
        )

    # -- Materializing a task's copy ------------------------------------------

    def materialize(
        self,
        path: Path | str | None = None,
        spec: Mapping | None = None,
        *,
        storage: Storage | None = None,
        overwrite: bool = False,
        workers: int | None = None,
        on_error: str = "raise",
        max_corrupt_ratio: float | None = None,
        **opts,
    ) -> StableDataset:
        """A lossy or task-specific copy of this dataset (or its selected rows) stored at ``path``, made once and reused.

        Options are the codec prep's: flat keywords for a dataset with one media column
        (``ds.materialize(path, max_side=256)``), or one dict per column (``ds.materialize(path, image={...})`` or
        ``spec={"image": {...}}``). ``path=None`` picks a directory next to this dataset's cache. An existing store
        at ``path`` is reused when its source and options match, and raises ``ValueError`` when they do not unless
        ``overwrite=True``. The result is a dataset like any other, and can be materialized again (a warning says when
        that would upscale or re-encode lossily). See :mod:`stable_datasets.core.materialize`.

        ``storage=ResizedImageStorage(...)`` / ``VideoStorage(...)`` / ``VolumeStorage(...)`` is the same copy spelled as
        the layout it is written in (its ``spec(features)`` are the options).

        ``on_error="skip"`` / ``"quarantine"`` drop the rows that cannot be converted (the latter records them in the
        store's ``quarantine.jsonl``; see :meth:`quarantine_report`); ``max_corrupt_ratio`` aborts when too many fail.
        """
        if storage is not None:
            if spec is not None or opts:
                raise TypeError("pass the options as storage=, spec= or keywords, not several")
            spec = storage.spec(self.features)
        if spec is not None and opts:
            raise TypeError("pass the options as spec= or as keywords, not both")
        return self._materialize(
            path,
            spec if spec is not None else opts,
            overwrite=overwrite,
            workers=workers,
            on_error=on_error,
            max_corrupt_ratio=max_corrupt_ratio,
        )

    def _materialize(self, path, spec, *, overwrite, workers, on_error, max_corrupt_ratio) -> StableDataset:
        from .materialize import materialize_dataset

        return materialize_dataset(
            self,
            path,
            spec,
            overwrite=overwrite,
            workers=workers,
            on_error=on_error,
            max_corrupt_ratio=max_corrupt_ratio,
        )

    def reencode(
        self,
        spec: Mapping | None = None,
        *,
        into: Path | str | None = None,
        free_source: bool = False,
        overwrite: bool = False,
        workers: int | None = None,
        on_error: str = "raise",
        max_corrupt_ratio: float | None = None,
        **opts,
    ) -> StableDataset:
        """This dataset's store re-encoded one Lance fragment at a time, so the disk never holds two copies of it.

        Options are those of :meth:`materialize` (``max_side``, ``quality``, ``restart_interval``, ... or one dict per
        column). By default the store is rewritten **in place**: Lance swaps each fragment for its re-encoded self and
        deletes the old one (peak disk: the store plus about one fragment; a crash leaves it readable, and calling again
        with the same options finishes it). That keeps the schema, so a prep that changes it needs ``into=PATH``: a
        sibling store converted fragment by fragment, resumable; ``free_source=True`` also deletes each source fragment
        once converted, for a disk too small for both. Returns the re-encoded dataset; this one (and loaders over it)
        should be opened again. See :mod:`stable_datasets.core.reencode`.

        ``on_error="skip"`` / ``"quarantine"`` drop the rows that cannot be re-encoded, as in :meth:`materialize`.
        """
        from .reencode import reencode_dataset

        if spec is not None and opts:
            raise TypeError("pass the options as spec= or as keywords, not both")
        return reencode_dataset(
            self,
            spec if spec is not None else opts,
            into=into,
            free_source=free_source,
            overwrite=overwrite,
            workers=workers,
            on_error=on_error,
            max_corrupt_ratio=max_corrupt_ratio,
        )

    # -- Quarantine -----------------------------------------------------------

    def quarantine_report(self, *, top: int = 5) -> QuarantineReport:
        """What a build or materialize with ``on_error="quarantine"`` set aside: the number of items, how many are
        retryable and how many permanent, the ``top`` most frequent error classes, and the path of the store's
        ``quarantine.jsonl``. See :mod:`stable_datasets.core.quarantine`."""
        if self._cache_dir is None:
            raise ValueError("an in-memory dataset has no quarantine")
        return quarantine_report(self._cache_dir, top=top)

    def retry_quarantined(self, fetch: Callable[[dict], dict | None] | None = None) -> StableDataset:
        """Try the retryable quarantined items again and return the dataset with those that now work appended (this
        dataset does not change; row order is not kept). ``fetch(entry)`` returns an item's full example, or None to
        leave it; without it an item is retried from its recorded file path. ``quarantine.jsonl`` keeps the ones that
        still fail."""
        from .cache import open_cache

        if retry_quarantined(self, fetch) == 0:
            return self
        opened = open_cache(self._cache_dir, self._features)
        return StableDataset(
            features=self._features,
            info=self._info,
            backend=opened.backend,
            num_rows=opened.num_rows,
            storage=opened.storage,
            _format_type=self._format_type,
            _decode_images=self._decode_images,
            _video_decode_config=self._video_decode_config,
            _transform=self._transform,
            _cache_dir=self._cache_dir,
        )

    # -- Column mutations -----------------------------------------------------

    def _logical_rows(self):
        """This view's rows in memory (a :class:`TableBackend`), for column mutations."""
        return self._backend.materialize(self._indices)

    def add_column(self, name: str, column) -> StableDataset:
        """Return a new dataset with an additional column.

        ``column`` can be a Python list or a numpy array.
        """
        backend = self._logical_rows().with_column(name, column)
        return self._with_backend(backend, Features({**self._features, name: backend.feature_of(name)}))

    def remove_columns(self, columns: list[str] | str) -> StableDataset:
        """Return a new dataset without the specified columns."""
        if isinstance(columns, str):
            columns = [columns]
        new_features = Features({k: v for k, v in self._features.items() if k not in columns})
        return self._with_backend(self._logical_rows().drop_columns(columns), new_features)

    def rename_column(self, old_name: str, new_name: str) -> StableDataset:
        """Return a new dataset with a column renamed."""
        return self.rename_columns({old_name: new_name})

    def rename_columns(self, mapping: dict[str, str]) -> StableDataset:
        """Return a new dataset with columns renamed per the mapping."""
        new_features = Features({mapping.get(k, k): v for k, v in self._features.items()})
        return self._with_backend(self._logical_rows().rename_columns(mapping), new_features)

    # -- Format and transform pipeline ----------------------------------------

    def with_format(self, format_type: str | None) -> StableDataset:
        """Return a view with the specified output format.

        Supported: ``None`` (PIL/numpy/Python), ``"torch"``, ``"numpy"``, ``"raw"``.
        """
        return self._shallow_copy(_format_type=format_type)

    def with_transform(self, fn: Callable | None) -> StableDataset:
        """Return a view with a transform applied after format conversion."""
        return self._shallow_copy(_transform=fn)

    def set_decode(self, decode: bool) -> StableDataset:
        """Control whether Image columns are decoded or left as raw bytes."""
        return self._shallow_copy(_decode_images=decode)

    def set_video_decode(
        self,
        config: VideoDecodeConfig | Mapping | None = None,
        **kwargs,
    ) -> StableDataset:
        """Return a view that decodes a video column at read time.

        Passing ``None`` with no keyword arguments disables video decoding on
        the returned view.

        For a ``Video(storage="frames")`` column, each sample is a frame
        window. ``num_frames`` sets the window length and ``frame_stride``
        sets the step between frames in a window. The output fields
        (``resize``, ``crop``, ``dtype``, ``scale``, ``layout``,
        ``output``) apply to the decoded window. ``None`` keeps the
        current window.
        """
        if config is None and not kwargs:
            return self._shallow_copy(_video_decode_config=None)
        if config is None:
            next_config = VideoDecodeConfig(**kwargs)
        elif isinstance(config, VideoDecodeConfig):
            next_config = replace(config, **kwargs) if kwargs else config
        elif isinstance(config, Mapping):
            data = dict(config)
            data.update(kwargs)
            next_config = VideoDecodeConfig(**data)
        else:
            raise TypeError(
                "set_video_decode expects a VideoDecodeConfig, mapping, None, "
                f"or keyword arguments, got {type(config).__name__}."
            )
        self._validate_video_decode_config(next_config)
        if self._features[next_config.column].storage not in ("frames", *Video.STORES):
            return self._shallow_copy(_video_decode_config=next_config)
        if self._indices is not None:
            raise ValueError("Set the video decode of a windowed video dataset before you select rows.")
        backend = self._backend.with_window(
            window_length=next_config.num_frames,
            frame_skip=next_config.frame_stride - 1,
        )
        return self._shallow_copy(_video_decode_config=next_config, backend=backend, num_rows=backend.num_rows)

    @property
    def is_built(self) -> bool:
        """Whether this dataset's store is on disk (False only for a dataset built lazily that no one has read yet)."""
        return True

    def download(self) -> StableDataset:
        """This dataset with its store on disk: a dataset built lazily downloads and builds it now (it would on first
        access anyway); one that is on disk is returned as it is."""
        return self

    def _adopt(self, other: StableDataset) -> None:
        """Read ``other``'s store from now on: an in-place materialize replaced the one this dataset was reading."""
        self.__dict__.update(
            _features=other._features,
            _info=other._info,
            _storage=other._storage,
            _backend=other._backend,
            _num_rows=other._num_rows,
            _cache_dir=other._cache_dir,
            _indices=None,
        )
        self._formatter = get_formatter(
            self._format_type, self._features, decode_images=self._decode_images, cache_dir=self._cache_dir
        )

    def loader(self, batch_size: int, *, materialize: Literal[False, "separate", "in_place"] = False, **kwargs):
        """A batch loader over this dataset, from its storage (``stable_datasets.storage``).

        ``materialize=False`` (the default) never writes anything. ``"separate"`` / ``"in_place"`` first write the layout
        this loader's pipeline wants, as ``ds.loader(...).materialize(mode)`` does (see :mod:`stable_datasets.core.auto`): a
        separate dataset (this one is untouched) or this dataset's own store replaced. Destinations, layouts and
        overrides go through the chained ``.materialize(mode, into=..., storage=..., **overrides)``.

        Pass ``backend="jax"`` (optional ``pip install stable-datasets[jax]``) to receive ``jax.Array`` batches;
        ``layout`` selects ``"NCHW"`` or ``"NHWC"`` (default ``"NCHW"`` for torch, ``"NHWC"`` for jax).

        Pass ``device="cuda"`` (or ``"cuda:N"`` / ``torch.device``) for CUDA batches: CPU ``workers`` read, format and
        run whatever cannot run on a GPU (plain Python / PIL / numpy callables), and a dedicated CUDA stream in this
        process copies each batch (pinned, non-blocking) and runs the fused GPU views one batch ahead of your
        training step. ``pin_memory``, ``persistent_workers`` and ``prefetch`` (the DataLoader's ``prefetch_factor``)
        are forwarded; ``loader.explain()`` shows which stage runs where.

        Plain callables in ``transforms`` that no translator lowers into a native fused op emit a
        ``FusionBreakWarning`` once; pass ``warn_fusion_breaks=False`` to silence it.
        """
        from .auto import DeferredLoader, LoaderPlan, check_flag

        check_flag(materialize)
        plan = LoaderPlan(self, batch_size, dict(kwargs))
        if materialize:
            return plan.materialize(materialize).build()
        if not self.is_built:
            return DeferredLoader(plan)
        loader = self.storage.loader(self, batch_size, **kwargs)
        loader._plan = plan
        return loader

    def make_sampler(self, kind: str = "shard_shuffle", **kwargs):
        """Return a backend-aware ``torch.utils.data.Sampler`` for this dataset.

        Convenience wrapper around the classes in
        :mod:`stable_datasets.loading.samplers`. Use as::

            sampler = ds.make_sampler("shard_shuffle", seed=42)
            loader = DataLoader(ds, batch_size=128, sampler=sampler, ...)

        ``DataLoader(ds, shuffle=True)`` (full-random via
        :class:`~torch.utils.data.RandomSampler`) continues to work
        unchanged; this is strictly opt-in for users who want an
        iteration order matched to the backend's I/O layout.

        Parameters
        ----------
        kind : str, default ``"shard_shuffle"``
            Currently the only supported kind.
        **kwargs :
            Forwarded to the underlying sampler class (e.g.
            ``seed``, ``within_shard``).
        """
        from stable_datasets.loading.samplers import ShardShuffleSampler

        if kind == "shard_shuffle":
            return ShardShuffleSampler(self, **kwargs)
        raise ValueError(f"Unknown sampler kind: {kind!r}")

    def as_iterable(
        self,
        *,
        shuffle: bool = False,
        seed: int = 0,
        buffer_size: int = 10_000,
        transform: Callable | None = None,
        rank: int | None = None,
        world_size: int | None = None,
    ):
        """Return a ``StableIterableDataset`` wrapping this dataset."""
        from ..loading.iterable import StableIterableDataset

        return StableIterableDataset(
            self,
            shuffle=shuffle,
            seed=seed,
            buffer_size=buffer_size,
            transform=transform,
            rank=rank,
            world_size=world_size,
        )

    def flatten_indices(self, cache_dir: Path | None = None) -> StableDataset:
        """Materialize an indexed view into a new contiguous Lance cache."""
        if self._indices is None:
            return self
        from ..storage.rows import write_lance_table
        from .cache import open_cache

        if cache_dir is None:
            cache_dir = Path(tempfile.mkdtemp(prefix=".flatten_"))
        write_lance_table(
            self._backend.materialize(self._indices),
            self._features,
            cache_dir,
            lineage={"operation": "flatten_indices", "source_num_rows": len(self)},
        )
        opened = open_cache(cache_dir, self._features)
        return StableDataset(
            features=self._features,
            info=self._info,
            backend=opened.backend,
            num_rows=opened.num_rows,
            _format_type=self._format_type,
            _decode_images=self._decode_images,
            _video_decode_config=self._video_decode_config,
            _transform=self._transform,
            _cache_dir=self._cache_dir,
        )

    # -- Internal helpers -----------------------------------------------------

    def _view_with_indices(self, indices: np.ndarray) -> StableDataset:
        """Return a new StableDataset sharing the same backend."""
        return StableDataset(
            features=self._features,
            info=self._info,
            backend=self._backend,
            storage=self._storage,
            _indices=np.asarray(indices, dtype=np.int64),
            _format_type=self._format_type,
            _decode_images=self._decode_images,
            _video_decode_config=self._video_decode_config,
            _transform=self._transform,
            _cache_dir=self._cache_dir,
        )

    def _shallow_copy(self, **overrides) -> StableDataset:
        """Return a shallow copy with optional attribute overrides.

        ``num_rows`` is forwarded from the current instance. Backends
        with process-local lazy state, such as :class:`LanceBackend`,
        can keep dataset handles unopened until the copy is used.
        """
        kw = {
            "features": self._features,
            "info": self._info,
            "backend": self._backend,
            "num_rows": self._num_rows,
            "storage": self._storage,
            "_indices": self._indices,
            "_format_type": self._format_type,
            "_decode_images": self._decode_images,
            "_video_decode_config": self._video_decode_config,
            "_transform": self._transform,
            "_cache_dir": self._cache_dir,
        }
        kw.update(overrides)
        return StableDataset(**kw)

    def _with_backend(self, backend: TableBackend, features: Features) -> StableDataset:
        """Return a new in-memory dataset over modified rows."""
        return StableDataset(
            features=features,
            info=self._info,
            backend=backend.typed(features),
            _format_type=self._format_type,
            _decode_images=self._decode_images,
            _video_decode_config=self._video_decode_config,
            _transform=self._transform,
            _cache_dir=self._cache_dir,
        )

    def _normalize_index(self, idx: int) -> int:
        n = len(self)
        if idx < 0:
            idx += n
        if idx < 0 or idx >= n:
            raise IndexError(f"Index {idx} out of range for dataset of length {n}")
        return idx

    def _validate_video_decode_config(self, config: VideoDecodeConfig) -> None:
        feat = self._features.get(config.column)
        if not isinstance(feat, Video):
            raise ValueError(f"Video decode column {config.column!r} must exist and be a Video feature.")
        if feat.storage in ("frames", *Video.STORES):
            if config.decode_fn is not None or config.decode_fn_batched is not None:
                raise ValueError(f"Video(storage={feat.storage!r}) decodes its own frames. Do not set decode_fn.")
            if config.sampling != "uniform" or config.pad != "error":
                raise ValueError(
                    f"Video(storage={feat.storage!r}) yields each frame window as a sample. Use the default sampling "
                    "and pad."
                )

    def _apply_video_decode_row(self, row: dict, *, sample_index: int | None) -> dict:
        config = self._video_decode_config
        if config is None:
            return row
        decoded = self._decode_video_value(row, config, sample_index=sample_index)
        out = dict(row)
        out[config.column] = decoded
        return out

    def _apply_video_decode_batch(
        self,
        rows: list[dict],
        *,
        sample_indices: list[int] | None,
    ) -> list[dict]:
        config = self._video_decode_config
        if config is None or not rows:
            return rows
        if config.decode_fn_batched is not None:
            refs = [self._coerce_video_ref(row[config.column], config) for row in rows]
            decoded = config.decode_fn_batched(
                refs,
                config,
                rows=rows,
                sample_indices=sample_indices,
            )
            if len(decoded) != len(rows):
                raise ValueError("decode_fn_batched must return one decoded value per input row.")
            out_rows = [dict(row) for row in rows]
            for row, value in zip(out_rows, decoded):
                row[config.column] = value
            return out_rows
        return [
            self._apply_video_decode_row(
                row,
                sample_index=None if sample_indices is None else sample_indices[i],
            )
            for i, row in enumerate(rows)
        ]

    def _decode_video_value(
        self,
        row: Mapping,
        config: VideoDecodeConfig,
        *,
        sample_index: int | None,
    ):
        storage = self._features[config.column].storage
        if storage == "frames":
            value = row[config.column]
            frames = decode_frame_blobs(value) if isinstance(value, list) else np.asarray(value)
            return _format_decoded_video_frames(frames, config, sample_index=sample_index)
        if storage in Video.STORES:
            value = row[config.column]
            frames = decode_store_window(value) if isinstance(value, Mapping) else np.asarray(value)
            return _format_decoded_video_frames(frames, config, sample_index=sample_index)
        ref = self._coerce_video_ref(row[config.column], config)
        if config.decode_fn is not None:
            return config.decode_fn(
                ref,
                config,
                row=row,
                sample_index=sample_index,
            )
        return _decode_video_builtin(ref, config, sample_index=sample_index)

    def _coerce_video_ref(self, value, config: VideoDecodeConfig) -> VideoRef:
        if isinstance(value, VideoRef):
            return value
        if isinstance(value, Mapping):
            return VideoRef(value, cache_dir=self._cache_dir)
        raise TypeError(
            f"Video decode column {config.column!r} produced {type(value).__name__}; "
            "expected VideoRef or raw video struct."
        )

    def _infer_cache_dir(self) -> Path | None:
        cache_dir = getattr(self._backend, "cache_dir", None)
        if cache_dir is not None:
            return Path(cache_dir)
        return None


def _decode_video_builtin(
    ref: VideoRef,
    config: VideoDecodeConfig,
    *,
    sample_index: int | None,
):
    if config.decoder == "cv2":
        frames = _decode_video_cv2(ref, config, sample_index=sample_index)
    elif config.decoder == "decord":
        frames = _decode_video_decord(ref, config, sample_index=sample_index)
    elif config.decoder == "torchcodec":
        frames = _decode_video_torchcodec(ref, config, sample_index=sample_index)
    else:  # pragma: no cover - VideoDecodeConfig validates this.
        raise ValueError(f"Unknown video decoder {config.decoder!r}.")
    return _format_decoded_video_frames(frames, config, sample_index=sample_index)


def _decode_video_cv2(
    ref: VideoRef,
    config: VideoDecodeConfig,
    *,
    sample_index: int | None,
) -> np.ndarray:
    try:
        import cv2
    except ImportError as exc:
        raise ImportError("VideoDecodeConfig(decoder='cv2') requires opencv-python.") from exc

    path = ref.path
    if path is None:
        raise ValueError("cv2 video decoding requires a filesystem path.")
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise ValueError(f"Could not open video for decoding: {path}")
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if total_frames <= 0:
            frames = []
            while True:
                ok, bgr = cap.read()
                if not ok:
                    break
                frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            if not frames:
                raise ValueError(f"Could not decode any frames from {path}")
            indices = _sample_video_indices(len(frames), config, sample_index=sample_index)
            return np.stack([frames[int(i)] for i in indices], axis=0)

        indices = _sample_video_indices(total_frames, config, sample_index=sample_index)
        decoded = []
        for idx in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
            ok, bgr = cap.read()
            if not ok:
                raise ValueError(f"Could not decode frame {int(idx)} from {path}")
            decoded.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        return np.stack(decoded, axis=0)
    finally:
        cap.release()


def _decode_video_decord(
    ref: VideoRef,
    config: VideoDecodeConfig,
    *,
    sample_index: int | None,
) -> np.ndarray:
    try:
        from decord import VideoReader, cpu
    except ImportError as exc:
        raise ImportError("VideoDecodeConfig(decoder='decord') requires decord.") from exc
    path = ref.path
    if path is None:
        raise ValueError("decord video decoding requires a filesystem path.")
    reader = VideoReader(str(path), ctx=cpu(0))
    indices = _sample_video_indices(len(reader), config, sample_index=sample_index)
    return reader.get_batch(indices.astype(np.int64).tolist()).asnumpy()


def _decode_video_torchcodec(
    ref: VideoRef,
    config: VideoDecodeConfig,
    *,
    sample_index: int | None,
) -> np.ndarray:
    try:
        import torch
        from torchcodec.decoders import VideoDecoder
    except ImportError as exc:
        raise ImportError("VideoDecodeConfig(decoder='torchcodec') requires torchcodec and torch.") from exc

    path = ref.path
    if path is None:
        raise ValueError("torchcodec video decoding requires a filesystem path.")

    decoder = VideoDecoder(str(path))
    total_frames = int(decoder.metadata.num_frames or len(decoder))
    if total_frames <= 0:
        raise ValueError(f"Could not determine the frame count of {path}")
    indices = _sample_video_indices(total_frames, config, sample_index=sample_index)
    # frame indices, not seconds (get_frame_at takes an index); one call decodes the whole clip
    batch = decoder.get_frames_at(indices=[int(i) for i in indices])
    frames = []
    for data in batch.data:
        if isinstance(data, torch.Tensor):
            arr = data.detach().cpu().numpy()
        else:
            arr = np.asarray(data)
        if arr.ndim == 3 and arr.shape[0] in (1, 3, 4):
            arr = np.transpose(arr, (1, 2, 0))
        if arr.dtype.kind == "f" and arr.max(initial=0) <= 1.0:
            arr = np.clip(arr * 255.0, 0, 255).astype(np.uint8)
        else:
            arr = arr.astype(np.uint8, copy=False)
        frames.append(arr[..., :3])
    return np.stack(frames, axis=0)


def _sample_video_indices(
    total_frames: int,
    config: VideoDecodeConfig,
    *,
    sample_index: int | None,
) -> np.ndarray:
    total_frames = int(total_frames)
    if total_frames <= 0:
        raise ValueError("Cannot sample frames from an empty video.")
    num_frames = int(config.num_frames)
    stride = int(config.frame_stride)

    if config.sampling == "uniform":
        if total_frames >= num_frames:
            return np.rint(np.linspace(0, total_frames - 1, num_frames)).astype(np.int64)
        return _pad_video_indices(np.arange(total_frames, dtype=np.int64), config)

    span = (num_frames - 1) * stride + 1
    if total_frames >= span:
        if config.sampling == "start":
            start = 0
        elif config.sampling == "center":
            start = (total_frames - span) // 2
        elif config.sampling == "random":
            if config.seed is None:
                rng = np.random.default_rng()
            else:
                idx_seed = 0 if sample_index is None else int(sample_index)
                rng = np.random.default_rng(int(config.seed) + idx_seed)
            start = int(rng.integers(0, total_frames - span + 1))
        else:  # pragma: no cover - VideoDecodeConfig validates this.
            raise ValueError(f"Unknown sampling strategy {config.sampling!r}.")
        return start + np.arange(num_frames, dtype=np.int64) * stride

    base = np.arange(0, total_frames, stride, dtype=np.int64)
    if base.size == 0:
        base = np.array([0], dtype=np.int64)
    return _pad_video_indices(base[:num_frames], config)


def _pad_video_indices(indices: np.ndarray, config: VideoDecodeConfig) -> np.ndarray:
    num_frames = int(config.num_frames)
    if indices.size >= num_frames:
        return indices[:num_frames].astype(np.int64)
    if config.pad == "error":
        raise ValueError(f"Video has only {indices.size} sampled frames, but num_frames={num_frames}.")
    if config.pad == "repeat_last":
        pad = np.full(num_frames - indices.size, int(indices[-1]), dtype=np.int64)
        return np.concatenate([indices.astype(np.int64), pad])
    if config.pad == "loop":
        return np.resize(indices.astype(np.int64), num_frames)
    raise ValueError(f"Unknown pad strategy {config.pad!r}.")


def _format_decoded_video_frames(
    frames: np.ndarray,
    config: VideoDecodeConfig,
    *,
    sample_index: int | None,
):
    frames = np.asarray(frames)
    if frames.ndim != 4:
        raise ValueError(f"Decoded video must have shape (T, H, W, C), got {frames.shape}.")
    if frames.shape[-1] > 3:
        frames = frames[..., :3]
    frames = _resize_video_frames(frames, config)
    frames = _crop_video_frames(frames, config, sample_index=sample_index)

    if config.dtype == "float32":
        frames = frames.astype(np.float32, copy=False)
        if config.scale == "zero_one":
            frames = frames / 255.0
    elif config.dtype == "uint8":
        frames = frames.astype(np.uint8, copy=False)
    else:  # pragma: no cover - VideoDecodeConfig validates this.
        raise ValueError(f"Unknown decoded dtype {config.dtype!r}.")

    frames = _layout_video_frames(frames, config.layout)
    if config.output == "numpy":
        return np.ascontiguousarray(frames)
    if config.output == "torch":
        import torch

        return torch.from_numpy(np.ascontiguousarray(frames))
    raise ValueError(f"Unknown decoded output {config.output!r}.")


def _resize_video_frames(frames: np.ndarray, config: VideoDecodeConfig) -> np.ndarray:
    if config.resize is None:
        return frames
    try:
        import cv2
    except ImportError as exc:
        raise ImportError("VideoDecodeConfig(resize=...) requires opencv-python.") from exc
    if isinstance(config.resize, int):
        height = width = int(config.resize)
    else:
        height, width = config.resize
    resized = [cv2.resize(frame, (int(width), int(height)), interpolation=cv2.INTER_AREA) for frame in frames]
    return np.stack(resized, axis=0)


def _crop_video_frames(
    frames: np.ndarray,
    config: VideoDecodeConfig,
    *,
    sample_index: int | None,
) -> np.ndarray:
    if config.crop == "none":
        return frames
    if config.resize is None:
        raise ValueError("VideoDecodeConfig(crop=...) requires resize to define the crop size.")
    if isinstance(config.resize, int):
        crop_h = crop_w = int(config.resize)
    else:
        crop_h, crop_w = config.resize
    _, height, width, _ = frames.shape
    if crop_h > height or crop_w > width:
        raise ValueError(f"Crop size {(crop_h, crop_w)} exceeds frame size {(height, width)}.")
    if config.crop == "center":
        top = (height - crop_h) // 2
        left = (width - crop_w) // 2
    elif config.crop == "random":
        if config.seed is None:
            rng = np.random.default_rng()
        else:
            idx_seed = 0 if sample_index is None else int(sample_index)
            rng = np.random.default_rng(int(config.seed) + idx_seed)
        top = int(rng.integers(0, height - crop_h + 1))
        left = int(rng.integers(0, width - crop_w + 1))
    else:  # pragma: no cover - VideoDecodeConfig validates this.
        raise ValueError(f"Unknown crop mode {config.crop!r}.")
    return frames[:, top : top + crop_h, left : left + crop_w, :]


def _layout_video_frames(frames: np.ndarray, layout: str) -> np.ndarray:
    if layout == "THWC":
        return frames
    if layout == "TCHW":
        return np.transpose(frames, (0, 3, 1, 2))
    if layout == "CTHW":
        return np.transpose(frames, (3, 0, 1, 2))
    raise ValueError(f"Unknown decoded video layout {layout!r}.")


class StableDatasetDict(dict):
    """Dict of ``split_name -> StableDataset``."""

    def materialize(self, path: Path | str | None = None, spec: Mapping | None = None, **kwargs) -> StableDatasetDict:
        """Each split materialized (see :meth:`StableDataset.materialize`), at ``path/<split>`` when ``path`` is given."""
        return StableDatasetDict(
            {
                name: ds.materialize(None if path is None else Path(path) / name, spec, **kwargs)
                for name, ds in self.items()
            }
        )

    def reencode(self, spec: Mapping | None = None, *, into: Path | str | None = None, **kwargs) -> StableDatasetDict:
        """Each split re-encoded (see :meth:`StableDataset.reencode`), into ``into/<split>`` when ``into`` is given."""
        return StableDatasetDict(
            {
                name: ds.reencode(spec, into=None if into is None else Path(into) / name, **kwargs)
                for name, ds in self.items()
            }
        )

    def set_video_decode(
        self,
        config: VideoDecodeConfig | Mapping | None = None,
        **kwargs,
    ) -> StableDatasetDict:
        """Return a split dict where each split applies the same video decode view."""
        return StableDatasetDict(
            {split: dataset.set_video_decode(config, **kwargs) for split, dataset in self.items()}
        )
