"""Lance implementation of :class:`StorageBackend`.

:class:`LanceBackend` is a thin, read-only wrapper over ``lance.LanceDataset`` that returns Arrow tables and batches
through the same protocol as :class:`TableBackend`, so :class:`StableDataset` consumes either interchangeably. In-memory
operations (``rename_column``, ``add_column``, ``map``, derived subsets) always produce a fresh :class:`TableBackend`.

* **Shards are fragments.** ``num_shards`` is the fragment count and ``iter_batches(shard_indices=...)`` iterates only
  those fragments.
* **Blob columns read as bytes.** A blob-encoded column (``lance-encoding:blob``: the planner's image stores keep
  their JPEGs so) comes back from Lance as descriptors; this backend returns its bytes like any binary column. A
  local dataset's ``take`` reads them straight from the data files by descriptor (``storage.lance_files``), scans use
  Lance's own ``blob_handling``.
* **Pickling is URI-based.** Only the dataset URI, storage options, Lance version and cached row/shard counts are
  pickled; unpickling reopens by URI (a local path or e.g. ``s3://bucket/prefix``; ``storage_options`` go to
  ``lance.dataset``).
* **Versions are pinned.** The backend reads one Lance version: the ``version`` argument, else the version it opens
  first, so pickled copies in DataLoader workers read the same version as the parent.
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pyarrow as pa

from ...core import _uri
from .. import lance_files
from ._arrow import ArrowReads


class LanceBackend(ArrowReads):
    def __init__(
        self,
        *,
        uri: str | Path,
        batch_readahead: int = 8,
        shard_row_counts: list[int] | None = None,
        storage_options: dict | None = None,
        version: int | None = None,
    ):
        """
        Parameters
        ----------
        uri : str or Path
            Local path or URI of the Lance dataset.
        batch_readahead : int, default 8
            Number of RecordBatches Lance reads ahead in the scanner
            when ``iter_batches`` is called. Matches Lance's own
            ``lance.torch.data.LanceDataset`` example which uses
            ``batch_readahead=8``. Higher values increase memory use
            during iteration but improve throughput on high-latency
            storage. Ignored by ``take``/``get_row``/``slice``.
        shard_row_counts : list of int, optional
            Row count of each fragment, from the cache metadata. With
            this value, the shape properties do not open the dataset.
        storage_options : dict, optional
            Object store options for ``lance.dataset``.
        version : int, optional
            Lance version to read. ``None`` pins the version that the
            backend opens first.
        """
        self._uri = os.fspath(uri)
        self._storage_options = storage_options
        self._version = version
        self._ds = None  # opened lazily so DataLoader workers re-open after fork
        self._blobs = None  # (blob columns, their file layout and reader), made on first use in each process
        self._shard_row_counts = list(shard_row_counts) if shard_row_counts is not None else None
        self._cached_num_rows: int | None = None
        self._cached_num_shards: int | None = None
        if self._shard_row_counts is not None:
            self._cached_num_rows = sum(self._shard_row_counts)
            self._cached_num_shards = len(self._shard_row_counts)
        self._batch_readahead = int(batch_readahead)

    # -- Lazy open ------------------------------------------------------------
    #
    # The Lance dataset opens lazily in each process. Opening initializes
    # Lance's Rust runtime, so worker-based callers should pass cached
    # metadata and leave this property untouched before DataLoader forks.

    @property
    def _dataset(self):
        if self._ds is None:
            import lance

            self._ds = lance.dataset(self._uri, version=self._version, storage_options=self._storage_options)
            self._version = self._ds.version
        return self._ds

    @property
    def blob_columns(self) -> list[str]:
        """The blob-encoded columns of the dataset (empty for most stores)."""
        return self._blob_state()[0]

    def _blob_state(self):
        if self._blobs is None:
            names = lance_files.blob_columns(self._dataset.schema)
            reader = None
            local = _uri.local_path(self._uri)
            if names and local is not None:
                from ..sources import LocalSource

                frags = self._dataset.get_fragments()
                files, data_fid, side_fid = lance_files.blob_files(str(local), frags)
                frag_start = np.cumsum([0] + [f.count_rows() for f in frags])
                reader = (LocalSource(files), data_fid, side_fid, frag_start)
            self._blobs = (names, reader)
        return self._blobs

    @property
    def version(self) -> int:
        """Lance version that this backend reads."""
        return self._dataset.version

    # -- Shape ----------------------------------------------------------------

    @property
    def num_rows(self) -> int:
        if self._cached_num_rows is None:
            self._cached_num_rows = self._dataset.count_rows()
        return self._cached_num_rows

    @property
    def num_shards(self) -> int:
        if self._cached_num_shards is None:
            self._cached_num_shards = len(self._dataset.get_fragments())
        return self._cached_num_shards

    @property
    def shard_row_counts(self) -> list[int]:
        """Row count of each fragment, in fragment order."""
        if self._shard_row_counts is None:
            self._shard_row_counts = [fragment.count_rows() for fragment in self._dataset.get_fragments()]
        return list(self._shard_row_counts)

    @property
    def is_file_backed(self) -> bool:
        return True

    @property
    def cache_dir(self) -> Path | None:
        """Local cache directory, or ``None`` for a remote URI."""
        return _uri.local_path(self._uri)

    @property
    def schema(self) -> pa.Schema:
        """The dataset's schema, a blob column as the ``large_binary`` its reads give."""
        schema = self._dataset.schema
        for name in self.blob_columns:
            i = schema.get_field_index(name)
            schema = schema.set(i, pa.field(name, pa.large_binary(), metadata=schema.field(i).metadata))
        return schema

    # -- Materialization ------------------------------------------------------

    @property
    def table(self) -> pa.Table:
        """Full materialization as a single ``pa.Table``.

        Expensive for large datasets. Use ``get_row``, ``take``,
        ``slice``, or ``iter_batches`` on hot paths.
        """
        return self._dataset.to_table(**self._scan_options())

    def _scan_options(self) -> dict:
        return {"blob_handling": "all_binary"} if self.blob_columns else {}

    # -- Random access --------------------------------------------------------

    def get_row(self, idx: int) -> dict:
        row = self._arrow_take([int(idx)]).to_pydict()
        return {k: v[0] for k, v in row.items()}

    def _arrow_take(self, indices: np.ndarray | list[int]) -> pa.Table:
        return self._arrow_take_columns(indices, None)

    def _arrow_take_columns(self, indices: np.ndarray | list[int], columns: list[str] | None) -> pa.Table:
        rows = np.asarray(indices, dtype=np.int64)
        if rows.size == 0:
            empty = self.schema.empty_table()
            return empty if columns is None else empty.select(columns)
        table = self._dataset.take(rows.tolist(), columns=columns)
        for name in self.blob_columns:
            if name in table.column_names:
                table = table.set_column(
                    table.schema.get_field_index(name), name, self._blob_bytes(name, rows, table.column(name))
                )
        return table

    def _blob_bytes(self, name: str, rows: np.ndarray, descriptors) -> pa.Array:
        """The bytes of ``rows`` of blob column ``name``, given as ``descriptors`` by ``take``."""
        reader = self._blob_state()[1]
        if reader is None:  # a remote dataset: Lance's own reader
            blobs = self._dataset.read_blobs(name, indices=rows.tolist(), preserve_order=True)
            return pa.array([b for _, b in blobs], pa.large_binary())
        source, data_fid, side_fid, frag_start = reader
        descriptors = descriptors.combine_chunks()
        frag = np.searchsorted(frag_start, rows, side="right") - 1
        fid, pos, size = lance_files.blob_locations(descriptors, frag, data_fid, side_fid)
        offsets = np.concatenate(([0], np.cumsum(size)))
        data = np.empty(int(offsets[-1]), np.uint8)
        source.read_into(fid, pos, size, data, offsets[:-1])
        valid = (
            None
            if descriptors.null_count == 0
            else pa.py_buffer(np.packbits(descriptors.is_valid().to_numpy(False), bitorder="little"))
        )
        return pa.Array.from_buffers(
            pa.large_binary(), len(rows), [valid, pa.py_buffer(offsets), pa.py_buffer(data)], descriptors.null_count
        )

    def _arrow_slice(self, start: int, length: int) -> pa.Table:
        return self._dataset.to_table(offset=start, limit=length, **self._scan_options())

    # -- Sequential iteration -------------------------------------------------

    def _arrow_batches(
        self,
        shard_indices: list[int] | None = None,
        shuffle: bool = False,
        seed: int | None = None,
    ) -> Iterator[pa.RecordBatch]:
        """Yield record batches from Lance fragments.

        ``shard`` maps to Lance ``Fragment``: ``shard_indices`` iterates only those fragments.

        With ``shuffle=True``, shuffle the fragment order. A ``seed`` of
        ``None`` gives a different order on each call.
        """
        fragments = self._dataset.get_fragments()

        if shard_indices is not None:
            fragments = [fragments[i] for i in shard_indices]

        if shuffle:
            rng = np.random.default_rng(seed)
            order = np.arange(len(fragments))
            rng.shuffle(order)
            fragments = [fragments[i] for i in order]

        for frag in fragments:
            yield from frag.to_batches(batch_readahead=self._batch_readahead, **self._scan_options())

    # -- Pickle / DataLoader compatibility ------------------------------------
    # Lance datasets reopen in constant time from a URI, so worker state
    # is just the path plus cached row/shard counts.

    def __getstate__(self) -> dict:
        return {
            "uri": self._uri,
            "storage_options": self._storage_options,
            "version": self._version,
            "num_rows": self._cached_num_rows,
            "num_shards": self._cached_num_shards,
            "shard_row_counts": self._shard_row_counts,
            "batch_readahead": self._batch_readahead,
        }

    def __setstate__(self, state: dict) -> None:
        self._uri = state["uri"]
        self._storage_options = state["storage_options"]
        self._version = state["version"]
        self._ds = None
        self._blobs = None
        self._cached_num_rows = state.get("num_rows")
        self._cached_num_shards = state.get("num_shards")
        self._shard_row_counts = state.get("shard_row_counts")
        self._batch_readahead = state.get("batch_readahead", 8)
