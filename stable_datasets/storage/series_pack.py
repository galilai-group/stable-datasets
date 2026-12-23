"""A Series column as one flat file of row-major array bytes, so a window or a set of patches is a few ``pread`` calls.

Lance reads a large binary row whole and cannot read part of it (about 2.3 ms per MB whatever the column), so a loader
that crops 1024 of 4000 steps still pays for all 4000. The first loader over a ``Series`` column packs its values once
into ``_series.<column>.<id>.bin`` next to the Lance dataset (``<id>`` names the Lance data files, so a rewritten store
gets a new pack); every later one memory-maps the index (a start offset and a length per row) and reads exactly the
byte ranges a window needs, straight into the batch tensor:

    pack = series_pack(dataset, "eeg")
    window, stats = pack.read(rows, starts, 1024)          # (B, 1024, C), each row's steps [start, start + 1024)

A pack needs every row of the column to share one dtype and trailing shape (``(T, C)`` with one ``C``).
"""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from loguru import logger as logging

from .record_index import RecordIndex


_CHUNK_BYTES = 256 << 20


@dataclass(frozen=True)
class ReadStats:
    """What :meth:`SeriesPack.read` fetched: bytes and ``pread`` calls, and the bytes of the rows it read from."""

    bytes_read: int
    reads: int
    row_bytes: int


class SeriesPack:
    def __init__(self, index: RecordIndex, blob: str, dtype: str):
        self.index, self.blob, self.dtype = index, str(blob), np.dtype(dtype)
        self.trailing = tuple(int(d) for d in index.meta["trailing"])
        self.step_bytes = int(np.prod(self.trailing, dtype=np.int64)) * self.dtype.itemsize
        self._source = None

    def __len__(self) -> int:
        return len(self.index)

    def __getstate__(self):
        return {"index": self.index, "blob": self.blob, "dtype": self.dtype.str}

    def __setstate__(self, state):
        self.__init__(state["index"], state["blob"], state["dtype"])

    @property
    def source(self):
        if self._source is None:
            from .sources import LocalSource

            self._source = LocalSource([self.blob])
        return self._source

    def lengths(self, rows) -> np.ndarray:
        """Steps (``T``) of each of ``rows``."""
        return np.asarray(self.index.columns["t"][np.asarray(rows, np.int64)], np.int64)

    def read(
        self,
        rows,
        starts,
        length: int,
        *,
        boxes=None,
        pad_value: float | int = 0,
        pin: bool = False,
        share: bool = False,
        out=None,
    ):
        """``(B, length, *trailing)`` windows, row ``i`` holding steps ``[starts[i], starts[i] + length)`` of ``rows[i]``
        (short rows end in ``pad_value``), and the :class:`ReadStats`.

        ``boxes`` = ``(sample, t0, t1)`` reads only those step ranges of each row (a sparse window: the rest of the
        window is zeros); without it each row's whole window is read. ``pin``
        reads into page-locked memory, for a host-to-device copy in this process. ``share`` reads, inside a DataLoader
        worker, into shared memory, for a window that is handed to the main process as it is. ``out`` is an optional
        pre-allocated contiguous tensor of shape ``(B, length, *trailing)`` and the pack's dtype to read into in place.
        """
        import torch

        rows = np.asarray(rows, np.int64)
        n = len(rows)
        starts = np.asarray(starts, np.int64)
        t = self.lengths(rows)
        lo, hi = starts, np.minimum(starts + length, t)
        if boxes is None:
            sample, t0, t1 = np.arange(n, dtype=np.int64), lo, hi
        else:
            sample, t0, t1 = (np.asarray(a, np.int64) for a in boxes)
            t0, t1 = np.maximum(t0, lo[sample]), np.minimum(t1, hi[sample])
        keep = t1 > t0
        sample, t0, t1 = _merge(sample[keep], t0[keep], t1[keep])

        shape = (n, int(length), *self.trailing)
        dtype = torch.from_numpy(np.empty(0, self.dtype)).dtype
        if out is None:
            out = handoff_empty(shape, dtype, pin=pin, share=share)
        elif tuple(out.shape) != shape or out.dtype != dtype or not out.is_contiguous():
            raise ValueError(
                f"out must be a contiguous {dtype} tensor of shape {shape}, got {tuple(out.shape)} {out.dtype}"
            )
        if (hi - lo < length).any():
            out.fill_(pad_value)
        elif len(t0) > n:
            out.zero_()
        sb = self.step_bytes
        size = (t1 - t0) * sb
        offset = self.index.columns["pos"][rows[sample]] + t0 * sb
        dst = (sample * length + t0 - starts[sample]) * sb
        if len(size):
            self.source.read_into(
                np.zeros(len(size), np.int64), offset, size, out.view(torch.uint8).numpy().reshape(-1), dst
            )
        return out, ReadStats(int(size.sum()), len(size), int((t * sb).sum()))


def handoff_empty(shape, dtype, *, pin: bool = False, share: bool = True):
    """An uninitialised tensor for a batch that is about to leave this process.

    In a DataLoader worker it is allocated in shared memory, so the worker fills it in place and the hand-off to the
    main process copies nothing (a plain tensor is copied into shared memory when it is put on the result queue)."""
    import torch

    out = torch.empty(shape, dtype=dtype, pin_memory=pin)
    if share and not pin and torch.utils.data.get_worker_info() is not None:
        out.share_memory_()
    return out


def _merge(sample, t0, t1):
    """Step ranges of each row, sorted, with those that overlap or touch joined."""
    if len(t0) < 2:
        return sample, t0, t1
    order = np.lexsort((t0, sample))
    sample, t0, t1 = sample[order], t0[order], t1[order]
    span = int(t1.max()) + 1
    end = np.maximum.accumulate(sample * span + t1) - sample * span
    new = np.r_[True, (sample[1:] != sample[:-1]) | (t0[1:] > end[:-1])]
    first = np.flatnonzero(new)
    return sample[first], t0[first], np.maximum.reduceat(t1, first)


__all__ = ["ReadStats", "SeriesPack", "series_pack"]


def series_pack(dataset, column: str) -> SeriesPack:
    """The pack of ``column`` for every physical row of the Lance store ``dataset`` reads (built on first use)."""
    cache = dataset._cache_dir
    lance = getattr(dataset._backend, "_dataset", None)
    if cache is None or lance is None:
        raise ValueError("a Series pack needs a dataset read from a Lance store on local disk")
    dtype = np.dtype(dataset.features[column].dtype)
    files = ",".join(d.path for f in lance.get_fragments() for d in f.data_files())
    stamp = hashlib.sha1(f"{lance.version}:{files}".encode()).hexdigest()[:12]
    blob = Path(cache) / f"_series.{column}.{stamp}.bin"
    index = RecordIndex.shared(
        f"series:{os.path.abspath(blob)}",
        lambda root: _build(dataset, column, dtype, blob, root),
        nbytes=dataset._backend.num_rows * 16,
        owner=os.path.abspath(blob),
    )
    return SeriesPack(index, str(blob), dtype.str)


def _build(dataset, column: str, dtype: np.dtype, blob: Path, root: str) -> None:
    from filelock import FileLock

    backend = dataset._backend
    n_rows = backend.num_rows
    logging.info(f"SERIES PACK of {column!r}: writing {n_rows} rows to {blob} (once; later loaders map it)")
    tmp = blob.with_name(blob.name + ".tmp")
    lengths = np.zeros(n_rows, np.int64)
    sizes = np.zeros(n_rows, np.int64)
    trailing: tuple[int, ...] | None = None
    with FileLock(f"{blob}.lock"):
        write = not blob.exists()
        out = open(tmp, "wb") if write else None
        try:
            at, step = 0, 64
            while at < n_rows:
                rows = np.arange(at, min(at + step, n_rows))
                values = backend.take(rows, [column])[column]
                chunk = 0
                for r, v in zip(rows.tolist(), values):
                    if v is None:
                        raise ValueError(f"column {column!r} has a null at row {r}: a Series pack needs every row")
                    shape = tuple(int(d) for d in v["shape"])
                    if not shape or (trailing is not None and shape[1:] != trailing):
                        raise ValueError(
                            f"column {column!r}: row {r} has shape {shape}, but a Series pack needs one trailing "
                            f"shape for every row (the first rows have {trailing})"
                        )
                    trailing = shape[1:]
                    if len(v["values"]) != int(np.prod(shape, dtype=np.int64)) * dtype.itemsize:
                        raise ValueError(
                            f"column {column!r}: row {r} holds {len(v['values'])} bytes for shape {shape}"
                        )
                    lengths[r], sizes[r] = shape[0], len(v["values"])
                    chunk += len(v["values"])
                if out is not None:
                    out.write(b"".join(v["values"] for v in values))
                at += len(rows)
                step = int(np.clip(_CHUNK_BYTES // max(chunk // len(rows), 1), 1, 4096))
            if out is not None:
                out.close()
                tmp.replace(blob)
                for stale in blob.parent.glob(f"_series.{column}.*.bin"):
                    if stale != blob:
                        stale.unlink(missing_ok=True)
        finally:
            if out is not None:
                out.close()
            tmp.unlink(missing_ok=True)
    pos = np.concatenate(([0], np.cumsum(sizes)[:-1])).astype(np.int64) if n_rows else np.zeros(0, np.int64)
    RecordIndex.write(
        root,
        [str(blob)],
        {"pos": pos, "t": lengths},
        dtype=dtype.str,
        trailing=list(trailing or ()),
    )
