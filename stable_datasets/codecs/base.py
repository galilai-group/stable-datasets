"""The Codec interface: what a stored record's bytes mean, and which of its units a region needs."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import numpy as np


@dataclass(frozen=True)
class Units:
    """Unit ids per sample, in CSR form: sample i needs ``ids[offsets[i] : offsets[i + 1]]`` (sorted, unique)."""

    offsets: np.ndarray
    ids: np.ndarray

    def __len__(self) -> int:
        return len(self.offsets) - 1

    def of(self, i: int) -> np.ndarray:
        return self.ids[self.offsets[i] : self.offsets[i + 1]]

    def sample(self) -> np.ndarray:
        """The sample of every entry of ``ids``."""
        return np.repeat(np.arange(len(self)), np.diff(self.offsets))

    @staticmethod
    def from_lists(lists) -> Units:
        sizes = [len(x) for x in lists]
        offsets = np.concatenate(([0], np.cumsum(sizes))).astype(np.int64)
        ids = np.concatenate([np.asarray(x, np.int64) for x in lists]) if lists else np.zeros(0, np.int64)
        return Units(offsets, ids.astype(np.int64))


@runtime_checkable
class Codec(Protocol):
    """A record is stored as units: pieces that decode on their own (an MCU of a restart-coded JPEG, a chunk of an
    array, the frames of a GOP). ``cover`` says which units a region of each record needs, dependencies included,
    so a reader fetches and decodes only those. Formats without random access have one unit per record."""

    name: str
    channels_last: bool

    def shapes(self, meta: dict[str, np.ndarray], record: np.ndarray) -> np.ndarray:
        """(n, ndim) spatial shape of each record."""
        ...

    def header_size(self, meta: dict[str, np.ndarray], record: np.ndarray) -> np.ndarray:
        """Bytes at the start of each record that every partial decode needs (0: none)."""
        ...

    def unit_ranges(self, meta, ragged, ragged_off, record, units: Units) -> tuple[np.ndarray, np.ndarray]:
        """(start, size) inside the record's bytes of every unit ``units`` names."""
        ...

    def decode_units(self, header, pieces, ids, meta_row: dict, box) -> np.ndarray:
        """The pixels (voxels) of ``box`` from the record's header bytes and the fetched units ``ids``."""
        ...

    def cover(self, meta: dict[str, np.ndarray], record: np.ndarray, boxes) -> Units:
        """Units of ``record[i]`` that ``boxes`` needs. ``meta`` holds per-record arrays; ``boxes`` is either
        an ``(n, 2 * ndim)`` array of single boxes ``(start_0, ..., start_k, stop_0, ..., stop_k)`` or a CSR
        multi-box :class:`~stable_datasets.transforms.Regions`."""
        ...


def grid_cover(shape: np.ndarray, unit: np.ndarray, boxes: np.ndarray) -> Units:
    """Ids of the cells of a regular grid that each box overlaps, cells numbered in row-major order.

    shape, unit: (n, ndim) record sizes and cell sizes; boxes: (n, 2 * ndim) starts then stops, clipped to the
    record. An empty box needs no cells.
    """
    shape, unit, boxes = (np.asarray(x, np.int64) for x in (shape, unit, boxes))
    n, ndim = shape.shape
    if boxes.shape != (n, 2 * ndim):
        raise ValueError(f"boxes must be (n, {2 * ndim}), got {boxes.shape}")
    lo = np.clip(boxes[:, :ndim], 0, shape)
    hi = np.clip(boxes[:, ndim:], 0, shape)
    cells = -(-shape // unit)
    first = lo // unit
    empty = (hi <= lo).any(axis=1)
    safe_hi = np.maximum(hi, 1)
    span = np.where(empty[:, None], 0, (safe_hi - 1) // unit - first + 1)
    counts = np.prod(span, axis=1, dtype=np.int64)
    offsets = np.empty(n + 1, np.int64)
    offsets[0] = 0
    np.cumsum(counts, out=offsets[1:])
    total = int(offsets[-1])
    if total == 0:
        return Units(offsets, np.zeros(0, np.int64))

    strides = np.ones((n, ndim), np.int64)
    for d in range(ndim - 2, -1, -1):
        strides[:, d] = strides[:, d + 1] * cells[:, d + 1]
    base_id = (first * strides).sum(axis=1)

    sample = np.repeat(np.arange(n, dtype=np.int64), counts)
    rem = np.arange(total, dtype=np.int64) - np.repeat(offsets[:-1], counts)
    ids = base_id[sample]
    for d in range(ndim - 1, -1, -1):
        if d > 0:
            rem, coord = np.divmod(rem, span[sample, d])
        else:
            coord = rem
        if d == ndim - 1:
            ids += coord
        else:
            ids += coord * strides[sample, d]
    return Units(offsets, ids)


def grid_cover_regions(
    shape: np.ndarray,
    unit: np.ndarray,
    boxes: np.ndarray,
    offsets: np.ndarray,
) -> Units:
    """Vectorized deduplicated grid coverage over multi-box CSR regions.

    ``shape``, ``unit``: ``(n, ndim)`` record sizes and cell sizes; ``boxes``: ``(M, 2 * ndim)`` starts then stops;
    ``offsets``: ``(n + 1,)`` CSR offsets assigning boxes to samples. Every grid cell overlapped by one or more
    boxes of sample ``i`` is returned at most once, in ascending row-major cell-id order.

    Each box covers one contiguous run of cells per row of its footprint, so the union is a difference array over the
    batch's cells (``O(cells + runs)``) rather than a sort of every (box, cell) pair. Batches whose grids are far
    larger than their footprints (huge slides, tiny patches) take :func:`_grid_cover_regions_sorted`.
    """
    shape = np.atleast_2d(np.asarray(shape, dtype=np.int64))
    unit = np.broadcast_to(np.atleast_2d(np.asarray(unit, dtype=np.int64)), shape.shape)
    boxes = np.asarray(boxes, dtype=np.int64)
    offsets = np.asarray(offsets, dtype=np.int64)
    n = len(offsets) - 1
    if len(shape) != n:
        raise ValueError(f"shape length {len(shape)} does not match {n} samples")
    empty_units = Units(np.zeros(n + 1, dtype=np.int64), np.zeros(0, dtype=np.int64))
    if len(boxes) == 0:
        return empty_units
    ndim = shape.shape[1]
    if boxes.shape != (len(boxes), 2 * ndim):
        raise ValueError(f"boxes must be (M, {2 * ndim}), got {boxes.shape}")

    box_sample = np.repeat(np.arange(n, dtype=np.int64), np.diff(offsets))
    shp, un = shape[box_sample], unit[box_sample]
    lo = np.clip(boxes[:, :ndim], 0, shp)
    hi = np.clip(boxes[:, ndim:], 0, shp)
    first = lo // un
    live = ~(hi <= lo).any(axis=1)
    span = np.where(live[:, None], (np.maximum(hi, 1) - 1) // un - first + 1, 0)
    if not live.any():
        return empty_units

    cells = -(-shape // unit)
    cells_per_sample = np.prod(cells, axis=1, dtype=np.int64)
    total_cells = int(cells_per_sample.sum())
    covered_pairs = int(np.prod(span, axis=1, dtype=np.int64).sum())
    if total_cells > 4 * covered_pairs + (1 << 16):
        return _grid_cover_regions_sorted(shape, unit, boxes, offsets)

    live_idx = np.flatnonzero(live)
    first, span, sample = first[live_idx], span[live_idx], box_sample[live_idx]
    strides = np.ones((n, ndim), np.int64)
    for d in range(ndim - 2, -1, -1):
        strides[:, d] = strides[:, d + 1] * cells[:, d + 1]
    cell_off = np.zeros(n + 1, np.int64)
    np.cumsum(cells_per_sample, out=cell_off[1:])

    lines_per_box = np.prod(span[:, :-1], axis=1, dtype=np.int64)
    box_of_line = np.repeat(np.arange(len(sample), dtype=np.int64), lines_per_box)
    rem = np.arange(len(box_of_line), dtype=np.int64) - np.repeat(
        np.cumsum(lines_per_box) - lines_per_box, lines_per_box
    )
    line_sample = sample[box_of_line]
    run_start = cell_off[line_sample] + first[box_of_line, ndim - 1]
    for d in range(ndim - 2, -1, -1):
        rem, coord = np.divmod(rem, span[box_of_line, d])
        run_start += (first[box_of_line, d] + coord) * strides[line_sample, d]
    run_end = run_start + span[box_of_line, ndim - 1]

    delta = np.bincount(run_start, minlength=total_cells + 1) - np.bincount(run_end, minlength=total_cells + 1)
    covered = np.flatnonzero(np.cumsum(delta[:total_cells]) > 0)
    offsets_out = np.searchsorted(covered, cell_off).astype(np.int64)
    return Units(offsets_out, covered - np.repeat(cell_off[:-1], np.diff(offsets_out)))


def _grid_cover_regions_sorted(
    shape: np.ndarray,
    unit: np.ndarray,
    boxes: np.ndarray,
    offsets: np.ndarray,
) -> Units:
    """:func:`grid_cover_regions` by expanding every (box, cell) pair, sorting and dropping duplicates."""
    n = len(offsets) - 1
    counts = np.diff(offsets)
    box_sample = np.repeat(np.arange(n, dtype=np.int64), counts)
    box_units = grid_cover(shape[box_sample], unit[box_sample], boxes)
    if len(box_units.ids) == 0:
        return Units(np.zeros(n + 1, dtype=np.int64), np.zeros(0, dtype=np.int64))

    unit_sample = box_sample[box_units.sample()]
    unit_id = box_units.ids

    order = np.lexsort((unit_id, unit_sample))
    s_sorted = unit_sample[order]
    u_sorted = unit_id[order]
    keep = np.empty(len(order), dtype=bool)
    keep[0] = True
    keep[1:] = (s_sorted[1:] != s_sorted[:-1]) | (u_sorted[1:] != u_sorted[:-1])
    s_uniq = s_sorted[keep]
    u_uniq = u_sorted[keep]

    u_counts = np.bincount(s_uniq, minlength=n)
    out_offsets = np.empty(n + 1, dtype=np.int64)
    out_offsets[0] = 0
    np.cumsum(u_counts, out=out_offsets[1:])
    return Units(out_offsets, u_uniq)


def cover_grid_or_regions(shape: np.ndarray, unit: np.ndarray, boxes_or_regions) -> Units:
    """Dispatch ``Codec.cover`` for either single-box ``(n, 2 * ndim)`` arrays or multi-box CSR ``Regions``."""
    if hasattr(boxes_or_regions, "boxes") and hasattr(boxes_or_regions, "offsets"):
        return grid_cover_regions(shape, unit, boxes_or_regions.boxes, boxes_or_regions.offsets)
    return grid_cover(shape, unit, boxes_or_regions)


def ragged_unit_ranges(
    ragged: np.ndarray,
    ragged_off: np.ndarray,
    record: np.ndarray,
    units: Units,
    *,
    stride_pad: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """(relative_start, size) of each unit in ``units``, computing prefix sums only over the batch's records.

    ``ragged`` holds per-unit byte sizes back to back for all records; ``ragged_off`` gives each record's start
    offset into ``ragged``. ``stride_pad`` adds a fixed per-unit byte overhead (e.g. 2-byte JPEG restart markers)
    to offsets without including it in the returned unit sizes.
    """
    if len(units.ids) == 0:
        empty = np.zeros(0, np.int64)
        return empty, empty

    record = np.asarray(record, np.int64)
    ragged_off = np.asarray(ragged_off, np.int64)
    u_rec, inv = np.unique(record, return_inverse=True)
    r_start = ragged_off[u_rec]
    r_len = ragged_off[u_rec + 1] - r_start
    b_off = np.empty(len(u_rec) + 1, np.int64)
    b_off[0] = 0
    np.cumsum(r_len, out=b_off[1:])
    total_seg = int(b_off[-1])

    g_idx = np.arange(total_seg, dtype=np.int64) + np.repeat(r_start - b_off[:-1], r_len)
    b_seg = np.asarray(ragged[g_idx], dtype=np.int64)
    b_csum = np.empty(total_seg + 1, np.int64)
    b_csum[0] = 0
    np.cumsum(b_seg + stride_pad if stride_pad else b_seg, out=b_csum[1:])

    base = b_off[inv[units.sample()]]
    pos = base + units.ids
    return b_csum[pos] - b_csum[base], b_seg[pos]
