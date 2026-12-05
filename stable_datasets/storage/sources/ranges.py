"""Byte ranges as arrays: one entry per range, (file id, offset, size)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Coalesced:
    """Reads that cover a set of ranges: read ``i`` is bytes ``[offset[i], offset[i] + size[i])`` of file
    ``fid[i]``; range ``j`` starts ``delta[j]`` bytes into read ``read[j]``."""

    fid: np.ndarray
    offset: np.ndarray
    size: np.ndarray
    read: np.ndarray
    delta: np.ndarray


def as_ranges(fid, offset, size) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The three columns as int64 arrays of one length, sizes not negative."""
    fid, offset, size = (np.ascontiguousarray(x, np.int64).reshape(-1) for x in (fid, offset, size))
    if not len(fid) == len(offset) == len(size):
        raise ValueError(f"ranges of unequal length: {len(fid)}, {len(offset)}, {len(size)}")
    if len(size) and (size.min() < 0 or offset.min() < 0 or fid.min() < 0):
        raise ValueError("byte ranges need file id, offset and size >= 0")
    return fid, offset, size


def coalesce(fid, offset, size, gap: int = 0) -> Coalesced:
    """Merge ranges of one file that overlap, touch, or lie at most ``gap`` bytes apart into one read.

    A larger ``gap`` gives fewer, larger reads that also fetch the bytes between ranges. Object stores, where each
    request costs latency and money, want a gap of about a megabyte; a local disk wants 0 or a few pages.
    """
    fid, offset, size = as_ranges(fid, offset, size)
    n = len(fid)
    if n == 0:
        empty = np.zeros(0, np.int64)
        return Coalesced(empty, empty, empty, empty, empty)
    order = np.lexsort((offset, fid))
    f, a = fid[order], offset[order]
    b = a + size[order]
    # running end of the reads so far within each file: a range starts a new read when it begins past it + gap
    end = _file_running_max(f, b)
    new = np.r_[True, (f[1:] != f[:-1]) | (a[1:] > end[:-1] + gap)]
    group = np.cumsum(new) - 1
    starts = np.flatnonzero(new)
    g_fid, g_off = f[starts], a[starts]
    g_end = np.maximum.reduceat(b, starts)
    read = np.empty(n, np.int64)
    read[order] = group
    delta = offset - g_off[read]
    return Coalesced(g_fid, g_off, g_end - g_off, read, delta)


def coalesce_capped(fid, offset, size, gap: int = 0, max_size: int | None = None) -> Coalesced:
    """:func:`coalesce`, where a read never grows past ``max_size`` bytes by bridging gaps.

    Ranges that overlap or touch always share a read (merging them fetches nothing extra), so a read can exceed
    ``max_size`` only when the ranges themselves are contiguous (or one range alone is larger); a gap of up to ``gap``
    bytes is bridged only while the merged read stays within ``max_size``. This is what bounds the wasted bytes of one
    request on an object store. ``max_size=None`` is plain :func:`coalesce`.
    """
    c = coalesce(fid, offset, size, gap)
    if not max_size or not len(c.size) or int(c.size.max()) <= max_size:
        return c
    fid, offset, size = as_ranges(fid, offset, size)
    n = len(fid)
    order = np.lexsort((offset, fid))
    first = np.r_[0, np.flatnonzero(np.diff(c.read[order])) + 1, n]
    start_all, end_all = offset[order], offset[order] + size[order]
    out = np.empty(n, np.int64)
    g_fid: list[int] = []
    g_off: list[int] = []
    g_end: list[int] = []
    for g in range(len(first) - 1):
        s, e = int(first[g]), int(first[g + 1])
        if c.size[g] <= max_size:
            out[s:e] = len(g_fid)
            g_fid.append(int(c.fid[g]))
            g_off.append(int(c.offset[g]))
            g_end.append(int(c.offset[g] + c.size[g]))
            continue
        lo, hi = int(start_all[s]), int(end_all[s])
        out[s] = len(g_fid)
        for k, (a, b) in enumerate(zip(start_all[s + 1 : e].tolist(), end_all[s + 1 : e].tolist()), s + 1):
            if a > hi and max(hi, b) - lo > max_size:
                g_fid.append(int(c.fid[g]))
                g_off.append(lo)
                g_end.append(hi)
                lo, hi = a, b
            else:
                hi = max(hi, b)
            out[k] = len(g_fid)
        g_fid.append(int(c.fid[g]))
        g_off.append(lo)
        g_end.append(hi)
    # out[k] indexes the group of the k-th range in sorted order; the open group of each loop closes above
    read = np.empty(n, np.int64)
    read[order] = out
    g_off_a = np.asarray(g_off, np.int64)
    return Coalesced(
        np.asarray(g_fid, np.int64), g_off_a, np.asarray(g_end, np.int64) - g_off_a, read, offset - g_off_a[read]
    )


def _file_running_max(f, b):
    """Running maximum of b that restarts where f changes (f sorted, b >= 0)."""
    span = int(b.max()) + 1
    if int(f.max()) < np.iinfo(np.int64).max // span:  # earlier files' keys are all below this file's
        key = f * span + b
        return np.maximum.accumulate(key) - f * span
    out = b.copy()
    bounds = np.r_[np.flatnonzero(np.r_[True, f[1:] != f[:-1]]), len(f)]
    for s, e in zip(bounds[:-1], bounds[1:]):
        np.maximum.accumulate(out[s:e], out=out[s:e])
    return out
