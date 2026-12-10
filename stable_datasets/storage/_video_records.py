"""The planner's :class:`Records` of a video store: where each video's bytes are and what ``H264`` / ``Mp4Clips`` /
``JpegFrames`` need to address its frames, built once from the store and cached next to it.

An MP4 store keeps each video as one blob, so its records point into the Lance files. A ``"fast"`` (baseline) store has
a slice index: the frame sizes, the coded geometry and where each video's slice records start go into
``_clips.h264.npz``, and the slice records themselves (every frame's slices: where they sit in the frame, how long they
are, where their data starts, their quantizer: the GPU decoder's input, copied from the store's slice index) into
``_clips.h264.slices.npy``, a flat array the loader's processes memory-map. A ``"compact"`` (High profile) store has no
slice index and B-frames, so a video is not addressable below the whole MP4: ``_clips.mp4-clips.npz`` holds the frame
counts and sizes, and the video is the one unit a clip reads. A JPEG store keeps one blob per frame, which the records
point into where Lance keeps it (no copy of any frame): the planner addresses a video as its one JPEG header and then
its frames' scan data back to back, and ``_clips.jpeg.frames.npy`` maps that run onto the frames' blobs (file id and
shift of every frame); the frame counts, geometry and segment lengths go into ``_clips.jpeg.npz``.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np


_INDEX_VIDEOS = 256  # videos indexed at a time (their first frames are read for the JPEG header facts)

_KEYS = {
    "h264": ("T", "h", "w", "transposed", "first", "keyint", "mb_h", "mb_w", "chroma_off", "slice_off"),
    "mp4-clips": ("T", "h", "w", "transposed", "keyint"),
    "jpeg": ("T", "h", "w", "mcu_h", "mcu_w", "sos_end", "frame0"),
}


def clip_records(cache: Path, store: str, codec: str, info: dict | None = None):
    """The :class:`Records` of every video of the video store at ``store`` (cache directory ``cache``), in store
    order, for codec ``"h264"`` (a baseline store with a slice index), ``"mp4-clips"`` (any MP4 store, a video one
    unit) or ``"jpeg"``. ``info``: the MP4 store's ``store_info``, kept in ``static["video"]`` for ``explain()``."""
    from filelock import FileLock

    from ..loading import Records

    index = cache / f"_clips.{codec}.npz"
    keys = _KEYS[codec]
    if not _current(index, keys):
        with FileLock(f"{index}.lock"):
            if not _current(index, keys):
                build = {"h264": _index_h264, "mp4-clips": _index_mp4_clips, "jpeg": _index_jpeg}[codec]
                build(store, index)
    a = np.load(index)
    meta = {k: a[k] for k in keys}
    files = [str(f) for f in a["files"]]
    video = {"video": info} if info is not None else {}
    if codec == "mp4-clips":
        return Records(files, a["fid"], a["pos"], meta, a["sizes"], a["size_off"], video)
    if codec == "h264":
        static = {"slices": str(slice_records_path(cache)), **video}
        return Records(files, a["fid"], a["pos"], meta, a["sizes"], a["size_off"], static)
    static = {"frames": str(frame_table_path(cache))}
    return Records(files, a["fid"], a["pos"], meta, a["seg"], a["seg_off"], static)


def _current(index: Path, keys) -> bool:
    """Whether the index file exists with every array in ``keys`` (one an older version wrote lacks the newer ones)."""
    if not index.exists():
        return False
    with np.load(index) as a:
        return set(keys) <= set(a.files)


def slice_records_path(cache: Path) -> Path:
    return cache / "_clips.h264.slices.npy"


def frame_table_path(cache: Path) -> Path:
    return cache / "_clips.jpeg.frames.npy"


def _save(index: Path, **arrays) -> None:
    tmp = index.with_name(index.stem + ".tmp.npz")
    try:
        np.savez(tmp, **arrays)
        os.replace(tmp, index)
    finally:
        tmp.unlink(missing_ok=True)


def _index_mp4_clips(store: str, index: Path) -> None:
    import lance

    from ._mp4_store import Mp4Store
    from .lance_files import blob_files

    s = Mp4Store(store)
    files = blob_files(store, lance.dataset(store).get_fragments())[0]
    _save(
        index,
        files=np.array(files),
        fid=np.asarray(s.loc["fid"], np.int64),
        pos=np.asarray(s.loc["pos"], np.int64),
        T=s.n.astype(np.int64),
        h=np.asarray(s.loc["h"], np.int64),
        w=np.asarray(s.loc["w"], np.int64),
        transposed=s.transposed,
        keyint=np.full(len(s), s.keyint, np.int64),
        sizes=np.asarray(s.loc["size"], np.int64),
        size_off=np.arange(len(s) + 1, dtype=np.int64),
    )


def _index_h264(store: str, index: Path) -> None:
    import lance

    from ._mp4_store import SLICE_REC, Mp4Store
    from .lance_files import blob_files

    s = Mp4Store(store)
    if s.sloc is None:
        raise ValueError(f"{store} has no slice index: rebuild the store")
    files = blob_files(store, lance.dataset(store).get_fragments())[0]
    size = np.asarray(s.loc["size"], np.int64)
    sizes, first = [], np.empty(len(s), np.int64)
    geometry, count = np.empty((len(s), 3), np.int64), np.empty(len(s), np.int64)
    for v in range(len(s)):
        n, mb_h, mb_w, chroma_off, offs, _ = s.slices(v)
        offs = np.asarray(offs, np.int64)
        first[v] = offs[0]
        sizes.append(np.diff(np.append(offs, size[v])))
        geometry[v] = mb_h, mb_w, chroma_off
        count[v] = n * mb_h
    path = slice_records_path(index.parent)
    tmp = path.with_name(path.stem + ".tmp.npy")
    try:
        slices = np.lib.format.open_memmap(tmp, "w+", SLICE_REC, (int(count.sum()),))
        at = 0
        for v in range(len(s)):
            slices[at : at + count[v]] = s.slices(v)[5].reshape(-1)
            at += count[v]
        slices.flush()
        del slices
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
    h, w = (np.asarray(s.loc[k], np.int64) for k in ("h", "w"))
    _save(
        index,
        files=np.array(files),
        fid=np.asarray(s.loc["fid"], np.int64),
        pos=np.asarray(s.loc["pos"], np.int64),
        T=s.n.astype(np.int64),
        h=h,
        w=w,
        transposed=s.transposed,
        first=first,
        keyint=np.full(len(s), s.keyint, np.int64),
        mb_h=geometry[:, 0],
        mb_w=geometry[:, 1],
        chroma_off=geometry[:, 2],
        slice_off=np.concatenate([[0], np.cumsum(count)[:-1]]).astype(np.int64),
        sizes=np.concatenate(sizes).astype(np.int64),
        size_off=np.concatenate([[0], np.cumsum([len(x) for x in sizes])]).astype(np.int64),
    )


def _index_jpeg(store: str, index: Path) -> None:
    from ..codecs import jpeg_restart as jr
    from ._frame_store import FrameStore, _copy_frames
    from .lance_files import blob_files

    fs = FrameStore(store)
    ix, n = fs.index, len(fs.ep_len)
    seg, seg_off = ix["seg"], ix["seg_off"]
    first = fs.ep_start
    # the scan bytes of every frame (its MCU segments and the marker after each), and each video's running total
    scan = np.empty(len(ix["pos"]), np.int64)
    before = np.empty(len(ix["pos"]), np.int64)
    geometry = {k: np.empty(n, np.int64) for k in ("h", "w", "mcu_h", "mcu_w", "sos_end")}
    for a in range(0, n, _INDEX_VIDEOS):
        b = min(a + _INDEX_VIDEOS, n)
        f0, f1 = int(first[a]), int(first[b - 1] + fs.ep_len[b - 1])
        cum = np.concatenate(([0], np.cumsum(seg[seg_off[f0] : seg_off[f1]], dtype=np.int64)))
        s0 = seg_off[f0 : f1 + 1] - seg_off[f0]
        scan[f0:f1] = cum[s0[1:]] - cum[s0[:-1]] + 2 * np.diff(s0)
        rows = first[a:b]
        buf = np.empty(int(ix["size"][rows].sum()), np.uint8)
        off, _, _ = fs.copy_frames(rows, buf)
        info = jr.probe(buf, off)
        if not (info["ok"] == 1).all():
            raise ValueError(f"{store}: a first frame is not a JPEG")
        sos = info["sos_end"] - off[:-1]
        for k in ("h", "w", "mcu_h", "mcu_w"):
            geometry[k][a:b] = info[k]
        geometry["sos_end"][a:b] = sos
        for v in range(a, b):
            lo, hi = int(first[v]), int(first[v]) + int(fs.ep_len[v])
            _check_header(fs, lo, hi, int(sos[v - a]), _copy_frames)
            run = np.concatenate(([0], np.cumsum(scan[lo:hi])))
            before[lo:hi] = run[:-1]
    shift = ix["pos"] - before
    index.parent.joinpath("_clips.jpeg.bin").unlink(missing_ok=True)  # the copy of the frames older versions made
    _save_npy(frame_table_path(index.parent), np.stack([ix["fid"], shift], 1).astype(np.int64))
    files = blob_files(store, fs.ds.get_fragments())[0]
    _save(
        index,
        files=np.array(files),
        fid=ix["fid"][first],
        pos=ix["pos"][first],
        T=fs.ep_len.astype(np.int64),
        frame0=first.astype(np.int64),
        seg=seg,
        seg_off=seg_off[np.concatenate((first, [len(ix["pos"])]))].astype(np.int64),
        **geometry,
    )


def _check_header(fs, lo: int, hi: int, sos: int, copy) -> None:
    """Every frame of the video in rows ``lo:hi`` starts with the same ``sos`` bytes of JPEG header (a clip's decode
    takes the header from the first frame)."""
    rows = np.arange(lo, hi)
    fid, pos = fs.index["fid"][rows], fs.index["pos"][rows]
    out = np.empty(len(rows) * sos, np.uint8)
    copy(fs.bufs, fid, pos, np.full(len(rows), sos, np.int64), np.arange(len(rows), dtype=np.int64) * sos, out)
    heads = out.reshape(len(rows), sos)
    if (heads != heads[0]).any():
        raise ValueError("the frames of a video do not share one JPEG header")


def _save_npy(path: Path, array: np.ndarray) -> None:
    tmp = path.with_name(path.stem + ".tmp.npy")
    try:
        np.save(tmp, array)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
