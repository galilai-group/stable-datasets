"""The planner's :class:`Records` of a video store: where each video's bytes are and what ``H264`` / ``JpegFrames``
need to address its frames, built once from the store and cached next to it.

An MP4 store keeps each video as one blob, so its records point into the Lance files and only the frame sizes are
read (from the store's slice index) into ``_clips.h264.npz``. A JPEG store keeps one blob per frame; the planner
addresses a video as one byte range, so its frames' scan data are packed back to back, behind the one JPEG header
they share, in ``_clips.jpeg.bin`` (the same bytes as the frames, in one file) with their segment lengths in
``_clips.jpeg.npz``.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np


def clip_records(cache: Path, store: str, codec: str):
    """The :class:`Records` of every video of the video store at ``store`` (cache directory ``cache``), in store
    order, for codec ``"h264"`` or ``"jpeg"``."""
    from filelock import FileLock

    from ..loading import Records

    blob, index = cache / f"_clips.{codec}.bin", cache / f"_clips.{codec}.npz"
    if not index.exists():
        with FileLock(f"{index}.lock"):
            if not index.exists():
                build = _pack_h264 if codec == "h264" else _pack_jpeg
                build(store, blob, index)
    a = np.load(index)
    keys = ("T", "h", "w", "transposed", "first", "keyint") if codec == "h264" else (
        "T", "h", "w", "mcu_h", "mcu_w", "sos_end")  # fmt: skip
    meta = {k: a[k] for k in keys}
    if codec == "h264":
        return Records([str(f) for f in a["files"]], a["fid"], a["pos"], meta, a["sizes"], a["size_off"], {})
    return Records([str(blob)], np.zeros(len(a["pos"]), np.int64), a["pos"], meta, a["seg"], a["seg_off"], {})


def _save(index: Path, **arrays) -> None:
    tmp = index.with_name(index.stem + ".tmp.npz")
    try:
        np.savez(tmp, **arrays)
        os.replace(tmp, index)
    finally:
        tmp.unlink(missing_ok=True)


def _pack_h264(store: str, blob: Path, index: Path) -> None:
    import lance

    from ._mp4_store import Mp4Store
    from .lance_files import blob_files

    s = Mp4Store(store)
    files = blob_files(store, lance.dataset(store).get_fragments())[0]
    size = np.asarray(s.loc["size"], np.int64)
    sizes, first = [], np.empty(len(s), np.int64)
    for v in range(len(s)):
        offs = np.asarray(s.slices(v)[4], np.int64)
        first[v] = offs[0]
        sizes.append(np.diff(np.append(offs, size[v])))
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
        sizes=np.concatenate(sizes).astype(np.int64),
        size_off=np.concatenate([[0], np.cumsum([len(x) for x in sizes])]).astype(np.int64),
    )


def _pack_jpeg(store: str, blob: Path, index: Path) -> None:
    from ..codecs import jpeg_restart as jr
    from ._frame_store import FrameStore

    fs = FrameStore(store, index=True)
    tmp = blob.with_name(blob.name + ".tmp")
    cols: dict[str, list] = {k: [] for k in ("h", "w", "mcu_h", "mcu_w", "sos_end", "size", "seg", "nseg")}
    try:
        with open(tmp, "wb") as out:
            for start, count in zip(fs.ep_start, fs.ep_len):
                rows = np.arange(start, start + count)
                buf = np.empty(int(fs.take_meta(rows)["size"].sum()), np.uint8)
                off, _, _ = fs.copy_frames(rows, buf)
                info = jr.probe(buf, off)
                seg, seg_off, ok = jr.segment_lengths(buf, off, info)
                sos = info["sos_end"] - off[:-1]
                head = buf[: sos[0]]
                if not ok.all():
                    raise ValueError("the store holds frames that are not restart-coded (one marker per MCU)")
                if (sos != sos[0]).any() or any((buf[off[i] : off[i] + sos[0]] != head).any() for i in range(count)):
                    raise ValueError("the frames of a video do not share one JPEG header")
                parts = [head] + [buf[off[i] + sos[0] : off[i + 1]] for i in range(count)]
                data = np.concatenate(parts)
                out.write(data)
                for k in ("h", "w", "mcu_h", "mcu_w"):
                    cols[k].append(info[k][0])
                cols["sos_end"].append(sos[0])
                cols["size"].append(len(data))
                cols["seg"].append(seg)
                cols["nseg"].append(len(seg))
        tmp.replace(blob)
    finally:
        tmp.unlink(missing_ok=True)
    size = np.array(cols["size"], np.int64)
    _save(
        index,
        pos=np.concatenate([[0], np.cumsum(size)[:-1]]).astype(np.int64),
        T=fs.ep_len.astype(np.int64),
        seg=np.concatenate(cols["seg"]).astype(np.uint16),
        seg_off=np.concatenate([[0], np.cumsum(cols["nseg"])]).astype(np.int64),
        **{k: np.array(cols[k], np.int64) for k in ("h", "w", "mcu_h", "mcu_w", "sos_end")},
    )
