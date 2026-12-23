"""Video: the prep that writes a clip store's bytes, and the planner codecs that read them.

    VideoPrep.prepare("clip.mkv", short_edge_px=256, fps=8)                    # baseline MP4, a keyframe every 16
    VideoPrep.prepare("clip.mkv", profile="high", short_edge_px=256)          # High profile, a keyframe every 32
    VideoPrep.prepare("clip.mkv", codec="jpeg", short_edge_px=256)            # one restart-coded JPEG per frame

The options are those of :class:`~stable_datasets.storage.VideoStorage`, which builds a whole dataset's video store
the same way (``storage()``); ``__call__`` runs one video through that builder's encoder. Needs ``torchcodec`` and, for
MP4, ``ffmpeg``; reading MP4 clips on the CPU needs ``av``.

``H264``, ``Mp4Clips`` and ``JpegFrames`` are the codecs of those stores. A record is a whole video and a sampled region
is a clip: a codec with ``lead_dims = 1`` has shapes ``(frames, height, width)`` and units that are frames (``H264``, a
baseline store: each frame with the frames of its GOP before it, since a frame needs its keyframe; ``JpegFrames``: each
MCU of each frame, so a sparse spatial and temporal region decodes only the frames and blocks it touches) or the whole
video (``Mp4Clips``, a high-profile store: B-frames reorder its samples, so a clip decodes by seeking in the MP4).
"""

from __future__ import annotations

import io
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import h264
from .base import Units, cover_grid_or_regions, grid_cover_regions, ragged_unit_ranges
from .prepare import Prep


try:
    import numba
except ImportError:
    numba = None


CODECS = ("h264", "jpeg")  # VideoStorage.codec; a high-profile h264 store is read by Mp4Clips


@dataclass(frozen=True)
class VideoPrep(Prep):
    """codec: ``"h264"`` or ``"jpeg"``. profile: ``"baseline"`` or ``"high"`` (see ``VideoStorage``). fps: frames kept
    per second (None: all). short_edge_px: the short edge in pixels. keyint, crf: frames between MP4 keyframes and
    libx264 quality, overriding the profile's (they hold the values in effect once built). quality: JPEG quality.
    restart_interval: MCUs per JPEG restart marker. canvas: the MP4's coded size (``"auto"``: 16:9 at the short edge;
    (H, W); None: each video's own)."""

    feature = "Video"
    stored_format = "raw"

    codec: str = "h264"
    profile: str = "baseline"
    fps: float | None = None
    short_edge_px: int | None = None
    keyint: int | None = None
    crf: int | None = None
    quality: int = 90
    restart_interval: int = 1
    canvas: str | tuple[int, int] | None = "auto"

    def __post_init__(self):
        check_codec(self.codec)
        if isinstance(self.canvas, list):
            object.__setattr__(self, "canvas", tuple(self.canvas))
        if self.fps is not None and not self.fps > 0:
            raise ValueError(f"fps must be positive, got {self.fps!r}")
        if self.short_edge_px is not None and not (isinstance(self.short_edge_px, int) and self.short_edge_px >= 1):
            raise ValueError(f"short_edge_px must be a positive int, got {self.short_edge_px!r}")
        if not (isinstance(self.quality, int) and 1 <= self.quality <= 100):
            raise ValueError(f"quality must be an int in [1, 100], got {self.quality!r}")
        storage = self.storage()
        for key in ("keyint", "crf", "profile", "restart_interval"):
            object.__setattr__(self, key, getattr(storage, key))

    def storage(self):
        """The :class:`~stable_datasets.storage.VideoStorage` with these options."""
        from ..storage.video import VideoStorage

        return VideoStorage(
            codec=self.codec,
            profile=self.profile,
            fps=self.fps,
            short_edge_px=self.short_edge_px,
            crf=self.crf,
            keyint=self.keyint,
            canvas=self.canvas,
            quality=self.quality,
            restart_interval=self.restart_interval,
        )

    def __call__(self, raw):
        from ..storage._mp4_store import default_canvas
        from ..storage._video_build import encode_video

        canvas = default_canvas(self.short_edge_px) if self.canvas == "auto" else self.canvas
        mp4 = {
            "crf": self.crf,
            "keyint": self.keyint,
            "profile": self.profile,
            "canvas": list(canvas) if canvas else None,
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = str(raw) if isinstance(raw, str | Path) else _write(tmp, raw)
            task = (
                0,
                path,
                self.short_edge_px,
                self.fps,
                self.quality,
                1,
                mp4 if self.codec == "h264" else None,
                self.restart_interval,
            )
            _, out, error = encode_video(task)
        if error is not None:
            raise RuntimeError(f"preparing the video failed: {error}")
        if self.codec == "h264":
            return out[1]
        buf, off = out[0], out[1]
        return [buf[off[i] : off[i + 1]].tobytes() for i in range(len(off) - 1)]


def check_codec(codec: str) -> None:
    if codec not in CODECS:
        raise ValueError(f"video codec must be 'h264' or 'jpeg', got {codec!r}")


def _write(tmp: str, data: bytes) -> str:
    path = os.path.join(tmp, "video.mp4")
    with open(path, "wb") as f:
        f.write(data)
    return path


def _clip_box(box, frames):
    """(frames, spatial box (y0, x0, y1, x1)) from a clip's (t0, y0, x0, t1, y1, x1) box."""
    box = [int(v) for v in box]
    return (np.arange(box[0], box[3], dtype=np.int64) if frames is None else np.asarray(frames, np.int64)), (
        box[1],
        box[2],
        box[4],
        box[5],
    )


def _chroma_taps(lo: int, hi: int, n: int):
    pos = (np.arange(lo, hi, dtype=np.float32) + 0.5) / 2 - 0.5
    i0 = np.floor(pos).astype(np.int64)
    return np.clip(i0, 0, n - 1), np.clip(i0 + 1, 0, n - 1), (pos - i0).astype(np.float32)


def yuv420_to_rgb(y: np.ndarray, u: np.ndarray, v: np.ndarray, box=None) -> np.ndarray:
    """BT.601 limited-range RGB, ``(y1 - y0, x1 - x0, 3)`` uint8 of ``box = (y0, x0, y1, x1)`` (default: the whole
    frame), from the planes of a 4:2:0 frame: ``y`` (h, w), ``u`` and ``v`` (ceil(h / 2), ceil(w / 2)). Chroma is
    upsampled bilinearly at the pixel centres, with the edge sample repeated. The reference every video decoder is
    checked against (the GPU one in float32: within one level); a pixel depends on the planes only around it, so
    converting a box equals cropping the converted frame."""
    h, w = y.shape
    y0, x0, y1, x1 = (0, 0, h, w) if box is None else (int(b) for b in box)
    r0, r1, fr = _chroma_taps(y0, y1, u.shape[0])
    c0, c1, fc = _chroma_taps(x0, x1, u.shape[1])

    def upsample(plane):
        p = plane.astype(np.float32)
        top = p[r0][:, c0] * (1 - fc) + p[r0][:, c1] * fc
        bottom = p[r1][:, c0] * (1 - fc) + p[r1][:, c1] * fc
        return top * (1 - fr)[:, None] + bottom * fr[:, None]

    luma = (y[y0:y1, x0:x1].astype(np.float32) - 16) * 1.164
    cb, cr = upsample(u) - 128, upsample(v) - 128
    rgb = np.stack([luma + 1.596 * cr, luma - 0.392 * cb - 0.813 * cr, luma + 2.017 * cb], -1)
    return np.clip(rgb + 0.5, 0, 255).astype(np.uint8)


if numba is not None:

    @numba.njit(cache=True, nogil=True)
    def _yuv420_to_rgb_nb(out, y, u, v, y0, x0, c0, c1, fx, fx1):
        """yuv420_to_rgb's arithmetic, float32 in the same order, for the box whose top left is (y0, x0) and whose size
        is that of ``out`` (a (h, w, 3) view of any strides); c0, c1 (unsigned), fx, fx1: the box's chroma column taps.

        The chroma rows two luma rows blend are blended horizontally once and kept for the next row (two consecutive
        luma rows share them), so the per-pixel loop reads only contiguous float rows and the luma plane, and writes the
        three channels into row buffers first: the interleaved store to a strided ``out`` is a separate short loop."""
        nh = u.shape[0]
        ow = out.shape[1]
        one, half, two = np.float32(1.0), np.float32(0.5), np.float32(2.0)
        zero, top = np.float32(0.0), np.float32(255.0)
        k16, k128 = np.float32(16.0), np.float32(128.0)
        kl, kr, kg1, kg2, kb = (
            np.float32(1.164),
            np.float32(1.596),
            np.float32(0.392),
            np.float32(0.813),
            np.float32(2.017),
        )
        u0, u1 = np.empty(ow, np.float32), np.empty(ow, np.float32)
        v0, v1 = np.empty(ow, np.float32), np.empty(ow, np.float32)
        tr, tg, tb = np.empty(ow, np.uint8), np.empty(ow, np.uint8), np.empty(ow, np.uint8)
        have0 = -1
        have1 = -1
        for i in range(out.shape[0]):
            cy = y0 + i
            py = (np.float32(cy) + half) / two - half
            iy = int(np.floor(py))
            fy = py - np.float32(iy)
            fy1 = one - fy
            r0 = min(max(iy, 0), nh - 1)
            r1 = min(max(iy + 1, 0), nh - 1)
            if r0 != have0:
                if r0 == have1:
                    u0, u1 = u1, u0
                    v0, v1 = v1, v0
                    have0 = have1
                    have1 = -1
                else:
                    ur, vr = u[r0], v[r0]
                    for j in range(ow):
                        a, b, g0, g1 = c0[j], c1[j], fx1[j], fx[j]
                        u0[j] = np.float32(ur[a]) * g0 + np.float32(ur[b]) * g1
                        v0[j] = np.float32(vr[a]) * g0 + np.float32(vr[b]) * g1
                    have0 = r0
            if r1 != have1:
                ur, vr = u[r1], v[r1]
                for j in range(ow):
                    a, b, g0, g1 = c0[j], c1[j], fx1[j], fx[j]
                    u1[j] = np.float32(ur[a]) * g0 + np.float32(ur[b]) * g1
                    v1[j] = np.float32(vr[a]) * g0 + np.float32(vr[b]) * g1
                have1 = r1
            yr = y[cy][x0 : x0 + ow]
            for j in range(ow):
                cb = (u0[j] * fy1 + u1[j] * fy) - k128
                cr = (v0[j] * fy1 + v1[j] * fy) - k128
                luma = (np.float32(yr[j]) - k16) * kl
                tr[j] = np.uint8(min(max(luma + kr * cr + half, zero), top))
                tg[j] = np.uint8(min(max(luma - kg1 * cb - kg2 * cr + half, zero), top))
                tb[j] = np.uint8(min(max(luma + kb * cb + half, zero), top))
            for j in range(ow):
                out[i, j, 0] = tr[j]
                out[i, j, 1] = tg[j]
                out[i, j, 2] = tb[j]


def yuv420_to_rgb_into(out: np.ndarray, y: np.ndarray, u: np.ndarray, v: np.ndarray, origin) -> None:
    """:func:`yuv420_to_rgb` of the box with top left ``origin = (y0, x0)`` and the size of ``out`` (a ``(h, w, 3)``
    uint8 view of any strides, e.g. a transposed canvas slice), written into ``out``: the same pixels, in one pass
    over the box when numba is installed (several times faster than the reference's float arrays)."""
    y0, x0 = int(origin[0]), int(origin[1])
    if numba is None:
        out[...] = yuv420_to_rgb(y, u, v, (y0, x0, y0 + out.shape[0], x0 + out.shape[1]))
    else:
        c0, c1, fx = _chroma_taps(x0, x0 + out.shape[1], u.shape[1])
        _yuv420_to_rgb_nb(out, y, u, v, y0, x0, c0.astype(np.uint64), c1.astype(np.uint64), fx, np.float32(1) - fx)


def decode_gops(header, pieces, ids, want=None):
    """``{frame: (Y, U, V)}`` (cropped to the display size) of the frames ``ids`` of an MP4 that are in ``want``
    (default: all), decoded by libavcodec (PyAV) from the MP4's header bytes and each frame's coded bytes. ``ids``
    ascend and every run of consecutive ids starts on a keyframe (what ``H264.cover`` returns)."""
    try:
        import av
    except ImportError as e:
        raise ImportError(
            "decoding H.264 video on the CPU needs PyAV: pip install av (a prebuilt wheel with libavcodec: "
            "no compiler or system ffmpeg needed)"
        ) from e
    sps, pps, nal_len = h264.mp4_config(bytes(np.asarray(header, np.uint8)))
    ctx = av.CodecContext.create("h264", "r")
    ctx.options = {"flags": "low_delay"}
    ctx.thread_count = 1
    keep = None if want is None else {int(f) for f in want}
    out = {}
    for fid, piece in zip(ids, pieces):
        data = np.asarray(piece, np.uint8).tobytes()
        nals = h264.sample_nals(data, 0, len(data), nal_len)
        lead = [sps, pps] if any(x[0] & 31 == 5 for x in nals) else []
        packet = av.Packet(b"".join(b"\x00\x00\x00\x01" + x for x in lead + list(nals)))
        for frame in ctx.decode(packet):
            if keep is not None and int(fid) not in keep:
                continue
            planes = [np.frombuffer(p, np.uint8).reshape(-1, p.line_size) for p in frame.planes]
            h, w = frame.height, frame.width
            out[int(fid)] = (
                planes[0][:h, :w],
                planes[1][: (h + 1) // 2, : (w + 1) // 2],
                planes[2][: (h + 1) // 2, : (w + 1) // 2],
            )
    return out


class H264:
    """The H.264 MP4 of a video store (``VideoStorage(codec="h264")``): a record is a video, its units are frames.

    Per-record meta: T (frames), h, w (the valid region of the coded size, in coded orientation), transposed (the
    store turned a portrait video on its side; readers turn it back), first (the byte where the first frame starts,
    after the MP4's header) and keyint. ``ragged`` holds every frame's coded size back to back, so a frame's byte
    range is a prefix sum; a frame needs the frames of its GOP before it, so ``cover`` names those too and a clip
    reads a few GOPs, never the video.
    """

    name = "h264"
    lead_dims = 1
    channels_last = True

    @staticmethod
    def prepare(raw, **opts) -> bytes:
        """``raw`` as the MP4 a store holds (see :class:`VideoPrep`)."""
        return VideoPrep(codec="h264", **opts)(raw)

    def decode_signature(self) -> tuple[str, ...]:
        return ("clips",)

    @staticmethod
    def shapes(meta, record) -> np.ndarray:
        record = np.asarray(record, np.int64)
        T, h, w = (np.asarray(meta[k])[record].astype(np.int64) for k in ("T", "h", "w"))
        turned = np.asarray(meta["transposed"])[record].astype(bool)
        return np.stack([T, np.where(turned, w, h), np.where(turned, h, w)], 1)

    @staticmethod
    def cover(meta, record, boxes) -> Units:
        """The frames a box ``(t0, y0, x0, t1, y1, x1)`` or multi-box ``Regions`` needs: each frame of it, with those
        from its GOP's keyframe on."""
        record = np.asarray(record, np.int64)
        n = len(record)
        b, off = (boxes.boxes, boxes.offsets) if hasattr(boxes, "boxes") else (np.asarray(boxes), np.arange(n + 1))
        sample = np.repeat(np.arange(n), np.diff(off))
        keyint = np.asarray(meta["keyint"])[record][sample]
        used = b[:, 3] > b[:, 0]
        span = np.stack([b[:, 0] // keyint * keyint, b[:, 3]], 1)[used]
        offsets = np.concatenate([[0], np.cumsum(np.bincount(sample[used], minlength=n))])
        T = np.asarray(meta["T"])[record].astype(np.int64)
        return grid_cover_regions(T[:, None], np.ones((n, 1), np.int64), span, offsets)

    @staticmethod
    def header_size(meta, record) -> np.ndarray:
        """The MP4's header (up to its first frame): all the sample table a decoder needs."""
        return np.asarray(meta["first"], np.int64)[np.asarray(record, np.int64)]

    @staticmethod
    def unit_ranges(meta, ragged, ragged_off, record, units: Units) -> tuple[np.ndarray, np.ndarray]:
        record = np.asarray(record, np.int64)
        rel, size = ragged_unit_ranges(ragged, ragged_off, record, units)
        return np.asarray(meta["first"], np.int64)[record[units.sample()]] + rel, size

    @staticmethod
    def decode_units(header, pieces, ids, meta_row, box, *, frames=None) -> np.ndarray:
        """``frames`` (default: the box's frame range) of a record cropped to the spatial part of ``box``, from its
        header and the frames ``ids`` names: ``(len(frames), y1 - y0, x1 - x0, 3)`` uint8, decoded by PyAV.
        Frames none of whose bytes were read are zeros."""
        frames, spatial = _clip_box(box, frames)
        return _clip_rgb(decode_gops(header, pieces, ids, frames), frames, spatial, meta_row)


def _clip_rgb(planes, frames, spatial, meta_row) -> np.ndarray:
    """``(len(frames), y1 - y0, x1 - x0, 3)`` uint8 of the frames' ``planes`` (``{frame: (Y, U, V)}``) cropped to
    ``spatial``, turned back if the store turned the video; frames without planes are zeros."""
    y0, x0, y1, x1 = spatial
    h, w, turned = int(meta_row["h"]), int(meta_row["w"]), bool(meta_row["transposed"])
    coded = (x0, y0, x1, y1) if turned else (y0, x0, y1, x1)
    out = np.zeros((len(frames), y1 - y0, x1 - x0, 3), np.uint8)
    for k, f in enumerate(frames):
        if int(f) not in planes:
            continue
        Y, U, V = planes[int(f)]
        rgb = yuv420_to_rgb(Y[:h, :w], U[: (h + 1) // 2, : (w + 1) // 2], V[: (h + 1) // 2, : (w + 1) // 2], coded)
        out[k] = rgb.transpose(1, 0, 2) if turned else rgb
    return out


def decode_mp4_planes(data, frames, keyint: int = 1) -> dict:
    """``{frame: (Y, U, V)}`` of the display frames ``frames`` of a whole MP4 (bytes or a uint8 array), decoded by
    libavcodec (PyAV): seeks to the keyframe at or before the first frame wanted (``keyint``: the store's keyframe
    interval, so a closed-GOP stream with B-frames starts on a clean boundary), decodes forward and maps each decoded
    frame back to its display index by presentation time, stopping after the last frame wanted. The planes are cropped
    to the display size, as :func:`decode_gops` returns them."""
    try:
        import av
    except ImportError as e:
        raise ImportError(
            "decoding H.264 video on the CPU needs PyAV: pip install av (a prebuilt wheel with libavcodec: "
            "no compiler or system ffmpeg needed)"
        ) from e
    want = sorted({int(f) for f in frames})
    out: dict = {}
    if not want:
        return out
    raw = data if isinstance(data, bytes | bytearray) else np.asarray(data, np.uint8).tobytes()
    with av.open(io.BytesIO(raw)) as container:
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        base = int(stream.start_time or 0)
        scale = stream.time_base * stream.average_rate
        first = want[0] // max(int(keyint), 1) * max(int(keyint), 1)
        if first:
            container.seek(int(first / scale) + base, stream=stream, backward=True)
        keep = set(want)
        for frame in container.decode(stream):
            index = round((frame.pts - base) * scale)
            if index in keep:
                planes = [np.frombuffer(p, np.uint8).reshape(-1, p.line_size) for p in frame.planes]
                h, w = frame.height, frame.width
                out[index] = (
                    planes[0][:h, :w],
                    planes[1][: (h + 1) // 2, : (w + 1) // 2],
                    planes[2][: (h + 1) // 2, : (w + 1) // 2],
                )
                if len(out) == len(keep):
                    break
    return out


class Mp4Clips:
    """The High-profile H.264 MP4 of a ``profile="high"`` video store: a record is a video, its one unit is the whole MP4.

    B-frames reorder the samples and the store keeps no slice index, so a frame is not addressable in bytes: a clip
    reads its whole video and decodes the frames it needs (PyAV on the CPU; ``NvdecPool`` on a CUDA device) by seeking
    to the closed GOP the clip starts in. Per-record meta: T, h, w, transposed, keyint; ``ragged`` holds each video's
    size. Trading read amplification (the whole video, not a few GOPs) for a store 15% to 27% smaller than the
    baseline one, and for a decoder that NVDEC runs at hardware speed.
    """

    name = "mp4-clips"
    lead_dims = 1
    channels_last = True

    @staticmethod
    def prepare(raw, **opts) -> bytes:
        """``raw`` as the MP4 a high-profile store holds (see :class:`VideoPrep`)."""
        return VideoPrep(codec="h264", **{"profile": "high", **opts})(raw)

    def decode_signature(self) -> tuple[str, ...]:
        return ("clips",)

    shapes = staticmethod(H264.shapes)

    @staticmethod
    def cover(meta, record, boxes) -> Units:
        """The video (unit 0) for each sample whose box or boxes span any frame, else nothing."""
        n = len(np.asarray(record))
        b, off = (boxes.boxes, boxes.offsets) if hasattr(boxes, "boxes") else (np.asarray(boxes), np.arange(n + 1))
        sample = np.repeat(np.arange(n), np.diff(off))
        needed = np.bincount(sample[b[:, 3] > b[:, 0]], minlength=n) > 0
        return Units(np.concatenate([[0], np.cumsum(needed)]).astype(np.int64), np.zeros(int(needed.sum()), np.int64))

    @staticmethod
    def header_size(meta, record) -> np.ndarray:
        return np.zeros(len(np.asarray(record)), np.int64)

    @staticmethod
    def unit_ranges(meta, ragged, ragged_off, record, units: Units) -> tuple[np.ndarray, np.ndarray]:
        return ragged_unit_ranges(ragged, ragged_off, np.asarray(record, np.int64), units)

    @staticmethod
    def decode_units(header, pieces, ids, meta_row, box, *, frames=None) -> np.ndarray:
        """``frames`` (default: the box's frame range) of a record cropped to the spatial part of ``box``:
        ``(len(frames), y1 - y0, x1 - x0, 3)`` uint8, decoded by PyAV from the whole MP4 (``pieces[0]``)."""
        frames, spatial = _clip_box(box, frames)
        planes = decode_mp4_planes(pieces[0], frames, int(meta_row["keyint"])) if len(ids) else {}
        return _clip_rgb(planes, frames, spatial, meta_row)


_FRAME_TABLES: dict[str, np.ndarray] = {}


def _frame_table(path: str) -> np.ndarray:
    """The memory map of a frame table (``(frames, 2)``: file id, shift), opened once per process."""
    table = _FRAME_TABLES.get(path)
    if table is None:
        table = _FRAME_TABLES[path] = np.load(path, mmap_mode="r")
    return table


class JpegFrames:
    """The restart-JPEG frames of a video store (``VideoStorage(codec="jpeg")``): a record is a video, its units are
    the MCUs of its frames, so a region decodes only the frames and blocks it touches.

    A record's bytes are described as the JPEG header every frame shares (``sos_end`` bytes), then each frame's scan data
    back to back; ``ragged`` holds the length of every MCU segment of every frame (frame-major, raster MCU order).
    ``unit_ranges`` places units in that run; a store that keeps each frame whole (one blob each, headers and all)
    names where in :meth:`relocate`. Per-record meta: T, h, w, mcu_h, mcu_w, sos_end (and frame0, the video's first
    frame in the store's frame table).
    """

    name = "video-jpeg"
    lead_dims = 1
    channels_last = True

    @staticmethod
    def prepare(raw, **opts) -> list[bytes]:
        """``raw`` as the restart-JPEG frames a store holds (see :class:`VideoPrep`)."""
        return VideoPrep(codec="jpeg", **opts)(raw)

    def decode_signature(self) -> tuple[str, ...]:
        return ("clips",)

    @staticmethod
    def shapes(meta, record) -> np.ndarray:
        record = np.asarray(record, np.int64)
        return np.stack([np.asarray(meta[k])[record] for k in ("T", "h", "w")], 1).astype(np.int64)

    @staticmethod
    def cover(meta, record, boxes) -> Units:
        """The MCUs of each frame a box ``(t0, y0, x0, t1, y1, x1)`` or multi-box ``Regions`` overlaps, in
        frame-major, raster order."""
        record = np.asarray(record, np.int64)
        shape = JpegFrames.shapes(meta, record)
        unit = np.stack([np.ones(len(record), np.int64), meta["mcu_h"][record], meta["mcu_w"][record]], 1)
        return cover_grid_or_regions(shape, unit, boxes)

    @staticmethod
    def header_size(meta, record) -> np.ndarray:
        return np.asarray(meta["sos_end"], np.int64)[np.asarray(record, np.int64)]

    @staticmethod
    def unit_ranges(meta, ragged, ragged_off, record, units: Units) -> tuple[np.ndarray, np.ndarray]:
        record = np.asarray(record, np.int64)
        rel, size = ragged_unit_ranges(ragged, ragged_off, record, units, stride_pad=2)
        return np.asarray(meta["sos_end"], np.int64)[record[units.sample()]] + rel, size

    @staticmethod
    def relocate(records, record, piece_sample, piece_unit, start, fid, offset):
        """Where the pieces are, when the store keeps each frame whole in a place of its own (``records.static["frames"]``:
        a file of the file id and the shift into the file of every frame, built by the store's index): a unit is read
        from its frame, not from a run of every frame's scan data. Without that table (``fid`` and ``offset`` locate
        each record's packed bytes) they are returned as they are."""
        path = records.static.get("frames")
        unit = np.asarray(piece_unit) >= 0
        if path is None or not unit.any():
            return fid, offset
        sample, record = np.asarray(piece_sample)[unit], np.asarray(record, np.int64)
        meta = records.meta
        r = record[sample]
        per = -(-meta["h"][r] // meta["mcu_h"][r]) * -(-meta["w"][r] // meta["mcu_w"][r])
        frame = meta["frame0"][r] + np.asarray(piece_unit)[unit] // per
        table = _frame_table(path)[frame]
        fid, offset = np.array(fid), np.array(offset)
        fid[unit], offset[unit] = table[:, 0], np.asarray(start)[unit] + table[:, 1]
        return fid, offset

    @staticmethod
    def blocks(meta_row) -> int:
        """MCUs per frame."""
        return -(-int(meta_row["h"]) // int(meta_row["mcu_h"])) * -(-int(meta_row["w"]) // int(meta_row["mcu_w"]))

    @staticmethod
    def decode_units(header, pieces, ids, meta_row, box, *, frames=None) -> np.ndarray:
        """``frames`` of a record cropped to the spatial part of ``box``: frames none of whose MCUs were read are
        zeros. ``(len(frames), y1 - y0, x1 - x0, 3)`` uint8, the reference decode."""
        from .jpeg import RestartJpeg

        frames, (y0, x0, y1, x1) = _clip_box(box, frames)
        ids = np.asarray(ids, np.int64)
        per = JpegFrames.blocks(meta_row)
        out = np.zeros((len(frames), y1 - y0, x1 - x0, 3), np.uint8)
        for k, f in enumerate(frames):
            mine = np.flatnonzero(ids // per == f)
            if len(mine):
                out[k] = RestartJpeg.decode_units(
                    header, [pieces[j] for j in mine], ids[mine] % per, meta_row, (y0, x0, y1, x1)
                )
        return out
