"""Site-1 ``FAST`` decode of video clips: a planned batch of clips (``H264`` or ``JpegFrames`` units) to a
:class:`~stable_datasets.fast.gpu_jpeg.DecodedCanvas` of ``(B, frames, H, W, 3)`` pixels that the Site-2 video views
read directly.

::

    h264, cpu:   PyAV (libavcodec) decodes the planned GOPs from their raw packets; planes are bit-exact with the
                 reference decoder and become RGB by the shared ``yuv420_to_rgb``. Without PyAV: the reference decoder.
    h264, cuda:  ``gpu_h264`` (Triton) decodes the GOPs of the whole batch at once, RGB on the GPU.
    video-jpeg:  the JPEG canvas decoders (``gpu_jpeg``, numpy or Triton) decode the touched MCUs of every touched
                 frame: a clip is expanded to one image per frame, decoded as a batch of images.

A canvas holds each clip's spatial bounding box at its origin; frames a sparse tubelet region never touches stay
zero (the view reads only the kept tubelets).
"""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np

from ..codecs import h264
from ..codecs.base import Units
from ..codecs.video import H264, JpegFrames, decode_gops, yuv420_to_rgb
from ..fallbacks import warn_once
from .gpu_jpeg import DecodedCanvas


def _clips(plan, buf, piece_start):
    """Per sample: (header bytes, unit ids, unit bytes), from the planner's pieces (every header, then every unit)."""
    n = len(plan)
    off = plan.units.offsets
    start = np.asarray(piece_start, np.int64)
    out = []
    for i in range(n):
        k = np.arange(off[i], off[i + 1]) + n
        out.append(
            (
                buf[start[i] : start[i] + plan.size[i]],
                plan.units.ids[off[i] : off[i + 1]],
                [buf[start[j] : start[j] + plan.size[j]] for j in k],
            )
        )
    return out


def _canvas_of(plan, planner, canvas, channels: int = 3) -> DecodedCanvas:
    n = len(plan)
    boxes = plan.spatial_boxes
    meta = planner.records.meta
    full = np.stack([np.asarray(meta["h"])[plan.record], np.asarray(meta["w"])[plan.record]], 1).astype(np.int64)
    if "transposed" in meta:
        full = np.where(np.asarray(meta["transposed"])[plan.record][:, None], full[:, ::-1], full)
    return DecodedCanvas(
        canvas=canvas,
        origins=boxes[:, :2].copy(),
        boxes=boxes.copy(),
        channels=np.full(n, channels, np.int64),
        dct_scales=np.ones(n, np.int32),
        full_shapes=full,
    )


def _canvas_shape(plan, planner):
    n, frames = plan.clip.shape
    boxes = plan.spatial_boxes
    return n, frames, int((boxes[:, 2] - boxes[:, 0]).max(initial=0)), int((boxes[:, 3] - boxes[:, 1]).max(initial=0))


def _have_av() -> bool:
    try:
        import av  # noqa: F401

        return True
    except ImportError:
        return False


def _planes_av(header, pieces, ids, want):
    """``{frame: (Y, U, V)}`` of the frames in ``want``, decoded by libavcodec from the frames' packets."""
    import av

    sps, pps, nal_len = h264.mp4_config(bytes(np.asarray(header, np.uint8)))
    ctx = av.CodecContext.create("h264", "r")
    ctx.options = {"flags": "low_delay"}
    ctx.thread_count = 1
    keep = {int(f) for f in want}
    out = {}
    for fid, piece in zip(ids, pieces):
        data = np.asarray(piece, np.uint8).tobytes()
        nals = h264.sample_nals(data, 0, len(data), nal_len)
        lead = [sps, pps] if any(x[0] & 31 == 5 for x in nals) else []
        packet = av.Packet(b"".join(b"\x00\x00\x00\x01" + x for x in lead + list(nals)))
        for frame in ctx.decode(packet):
            if int(fid) not in keep:
                continue
            planes = [np.frombuffer(p, np.uint8).reshape(-1, p.line_size) for p in frame.planes]
            h, w = frame.height, frame.width
            out[int(fid)] = (
                planes[0][:h, :w],
                planes[1][: (h + 1) // 2, : (w + 1) // 2],
                planes[2][: (h + 1) // 2, : (w + 1) // 2],
            )
    return out


def _fill(canvas_i, planes, frames, meta_row, spatial):
    y0, x0, y1, x1 = spatial
    h, w, turned = int(meta_row["h"]), int(meta_row["w"]), bool(meta_row["transposed"])
    coded = (x0, y0, x1, y1) if turned else (y0, x0, y1, x1)
    ch, cw = (h + 1) // 2, (w + 1) // 2
    for j, f in enumerate(frames):
        if int(f) not in planes:
            continue
        Y, U, V = planes[int(f)]
        rgb = yuv420_to_rgb(Y[:h, :w], U[:ch, :cw], V[:ch, :cw], coded)
        canvas_i[j, : y1 - y0, : x1 - x0] = rgb.transpose(1, 0, 2) if turned else rgb


def fast_decode_h264_cpu(plan, planner, buf, piece_start, *, device: str | None = None) -> DecodedCanvas:
    """Clips of ``H264`` units on the CPU: libavcodec (PyAV) planes (the reference decoder without PyAV), shared RGB
    conversion."""
    n, frames, ch, cw = _canvas_shape(plan, planner)
    canvas = np.zeros((n, frames, ch, cw, 3), np.uint8)
    have_av = _have_av()
    if not have_av:
        warn_once(
            "pyav:missing",
            "H.264 clips decode with the pure-Python reference decoder because PyAV is not installed",
            fix="pip install av (a prebuilt wheel with libavcodec: no compiler or system ffmpeg needed)",
            stacklevel=3,
        )
    for i, (header, ids, pieces) in enumerate(_clips(plan, buf, piece_start)):
        if not len(ids):
            continue
        planes = (_planes_av if have_av else decode_gops)(header, pieces, ids, plan.clip[i])
        _fill(canvas[i], planes, plan.clip[i], planner.records.row(int(plan.record[i])), plan.spatial_boxes[i])
    return _canvas_of(plan, planner, canvas)


def yuv420_to_rgb_torch(Y, U, V, box):
    """``yuv420_to_rgb`` on torch tensors (any device): ``Y`` (F, h, w), ``U``/``V`` (F, ceil(h / 2), ceil(w / 2))
    uint8, ``box = (y0, x0, y1, x1)`` -> (F, y1 - y0, x1 - x0, 3) uint8."""
    import torch

    y0, x0, y1, x1 = (int(b) for b in box)

    def taps(lo, hi, n):
        pos = (torch.arange(lo, hi, dtype=torch.float32, device=Y.device) + 0.5) / 2 - 0.5
        i0 = torch.floor(pos).long()
        return i0.clamp(0, n - 1), (i0 + 1).clamp(0, n - 1), pos - i0

    r0, r1, fr = taps(y0, y1, U.shape[1])
    c0, c1, fc = taps(x0, x1, U.shape[2])

    def upsample(plane):
        p = plane.float()
        top = p[:, r0][:, :, c0] * (1 - fc) + p[:, r0][:, :, c1] * fc
        bottom = p[:, r1][:, :, c0] * (1 - fc) + p[:, r1][:, :, c1] * fc
        return top * (1 - fr)[None, :, None] + bottom * fr[None, :, None]

    luma = (Y[:, y0:y1, x0:x1].float() - 16) * 1.164
    cb, cr = upsample(U) - 128, upsample(V) - 128
    rgb = torch.stack([luma + 1.596 * cr, luma - 0.392 * cb - 0.813 * cr, luma + 2.017 * cb], -1)
    return (rgb + 0.5).clamp(0, 255).to(torch.uint8)


def fast_decode_h264_cuda(plan, planner, buf, piece_start, *, device: str | None = None) -> DecodedCanvas:
    """Clips of ``H264`` units on the GPU: one ``gpu_h264`` batch holds every run of consecutive frames (each starts
    on a keyframe) of every clip, and the RGB conversion runs on the GPU. A batch the Triton decoder cannot take
    (videos of several coded sizes, a stream outside its subset) is decoded on the CPU."""
    import torch

    from . import gpu_h264

    n, frames, ch, cw = _canvas_shape(plan, planner)
    clips, where = [], []
    for i, (header, ids, pieces) in enumerate(_clips(plan, buf, piece_start)):
        sps, pps, nal_len = h264.mp4_config(bytes(np.asarray(header, np.uint8)))
        cut = np.flatnonzero(np.diff(ids) != 1) + 1
        for run in np.split(np.arange(len(ids)), cut):
            if len(run):
                clips.append((sps, pps, nal_len, [np.asarray(pieces[k], np.uint8).tobytes() for k in run]))
                where.append((i, ids[run]))
    try:
        batch = gpu_h264.prepare_samples(clips)
        Y, U, V = gpu_h264.decode(batch, device=device or "cuda")[0]
    except (ValueError, h264.UnsupportedStream) as e:
        warn_once(
            f"h264:gpu-to-cpu:{str(e)[:80]}",
            f"the Triton H.264 decoder cannot take this batch ({e}): decoding it on the CPU",
            fix="re-encode the videos to one coded size and the supported H.264 subset (see stable_datasets.fast.gpu_h264)",
            stacklevel=3,
        )
        return fast_decode_h264_cpu(plan, planner, buf, piece_start)
    cl, cr, ct, cb = batch.crop
    Y = Y[:, 2 * ct : Y.shape[1] - 2 * cb, 2 * cl : Y.shape[2] - 2 * cr]
    U = U[:, ct : U.shape[1] - cb, cl : U.shape[2] - cr]
    V = V[:, ct : V.shape[1] - cb, cl : V.shape[2] - cr]
    canvas = torch.zeros((n, frames, ch, cw, 3), dtype=torch.uint8, device=Y.device)
    row = 0
    for i, ids in where:
        meta_row = planner.records.row(int(plan.record[i]))
        h, w, turned = int(meta_row["h"]), int(meta_row["w"]), bool(meta_row["transposed"])
        y0, x0, y1, x1 = (int(v) for v in plan.spatial_boxes[i])
        coded = (x0, y0, x1, y1) if turned else (y0, x0, y1, x1)
        pick = np.flatnonzero(np.isin(plan.clip[i], ids))
        if len(pick):
            at = row + np.searchsorted(ids, plan.clip[i][pick])
            idx = torch.as_tensor(at, device=Y.device)
            rgb = yuv420_to_rgb_torch(
                Y[idx][:, :h, :w],
                U[idx][:, : (h + 1) // 2, : (w + 1) // 2],
                V[idx][:, : (h + 1) // 2, : (w + 1) // 2],
                coded,
            )
            canvas[i, torch.as_tensor(pick, device=Y.device), : y1 - y0, : x1 - x0] = (
                rgb.transpose(1, 2) if turned else rgb
            )
        row += len(ids)
    return _canvas_of(plan, planner, canvas)


@dataclass(frozen=True)
class _FramePlan:
    record: np.ndarray
    piece_sample: np.ndarray
    piece_unit: np.ndarray
    size: np.ndarray
    units: Units
    boxes: np.ndarray

    def __len__(self) -> int:
        return len(self.record)


def _frame_plan(plan, planner, piece_start):
    """A clip batch of ``JpegFrames`` units as the image batch the JPEG canvas decoders take: one image per (clip,
    frame), its header piece shared with its clip, its units renumbered to MCUs of the frame."""
    n, frames = plan.clip.shape
    meta = planner.records.meta
    per = np.array(
        [JpegFrames.blocks({k: meta[k][r] for k in ("h", "w", "mcu_h", "mcu_w")}) for r in plan.record], np.int64
    )
    sample = plan.units.sample()
    frame_of = plan.units.ids // per[sample]
    slot = (plan.clip[sample] == frame_of[:, None]).argmax(1)
    expanded = sample * frames + slot
    count = np.bincount(expanded, minlength=n * frames)
    start = np.asarray(piece_start, np.int64)
    rep = np.arange(n * frames)
    spatial = np.repeat(plan.spatial_boxes, frames, axis=0)
    ep = _FramePlan(
        record=rep,
        piece_sample=np.concatenate([rep, expanded]),
        piece_unit=np.concatenate([np.full(len(rep), -1, np.int64), plan.units.ids % per[sample]]),
        size=np.concatenate([np.repeat(plan.size[:n], frames), plan.size[n:]]),
        units=Units(np.concatenate([[0], np.cumsum(count)]), plan.units.ids % per[sample]),
        boxes=spatial,
    )
    meta_e = {k: np.repeat(np.asarray(meta[k])[plan.record], frames) for k in ("h", "w", "mcu_h", "mcu_w")}
    return ep, SimpleNamespace(meta=meta_e), np.concatenate([np.repeat(start[:n], frames), start[n:]])


def _fast_decode_jpeg(plan, planner, buf, piece_start, decoder, **kwargs) -> DecodedCanvas:
    n, frames = plan.clip.shape
    ep, records, start = _frame_plan(plan, planner, piece_start)
    got = decoder(ep, records, buf, start, **kwargs)
    pixels = got.canvas.reshape(n, frames, *got.canvas.shape[1:])
    meta = planner.records.meta
    mh = np.asarray(meta["mcu_h"])[plan.record]
    mw = np.asarray(meta["mcu_w"])[plan.record]
    boxes = plan.spatial_boxes
    return DecodedCanvas(
        canvas=pixels,
        origins=np.stack([boxes[:, 0] // mh * mh, boxes[:, 1] // mw * mw], 1),
        boxes=boxes.copy(),
        channels=np.full(n, 3, np.int64),
        dct_scales=np.ones(n, np.int32),
        full_shapes=np.stack([np.asarray(meta["h"])[plan.record], np.asarray(meta["w"])[plan.record]], 1).astype(
            np.int64
        ),
    )


def fast_decode_jpeg_frames_cpu(plan, planner, buf, piece_start, *, device: str | None = None) -> DecodedCanvas:
    from .gpu_jpeg import decode_canvas_np

    return _fast_decode_jpeg(plan, planner, buf, piece_start, decode_canvas_np)


def fast_decode_jpeg_frames_cuda(plan, planner, buf, piece_start, *, device: str | None = None) -> DecodedCanvas:
    from .gpu_jpeg import decode_canvas

    return _fast_decode_jpeg(plan, planner, buf, piece_start, decode_canvas, device=device or "cuda")


def register_video_fast_paths() -> None:
    """Register the Site-1 ``decode`` entries of the video codecs (``h264`` and ``video-jpeg``, signature ``clips``)."""
    from .registry import cuda_triton_available, register_fast

    for codec, cpu, cuda, cpu_name, cuda_name, cpu_desc, cuda_desc, approx in (
        (
            H264.name,
            fast_decode_h264_cpu,
            fast_decode_h264_cuda,
            "video.h264_cpu_av",
            "video.h264_gpu_triton",
            "libavcodec (PyAV) decode of the planned GOPs, shared BT.601 RGB",
            "Triton H.264 decode of the batch's GOPs, BT.601 RGB on the GPU",
            True,
        ),
        (
            JpegFrames.name,
            fast_decode_jpeg_frames_cpu,
            fast_decode_jpeg_frames_cuda,
            "video.jpeg_cpu_canvas",
            "video.jpeg_gpu_canvas",
            "Selective MCU decode of the touched frames into a clip canvas (numpy)",
            "Selective MCU decode of the touched frames into a clip canvas (Triton)",
            False,
        ),
    ):
        register_fast(
            "decode",
            codec,
            ("clips",),
            "cpu",
            name=cpu_name,
            fn=cpu,
            tolerance={"exact": True},
            description=cpu_desc,
            overwrite=True,
        )
        register_fast(
            "decode",
            codec,
            ("clips",),
            "cuda",
            name=cuda_name,
            fn=cuda,
            approximate=approx,
            tolerance={"max_abs_err": 1} if approx else {"exact": True},
            description=cuda_desc,
            available=cuda_triton_available,
            overwrite=True,
        )
