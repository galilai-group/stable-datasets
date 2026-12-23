"""Decode-stage ``FAST`` decode of video clips: a planned batch of clips (``H264``, ``Mp4Clips`` or ``JpegFrames``) to a
:class:`~stable_datasets.codecs.gpu_jpeg.DecodedCanvas` of ``(B, frames, H, W, 3)`` pixels that the view-stage video views
read directly.

::

    h264, cpu:   PyAV (libavcodec) decodes the planned GOPs from their raw packets; planes are bit-exact with the
                 reference decoder and become RGB by ``yuv420_to_rgb_into`` (``yuv420_to_rgb``'s pixels, one pass over
                 the clip's box). PyAV is required (``ImportError`` says so).
    h264, cuda:  ``gpu_h264`` (Triton) decodes the GOPs of the whole batch at once from the store's slice records (no
                 host parse of the bytes: a CPU worker builds the slice table, the main process copies the batch's bytes
                 and runs the kernels), and one kernel writes the RGB canvas.
    mp4-clips, cpu:   PyAV seeks each clip's closed GOP in its whole MP4 (a high-profile store: B-frames), decodes
                 forward, and the planes become RGB as above.
    mp4-clips, cuda:  ``NvdecPool``: up to 16 threads, each with its own CUDA stream and torchcodec NVDEC decoder, decode
                 the batch's clips concurrently into the canvas. Without NVDEC (no CUDA, a CPU torchcodec) the loader's CPU
                 workers decode with PyAV instead, after one ``PerformanceWarning`` with the fix.
    video-jpeg:  the JPEG canvas decoders (``gpu_jpeg``, numpy or Triton) decode the touched MCUs of every touched
                 frame: a clip is expanded to one image per frame, decoded as a batch of images.

A canvas holds each clip's spatial bounding box at its origin; frames a sparse tubelet region never touches stay
zero (the view reads only the kept tubelets).
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from types import SimpleNamespace
from typing import Any

import numpy as np

from ..core.fallbacks import warn_once
from . import h264
from .base import Units
from .gpu_jpeg import CanvasPlan, DecodedCanvas, prepare_canvas
from .video import H264, JpegFrames, Mp4Clips, decode_gops, decode_mp4_planes, yuv420_to_rgb_into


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


def _canvas_shape(plan):
    n, frames = plan.clip.shape
    boxes = plan.spatial_boxes
    return n, frames, int((boxes[:, 2] - boxes[:, 0]).max(initial=0)), int((boxes[:, 3] - boxes[:, 1]).max(initial=0))


def _fill(canvas_i, planes, frames, meta_row, spatial):
    y0, x0, y1, x1 = spatial
    h, w, turned = int(meta_row["h"]), int(meta_row["w"]), bool(meta_row["transposed"])
    ch, cw = (h + 1) // 2, (w + 1) // 2
    for j, f in enumerate(frames):
        if int(f) not in planes:
            continue
        Y, U, V = planes[int(f)]
        out = canvas_i[j, : y1 - y0, : x1 - x0]
        if turned:  # the store turned the video on its side: write the coded box transposed
            yuv420_to_rgb_into(out.transpose(1, 0, 2), Y[:h, :w], U[:ch, :cw], V[:ch, :cw], (x0, y0))
        else:
            yuv420_to_rgb_into(out, Y[:h, :w], U[:ch, :cw], V[:ch, :cw], (y0, x0))


def fast_decode_h264_cpu(plan, planner, buf, piece_start, *, device: str | None = None) -> DecodedCanvas:
    """Clips of ``H264`` units on the CPU: libavcodec (PyAV) planes, shared RGB conversion."""
    n, frames, ch, cw = _canvas_shape(plan)
    canvas = np.zeros((n, frames, ch, cw, 3), np.uint8)
    for i, (header, ids, pieces) in enumerate(_clips(plan, buf, piece_start)):
        if not len(ids):
            continue
        planes = decode_gops(header, pieces, ids, plan.clip[i])
        _fill(canvas[i], planes, plan.clip[i], planner.records.row(int(plan.record[i])), plan.spatial_boxes[i])
    return _canvas_of(plan, planner, canvas)


def fast_decode_mp4_cpu(plan, planner, buf, piece_start, *, device: str | None = None) -> DecodedCanvas:
    """Clips of ``Mp4Clips`` units on the CPU: PyAV seeks and decodes each clip's frames from its whole MP4."""
    n, frames, ch, cw = _canvas_shape(plan)
    canvas = np.zeros((n, frames, ch, cw, 3), np.uint8)
    keyint = np.asarray(planner.records.meta["keyint"])
    for i, (_, ids, pieces) in enumerate(_clips(plan, buf, piece_start)):
        if not len(ids):
            continue
        record = int(plan.record[i])
        planes = decode_mp4_planes(pieces[0], plan.clip[i], int(keyint[record]))
        _fill(canvas[i], planes, plan.clip[i], planner.records.row(record), plan.spatial_boxes[i])
    return _canvas_of(plan, planner, canvas)


def fast_decode_mp4_nvdec(plan, planner, buf, piece_start, *, device: str | None = None) -> DecodedCanvas:
    """Clips of ``Mp4Clips`` units on NVDEC through the process's ``NvdecPool``. A runtime failure of the hardware
    decoder (an unsupported stream, a driver error) decodes the batch on the CPU after one ``PerformanceWarning``."""
    import torch

    from . import nvdec

    dev = device or "cuda"
    n, frames, ch, cw = _canvas_shape(plan)
    meta = planner.records.meta
    canvas = torch.zeros((n, frames, ch, cw, 3), dtype=torch.uint8, device=dev)
    jobs = []
    for i, (_, ids, pieces) in enumerate(_clips(plan, buf, piece_start)):
        if not len(ids):
            continue
        r = int(plan.record[i])
        y0, x0, y1, x1 = (int(v) for v in plan.spatial_boxes[i])
        jobs.append(
            nvdec.NvdecJob(
                np.asarray(pieces[0], np.uint8),
                np.asarray(plan.clip[i], np.int64),
                canvas[i],
                (int(meta["h"][r]), int(meta["w"][r])),
                bool(meta["transposed"][r]),
                (y0, x0, y1, x1),
            )
        )
    try:
        try:
            nvdec.get_pool(dev).decode(jobs)
        except nvdec.PoolClosed:  # another loader closed the shared pool between lookup and submit
            nvdec.get_pool(dev).decode(jobs)
    except (RuntimeError, NotImplementedError, ImportError) as e:
        warn_once(
            f"mp4:nvdec-to-cpu:{str(e)[:80]}",
            f"NVDEC could not decode this batch ({e}): decoding it on the CPU with PyAV",
            fix="check the NVIDIA driver and that torchcodec is a CUDA build; use VideoStorage(profile='baseline') for the Triton decoder",
            stacklevel=3,
        )
        cpu = fast_decode_mp4_cpu(plan, planner, buf, piece_start)
        return replace(cpu, canvas=torch.from_numpy(cpu.canvas).to(dev))
    return _canvas_of(plan, planner, canvas)


_SLICES: dict[str, np.ndarray] = {}  # path -> a store's slice records, memory-mapped once per process


def _slice_records(path: str) -> np.ndarray:
    m = _SLICES.get(path)
    if m is None:
        m = _SLICES[path] = np.load(path, mmap_mode="r")
    return m


@dataclass(frozen=True)
class H264Batch:
    """What the GPU needs of a planned H.264 clip batch besides its bytes, all arrays, built in a CPU worker
    (:func:`prepare_h264_batch`): the slice table (one row per slice of every frame the batch decodes: payload offset in
    the batch's bytes, payload size, data bit, qp | intra << 7), the coded geometry (mb_h, mb_w, chroma qp offset), the
    decoded frame each clip frame is (``rows``, -1: none) and each clip's canvas geometry (``geo``, see
    ``gpu_h264.to_canvas``)."""

    table: Any
    geom: tuple[int, int, int]
    rows: Any
    geo: Any

    def to_tensors(self) -> H264Batch:
        """The arrays as CPU tensors, which ``DataLoader`` workers hand over through shared memory."""
        import torch

        return replace(
            self, table=torch.from_numpy(self.table), rows=torch.from_numpy(self.rows), geo=torch.from_numpy(self.geo)
        )


def _frame_rows(plan, sample: np.ndarray, ids: np.ndarray) -> np.ndarray:
    """(n, frames) int32: the index among the decoded frames (the plan's units) of each frame of each clip, -1 for
    one whose bytes were not read. Units ascend by sample, then frame, so one sorted search finds them all."""
    n = len(plan)
    if not len(ids):
        return np.full(plan.clip.shape, -1, np.int32)
    unit = (sample.astype(np.int64) << 32) + ids
    want = (np.arange(n, dtype=np.int64)[:, None] << 32) + np.asarray(plan.clip, np.int64)
    at = np.minimum(np.searchsorted(unit, want), len(unit) - 1)
    return np.where(unit[at] == want, at, -1).astype(np.int32)


def prepare_h264_batch(plan, planner, buf, piece_start) -> H264Batch:
    """The slice table and canvas geometry of a clip batch from the store's slice records: a few vectorized numpy
    operations on the plan, not one touch of the batch's bytes. Raises ``ValueError`` where the GPU decoder cannot take
    the batch (a store without slice records, videos of several coded sizes, a clip that starts off a keyframe)."""
    records = planner.records
    path = records.static.get("slices")
    if path is None:
        raise ValueError("the store has no slice records (rebuild it to decode on the GPU)")
    n = len(plan)
    meta = records.meta
    geoms = np.unique(np.stack([np.asarray(meta[k])[plan.record] for k in ("mb_h", "mb_w", "chroma_off")], 1), axis=0)
    if len(geoms) > 1:
        raise ValueError("a batch's videos must share one coded size (build the store with a canvas)")
    H, W, coff = (int(x) for x in geoms[0])
    units = plan.units
    sample, ids = units.sample(), np.asarray(units.ids, np.int64)
    first = np.asarray(meta["slice_off"], np.int64)[plan.record[sample]] + ids * H
    rec = _slice_records(path)[first[:, None] + np.arange(H)]
    start = np.asarray(piece_start, np.int64)[n : n + len(ids)]  # the pieces: a header per clip, then each unit
    table = np.empty((len(ids) * H, 4), np.int32)
    table[:, 0] = (start[:, None] + rec["off"]).reshape(-1)
    table[:, 1] = rec["size"].reshape(-1)
    table[:, 2] = rec["data_bit"].reshape(-1)
    table[:, 3] = rec["qp_i"].reshape(-1)
    run_start = np.concatenate([[True], (np.diff(ids) != 1) | (sample[1:] != sample[:-1])])[: len(ids)]
    if len(ids) and not ((table[::H, 3] >> 7) & 1)[run_start].all():
        raise ValueError("a clip starts on a frame that is not a keyframe")
    boxes = plan.spatial_boxes
    geo = np.zeros((n, 8), np.int32)
    geo[:, 0] = np.asarray(meta["h"])[plan.record]
    geo[:, 1] = np.asarray(meta["w"])[plan.record]
    geo[:, 2] = np.asarray(meta["transposed"])[plan.record]
    geo[:, 3:5] = boxes[:, :2]
    geo[:, 5:7] = boxes[:, 2:] - boxes[:, :2]
    return H264Batch(table, (H, W, coff), _frame_rows(plan, sample, ids), geo)


def _prepare_h264(plan, planner, buf, piece_start) -> H264Batch | None:
    """The registered CPU half of the GPU decode: None for a batch the GPU decoder cannot take, which then decodes
    on the CPU in the main process like any other fallback."""
    try:
        return prepare_h264_batch(plan, planner, buf, piece_start)
    except ValueError:
        return None


def fast_decode_h264_cuda(
    plan, planner, buf, piece_start, *, device: str | None = None, prepared: H264Batch | None = None
) -> DecodedCanvas:
    """Clips of ``H264`` units on the GPU: the batch's bytes go to the device once, ``gpu_h264`` removes the emulation
    prevention bytes there and decodes every GOP of every clip together, and one kernel writes each clip's canvas
    from the planes. ``prepared`` is :func:`prepare_h264_batch`'s result when a CPU worker already built it. A batch the
    Triton decoder cannot take (videos of several coded sizes, a store without slice records, a stream outside its
    subset) is decoded on the CPU."""
    import torch

    from . import gpu_h264

    dev = device or "cuda"
    n, frames, ch, cw = _canvas_shape(plan)
    try:
        pre = prepared if prepared is not None else prepare_h264_batch(plan, planner, buf, piece_start)
        canvas = torch.zeros((n, frames, ch, cw, 3), dtype=torch.uint8, device=dev)
        if len(pre.table):
            table = pre.table.numpy() if isinstance(pre.table, torch.Tensor) else pre.table
            batch = gpu_h264.prepare_device(buf, table, pre.geom, device=dev)
            (Y, U, V), _ = gpu_h264.decode(batch, device=dev, defer=prepared is not None)
            rows, geo = (torch.as_tensor(x).to(canvas.device, non_blocking=True) for x in (pre.rows, pre.geo))
            gpu_h264.to_canvas(Y, U, V, rows, geo, canvas)
    except (ValueError, h264.UnsupportedStream) as e:
        if prepared is not None and not len(plan.units.ids):
            raise  # a slim plan: the CPU decoder has no units to read
        warn_once(
            f"h264:gpu-to-cpu:{str(e)[:80]}",
            f"the Triton H.264 decoder cannot take this batch ({e}): decoding it on the CPU",
            fix="re-encode the videos to one coded size and the supported H.264 subset (see stable_datasets.codecs.gpu_h264)",
            stacklevel=3,
        )
        cpu_buf = np.asarray(buf, np.uint8) if buf is not None else buf
        return fast_decode_h264_cpu(plan, planner, cpu_buf, piece_start)
    return _canvas_of(plan, planner, canvas)


def finish_deferred_h264(device) -> None:
    """Raise the H.264 error flag ``gpu_h264.decode(defer=True)`` left for ``device``: the one nothing else reads once
    a loader's last batch has decoded. A no-op unless the GPU decoder ran in this process."""
    import sys

    import torch

    mod = sys.modules.get(f"{__package__}.gpu_h264")
    if mod is not None:
        mod._raise_pending(torch.device(device))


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
    big = int(max(plan.clip.max(initial=0), frame_of.max(initial=0))) + 2  # clips list frames a sparse view skips
    slot = (
        np.searchsorted((np.arange(n)[:, None] * big + plan.clip).ravel(), sample * big + frame_of) - sample * frames
    )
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


def _jpeg_clip_geometry(plan, planner):
    n = len(plan.clip)
    meta = planner.records.meta
    mh = np.asarray(meta["mcu_h"])[plan.record]
    mw = np.asarray(meta["mcu_w"])[plan.record]
    boxes = plan.spatial_boxes
    origins = np.stack([boxes[:, 0] // mh * mh, boxes[:, 1] // mw * mw], 1)
    channels = np.full(n, 3, np.int64)
    scales = np.ones(n, np.int32)
    full_shapes = np.stack([np.asarray(meta["h"])[plan.record], np.asarray(meta["w"])[plan.record]], 1).astype(
        np.int64
    )
    return origins, boxes.copy(), channels, scales, full_shapes


@dataclass(frozen=True)
class JpegClipBatch:
    """The CPU half of a clip batch's GPU decode, built in a loader worker: the canvas plan of its (clip, frame) images
    plus clip-level geometry for packing view launches."""

    frames: CanvasPlan
    origins: np.ndarray | None = None
    boxes: np.ndarray | None = None
    channels: np.ndarray | None = None
    scales: np.ndarray | None = None
    full_shapes: np.ndarray | None = None

    def to_tensors(self) -> JpegClipBatch:
        return replace(self, frames=self.frames.to_tensors())


def _prepare_jpeg_frames(plan, planner, buf, piece_start) -> JpegClipBatch:
    ep, records, start = _frame_plan(plan, planner, piece_start)
    origins, boxes, channels, scales, full_shapes = _jpeg_clip_geometry(plan, planner)
    return JpegClipBatch(
        prepare_canvas(ep, records, buf, start),
        origins=origins,
        boxes=boxes,
        channels=channels,
        scales=scales,
        full_shapes=full_shapes,
    )


def _fast_decode_jpeg(plan, planner, buf, piece_start, decoder, prepared=None, **kwargs) -> DecodedCanvas:
    n, frames = plan.clip.shape
    if prepared is None:
        ep, records, start = _frame_plan(plan, planner, piece_start)
        got = decoder(ep, records, buf, start, **kwargs)
    else:
        got = decoder(None, None, buf, None, prepared=prepared.frames, **kwargs)
    pixels = got.canvas.reshape(n, frames, *got.canvas.shape[1:])
    if prepared is not None and prepared.origins is not None:
        origins, boxes, channels, scales, full_shapes = (
            prepared.origins,
            prepared.boxes,
            prepared.channels,
            prepared.scales,
            prepared.full_shapes,
        )
    else:
        origins, boxes, channels, scales, full_shapes = _jpeg_clip_geometry(plan, planner)
    return DecodedCanvas(
        canvas=pixels,
        origins=origins,
        boxes=boxes,
        channels=channels,
        dct_scales=scales,
        full_shapes=full_shapes,
    )


def fast_decode_jpeg_frames_cpu(plan, planner, buf, piece_start, *, device: str | None = None) -> DecodedCanvas:
    from .gpu_jpeg import decode_canvas_np

    return _fast_decode_jpeg(plan, planner, buf, piece_start, decode_canvas_np)


def fast_decode_jpeg_frames_cuda(
    plan, planner, buf, piece_start, *, device: str | None = None, prepared: JpegClipBatch | None = None
) -> DecodedCanvas:
    from .gpu_jpeg import decode_canvas

    return _fast_decode_jpeg(plan, planner, buf, piece_start, decode_canvas, prepared, device=device or "cuda")


def register_video_fast_paths() -> None:
    """Register the decoders of ``h264``, ``mp4-clips`` and ``video-jpeg`` (signature ``clips``)."""
    from .nvdec import nvdec_available, nvdec_unavailable
    from .registry import cuda_triton_available, register_decode

    for codec, cpu, cuda, cpu_name, cuda_name, approx, prepare in (
        (
            H264.name,
            fast_decode_h264_cpu,
            fast_decode_h264_cuda,
            "video.h264_cpu_av",
            "video.h264_gpu_triton",
            True,
            _prepare_h264,
        ),
        (
            JpegFrames.name,
            fast_decode_jpeg_frames_cpu,
            fast_decode_jpeg_frames_cuda,
            "video.jpeg_cpu_canvas",
            "video.jpeg_gpu_canvas",
            False,
            _prepare_jpeg_frames,
        ),
    ):
        register_decode(codec, ("clips",), "cpu", name=cpu_name, fn=cpu, overwrite=True)
        register_decode(
            codec,
            ("clips",),
            "cuda",
            name=cuda_name,
            fn=cuda,
            prepare=prepare,
            approximate=approx,
            available=cuda_triton_available,
            overwrite=True,
        )
    register_decode(Mp4Clips.name, ("clips",), "cpu", name="video.mp4_cpu_av", fn=fast_decode_mp4_cpu, overwrite=True)
    register_decode(
        Mp4Clips.name,
        ("clips",),
        "cuda",
        name="video.mp4_nvdec_pool",
        fn=fast_decode_mp4_nvdec,
        approximate=True,
        available=nvdec_available,
        unavailable=nvdec_unavailable,
        overwrite=True,
    )
