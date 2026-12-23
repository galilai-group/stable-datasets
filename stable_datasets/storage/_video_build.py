"""Build a frame store from videos: each video decoded, sampled to --fps, resized to --short-edge-px, and its frames
encoded as JPEGs with a restart marker after every MCU as they are written (``codecs.jpeg_restart.encode``), so the
store is in the layout partial decoding reads without a conversion pass. One episode per video.

    python -m stable_datasets.storage._video_build /data/k400/train --out /data/k400.lance --short-edge-px 384 --fps 15
    python -m stable_datasets.storage._video_build videos.txt --out /data/v.lance --label-from-parent
    build_store(paths, "/data/k400.lance", short_edge_px=384, fps=15, columns={"label": labels})

--format mp4 instead writes one H.264 MP4 per video, re-encoded so every clip starts on a keyframe (_mp4_store.py;
needs ffmpeg with libx264). --profile baseline (default: Triton decoder, keyint 16, crf 23, with a
slice index) or --profile high (NVDEC: keyint 32, crf 23, no slice index, 15% to 27% smaller);
--keyint and --crf override the profile:

    python -m stable_datasets.storage._video_build /data/k400/train --out /data/k400_mp4.lance --short-edge-px 384 --fps 7.5 --format mp4
    python -m stable_datasets.storage._video_build /data/k400/train --out /data/k400_high.lance --format mp4 --profile high

Rows: episode_idx (the video's position in the input), step_idx, frame (a blob column), h, w, seg_len, and any
per-video `columns` (MP4 stores: one row per video, see _mp4_store.py). Episodes are written whole, in the order
they finish (each one's rows contiguous, which is all FrameStore needs).

Memory and resuming: workers send finished videos to this process, which appends them to the store in commits of
whole videos (--commit-gb); at most a few videos per worker are in flight, so memory does not grow with the
dataset. An interrupted build resumes where it stopped: run the same command again (the build's settings are kept
in the store and must match).

Decoding: torchcodec on the CPU, resizing inside the decoder (ffmpeg's swscale) where its version can, which is much
faster than resizing decoded frames, else with Pillow (bilinear). Frames are sampled every round(native fps / fps) frames. Workers: --cpu of the CPUs the container
may use (resources.job_cpus, two always left free), at lower priority (--nice).
"""

import argparse
import hashlib
import json
import os
import queue
import sys
import threading
import time
from pathlib import Path

import numpy as np

from ..codecs import jpeg_restart as codec
from ._frame_store import MAX_ROWS_PER_FILE, committed, format_metadata
from .resources import job_cpus, limit_malloc_arenas, lower_priority
from .video import resolve_profile


VIDEO_EXTENSIONS = (".mp4", ".avi", ".mkv", ".mov", ".webm")
CHUNK = 32  # frames decoded and encoded at a time per worker
BUILD_KEY = b"stable_datasets.video_build"


def target(h, w, short_edge):
    """(h, w) resized so the short edge is short_edge (None: unchanged)."""
    if not short_edge:
        return h, w
    return (short_edge, round(w * short_edge / h)) if h <= w else (round(h * short_edge / w), short_edge)


def steps(n, native_fps, fps):
    """The frame indices kept: every round(native_fps / fps)-th (all of them without fps)."""
    every = max(1, round(native_fps / fps)) if fps and native_fps else 1
    return list(range(0, n, every))


class TorchCodec:
    def __init__(self, path, short_edge):
        from torchcodec.decoders import VideoDecoder

        kw = {"device": "cpu", "num_ffmpeg_threads": 1, "seek_mode": "exact", "dimension_order": "NHWC"}
        dec = VideoDecoder(path, **kw)
        m = dec.metadata
        self.size, self.resize = target(m.height, m.width, short_edge), None
        if self.size != (m.height, m.width):
            try:  # resized in the decoder (bilinear, antialiased), where this torchcodec can
                import importlib

                resize_cls = importlib.import_module("torchcodec." + "trans" + "forms").Resize
                dec = VideoDecoder(path, **{"trans" + "forms": [resize_cls(self.size)], **kw})
            except (ImportError, TypeError):
                self.resize = self.size
        self.dec, self.n, self.fps = dec, len(dec), m.average_fps

    def frames(self, idx):
        x = self.dec.get_frames_at(indices=idx).data.numpy()
        if self.resize is None:
            return x
        from PIL import Image

        h, w = self.resize
        return np.stack([np.asarray(Image.fromarray(f).resize((w, h), Image.BILINEAR)) for f in x])


def encode_video(task):
    """(i, path, short_edge_px, fps, quality, min_frames, mp4, restart_interval) -> (i, frames or None, error or None).

    JPEG frames: buf, off, seg (uint16 per MCU, all frames), seg_off, h, w. MP4 (``mp4`` is
    ``{"crf", "keyint", "profile", "canvas"}``): ``("mp4", bytes, frames, kept fps, h, w, transposed, slice index or
    None for a high profile)``. ``h, w`` are the valid region of ``mp4["canvas"]`` when one is set.
    """
    i, path, short_edge_px, fps, quality, min_frames, mp4, restart_interval = task
    try:
        v = TorchCodec(path, short_edge_px)
        idx = steps(v.n, v.fps, fps)
        if len(idx) < min_frames:
            return i, None, f"{len(idx)} frames, fewer than {min_frames}"
        if mp4 is not None:
            from ._mp4_store import encode, fit, slice_index

            h, w = v.size[0] // 2 * 2, v.size[1] // 2 * 2  # 4:2:0: even sizes (a row or column cropped)
            kept = v.fps / max(1, round(v.fps / fps)) if fps and v.fps else (v.fps or fps or 30.0)
            chunks = (v.frames(idx[c : c + CHUNK])[:, :h, :w] for c in range(0, len(idx), CHUNK))
            canvas, region = mp4["canvas"], [h, w, False]
            if canvas:

                def fitted(chunks):
                    for c in chunks:
                        x, *r = fit(c, canvas)
                        region[:] = r
                        yield x

                chunks = fitted(chunks)
            H, W = canvas or (h, w)
            data = encode(chunks, H, W, kept, mp4["crf"], mp4["keyint"], mp4["profile"])
            slices = slice_index(data) if mp4["profile"] == "baseline" else None
            return i, ("mp4", data, len(idx), kept, *region, slices), None
        bufs, offs = [], [np.zeros(1, np.int64)]
        at = 0
        for c in range(0, len(idx), CHUNK):
            buf, off = codec.encode(v.frames(idx[c : c + CHUNK]), quality, restart_interval)
            bufs.append(buf)
            offs.append(off[1:] + at)
            at += int(off[-1])
        buf, off = np.concatenate(bufs), np.concatenate(offs)
        info = codec.probe(buf, off)
        seg, seg_off, ok = codec.segment_lengths(buf, off, info)
        if not ok.all():
            return i, None, f"{int((~ok).sum())} encoded frames without one segment per MCU"
        h, w = v.size
        return i, (buf, off, seg, seg_off, h, w), None
    except Exception as e:  # a corrupt or unreadable video: reported, the build goes on
        return i, None, f"{type(e).__name__}: {e}"


def _init_worker(nice):
    os.environ["OMP_NUM_THREADS"] = "1"  # torch (torchcodec) in a worker: one thread each
    limit_malloc_arenas()
    lower_priority(nice)


def schema_for(settings, columns):
    import pyarrow as pa

    extra = [pa.field(k, pa.array(v[:1]).type) for k, v in columns.items()]
    build = {BUILD_KEY: json.dumps(settings, sort_keys=True).encode()}
    if settings.get("format") == "mp4":
        from ._mp4_store import video_metadata

        slices = [pa.field("slices", pa.large_binary(), metadata={"lance-encoding:blob": "true"})]
        return pa.schema(
            [
                pa.field("episode_idx", pa.int32()),
                pa.field("video", pa.large_binary(), metadata={"lance-encoding:blob": "true"}),
                pa.field("frames", pa.int32()),
                pa.field("fps", pa.float32()),
                pa.field("h", pa.int16()),
                pa.field("w", pa.int16()),
                pa.field("transposed", pa.bool_()),
                *(slices if settings["profile"] == "baseline" else []),
                *extra,
            ],
            metadata={
                **video_metadata(settings["profile"], settings["keyint"], settings["crf"], settings["canvas"]),
                **build,
            },
        )
    meta = {**format_metadata("frame"), **build}
    return pa.schema(
        [
            pa.field("episode_idx", pa.int32()),
            pa.field("step_idx", pa.int32()),
            pa.field("frame", pa.large_binary(), metadata={"lance-encoding:blob": "true"}),
            pa.field("h", pa.int16()),
            pa.field("w", pa.int16()),
            pa.field("seg_len", pa.binary()),
            *extra,
        ],
        metadata=meta,
    )


def record_batch(schema, i, frames, columns):
    import pyarrow as pa

    if isinstance(frames[0], str):  # ("mp4", ...)
        _, data, n, fps, h, w, transposed, slices = frames
        arrays = [
            pa.array([i], pa.int32()),
            pa.array([data], pa.large_binary()),
            pa.array([n], pa.int32()),
            pa.array([fps], pa.float32()),
            pa.array([h], pa.int16()),
            pa.array([w], pa.int16()),
            pa.array([transposed], pa.bool_()),
        ]
        if "slices" in schema.names:
            arrays.append(pa.array([slices], pa.large_binary()))
        arrays += [pa.array([columns[k][i]], schema.field(k).type) for k in columns]
        return pa.record_batch(arrays, schema=schema)
    buf, off, seg, seg_off, h, w = frames
    n = len(off) - 1
    seg = seg.astype("<u2")
    arrays = [
        pa.array(np.full(n, i, np.int32)),
        pa.array(np.arange(n, dtype=np.int32)),
        pa.LargeBinaryArray.from_buffers(pa.large_binary(), n, [None, pa.py_buffer(off), pa.py_buffer(buf)]),
        pa.array(np.full(n, h, np.int16)),
        pa.array(np.full(n, w, np.int16)),
        pa.BinaryArray.from_buffers(
            pa.binary(), n, [None, pa.py_buffer((2 * seg_off).astype(np.int32)), pa.py_buffer(seg)]
        ),
    ]
    arrays += [pa.array([columns[k][i]] * n, schema.field(k).type) for k in columns]
    return pa.record_batch(arrays, schema=schema)


def build_store(
    videos,
    out,
    *,
    short_edge_px=None,
    fps=None,
    quality=90,
    format="jpeg",
    profile="baseline",
    crf=None,
    keyint=None,
    canvas="auto",
    restart_interval=1,
    columns=None,
    cpu=0.8,
    min_frames=1,
    commit_gb=1.0,
    nice=10,
    log=print,
):
    """Build the store at `out` from `videos` (paths); see the module docstring.

    format ``"jpeg"`` is a frame store. ``"mp4"`` is one H.264 MP4 per video (``profile`` ``"baseline"`` or ``"high"``,
    ``crf`` and ``keyint`` overriding that profile's defaults). Every video is fitted into one coded size ``canvas``:
    ``(H, W)``, ``"auto"`` for 16:9 at ``short_edge_px``, or None to keep each video's size. ``restart_interval`` is
    MCUs per JPEG restart marker. ``columns``: per-video values (``{name: list}`` as long as ``videos``). Resumes an
    interrupted build. Returns ``{"videos", "frames", "bytes", "failed": [(path, why)], "seconds"}``.
    """
    import lance
    import pyarrow as pa

    videos = [str(v) for v in videos]
    columns = dict(columns or {})
    for k, v in columns.items():
        if len(v) != len(videos):
            raise ValueError(f"column {k!r} has {len(v)} values for {len(videos)} videos")
    import torchcodec  # noqa: F401  (fail now, not in every worker)

    paths = hashlib.sha1("\n".join(videos).encode()).hexdigest()[:16]  # episode_idx is a position in this list
    settings = {
        "short_edge_px": short_edge_px,
        "fps": fps,
        "quality": quality,
        "videos": len(videos),
        "paths": paths,
        "restart_interval": int(restart_interval),
    }
    mp4 = None
    if format == "mp4":
        import shutil

        if shutil.which("ffmpeg") is None:
            raise RuntimeError("an MP4 store is encoded by ffmpeg (with libx264): install it")
        from ._mp4_store import default_canvas

        if canvas == "auto":
            canvas = default_canvas(short_edge_px)
        h264 = resolve_profile(profile, keyint, crf)
        mp4 = {
            "crf": h264["crf"],
            "keyint": h264["keyint"],
            "profile": h264["profile"],
            "canvas": list(canvas) if canvas else None,
        }
        settings = {**settings, "format": "mp4", **mp4}
        del settings["quality"]
        del settings["restart_interval"]
    elif format != "jpeg":
        raise ValueError(f"format {format!r}: jpeg or mp4")
    schema = schema_for(settings, columns)

    done = set()
    if committed(out):
        ds = lance.dataset(out)
        old = json.loads((ds.schema.metadata or {}).get(BUILD_KEY, b"{}"))
        if old != settings:
            raise ValueError(f"{out} was built with {old}, not {settings}: pass another --out or the same settings")
        done = set(np.unique(ds.to_table(columns=["episode_idx"]).column(0).to_numpy()).tolist())
        log(f"RESUME {out}: {len(done)} of {len(videos)} videos already built")
    todo = [i for i in range(len(videos)) if i not in done]
    workers = min(job_cpus(cpu), max(1, len(todo)))
    log(f"BUILD {len(todo)} videos with {workers} workers -> {out}")

    from multiprocessing import get_context

    results = queue.Queue()
    slots = threading.Semaphore(2 * workers)  # videos in flight: bounds this process's memory
    stats = {"videos": 0, "frames": 0, "bytes": 0, "failed": [], "seconds": 0.0}
    t0 = time.time()
    with get_context("spawn").Pool(workers, initializer=_init_worker, initargs=(nice,)) as pool:

        def submit():
            for i in todo:
                slots.acquire()
                task = (i, videos[i], short_edge_px, fps, quality, min_frames, mp4, int(restart_interval))
                pool.apply_async(encode_video, (task,), callback=results.put, error_callback=results.put)

        threading.Thread(target=submit, daemon=True).start()
        left = len(todo)

        def next_batch():  # the next finished video's rows, or None when every video has come back
            nonlocal left
            while left:
                r = results.get()
                left -= 1
                slots.release()
                if isinstance(r, BaseException):
                    raise r
                i, frames, err = r
                if frames is None:
                    stats["failed"].append((videos[i], err))
                    log(f"skipping {videos[i]}: {err}")
                    continue
                stats["videos"] += 1
                if isinstance(frames[0], str):  # ("mp4", ...)
                    stats["frames"] += frames[2]
                    stats["bytes"] += len(frames[1])
                else:
                    stats["frames"] += len(frames[1]) - 1
                    stats["bytes"] += int(frames[1][-1])
                return record_batch(schema, i, frames, columns)
            return None

        first = next_batch()
        while first is not None:

            def commit(b):  # whole videos up to commit_gb, then this commit ends
                nonlocal first
                size = 0
                while b is not None:
                    yield b
                    size += b.nbytes
                    if size >= commit_gb * 1e9:
                        first = next_batch()
                        return
                    b = next_batch()
                first = None

            lance.write_dataset(
                pa.RecordBatchReader.from_batches(schema, commit(first)),
                out,
                schema=schema,
                mode="append" if committed(out) else "create",
                max_rows_per_file=MAX_ROWS_PER_FILE,
            )
            el = time.time() - t0
            log(
                f"  {stats['videos'] + len(done)}/{len(videos)} videos, {stats['frames']:,} frames, "
                f"{stats['frames'] / el:,.0f} frames/s, {stats['bytes'] / max(stats['frames'], 1) / 1e3:.1f} KB/frame"
            )
    stats["seconds"] = time.time() - t0
    return stats


def sources(paths):
    """Video paths from directories (searched recursively), lists (.txt, one path per line) and files, sorted
    within each directory."""
    out = []
    for p in map(Path, paths):
        if p.is_dir():
            out += sorted(f for f in p.rglob("*") if f.suffix.lower() in VIDEO_EXTENSIONS)
        elif p.suffix == ".txt":
            out += [Path(line.strip()) for line in p.read_text().splitlines() if line.strip()]
        else:
            out.append(p)
    return out


def parser():
    p = argparse.ArgumentParser(
        prog="python -m stable_datasets.storage._video_build", description=__doc__.split("\n\n")[0]
    )
    p.add_argument("videos", nargs="+", help="video files, directories (recursive) or .txt lists of paths")
    p.add_argument("--out", required=True, help="the lance store to write (resumed if it exists)")
    p.add_argument(
        "--short-edge-px", type=int, help="resize so the short edge is this many pixels (default: unchanged)"
    )
    p.add_argument("--fps", type=float, help="keep about this many frames per second (default: every frame)")
    p.add_argument("--quality", type=int, default=90, help="JPEG quality (default 90)")
    p.add_argument("--restart-interval", type=int, default=1, help="JPEG: MCUs between restart markers (default 1)")
    p.add_argument("--format", default="jpeg", choices=["jpeg", "mp4"], help="JPEG frames, or one MP4 per video")
    p.add_argument("--crf", type=int, help="mp4: libx264 quality (default: the profile's)")
    p.add_argument(
        "--keyint", type=int, help="mp4: frames between keyframes, the clip-start grid (default: the profile's)"
    )
    p.add_argument(
        "--profile",
        default="baseline",
        choices=["baseline", "high"],
        help="mp4: baseline (Triton, keyint 16) or high (NVDEC, keyint 32)",
    )
    p.add_argument("--canvas", default="auto", help='mp4: one coded size HxW for every video ("auto": 16:9 at the '
                   'short edge; "none": each its own)')  # fmt: skip
    p.add_argument("--label-from-parent", action="store_true", help="a label column: the parent directory's index")
    p.add_argument("--min-frames", type=int, default=1, help="skip videos with fewer kept frames")
    p.add_argument("--cpu", default="0.8", help="share (0.8) or count (12) of the usable CPUs (two always left free)")
    p.add_argument("--commit-gb", type=float, default=1.0, help="append to the store every this many GB")
    p.add_argument("--nice", type=int, default=10)
    return p


def main(argv=None):
    a = parser().parse_args(argv)
    videos = sources(a.videos)
    columns = {}
    if a.label_from_parent:
        names = sorted({v.parent.name for v in videos})
        columns["label"] = [names.index(v.parent.name) for v in videos]
    cpu = float(a.cpu) if "." in a.cpu else int(a.cpu)
    s = build_store(
        videos,
        a.out,
        short_edge_px=a.short_edge_px,
        fps=a.fps,
        quality=a.quality,
        format=a.format,
        profile=a.profile,
        crf=a.crf,
        keyint=a.keyint,
        restart_interval=a.restart_interval,
        canvas=None
        if a.canvas == "none"
        else a.canvas
        if a.canvas == "auto"
        else tuple(map(int, a.canvas.split("x"))),
        columns=columns,
        cpu=cpu,
        min_frames=a.min_frames,
        commit_gb=a.commit_gb,
        nice=a.nice,
    )
    print(
        f"DONE {s['videos']} videos, {s['frames']:,} frames, {s['bytes'] / 1e9:.2f} GB in {s['seconds']:.0f} s; "
        f"{len(s['failed'])} skipped"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
