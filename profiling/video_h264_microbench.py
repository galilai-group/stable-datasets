#!/usr/bin/env python3
"""Micro-benchmark of the H.264 clip loader (``VideoStorage(codec="h264")``) against plain PyAV decoding of the same
clips, on synthetic videos, with the time of one batch split by stage. The CPU rows need no GPU; ``--device cuda``
adds the Triton decoder (one in-process loader, then a ``--workers`` worker loader) for a GPU node.

    python profiling/video_h264_microbench.py [--videos 24] [--batch 16] [--frames 16] [--stride 2] [--device cuda]

Rows, in clips/s (one process, so a loader with N workers is about N times the CPU rows):
  PyAV CPU      decode the clip's frames from the store's MP4 (seek to the keyframe), ``to_ndarray("rgb24")``, torch
                bilinear resize of each clip to the output size, flip, normalize: a hand-written PyAV loader
  SDS CPU       the planner + fast CPU entry (PyAV planes + numba RGB) + the generic views, ``workers=0``
  stages        fetch (plan + read bytes), decode (decode-stage: planes -> RGB canvas), views (view-stage) per batch, in ms
  SDS GPU       ``device="cuda"``: the loader in this process (CPU parse inline), then with ``--workers`` workers
                (the slice table built off the main process)
"""

from __future__ import annotations

import argparse
import statistics
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np
import torch


MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def make_sources(d: Path, n: int, seconds: int = 5, size: str = "480x360", fps: int = 30) -> list[Path]:
    paths = []
    for i in range(n):
        p = d / f"v{i:03d}.mp4"
        subprocess.run(
            ["ffmpeg", "-loglevel", "error", "-y", "-f", "lavfi", "-i", f"testsrc2=size={size}:rate={fps}",
             "-vf", f"noise=alls=14:allf=t,hue=h={i * 7}", "-t", str(seconds), "-pix_fmt", "yuv420p", str(p)],
            check=True,
        )  # fmt: skip
        paths.append(p)
    return paths


def open_dataset(paths: list[Path], cache: Path, fps: float, short_edge: int):
    from stable_datasets.core.schema import DatasetInfo, DatasetSource, Features, Value, Version, Video, VideoStorage
    from stable_datasets.core.splits import SplitGenerator
    from stable_datasets.core.utils import BaseDatasetBuilder

    class SynthVideo(BaseDatasetBuilder):
        VERSION = Version("0.1.0")
        SOURCE = DatasetSource(homepage="https://example.com", assets={}, citation="synthetic")

        def _info(self):
            return DatasetInfo(features=Features({"video": Video(), "label": Value("int64")}))

        def _split_generators(self):
            return [SplitGenerator(name="train", gen_kwargs={})]

        def _iter_examples(self):
            for i, p in enumerate(paths):
                yield str(i), {"video": str(p), "label": i % 10}

    return SynthVideo(split="train", processed_cache_dir=cache, storage=VideoStorage(fps=fps, short_edge=short_edge))


def rate(fn, batch: int, seconds: float) -> float:
    fn()  # warm up: JIT compilation, page cache, worker start
    n, t = 0, time.perf_counter()
    while time.perf_counter() - t < seconds:
        fn()
        n += batch
    return n / (time.perf_counter() - t)


def pyav_clips(store, rng, batch: int, frames: int, stride: int, out: int):
    """What a plain PyAV loader does per clip: seek to the clip's keyframe, decode, RGB, resize."""
    import av

    for _ in range(batch):
        v = int(rng.integers(len(store)))
        span = (frames - 1) * stride + 1
        first = int(rng.integers(0, store.n[v] - span + 1))
        c = av.open(store.file(v))
        s = c.streams.video[0]
        s.thread_type = "AUTO"
        c.seek(int(first / s.average_rate / s.time_base), stream=s, backward=True)
        got = []
        for fr in c.decode(s):
            k = round(float(fr.pts * s.time_base * s.average_rate))
            if k >= first and (k - first) % stride == 0:
                got.append(fr.to_ndarray(format="rgb24"))
            if len(got) == frames:
                break
        c.close()
        x = torch.from_numpy(np.stack(got)).permute(0, 3, 1, 2).float().div(255)
        x = torch.nn.functional.interpolate(x, size=(out, out), mode="bilinear", antialias=True)
        (x.flip(-1) - MEAN) / STD


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", type=int, default=24)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--frames", type=int, default=16)
    ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--fps", type=float, default=15)
    ap.add_argument("--short-edge", type=int, default=256)
    ap.add_argument("--out", type=int, default=224)
    ap.add_argument("--seconds", type=float, default=6)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    args = ap.parse_args()

    from stable_datasets.loading import ClipWindows, Uniform, fetch
    from stable_datasets.loading.plan import decode_plan_canvas
    from stable_datasets.storage._mp4_store import Mp4Store
    from stable_datasets.transforms import Compose, Flip, Normalize, RandomResizedCrop

    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        ds = open_dataset(make_sources(d, args.videos), d / "store", args.fps, args.short_edge)
        chain = Compose(
            RandomResizedCrop((args.out, args.out)), Flip(), Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
        )

        def loader(device, workers):
            return ds.loader(
                args.batch, windows=ClipWindows(args.frames, args.stride), transforms=chain, sampler=Uniform(), seed=0,
                batches=1 << 16, workers=workers, device=device,
            )  # fmt: skip

        def per_batch(ld):
            # one long epoch: a short one (videos / batch) would restart the workers' pipeline every batch and time its
            # latency (nothing to overlap) instead of its throughput
            it = iter(ld)

            def step():
                nonlocal it
                try:
                    next(it)
                except StopIteration:
                    it = iter(ld)
                    next(it)

            return step

        store = Mp4Store(ds._backend.store_path)
        rng = np.random.default_rng(0)
        print(f"{args.videos} videos, batch {args.batch} x {args.frames} frames (stride {args.stride}), {args.out}px")
        pyav_rate = rate(
            lambda: pyav_clips(store, rng, args.batch, args.frames, args.stride, args.out), args.batch, args.seconds
        )
        print(f"PyAV CPU   {pyav_rate:8.1f} clips/s")
        print(f"SDS CPU    {rate(per_batch(loader('cpu', 0)), args.batch, args.seconds):8.1f} clips/s (in process)")

        ld = loader("cpu", 0)
        planner = ld.planner
        ref = planner.records
        plan_t, dec_t = [], []
        for b in range(12):
            t0 = time.perf_counter()
            plan = planner.plan(
                np.random.default_rng(b), args.batch, np.random.default_rng(b).integers(0, len(store), args.batch)
            )
            buf, start = fetch(plan, ld.source)
            t1 = time.perf_counter()
            decode_plan_canvas(plan, planner, buf, start, decode_fast=ld.decode_fast)
            t2 = time.perf_counter()
            plan_t.append(t1 - t0)
            dec_t.append(t2 - t1)
        del ref
        print(
            f"stages     fetch {1e3 * statistics.median(plan_t):6.1f} ms   decode {1e3 * statistics.median(dec_t):6.1f} ms  per batch"
        )

        if args.device == "cuda":
            print(
                f"SDS GPU    {rate(per_batch(loader('cuda', 0)), args.batch, args.seconds):8.1f} clips/s (in process)"
            )
            wl = loader("cuda", args.workers)
            print(f"SDS GPU    {rate(per_batch(wl), args.batch, args.seconds):8.1f} clips/s ({args.workers} workers)")


if __name__ == "__main__":
    main()
