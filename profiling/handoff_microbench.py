#!/usr/bin/env python3
"""CPU micro-benchmark of the worker-to-main handoff of a codec-plan ``PlanLoader`` (no GPU).

Spawns real ``DataLoader`` workers over ``PlanBatches(stage="bytes")`` and times, per batch, how long the main process
waits in ``next()`` while it also does ``--main-ms`` of its own work per batch (a stand-in for ``_finish_staged`` and the
consumer). ``packed=False`` is the per-tensor handoff (every small tensor its own shared-memory fd); ``packed=True`` is
``pack_staged`` (all small tensors in one buffer). It also reports how many tensors cross the boundary per batch.

    python profiling/handoff_microbench.py [--batch 128] [--workers 2 4] [--main-ms 0 17] [--chain mv rrc]
"""

from __future__ import annotations

import argparse
import statistics
import tempfile
import time
from pathlib import Path

import torch

from stable_datasets.codecs import RestartJpeg
from stable_datasets.loading import Planner
from stable_datasets.loading import _batches as batches_mod
from stable_datasets.loading._batches import PlanBatches, make_control, worker_init
from stable_datasets.loading.stages import PackedStaged, map_tensors
from stable_datasets.transforms import Compose, Flip, Normalize, RandomResizedCrop


try:
    from profiling.planner_microbench import build_store, multiview
except ImportError:
    from planner_microbench import build_store, multiview


class _Handoff(torch.utils.data.IterableDataset):
    def __init__(self, inner: PlanBatches, packed: bool):
        self.inner, self.packed = inner, packed

    def __iter__(self):
        if not self.packed:
            batches_mod.pack_staged = lambda staged, **kw: staged
        yield from self.inner


def _busy(ms: float) -> None:
    end = time.perf_counter() + ms / 1000
    while time.perf_counter() < end:
        pass


def measure(planner, source, *, batch, workers, packed, main_ms, n=40) -> dict[str, float]:
    spec = PlanBatches(
        planner, source, batch, 1, make_control(0, 0, None, shared=False), "image", False, False, 0,
        "torch", None, "bytes", None, True,
    )  # fmt: skip
    dl = torch.utils.data.DataLoader(
        _Handoff(spec, packed), batch_size=None, num_workers=workers, multiprocessing_context="spawn",
        worker_init_fn=worker_init, prefetch_factor=2,
    )  # fmt: skip
    it = iter(dl)
    for _ in range(6):
        next(it)
    waits, shipped = [], 0
    t0 = time.perf_counter()
    for _ in range(n):
        t = time.perf_counter()
        b = next(it)
        waits.append((time.perf_counter() - t) * 1000)
        if isinstance(b, PackedStaged):
            count = []
            map_tensors(b.staged, lambda x: count.append(x) or x)
            shipped = len(count) + 1
        else:
            count = []
            map_tensors(b, lambda x: count.append(x) or x)
            shipped = len(count)
        _busy(main_ms)
    total = (time.perf_counter() - t0) / n * 1000
    it._shutdown_workers()
    return {"wait_ms": statistics.mean(waits), "batch_ms": total, "tensors": shipped}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--workers", type=int, nargs="+", default=[2, 4])
    ap.add_argument("--main-ms", type=float, nargs="+", default=[0, 17])
    ap.add_argument("--chain", nargs="+", default=["mv", "rrc"])
    ap.add_argument("--images", type=int, default=500)
    ap.add_argument("--size", type=int, default=500)
    args = ap.parse_args()
    chains = {
        "mv": multiview,
        "rrc": lambda: Compose(RandomResizedCrop(224, scale=(0.25, 0.75)), Flip(p=0.5), Normalize()),
    }
    with tempfile.TemporaryDirectory() as d:
        records, source = build_store(Path(d), images=args.images, distinct=12, size=args.size)
        print(
            f"{'chain':5} {'workers':>7} {'main_ms':>7} | {'per-tensor wait':>16} {'packed wait':>12} | tensors/batch"
        )
        for name in args.chain:
            planner = Planner(RestartJpeg(), records, chains[name](), gap=16)
            for w in args.workers:
                for m in args.main_ms:
                    a = measure(planner, source, batch=args.batch, workers=w, packed=False, main_ms=m)
                    b = measure(planner, source, batch=args.batch, workers=w, packed=True, main_ms=m)
                    print(
                        f"{name:5} {w:>7} {m:>7.0f} | {a['wait_ms']:>13.1f} ms {b['wait_ms']:>9.1f} ms | "
                        f"{a['tensors']} -> {b['tensors']}   (batch {a['batch_ms']:.1f} -> {b['batch_ms']:.1f} ms)",
                        flush=True,
                    )


if __name__ == "__main__":
    main()
