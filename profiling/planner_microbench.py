#!/usr/bin/env python3
"""CPU micro-benchmark of the host-side hot path of a codec-plan ``PlanLoader`` (no GPU, no decode).

Times, per batch, the three pieces of CPU work that sit between the sampler and the first GPU kernel:

* ``Planner.plan()``: rows, drawn params, regions, unit cover and coalesced reads (runs in a CPU DataLoader worker);
* canvas prepare (``prepare_canvas``): per-sample header lookup, canvas geometry and per-MCU offsets that the GPU
  decode kernels consume (``_prepare_canvas_plan`` before the worker stage owned it; it ran in the main process);
* ``fetch``: the compressed-byte reads of the plan;
* ``main_unpickle_full`` / ``main_unpickle_slim``: what the main process pays to receive the plan from a worker. The
  full ``Plan`` carries every unit's arrays; ``Plan.slim()`` plus the prepared canvas (offsets as shared-memory
  tensors) is what a CUDA ``bytes`` stage ships now. ``main_before`` = unpickle full + prepare; ``main_after`` =
  unpickle slim.

    python profiling/planner_microbench.py [--batch 128] [--reps 20] [--images 500] [--json out.json]

The store is synthetic: ``--distinct`` natural-looking restart-coded JPEGs of about ``--size`` px replicated to
``--images`` records, which gives the same per-batch unit counts as an ImageNet-like store.
"""

from __future__ import annotations

import argparse
import json
import pickle
import statistics
import tempfile
import time
from pathlib import Path

import numpy as np

from stable_datasets.codecs import RestartJpeg
from stable_datasets.loading import Planner, Records, fetch
from stable_datasets.sources import LocalSource
from stable_datasets.transforms import (
    ColorJitter,
    Compose,
    Flip,
    GaussianBlur,
    Grayscale,
    MultiView,
    Normalize,
    RandomResizedCrop,
    Solarize,
)


def build_store(tmp: Path, *, images: int, distinct: int, size: int) -> tuple[Records, LocalSource]:
    from stable_datasets.codecs import jpeg_restart as fcodec
    from stable_datasets.tests.fast.test_fast_equivalence import _natural_img
    from stable_datasets.tests.fast.test_gpu_jpeg import restart_coded

    rng = np.random.default_rng(0)
    coded = []
    for k in range(distinct):
        h = int(size * rng.uniform(0.75, 1.25))
        w = int(size * rng.uniform(0.75, 1.25))
        sub = (2, 2, 1, 0)[k % 4]
        coded.extend(restart_coded([_natural_img(h, w, k)], quality=85 + (k % 3) * 4, subsampling=sub))
    blobs = [j.tobytes() for j, _ in coded]
    path = tmp / "bench.bin"
    path.write_bytes(b"".join(blobs))
    pos0 = np.cumsum([0] + [len(b) for b in blobs[:-1]], dtype=np.int64)
    buf = np.concatenate([j for j, _ in coded])
    off = np.concatenate(([0], np.cumsum([len(b) for b in blobs], dtype=np.int64)))
    info = fcodec.probe(buf, off)
    seg, seg_off, ok = fcodec.segment_lengths(buf, off, info)
    assert ok.all()
    pick = np.arange(images) % distinct
    meta = {k: np.asarray(info[k])[pick] for k in ("h", "w", "mcu_h", "mcu_w")}
    meta["sos_end"] = (info["sos_end"] - off[:-1])[pick]
    seg_per = [seg[seg_off[i] : seg_off[i + 1]] for i in range(distinct)]
    ragged = np.concatenate([seg_per[i] for i in pick])
    ragged_off = np.concatenate(([0], np.cumsum([len(seg_per[i]) for i in pick]))).astype(np.int64)
    records = Records([str(path)], np.zeros(images, np.int64), pos0[pick], meta, ragged, ragged_off, {})
    return records, LocalSource(records.files)


def multiview(n_local: int = 6) -> MultiView:
    def view(size, scale, blur_p):
        return Compose(
            RandomResizedCrop(size, scale=scale),
            Flip(p=0.5),
            ColorJitter(0.4, 0.4, 0.2, 0.1, p=0.8),
            Grayscale(p=0.2),
            GaussianBlur(23, p=blur_p),
            Solarize(0.5, p=0.2),
            Normalize(),
        )

    return MultiView(
        {
            **{f"global_{k}": view(224, (0.32, 1.0), 1.0 if k == 0 else 0.1) for k in range(2)},
            **{f"local_{k}": view(96, (0.05, 0.32), 0.5) for k in range(n_local)},
        }
    )


def rrc() -> Compose:
    return Compose(RandomResizedCrop(224, scale=(0.08, 1.0)), Flip(p=0.5), Normalize())


def _time(fn, reps: int) -> dict[str, float]:
    fn()
    xs = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        xs.append((time.perf_counter() - t0) * 1000.0)
    return {"median_ms": statistics.median(xs), "min_ms": min(xs), "p95_ms": float(np.percentile(xs, 95))}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--images", type=int, default=500)
    ap.add_argument("--distinct", type=int, default=12)
    ap.add_argument("--size", type=int, default=500)
    ap.add_argument("--json", type=str, default=None)
    args = ap.parse_args()

    from stable_datasets.fast import gpu_jpeg

    prepare = gpu_jpeg.prepare_canvas
    out: dict[str, dict[str, dict[str, float]]] = {}
    with tempfile.TemporaryDirectory() as d:
        records, source = build_store(Path(d), images=args.images, distinct=args.distinct, size=args.size)
        for name, chain in (("multiview 2x224+6x96", multiview()), ("rrc224", rrc())):
            planner = Planner(RestartJpeg(), records, chain, gap=16)
            seeds = iter(range(10**6))

            def plan(planner=planner):
                return planner.plan(np.random.default_rng(next(seeds)), args.batch)

            p = plan()
            buf, piece_start = fetch(p, source)
            res = {
                "plan": _time(plan, args.reps),
                "fetch": _time(lambda p=p: fetch(p, source), args.reps),
                "canvas_prepare": _time(lambda p=p: prepare(p, records, buf, piece_start), args.reps),
            }
            full, slim = pickle.dumps(p), pickle.dumps(p.slim())
            res["main_unpickle_full"] = _time(lambda full=full: pickle.loads(full), args.reps)
            res["main_unpickle_slim"] = _time(lambda slim=slim: pickle.loads(slim), args.reps)
            res["main_before"] = {
                k: res["main_unpickle_full"][k] + res["canvas_prepare"][k] for k in ("median_ms", "min_ms", "p95_ms")
            }
            res["main_after"] = res["main_unpickle_slim"]
            res["pickle_kb"] = {"median_ms": len(full) / 1024, "min_ms": len(slim) / 1024}
            res["units_per_batch"] = {"median_ms": float(len(p.units.ids))}
            out[name] = res
            print(f"\n{name}  (B={args.batch}, units/batch={len(p.units.ids)}, pieces={len(p.size)})")
            print(f"  plan pickle: full {len(full) / 1024:.0f} KiB, slim {len(slim) / 1024:.1f} KiB")
            for k, v in res.items():
                if k not in ("units_per_batch", "pickle_kb"):
                    print(
                        f"  {k:15s} median {v['median_ms']:8.2f} ms   min {v['min_ms']:8.2f}   p95 {v['p95_ms']:8.2f}"
                    )
    if args.json:
        Path(args.json).write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
