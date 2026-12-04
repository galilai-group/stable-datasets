#!/usr/bin/env python3
"""CPU micro-benchmark of the host-side hot path of a codec-plan ``PlanLoader`` (no GPU, no decode).

Times, per batch, the three pieces of CPU work that sit between the sampler and the first GPU kernel:

* ``Planner.plan()``: rows, drawn params, regions, unit cover and coalesced reads (runs in a CPU DataLoader worker);
* canvas prepare (``prepare_canvas``): per-sample header lookup, canvas geometry and per-MCU offsets that the GPU
  decode kernels consume (``_prepare_canvas_plan`` before the worker stage owned it; it ran in the main process);
* ``draw_batch`` / ``draw_counter`` / ``draw_per_gen``: the chain's parameter draw with one batch ``Generator`` (before
  per-sample keyed randomness), with the vectorized counter-based per-sample RNG that makes resume exact
  (``SampleRngs``), and with the slow per-sample ``Generator`` fallback; ``plan_per_sample`` is ``plan()`` driven by
  ``SampleRngs``;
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
import contextlib
import json
import pickle
import statistics
import tempfile
import time
from pathlib import Path

import numpy as np

from stable_datasets.codecs import RestartJpeg
from stable_datasets.loading import Planner, Records, fetch
from stable_datasets.loading._rng import SampleRngs
from stable_datasets.storage.sources import LocalSource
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
    from stable_datasets.tests.codecs.test_gpu_jpeg import restart_coded
    from stable_datasets.tests.kernels.test_fast_equivalence import _natural_img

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


def four_op() -> Compose:
    return Compose(RandomResizedCrop(224), Flip(p=0.5), ColorJitter(0.4, 0.4, 0.4, 0.1), Normalize())


def rrc() -> Compose:
    return Compose(RandomResizedCrop(224, scale=(0.08, 1.0)), Flip(p=0.5), Normalize())


class _CountingKernel:
    """Stands in for a ``triton.jit`` kernel: ``kernel[grid](...)`` records one launch and does nothing."""

    def __init__(self, counts: dict[str, int]):
        self.counts = counts

    def __getitem__(self, grid):
        def launch(*args, **kwargs):
            self.counts["kernel_launches"] += 1

        return launch


@contextlib.contextmanager
def fake_cuda_site2(counts: dict[str, int]):
    """Run the CUDA Site-2 launch path (``_launch_canvas_triton``) on CPU tensors with no-op kernels.

    Measures the main-process host work of Site-2 (parameter extraction, packing, tensor creation, launches) without
    a GPU. ``counts`` receives ``kernel_launches``, ``host_tensors`` (each ``as_tensor`` / ``tensor`` / ``from_numpy``
    of host data, one H2D copy each on a real device) and ``device_allocs``. Trailing ops (blur) are device work and are
    skipped.
    """
    import torch

    from stable_datasets.transforms.kernels.views import execute, kernels, runners

    for k in ("kernel_launches", "host_tensors", "device_allocs"):
        counts.setdefault(k, 0)
    patched = []

    def wrap(owner, name, key):
        orig = getattr(owner, name)

        def counted(*a, **kw):
            counts[key] += 1
            return orig(*a, **kw)

        patched.append((owner, name, orig))
        setattr(owner, name, counted)

    for name in ("as_tensor", "tensor", "from_numpy"):
        wrap(torch, name, "host_tensors")
    for name in ("empty", "zeros", "arange"):
        wrap(torch, name, "device_allocs")
    for name in ("_canvas_view_kernel", "_canvas_jitter_kernel"):
        patched.append((kernels, name, getattr(kernels, name, None)))
        setattr(kernels, name, _CountingKernel(counts))
    for owner, name, value in (
        (runners, "_can_use_triton_canvas", lambda src, channels_ok: channels_ok),
        (execute, "_on_cuda", lambda pixels: True),
        (runners, "run_trailing_ops", lambda ops, params, x, **kw: x),
    ):
        patched.append((owner, name, getattr(owner, name, None)))
        setattr(owner, name, value)
    try:
        yield
    finally:
        for owner, name, orig in reversed(patched):
            if orig is None:
                delattr(owner, name)
            else:
                setattr(owner, name, orig)


def site2_host(planner, plan, buf, piece_start, reps: int) -> dict[str, dict[str, float]]:
    """Main-process host time and launch / tensor counts of the CUDA Site-2 stage, via :func:`fake_cuda_site2`.

    ``site2_host`` extracts and packs every view's launch arrays in the main process (the stage as a loader without
    worker-side packing runs it). ``site2_prepare`` is that extraction and packing done in a CPU worker instead, and
    ``site2_host_prepacked`` what the main process then pays. Counts per batch: ``kernel_launches``, ``host_tensors``
    (one pageable host-to-device copy each on a real GPU) and ``device_allocs``.
    """
    import dataclasses

    import torch

    from stable_datasets.loading.engine import _select_site1_decode, _select_site2_view
    from stable_datasets.loading.plan import decode_plan_canvas
    from stable_datasets.transforms.kernels import views

    sel = _select_site1_decode(planner, "cpu", False)
    canvas, _, eff_params, _, _ = decode_plan_canvas(plan, planner, buf, piece_start, decode_fast=sel, device="cpu")
    canvas = dataclasses.replace(canvas, canvas=torch.from_numpy(canvas.canvas))
    _, _, view_plan = _select_site2_view(planner.chain, "cpu", False, modality="img2d")

    def measure(launches):
        counts: dict[str, int] = {}
        with fake_cuda_site2(counts):

            def run():
                kw = {} if launches is None else {"launches": launches}
                return views.execute_view_fast_canvas(
                    canvas, view_plan, eff_params, base_boxes=plan.base, device="cpu", **kw
                )

            run()
            counts.update(kernel_launches=0, host_tensors=0, device_allocs=0)
            run()
            per_batch = dict(counts)
            res = _time(run, reps)
        res.update({k: float(v) for k, v in per_batch.items()})
        return res

    from stable_datasets.transforms.kernels.trailing import run_trailing_ops, stage_trailing, trailing_arrays

    x = torch.rand(len(plan), 3, 32, 32)
    branch_params = [eff_params] if view_plan.kind == "single" else eff_params["branches"]
    chains = []
    for bp, params in zip(view_plan.branches, branch_params):
        p_list = [params] if bp.is_single_op else params
        ops = tuple(bp.ops[i] for i in bp.trailing_indices)
        chains.append((ops, [p_list[i] for i in bp.trailing_indices]))
    # what a CPU worker packs ahead of time; on a GPU the main process copies each buffer once
    staged = [stage_trailing(trailing_arrays(ops, ps), "cpu") for ops, ps in chains]

    def trailing(prestaged):
        for (ops, ps), st in zip(chains, staged):
            run_trailing_ops(ops, ps, x, staged=st if prestaged else {})

    counts = {}
    trailing_counts = {}
    for key, prestaged in (("trailing_host_tensors", False), ("trailing_staged_host_tensors", True)):
        counts = {}
        with fake_cuda_site2(counts):
            trailing(prestaged)
            counts.update(kernel_launches=0, host_tensors=0, device_allocs=0)
            trailing(prestaged)
            trailing_counts[key] = float(counts["host_tensors"])
            trailing_counts[key.replace("host_tensors", "ms")] = _time(lambda p=prestaged: trailing(p), reps)[
                "median_ms"
            ]
    out = {"site2_host": measure(None)}
    if hasattr(views, "prepare_view_launches"):

        def prepare():
            return views.prepare_view_launches(canvas, view_plan, eff_params, base_boxes=plan.base)

        packed = prepare()
        out["site2_prepare"] = _time(prepare, reps)
        out["site2_host_prepacked"] = measure(packed)
    for k in ("site2_host", "site2_host_prepacked"):
        if k in out:
            out[k].update(trailing_counts)
    return out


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

    from stable_datasets.codecs import gpu_jpeg

    prepare = gpu_jpeg.prepare_canvas
    out: dict[str, dict[str, dict[str, float]]] = {}
    with tempfile.TemporaryDirectory() as d:
        records, source = build_store(Path(d), images=args.images, distinct=args.distinct, size=args.size)
        for name, chain in (("multiview 2x224+6x96", multiview()), ("four-op", four_op()), ("rrc224", rrc())):
            planner = Planner(RestartJpeg(), records, chain, gap=16)
            seeds = iter(range(10**6))

            def plan(planner=planner):
                return planner.plan(np.random.default_rng(next(seeds)), args.batch)

            p = plan()
            buf, piece_start = fetch(p, source)
            shapes = np.full((args.batch, 2), 400, dtype=np.int64)
            pos = np.arange(args.batch)
            res = {
                "plan": _time(plan, args.reps),
                "draw_batch": _time(lambda: chain.draw(np.random.default_rng(1), shapes), args.reps),
                "draw_counter": _time(lambda: SampleRngs(1, 0, pos).draw(chain.draw, shapes), args.reps),
                "draw_per_gen": _time(lambda: SampleRngs(1, 0, pos)._draw_per_sample(chain.draw, shapes), args.reps),
                "plan_per_sample": _time(
                    lambda: planner.plan(np.random.default_rng(1), args.batch, draw_rngs=SampleRngs(1, 0, pos)),
                    args.reps,
                ),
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
            res.update(site2_host(planner, p, buf, piece_start, args.reps))
            out[name] = res
            print(f"\n{name}  (B={args.batch}, units/batch={len(p.units.ids)}, pieces={len(p.size)})")
            print(f"  plan pickle: full {len(full) / 1024:.0f} KiB, slim {len(slim) / 1024:.1f} KiB")
            for k, v in res.items():
                if "kernel_launches" in v and "trailing_host_tensors" in v:
                    print(
                        f"  {k:15s} median {v['median_ms']:8.2f} ms   min {v['min_ms']:8.2f}   p95 {v['p95_ms']:8.2f}"
                        f"   ({v['kernel_launches']:.0f} launches, {v['host_tensors']:.0f} host tensors"
                        f" + {v['trailing_host_tensors']:.0f} in trailing ops, {v['device_allocs']:.0f} device allocs)"
                    )
                    print(
                        f"  {'':15s} trailing ops: {v['trailing_host_tensors']:.0f} host tensors / {v['trailing_ms']:.2f} ms "
                        f"per-op uploads -> {v['trailing_staged_host_tensors']:.0f} / {v['trailing_staged_ms']:.2f} ms staged"
                    )
                elif k not in ("units_per_batch", "pickle_kb"):
                    print(
                        f"  {k:15s} median {v['median_ms']:8.2f} ms   min {v['min_ms']:8.2f}   p95 {v['p95_ms']:8.2f}"
                    )
    if args.json:
        Path(args.json).write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
