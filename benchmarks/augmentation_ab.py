"""A/B micro-benchmark of ``GaussianNoise``, ``RandAugment`` and ``RandomChannelPermutation``.

For each op it times, on CUDA and CPU, one ``draw`` + ``apply_batch_tensor`` of a ``(B, 3, S, S)`` batch for

* ``legacy``    the implementation before this change: ``RandAugment`` as one take / op / put per op (below),
                ``RandomChannelPermutation`` with the device-side hash and sort (below), ``GaussianNoise`` through
                the multi-pass torch generator (the Triton path switched off). The legacy ``RandAugment`` shares the
                cached warp constants of the new code, so its column isolates the restructuring,
* ``new``       the current one (stateless counter-based randomness, so a resumed run reproduces the same pixels),
* ``stateful``  the same work with the randomness taken from a stateful ``torch`` generator on the device
                (``randn_like`` + add, ``rand().argsort()`` + gather): what a non-resumable implementation does,
* ``kornia`` / ``tv2`` the closest ``kornia`` and ``torchvision.transforms.v2`` (per-sample loop) equivalents,

plus ``launches`` (ATen ops and Triton kernels per call: on a GPU a launch-bound op costs about that many microseconds) and, per op, the
host time of ``draw`` with the stateless ``SampleRngs`` against a stateful ``numpy`` generator.
``new / stateful`` is the measured determinism tax of the op.

    python benchmarks/augmentation_ab.py                    # CUDA if present, then CPU
    python benchmarks/augmentation_ab.py --device cuda --batch 128 --size 224 --dtype float32 uint8 --json ab.json

Needs ``torch``; ``kornia``, ``torchvision`` and ``triton`` are used when installed.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import statistics
import time
from unittest import mock

import numpy as np
import torch

import stable_datasets.transforms as T
from stable_datasets.loading._rng import SampleRngs
from stable_datasets.transforms.kernels import image_triton
from stable_datasets.transforms.ops import _pixel
from stable_datasets.transforms.ops.randaugment import _GEOMETRIC, _OPS
from stable_datasets.transforms.timeseries import _stateless_uniform


# ---------------------------------------------------------------------------------------------------------------
# The code this change replaced, for the "legacy" column
# ---------------------------------------------------------------------------------------------------------------
def legacy_permute_channels(x, seed, on):
    """Device-side hash + argsort of the seeds, then ``x[arange(b)[:, None], order]``."""
    b, c = x.shape[:2]
    seed_t = torch.as_tensor(seed, device=x.device)
    order = _stateless_uniform((b, c), seed_t, device=x.device, dtype=torch.float32).argsort(1)
    if on is not None:
        mask = torch.as_tensor(on, device=x.device).view(b, 1)
        order = torch.where(mask, order, torch.arange(c, device=x.device))
    return x[torch.arange(b, device=x.device)[:, None], order]


def legacy_randaugment(o, xs, params):
    """One take / op / put per (round, op), each with its own index upload, and a separate warp for each geometric op."""
    ns, cur = _pixel, xs.clone()
    for r in range(o.num_ops):
        for k, name in enumerate(_OPS[1:], 1):
            rows = np.flatnonzero(params["op"][:, r] == k)
            if not rows.size:
                continue
            sub = ns.take(cur, rows)
            if name in _GEOMETRIC:
                new = ns.warp(sub, params["matrix"][rows, r], o.interpolation, o.fill, None)
            else:
                factor = 1.0 + params["sign"][rows, r] * o._strength("Brightness", None)
                new = o._apply(ns, sub, name, ns.rows(factor.astype(np.float32), sub))
            cur = ns.put(cur, rows, new, inplace=True)
    return cur


# ---------------------------------------------------------------------------------------------------------------
# Harness
# ---------------------------------------------------------------------------------------------------------------
def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()


def bench(fn, device, iters, repeats=5, warmup=3):
    """Median ms per call over ``repeats`` batches of ``iters`` calls (CUDA work is synchronised around each batch)."""
    for _ in range(warmup):
        fn()
    sync(device)
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        for _ in range(iters):
            fn()
        sync(device)
        times.append((time.perf_counter() - t0) / iters * 1e3)
    return statistics.median(times)


def count_launches(fn):
    """Number of ATen ops (views excluded) plus Triton kernel launches one call makes: what a GPU run launches, so on a
    launch-bound op about that many microseconds. A CPU run is counted without its cache chunking."""
    from torch.utils._python_dispatch import TorchDispatchMode

    class Counter(TorchDispatchMode):
        n = 0

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            views = any(r.alias_info is not None and not r.alias_info.is_write for r in func._schema.returns)
            Counter.n += not views
            return func(*args, **(kwargs or {}))

    patches = [mock.patch.object(_pixel, "block_images", lambda x, block_bytes: len(x))]  # as on a device
    try:
        from triton.runtime.jit import JITFunction

        run = JITFunction.run

        def counted(self, *a, **kw):
            Counter.n += 1
            return run(self, *a, **kw)

        patches.append(mock.patch.object(JITFunction, "run", counted))
    except ImportError:
        pass
    fn()
    Counter.n = 0
    with contextlib.ExitStack() as stack, Counter():
        for patch in patches:
            stack.enter_context(patch)
        fn()
    return Counter.n


def make_images(batch, size, dtype, device):
    g = torch.Generator().manual_seed(0)
    if dtype == torch.uint8:
        return torch.randint(0, 256, (batch, 3, size, size), dtype=torch.uint8, generator=g).to(device)
    return torch.rand((batch, 3, size, size), generator=g).to(device)


def stateless_draw(op, shapes, step=[0]):
    step[0] += 1
    return SampleRngs(0, 0, np.arange(len(shapes)) + step[0] * len(shapes)).draw(op.draw, shapes)


def stateful_draw(op, shapes, rng=np.random.default_rng(0)):
    return op.draw(rng, shapes)


def ours(op, xs, legacy=None):
    shapes = np.full((len(xs), 2), xs.shape[-2:])

    def run():
        params = stateless_draw(op, shapes)
        return legacy(op, xs, params) if legacy else op.apply_batch_tensor(xs, params)

    return run


def per_sample(t, xs):
    return lambda: torch.stack([t(x) for x in xs])


def kornia_ops():
    try:
        import kornia.augmentation as K
        from kornia.augmentation.auto import RandAugment as KRandAugment
    except ImportError:
        return {}
    return {
        "noise": K.RandomGaussianNoise(mean=0.0, std=0.05, p=1.0),
        "perm": K.RandomChannelShuffle(p=1.0),
        "randaugment": KRandAugment(n=2, m=9),
    }


def tv2_ops():
    try:
        from torchvision.transforms import v2
    except ImportError:
        return {}
    return {
        "noise": v2.GaussianNoise(sigma=0.05),
        "perm": v2.RandomChannelPermutation(),
        "randaugment": v2.RandAugment(2, 9),
    }


def stateful_noise(xs, sigma=0.05):
    y = xs.float().div_(255) if xs.dtype == torch.uint8 else xs
    return y + sigma * torch.randn_like(y)


def stateful_perm(xs):
    b, c = xs.shape[:2]
    order = torch.rand(b, c, device=xs.device).argsort(1)
    return xs[torch.arange(b, device=xs.device)[:, None], order]


@contextlib.contextmanager
def triton_off():
    with mock.patch.object(image_triton, "usable", lambda x: False):
        yield


def agree(name, new, old, dtype):
    """A cheap parity check that the fast path computes what the legacy one did (a real-CUDA test of the kernels)."""
    new, old = new.float(), old.float()
    tol = {"noise": 2e-6, "perm": 0.0, "randaugment": 1.01 if dtype == torch.uint8 else 1e-4}[name]
    bad = (new - old).abs().gt(tol).float().mean().item()
    return f"{name}: {100 * bad:.4f}% of pixels differ by more than {tol:g}"


def run_device(device, args):
    rows = []
    kor, tv = kornia_ops(), tv2_ops()
    for dtype in (getattr(torch, d) for d in args.dtype):
        xs = make_images(args.batch, args.size, dtype, device)
        xf = xs.float().div(255) if dtype == torch.uint8 else xs
        shapes = np.full((args.batch, 2), xs.shape[-2:])
        iters = args.iters if device.type == "cuda" else max(1, args.iters // 10)
        cases = {
            "noise": (T.GaussianNoise(0.05, time_axis=None), None),
            "perm": (T.RandomChannelPermutation(1.0), None),
            "randaugment": (T.RandAugment(2, 9), legacy_randaugment),
        }
        for name, (op, legacy) in cases.items():
            new = ours(op, xs)
            variants = {"new": new}
            if name == "noise":
                variants["legacy"] = lambda: _with_triton_off(new)
                variants["stateful"] = lambda: stateful_noise(xs)
            elif name == "perm":
                variants["legacy"] = _legacy_perm(op, xs)
                variants["stateful"] = lambda: stateful_perm(xs)
            else:
                variants["legacy"] = ours(op, xs, legacy)
            if name in kor:
                variants["kornia"] = lambda k=kor[name]: k(xf)
            if name in tv:
                variants["tv2"] = per_sample(tv[name], xf if name == "noise" else xs)
            row = {"device": device.type, "dtype": str(dtype).split(".")[-1], "op": name}
            for label, fn in variants.items():
                row[label] = bench(fn, device, iters)
            row["launches_new"], row["launches_legacy"] = count_launches(new), count_launches(variants["legacy"])
            row["draw_stateless"] = bench(lambda: stateless_draw(op, shapes), torch.device("cpu"), 50)
            row["draw_stateful"] = bench(lambda: stateful_draw(op, shapes), torch.device("cpu"), 50)
            row["parity"] = _parity(name, op, xs, dtype, variants)
            rows.append(row)
    return rows


def _with_triton_off(fn):
    with triton_off():
        return fn()


def _legacy_perm(op, xs):
    shapes = np.full((len(xs), 2), xs.shape[-2:])

    def run():
        params = stateless_draw(op, shapes)
        return legacy_permute_channels(xs, params["seed"], None if params["on"].all() else params["on"])

    return run


def _parity(name, op, xs, dtype, variants):
    shapes = np.full((len(xs), 2), xs.shape[-2:])
    params = op.draw(np.random.default_rng(1), shapes)
    fast = op.apply_batch_tensor(xs, params)
    with triton_off():
        slow = op.apply_batch_tensor(xs, params)
    if name == "perm":
        slow = legacy_permute_channels(xs, params["seed"], None if params["on"].all() else params["on"])
    if name == "randaugment":
        slow = legacy_randaugment(op, xs, params)
    return agree(name, fast, slow, dtype)


def table(rows):
    cols = ["legacy", "new", "stateful", "kornia", "tv2"]
    head = f"{'device':6} {'dtype':8} {'op':12} " + " ".join(f"{c:>9}" for c in cols)
    head += f" {'new/legacy':>10} {'new/stateful':>12} {'new/kornia':>10} {'launches old>new':>17} {'draw us (stateless/stateful)':>30}"
    lines = [head, "-" * len(head)]
    for r in rows:
        cells = " ".join(f"{r[c]:9.3f}" if c in r else f"{'-':>9}" for c in cols)
        ratio = lambda c: f"{r['new'] / r[c]:.2f}x" if c in r else "-"  # noqa: E731
        draws = f"{r['draw_stateless'] * 1e3:.0f} / {r['draw_stateful'] * 1e3:.0f}"
        lines.append(
            f"{r['device']:6} {r['dtype']:8} {r['op']:12} {cells} {ratio('legacy'):>10} {ratio('stateful'):>12} "
            f"{ratio('kornia'):>10} {str(r['launches_legacy']) + '>' + str(r['launches_new']):>17} {draws:>30}"
        )
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--device", nargs="+", default=["cuda", "cpu"] if torch.cuda.is_available() else ["cpu"])
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--size", type=int, default=224)
    ap.add_argument("--dtype", nargs="+", default=["float32", "uint8"], choices=["float32", "uint8"])
    ap.add_argument("--iters", type=int, default=50, help="calls per timing batch on CUDA (a tenth of it on CPU)")
    ap.add_argument("--threads", type=int, default=1, help="torch CPU threads")
    ap.add_argument("--json", help="also write the rows here")
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name()}  torch {torch.__version__}  triton={_triton_version()}")
    rows = []
    for dev in args.device:
        rows += run_device(torch.device(dev), args)
    print("\nms per batch (draw + apply); new/x < 1 means new is faster\n")
    print(table(rows))
    print("\nparity of new against legacy (same drawn parameters):")
    for r in rows:
        print(f"  {r['device']} {r['dtype']:8} {r['parity']}")
    if args.json:
        with open(args.json, "w") as f:
            json.dump(rows, f, indent=1)


def _triton_version():
    try:
        import triton

        return triton.__version__
    except ImportError:
        return None


if __name__ == "__main__":
    main()
