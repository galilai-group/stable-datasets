#!/usr/bin/env python3
"""3D volumetric loader benchmark: SDS ``VolumeStorage`` vs Torch ``DataLoader`` baselines, CPU or CUDA.

Synthetic CT-style volumes (a body ellipsoid of smooth tissue, air outside, integer-valued HU plus noise) are written once
per ``(dtype, compression, chunk)`` and once as ``.npy`` files for the Torch baselines. Two workloads, both on a random
``96^3`` crop with three random flips and a z-score:

* ``dense``: the normalized crop ``(B, 1, 96, 96, 96)``;
* ``masked``: ``PatchMask3D(16, keep_ratio=0.25)`` over the crop: ``(B, 54, 4096)`` tokens (216 cubelets, 54 kept).

    python -m profiling.vol3d_bench build --root /tmp/vol3d --volumes 128
    python -m profiling.vol3d_bench run --root /tmp/vol3d --workers 4 --out results.json
    python -m profiling.vol3d_bench analyze --root /tmp/vol3d          # explain(analyze=True) breakdown only
    python -m profiling.vol3d_bench run --device cuda ...              # SDS on a GPU (Torch baselines stay on the CPU)
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np


SHAPE = (128, 128, 128)
CROP = (96, 96, 96)
PATCH = (16, 16, 16)
KEEP_RATIO = 0.25
MEAN, STD = -300.0, 400.0


def make_volume(i: int, shape=SHAPE) -> np.ndarray:
    """A CT-like int-valued volume (HU in about [-1000, 1500]) as float32; reproducible per ``i``."""
    from scipy.ndimage import zoom

    rng = np.random.default_rng(1000 + i)
    base = zoom(rng.normal(size=(8, 8, 8)), tuple(s / 8 for s in shape), order=1)
    zz, yy, xx = np.meshgrid(*[np.linspace(-1, 1, s) for s in shape], indexing="ij")
    body = (zz / 0.95) ** 2 + (yy / 0.8) ** 2 + (xx / 0.9) ** 2 < 1.0
    hu = np.where(body, 40.0 + 120.0 * base, -1000.0)
    bone = (np.abs(np.sqrt(yy**2 + xx**2) - 0.55) < 0.06) & body
    hu = np.where(bone, 700.0 + 200.0 * base, hu)
    hu = hu + rng.normal(0, 12.0, size=shape) * body + rng.normal(0, 4.0, size=shape) * ~body
    return np.rint(hu).astype(np.float32)


def config_name(dtype: str, compression: str, chunk: int) -> str:
    return f"{dtype}_{compression}_c{chunk}"


def build(args) -> None:
    from stable_datasets.core.schema import Features, Volume
    from stable_datasets.storage import VolumeStorage

    root = Path(args.root)
    root.mkdir(parents=True, exist_ok=True)
    npy = root / "npy"
    for dtype in args.dtypes:
        d = npy / dtype
        if not (d / "DONE").exists():
            d.mkdir(parents=True, exist_ok=True)
            import zstandard

            comp = zstandard.ZstdCompressor(level=3)
            for i in range(args.volumes):
                arr = make_volume(i).astype(dtype)
                np.save(d / f"{i}.npy", arr)
                (d / f"{i}.npy.zst").write_bytes(comp.compress(arr.tobytes()))
            (d / "DONE").touch()
    for dtype in args.dtypes:
        for compression in args.compressions:
            for chunk in args.chunks:
                cache = root / "sds" / config_name(dtype, compression, chunk)
                if (cache / "DONE").exists():
                    continue
                shutil.rmtree(cache, ignore_errors=True)
                storage = VolumeStorage(chunk=chunk, compression=compression, dtype=dtype)
                features = storage.apply(Features({"image": Volume(dtype)}))
                rows = ({"image": np.load(npy / dtype / f"{i}.npy")} for i in range(args.volumes))
                t0 = time.perf_counter()
                storage.write(enumerate(rows), features, str(cache / "store"))
                (cache / "DONE").touch()
                print(f"built {cache.name} in {time.perf_counter() - t0:.1f}s", flush=True)


def open_dataset(root: Path, dtype: str, compression: str, chunk: int):
    from stable_datasets.core.cache import open_cache
    from stable_datasets.core.dataset import StableDataset
    from stable_datasets.core.schema import DatasetInfo, Features, Volume
    from stable_datasets.storage import VolumeStorage

    cache = root / "sds" / config_name(dtype, compression, chunk) / "store"
    features = VolumeStorage(chunk=chunk, compression=compression, dtype=dtype).apply(
        Features({"image": Volume(dtype)})
    )
    opened = open_cache(str(cache), features)
    return StableDataset(
        features=features,
        info=DatasetInfo(features=features),
        backend=opened.backend,
        num_rows=opened.num_rows,
        storage=opened.storage,
        _cache_dir=cache,
    )


def sds_pipeline(workload: str, patch=PATCH, keep_ratio=KEEP_RATIO, crop=CROP):
    import stable_datasets.transforms as T

    ops = [T.RandomCrop(crop, source="image")]
    ops += [T.Flip(p=0.5, axis=a, source="image") for a in (-3, -2, -1)]
    ops += [T.Normalize(mean=MEAN, std=STD, source="image")]
    if workload == "masked":
        ops += [T.PatchMask3D(patch, keep_ratio=keep_ratio, mask_target="patch_idx")]
    return T.Compose(*ops)


# -- Torch baselines ----------------------------------------------------------------------------------------------------


class TorchVolumes:
    """``Torch zstd-full`` (one zstd frame per volume: decompress all of it, then crop), ``Torch full`` (``np.load`` the whole volume), ``Torch mmap`` (slice the crop out of a memory map) and
    ``Torch mmap-patches`` (masked only: read just the kept cubelets out of the memory map)."""

    def __init__(self, root: Path, dtype: str, n: int, mode: str, workload: str, seed: int = 0):
        self.dir, self.n, self.mode, self.workload, self.seed = root / "npy" / dtype, n, mode, workload, seed

    def __len__(self):
        return self.n

    def __getitem__(self, idx):
        import torch

        i, epoch = idx if isinstance(idx, tuple) else (idx, 0)
        rng = np.random.default_rng((self.seed, epoch, i))
        start = rng.integers(0, np.asarray(SHAPE) - np.asarray(CROP) + 1)
        flips = rng.random(3) < 0.5
        grid = tuple(c // p for c, p in zip(CROP, PATCH))
        total = int(np.prod(grid))
        keep = max(1, int(round(total * KEEP_RATIO)))
        kept = np.sort(rng.permutation(total)[:keep]) if self.workload == "masked" else None
        path = self.dir / f"{i}.npy"
        if self.mode == "zstd-full":
            import zstandard

            dtype = np.dtype(self.dir.name)
            raw = zstandard.ZstdDecompressor().decompress(
                (self.dir / f"{i}.npy.zst").read_bytes(), max_output_size=int(np.prod(SHAPE)) * dtype.itemsize
            )
            x = np.frombuffer(raw, dtype).reshape(SHAPE)
        elif self.mode == "mmap-patches":
            return torch.from_numpy(
                self._patches(np.load(path, mmap_mode="r"), start, flips, grid, kept)
            ), torch.from_numpy(kept)
        else:
            x = np.load(path, mmap_mode="r" if self.mode == "mmap" else None)
        sl = tuple(slice(int(s), int(s) + c) for s, c in zip(start, CROP))
        crop = x[sl]
        if flips.any():
            crop = crop[tuple(slice(None, None, -1) if f else slice(None) for f in flips)]
        t = torch.from_numpy(np.ascontiguousarray(crop)).float()
        t = (t - MEAN) / STD
        if self.workload == "dense":
            return t[None], torch.zeros(0)
        d, h, w = grid
        p = PATCH
        tok = t.reshape(d, p[0], h, p[1], w, p[2]).permute(0, 2, 4, 1, 3, 5).reshape(total, -1)
        return tok[torch.from_numpy(kept)], torch.from_numpy(kept)

    @staticmethod
    def _patches(x, start, flips, grid, kept):
        out = np.empty((len(kept), int(np.prod(PATCH))), np.float32)
        for k, flat in enumerate(kept):
            cell = np.unravel_index(int(flat), grid)
            sl = []
            for a in range(3):
                lo = cell[a] * PATCH[a]
                if flips[a]:
                    lo = CROP[a] - lo - PATCH[a]
                sl.append(slice(int(start[a]) + lo, int(start[a]) + lo + PATCH[a]))
            block = np.asarray(x[tuple(sl)], np.float32)
            block = block[tuple(slice(None, None, -1) if f else slice(None) for f in flips)]
            out[k] = ((block - MEAN) / STD).reshape(-1)
        return out


class EpochSampler:
    def __init__(self, n, epoch_ref, shuffle_seed=0):
        self.n, self.epoch_ref, self.seed = n, epoch_ref, shuffle_seed

    def __len__(self):
        return self.n

    def __iter__(self):
        perm = np.random.default_rng((self.seed, self.epoch_ref[0])).permutation(self.n)
        return iter((int(i), self.epoch_ref[0]) for i in perm)


def drain(loader, n_volumes: int, batch_size: int, warmup: int, measure_batches: int, key_fn, set_epoch=None):
    """Time ``measure_batches`` batches after ``warmup`` ones; returns (seconds, volumes, bytes delivered)."""
    done = 0
    nbytes = 0
    t0 = None
    epoch = 0
    batches = 0
    while batches < warmup + measure_batches:
        if set_epoch is not None:
            set_epoch(epoch)
        for batch in loader:
            batches += 1
            if batches == warmup:
                t0 = time.perf_counter()
            elif batches > warmup:
                x = key_fn(batch)
                done += x.shape[0]
                nbytes += x.numel() * x.element_size()
            if batches >= warmup + measure_batches:
                break
        epoch += 1
    return time.perf_counter() - t0, done, nbytes


def run_torch(root, dtype, mode, workload, workers, batch_size, volumes, measure_batches, warmup):
    from torch.utils.data import DataLoader

    ds = TorchVolumes(root, dtype, volumes, mode, workload)
    epoch_ref = [0]

    class Loader:
        def __init__(self):
            self.inner = DataLoader(
                ds,
                batch_size=batch_size,
                sampler=EpochSampler(volumes, epoch_ref),
                num_workers=workers,
                persistent_workers=workers > 0,
                prefetch_factor=2 if workers else None,
            )

        def __iter__(self):
            return iter(self.inner)

    loader = Loader()

    def set_epoch(e):
        epoch_ref[0] = e

    sec, done, nbytes = drain(loader, volumes, batch_size, warmup, measure_batches, lambda b: b[0], set_epoch)
    del loader
    return {"seconds": sec, "volumes": done, "volumes_per_s": done / sec, "out_mb_per_s": nbytes / sec / 1e6}


def run_sds(root, dtype, compression, chunk, workload, workers, batch_size, measure_batches, warmup, device="cpu"):
    ds = open_dataset(root, dtype, compression, chunk)
    tf = sds_pipeline(workload)
    loader = ds.loader(batch_size, transforms=tf, shuffle=True, seed=0, workers=workers, device=device)
    key = "image"

    def set_epoch(e):
        loader.set_epoch(e)

    sec, done, nbytes = drain(loader, len(ds), batch_size, warmup, measure_batches, lambda b: b[key], set_epoch)
    loader.close()
    return {"seconds": sec, "volumes": done, "volumes_per_s": done / sec, "out_mb_per_s": nbytes / sec / 1e6}


def analyze_sds(root, dtype, compression, chunk, workload, batch_size, batches=4):
    ds = open_dataset(root, dtype, compression, chunk)
    loader = ds.loader(batch_size, transforms=sds_pipeline(workload), shuffle=True, seed=0)
    a = loader.explain(analyze=True, batches=batches).analyze
    n = max(a.samples, 1)
    return {
        "decoded_units": a.decoded_units,
        "total_units": a.total_units,
        "unit_ratio": a.unit_ratio,
        "byte_ratio": a.byte_ratio,
        "bytes_read_per_volume": a.bytes_read / n,
        "read_calls": a.read_calls,
        "ms_per_volume": {
            k: getattr(a, f"{k}_ms") / n for k in ("plan", "io", "decode", "transform", "collate", "total")
        },
        "fast_view": a.fast_view_name,
    }


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("build", "run", "analyze"):
        p = sub.add_parser(name)
        p.add_argument("--root", default="/tmp/vol3d")
        p.add_argument("--volumes", type=int, default=128)
        p.add_argument("--dtypes", nargs="+", default=["float32", "float16"])
        p.add_argument("--compressions", nargs="+", default=["none", "zstd"])
        p.add_argument("--chunks", nargs="+", type=int, default=[16, 32])
        if name != "build":
            p.add_argument("--workloads", nargs="+", default=["dense", "masked"])
            p.add_argument("--batch-size", type=int, default=8)
            p.add_argument("--out", default=None)
        if name == "run":
            p.add_argument("--workers", nargs="+", type=int, default=[4, 8])
            p.add_argument("--batches", type=int, default=24)
            p.add_argument("--warmup", type=int, default=3)
            p.add_argument("--baselines", nargs="+", default=["full", "mmap", "mmap-patches", "zstd-full"])
            p.add_argument("--no-sds", action="store_true")
            p.add_argument("--device", default="cpu")
    args = ap.parse_args(argv)
    if args.cmd == "build":
        return build(args)
    root = Path(args.root)
    results: list[dict] = []
    if args.cmd == "analyze":
        for workload in args.workloads:
            for dtype in args.dtypes:
                for comp in args.compressions:
                    for chunk in args.chunks:
                        r = analyze_sds(root, dtype, comp, chunk, workload, args.batch_size)
                        r.update(workload=workload, dtype=dtype, compression=comp, chunk=chunk)
                        results.append(r)
                        ms = r["ms_per_volume"]
                        print(
                            f"{workload:6s} {dtype:8s} {comp:5s} c{chunk:<3d} units {r['decoded_units']}/{r['total_units']} "
                            f"byte_ratio {r['byte_ratio']:.3f} | ms/vol "
                            + " ".join(f"{k} {v:.1f}" for k, v in ms.items()),
                            flush=True,
                        )
    else:
        for workload in args.workloads:
            for W in args.workers:
                for dtype in args.dtypes:
                    if not args.no_sds:
                        for comp in args.compressions:
                            for chunk in args.chunks:
                                r = run_sds(
                                    root,
                                    dtype,
                                    comp,
                                    chunk,
                                    workload,
                                    W,
                                    args.batch_size,
                                    args.batches,
                                    args.warmup,
                                    args.device,
                                )
                                r.update(who=f"SDS {comp} c{chunk}", workload=workload, workers=W, dtype=dtype)
                                results.append(r)
                                print(fmt(r), flush=True)
                    for mode in args.baselines:
                        if mode == "mmap-patches" and workload != "masked":
                            continue
                        r = run_torch(
                            root, dtype, mode, workload, W, args.batch_size, args.volumes, args.batches, args.warmup
                        )
                        r.update(who=f"Torch {mode}", workload=workload, workers=W, dtype=dtype)
                        results.append(r)
                        print(fmt(r), flush=True)
    if args.out:
        Path(args.out).write_text(json.dumps(results, indent=1))


def fmt(r) -> str:
    return (
        f"{r['workload']:6s} W={r['workers']} {r['dtype']:8s} {r['who']:22s} "
        f"{r['volumes_per_s']:8.1f} vol/s {r['out_mb_per_s']:9.1f} MB/s"
    )


if __name__ == "__main__":
    sys.exit(main())
