"""``PlanLoader`` throughput against a torchvision ``DataLoader``, in one reproducible run.

    python -m benchmarks.loader --out results/loader                      # every arm on CPU and, if present, CUDA
    python -m benchmarks.loader --out results/smoke --smoke               # a minute on a laptop CPU

Arms (samples/s, batch 128, synthetic ~500 px JPEGs):

- ``p1`` RandomResizedCrop -> ToImage -> ToDtype -> Normalize;
  ``p2`` RandomResizedCrop -> Flip -> RandAugment(2, 9) -> Normalize -> RandomErasing;
  ``p3`` RandomResizedCrop -> Flip -> RandomAffine -> GaussianNoise -> Normalize.
  ``sds``: ``PlanLoader`` over the materialized restart-JPEG store (the crop is pushed into the decode);
  ``tv2``: a ``DataLoader`` that decodes the full JPEG files and runs ``torchvision.transforms.v2``.
- ``materialized`` (arm 4): RandomResizedCrop -> Normalize -> ``PatchMask`` (25% of 16 px patches), asking what the
  layout and the selective decode buy:
  ``plain-rows`` ``PlanLoader`` over the plain-JPEG row layout (no restart markers, so a full decode);
  ``restart-overwrite`` over the restart-JPEG store, ``PatchMask(target == source)``: only the kept patches' MCUs decode;
  ``restart-keep-source`` the same store with ``PatchMask(target="patches")``: the image survives whole, so the crop's
  MCUs all decode (the cost of also needing the full view); ``tv2`` the torchvision ``DataLoader`` doing the same.

Writes ``results.json``, ``results.csv`` and ``report.md`` under ``--out`` after every cell. The ``materialized`` arm
fails the run, once the files are written, if the selective decode did not trigger where it must.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import os
import statistics
import subprocess
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

import stable_datasets as sds
import stable_datasets.transforms as T
from stable_datasets import DatasetInfo, Features, Image, ResizedImageStorage, StableDataset, Value
from stable_datasets.core.cache import open_cache
from stable_datasets.storage import RowStorage


MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
SIZE, PATCH, KEEP = 224, 16, 0.25
FEATURES = Features({"image": Image(), "label": Value("int64"), "id": Value("int64")})
P_ARMS = ("p1", "p2", "p3")
ARMS = (*P_ARMS, "materialized")
P_DESCRIPTIONS = {
    "p1": "RRC -> ToImage -> ToDtype -> Normalize",
    "p2": "RRC -> Flip -> RandAugment(2, 9) -> Normalize -> RandomErasing",
    "p3": "RRC -> Flip -> RandomAffine -> GaussianNoise -> Normalize",
}


# -- data -------------------------------------------------------------------------------------------------------------
def synthetic_jpeg(i: int) -> bytes:
    """A 330-500 x 400-640 px photograph-like JPEG: smooth colour fields plus sensor noise, mixed quality and chroma."""
    from io import BytesIO

    from PIL import Image as PILImage

    rng = np.random.default_rng(i)
    h, w = int(rng.integers(330, 500)), int(rng.integers(400, 640))
    field = rng.uniform(0, 255, (h // 24 + 2, w // 24 + 2, 3)).astype(np.uint8)
    pixels = np.asarray(PILImage.fromarray(field).resize((w, h), PILImage.BICUBIC), dtype=np.float32)
    pixels += rng.normal(0, 4, pixels.shape)
    out = BytesIO()
    PILImage.fromarray(pixels.clip(0, 255).astype(np.uint8)).save(
        out,
        "JPEG",
        quality=int(rng.choice([75, 85, 90, 92, 95])),
        subsampling=int(rng.choice([2, 2, 2, 2, 1, 0])),
    )
    return out.getvalue()


@dataclass
class Data:
    files: list[str]
    plain: StableDataset
    restart: StableDataset


def _open(cache_dir: str) -> StableDataset:
    opened = open_cache(cache_dir, FEATURES)
    return StableDataset(
        features=FEATURES,
        info=DatasetInfo(features=FEATURES),
        backend=opened.backend,
        num_rows=opened.num_rows,
        storage=opened.storage,
    )


def build_data(root: Path, n: int) -> Data:
    """``n`` JPEG files plus the same bytes as a plain row store and a lossless restart-JPEG store, built once per ``n``."""
    marker = root / "DONE"
    if not marker.exists() or marker.read_text() != str(n):
        jpg = root / "jpg"
        jpg.mkdir(parents=True, exist_ok=True)
        blobs = [synthetic_jpeg(i) for i in range(n)]
        for i, blob in enumerate(blobs):
            (jpg / f"{i:06d}.jpg").write_bytes(blob)
        rows = lambda: ((i, {"image": blob, "label": i % 1000, "id": i}) for i, blob in enumerate(blobs))  # noqa: E731
        for name, storage in (("plain", RowStorage()), ("restart", ResizedImageStorage())):
            storage.write(rows(), FEATURES, str(root / name))
        marker.write_text(str(n))
    files = sorted(str(p) for p in (root / "jpg").glob("*.jpg"))
    return Data(files, _open(str(root / "plain")), _open(str(root / "restart")))


# -- pipelines --------------------------------------------------------------------------------------------------------
def sds_pipeline(arm: str) -> T.Compose:
    crop, norm = T.RandomResizedCrop(SIZE), T.Normalize(mean=MEAN, std=STD)
    if arm == "p1":
        return T.Compose(crop, T.ToImage(), norm)
    if arm == "p2":
        return T.Compose(crop, T.Flip(p=0.5), T.RandAugment(2, 9), norm, T.RandomErasing(0.5))
    return T.Compose(
        crop,
        T.Flip(p=0.5),
        T.RandomAffine(15, (0.1, 0.1), (0.9, 1.1), (-5, 5), interpolation="bilinear"),
        T.GaussianNoise(0.1, clip=True, time_axis=None),
        norm,
    )


def mask_pipeline(**mask) -> T.Compose:
    return T.Compose(
        T.RandomResizedCrop(SIZE), T.Normalize(mean=MEAN, std=STD), T.PatchMask(PATCH, keep_ratio=KEEP, **mask)
    )


class KeepPatches:
    """The torchvision stand-in of ``PatchMask``: a random 25% of the 16 px patches as ``(S, C * 16 * 16)`` tokens."""

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        c, h, w = x.shape
        tokens = (
            x.reshape(c, h // PATCH, PATCH, w // PATCH, PATCH).permute(1, 3, 0, 2, 4).reshape(-1, c * PATCH * PATCH)
        )
        return tokens[torch.randperm(len(tokens), device=x.device)[: round(KEEP * len(tokens))]]


def tv2_pipeline(arm: str):
    import torchvision.transforms.v2 as v2
    from torchvision.transforms import InterpolationMode

    crop = v2.RandomResizedCrop(SIZE, antialias=True)
    to_float, norm = v2.ToDtype(torch.float32, scale=True), v2.Normalize(MEAN, STD)
    if arm == "p1":
        return v2.Compose([crop, v2.ToImage(), to_float, norm])
    if arm == "p2":
        return v2.Compose(
            [crop, v2.RandomHorizontalFlip(0.5), v2.RandAugment(2, 9), to_float, norm, v2.RandomErasing(0.5)]
        )
    if arm == "p3":
        affine = v2.RandomAffine(
            15, translate=(0.1, 0.1), scale=(0.9, 1.1), shear=5, interpolation=InterpolationMode.BILINEAR
        )
        return v2.Compose(
            [crop, v2.RandomHorizontalFlip(0.5), affine, to_float, v2.GaussianNoise(0.0, 0.1, clip=True), norm]
        )
    return v2.Compose([crop, to_float, norm, KeepPatches()])


# -- loaders ----------------------------------------------------------------------------------------------------------
class JpegFiles(Dataset):
    """Full-JPEG decode in the worker, then ``transform`` per sample (or nothing, for transforms that run on the GPU)."""

    def __init__(self, files, transform=None):
        self.files, self.transform = files, transform

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        from torchvision.io import ImageReadMode, decode_jpeg, read_file

        image = decode_jpeg(read_file(self.files[i]), mode=ImageReadMode.RGB)
        return image if self.transform is None else self.transform(image)


def _single_thread(_):
    torch.set_num_threads(1)


def _no_collate(batch):
    return batch


class OnGpu:
    """The main-process step of the GPU torchvision baseline: each decoded sample is transformed on the device."""

    def __init__(self, transform):
        self.transform = transform

    def __call__(self, batch):
        return torch.stack([self.transform(image.cuda(non_blocking=True)) for image in batch])


@dataclass
class Cell:
    arm: str
    impl: str
    make: Callable[[str, int], Iterable]  # (device, workers) -> an epoch-restartable batch iterable
    step: Callable[[str], Callable] = lambda device: lambda batch: batch  # noqa: E731
    planloader: bool = False  # PlanLoader cells also report the fast paths and decode volume


def _sds_cell(data: Data, arm: str, impl: str, store: str, pipeline: T.Compose, batch_size: int) -> Cell:
    dataset = getattr(data, store)

    def make(device, workers):
        return dataset.loader(
            batch_size,
            transforms=pipeline,
            shuffle=True,
            seed=0,
            drop_last=True,
            workers=workers,
            device=device,
            warn_fusion_breaks=False,
        )

    return Cell(arm, impl, make, planloader=True)


def _tv2_cell(data: Data, arm: str, batch_size: int) -> Cell:
    transform = tv2_pipeline(arm)

    def make(device, workers):
        on_gpu = device == "cuda"
        return DataLoader(
            JpegFiles(data.files, None if on_gpu else transform),
            batch_size,
            shuffle=True,
            drop_last=True,
            num_workers=workers,
            collate_fn=_no_collate if on_gpu else None,
            pin_memory=on_gpu,
            persistent_workers=workers > 0,
            worker_init_fn=_single_thread if workers > 0 else None,
        )

    return Cell(arm, "tv2", make, step=lambda device: OnGpu(transform) if device == "cuda" else (lambda b: b))


def cells(data: Data, arm: str, batch_size: int) -> list[Cell]:
    if arm in P_ARMS:
        return [
            _sds_cell(data, arm, "sds", "restart", sds_pipeline(arm), batch_size),
            _tv2_cell(data, arm, batch_size),
        ]
    return [
        _sds_cell(data, arm, "plain-rows", "plain", mask_pipeline(), batch_size),
        _sds_cell(data, arm, "restart-overwrite", "restart", mask_pipeline(), batch_size),
        _sds_cell(data, arm, "restart-keep-source", "restart", mask_pipeline(target="patches"), batch_size),
        _tv2_cell(data, arm, batch_size),
    ]


# -- measuring --------------------------------------------------------------------------------------------------------
def _sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def measure(make, step, batch_size, *, warmup, rounds, min_batches, min_seconds, max_seconds) -> dict:
    """Steady-state samples/s: ``warmup`` batches discarded, then ``rounds`` timed rounds chaining epochs."""
    loader, epoch = make(), 0
    batches = iter(loader)

    def next_batch():
        nonlocal batches, epoch
        try:
            return next(batches)
        except StopIteration:
            epoch += 1
            if hasattr(loader, "set_epoch"):
                loader.set_epoch(epoch)
            batches = iter(loader)
            return next(batches)

    for _ in range(warmup):
        step(next_batch())
    per_round = []
    for _ in range(rounds):
        _sync()
        start, n = time.perf_counter(), 0
        while (
            n < min_batches or time.perf_counter() - start < min_seconds
        ) and time.perf_counter() - start < max_seconds:
            step(next_batch())
            n += 1
        _sync()
        per_round.append(n * batch_size / (time.perf_counter() - start))
    if hasattr(loader, "close"):
        loader.close()
    gc.collect()
    mean = statistics.fmean(per_round)
    return {
        "samples_per_s": round(mean, 1),
        "round_samples_per_s": [round(r, 1) for r in per_round],
        "spread_pct": round(100 * (max(per_round) - min(per_round)) / mean, 1),
    }


def analyze(loader) -> dict:
    """The fast paths and decode volume the planner reports for two batches."""
    report = loader.explain(analyze=True, batches=2)
    fast = lambda f: "none" if f is None else (f.name if f.matched else f"fallback: {f.fallback_reason}")  # noqa: E731
    stats = report.analyze
    return {
        "decode": fast(report.decode_fast),
        "view": fast(report.view_fast),
        "unit_ratio": round(stats.unit_ratio, 3),
        "byte_ratio": round(stats.byte_ratio, 3),
    }


def environment() -> dict:
    def git(*args):
        try:
            return subprocess.run(
                ["git", *args], capture_output=True, text=True, cwd=Path(__file__).parent
            ).stdout.strip()
        except OSError:
            return None

    return {
        "git_sha": git("rev-parse", "HEAD"),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "cpu_count": os.cpu_count(),
        "load_avg": os.getloadavg()[0],
        "stable_datasets": sds.__version__,
    }


# -- checks and reports -----------------------------------------------------------------------------------------------
def selective_decode_failures(records: list[dict]) -> list[str]:
    """What the ``materialized`` arm must show: only the overwrite mask decodes fewer MCUs than the whole crop."""
    failures = []
    by = {(r["device"], r["impl"]): r for r in records if r["arm"] == "materialized" and "unit_ratio" in r}
    for device in {d for d, _ in by}:
        plain, overwrite, keep = (
            by.get((device, k)) for k in ("plain-rows", "restart-overwrite", "restart-keep-source")
        )
        if overwrite and "sparse_patches" not in str(overwrite["view"]):
            failures.append(f"{device}: restart-overwrite did not take the sparse-patch view ({overwrite['view']})")
        if overwrite and keep and not overwrite["unit_ratio"] < keep["unit_ratio"] < 1.0:
            failures.append(
                f"{device}: expected unit_ratio overwrite < keep-source < 1, got {overwrite['unit_ratio']} / {keep['unit_ratio']}"
            )
        if plain and plain["unit_ratio"] != 1.0:
            failures.append(f"{device}: the plain row layout decoded {plain['unit_ratio']} of its units, expected 1.0")
    return failures


def _ratio(record, records, impl):
    ref = next(
        (
            r
            for r in records
            if (r["arm"], r["device"], r["workers"], r["impl"])
            == (record["arm"], record["device"], record["workers"], impl)
        ),
        None,
    )
    return f"{record['samples_per_s'] / ref['samples_per_s']:.2f}x" if ref and ref is not record else ""


def report_markdown(records: list[dict], env: dict, config: dict) -> str:
    lines = [
        "# PlanLoader loader benchmark",
        "",
        f"`{env['git_sha']}` | torch {env['torch']} | {env['gpu'] or 'no GPU'} | {env['cpu_count']} CPUs | "
        f"{config['n']} JPEGs, batch {config['batch_size']}",
        "",
    ]
    for arm in ARMS:
        rows = [r for r in records if r["arm"] == arm]
        if not rows:
            continue
        lines += [
            f"## {arm}"
            + (f": {P_DESCRIPTIONS[arm]}" if arm in P_ARMS else ": materialized layout and selective decode"),
            "",
        ]
        base = "plain-rows" if arm == "materialized" else None
        head = ["impl", "device", "workers", "samples/s", "spread %", "vs tv2"] + (["vs plain-rows"] if base else [])
        head += ["decode", "view", "unit ratio", "byte ratio"]
        lines += ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
        for r in sorted(rows, key=lambda r: (r["device"], r["workers"])):
            cells_ = [
                r["impl"],
                r["device"],
                r["workers"],
                f"{r['samples_per_s']:,.0f}",
                r["spread_pct"],
                _ratio(r, records, "tv2"),
            ]
            cells_ += [_ratio(r, records, base)] if base else []
            cells_ += [r.get("decode", ""), r.get("view", ""), r.get("unit_ratio", ""), r.get("byte_ratio", "")]
            lines.append("| " + " | ".join(str(c) for c in cells_) + " |")
        lines.append("")
    return "\n".join(lines)


def save(out: Path, records: list[dict], env: dict, config: dict) -> None:
    (out / "results.json").write_text(json.dumps({"env": env, "config": config, "cells": records}, indent=1))
    fields = [
        "arm",
        "impl",
        "device",
        "workers",
        "samples_per_s",
        "spread_pct",
        "decode",
        "view",
        "unit_ratio",
        "byte_ratio",
    ]
    with open(out / "results.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(records)
    (out / "report.md").write_text(report_markdown(records, env, config))


# -- entry point ------------------------------------------------------------------------------------------------------
def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "--out", type=Path, required=True, help="results directory; the synthetic data is built in <out>/data"
    )
    ap.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    ap.add_argument(
        "--devices", nargs="+", choices=("cpu", "cuda"), default=["cpu", *(["cuda"] * torch.cuda.is_available())]
    )
    ap.add_argument("--workers", nargs="+", type=int, default=[4], help="DataLoader workers for p1-p3")
    ap.add_argument(
        "--materialized-workers", nargs="+", type=int, default=[0, 4], help="workers for the materialized arm"
    )
    ap.add_argument("--n", type=int, default=2048, help="number of JPEGs")
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--warmup", type=int, default=6, help="batches discarded before timing")
    ap.add_argument("--min-batches", type=int, default=16)
    ap.add_argument("--min-seconds", type=float, default=8.0)
    ap.add_argument("--max-seconds", type=float, default=60.0, help="stop a slow round after this long")
    ap.add_argument("--smoke", action="store_true", help="tiny settings to check that every cell runs end to end")
    args = ap.parse_args(argv)
    if args.smoke:
        args.n, args.batch_size, args.rounds, args.warmup = 64, 16, 1, 1
        args.min_batches, args.min_seconds, args.workers, args.materialized_workers = 2, 0.0, [0], [0, 2]
    if "cuda" in args.devices and not torch.cuda.is_available():
        ap.error("--devices cuda needs a CUDA GPU")

    args.out.mkdir(parents=True, exist_ok=True)
    data = build_data(args.out / "data", args.n)
    env = environment()
    config = {k: v for k, v in vars(args).items() if k != "out"}
    config["out"] = str(args.out)
    records: list[dict] = []
    for arm in args.arms:
        for device in args.devices:
            for workers in args.materialized_workers if arm == "materialized" else args.workers:
                for cell in cells(data, arm, args.batch_size):
                    torch.manual_seed(0)
                    record = {"arm": arm, "impl": cell.impl, "device": device, "workers": workers}
                    if cell.planloader:
                        record |= analyze(cell.make(device, workers))
                    record |= measure(
                        lambda: cell.make(device, workers),
                        cell.step(device),
                        args.batch_size,
                        warmup=args.warmup,
                        rounds=args.rounds,
                        min_batches=args.min_batches,
                        min_seconds=args.min_seconds,
                        max_seconds=args.max_seconds,
                    )
                    records.append(record)
                    print(json.dumps(record), flush=True)
                    save(args.out, records, env, config)
    failures = selective_decode_failures(records)
    if failures:
        raise SystemExit("selective decode check failed:\n  " + "\n  ".join(failures))
    print(f"wrote {args.out}/results.json, results.csv, report.md")


if __name__ == "__main__":
    main()
