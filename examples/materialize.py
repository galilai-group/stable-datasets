"""Materialize example: a small, fast copy of a dataset for one task, made once and reused. Downloads CIFAR-10 once."""

import time
from pathlib import Path

from stable_datasets import ResizedImageStorage, load_dataset
from stable_datasets.images import CIFAR10
from stable_datasets.transforms import Compose, Flip, Normalize, RandomResizedCrop


def main() -> None:
    canonical = load_dataset(CIFAR10, split="train")  # lossless; downloads once
    print("canonical:", len(canonical), "rows,", canonical.features["image"])

    # 1) the copy is made from the canonical cache (no download) and stored next to it; the second call reuses it
    for attempt in range(2):
        start = time.perf_counter()
        small = canonical.materialize(None, max_side=24)
        print(f"materialize call {attempt + 1}: {time.perf_counter() - start:.2f}s -> {small._cache_dir}")

    # 2) the same at a path of your choice; `overwrite=True` replaces a store made with other options
    path = Path("/tmp/cifar10-16")
    tiny = canonical.materialize(path, max_side=16, overwrite=True)
    print("tiny:", tiny[0]["image"].size, "stored at", path)

    # 3) the same store, spelled as the storage layout it is written in
    same = canonical.materialize(None, storage=ResizedImageStorage(max_side=24))
    assert same._cache_dir == small._cache_dir

    # 4) a materialized store loads through the planner with the fused decode and views
    loader = small.loader(128, transforms=Compose(RandomResizedCrop(16), Flip(), Normalize()), shuffle=True, workers=2)
    batch = next(iter(loader))
    print("batch:", tuple(batch["image"].shape), batch["label"][:8].tolist())


if __name__ == "__main__":
    main()
