"""Materialize a smaller image store, then decode batches from it."""

from pathlib import Path

from stable_datasets import ResizedImageStorage, write_lance
from stable_datasets.images import CIFAR10


def main() -> None:
    ds = CIFAR10(split="train")
    root = Path("materialize_demo")
    root.mkdir(exist_ok=True)

    small_path = root / "cifar48"
    small = ds.materialize({"image": {"max_side": 48, "quality": 85}}, path=small_path)
    same = ds.materialize(storage=ResizedImageStorage(max_side=48, quality=85), path=root / "cifar48_layout")
    assert small._cache_dir == same._cache_dir

    batch = next(iter(small.decode_loader(8, shuffle=False)))
    print("decode_loader batch image:", batch["image"].shape, batch["image"].dtype)

    subset = write_lance([small[i] for i in range(16)], root / "subset")
    print("subset rows:", len(subset))


if __name__ == "__main__":
    main()
