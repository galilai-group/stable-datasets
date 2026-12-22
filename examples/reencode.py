"""In-place materialize (formerly reencode): rewrite a Lance store fragment by fragment."""

from pathlib import Path

from stable_datasets import Features, Image, ResizedImageStorage, Value, write_lance
from stable_datasets.images import CIFAR10


def main() -> None:
    ds = CIFAR10(split="train")
    # New store at a path
    ds.materialize({"image": {"max_side": 48, "quality": 85}}, path=Path("reencode_demo") / "out")
    # In place on an existing small Lance dataset
    tiny = write_lance(
        [{"image": ds[i]["image"], "label": ds[i]["label"]} for i in range(32)],
        Path("reencode_demo") / "tiny",
        features=Features({"image": Image(), "label": Value("int64")}),
    )
    inplace = tiny.materialize(storage=ResizedImageStorage(max_side=32, quality=80), inplace=True)
    assert inplace._cache_dir == tiny._cache_dir
    print("inplace decode batch:", next(iter(inplace.decode_loader(4)))["image"].shape)


if __name__ == "__main__":
    main()
