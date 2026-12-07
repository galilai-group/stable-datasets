"""Tile example: a whole-slide image as a grid of tiles, sampled by tissue, read back with partial JPEG decode.

Runs offline on a synthetic pyramid. With real slides, replace ``slides()`` by paths to tiled TIFFs (``image``) and
their masks (``mask``), or use the ``CAMELYON16`` builder (``CAMELYON16(split="train", storage=TileStorage(...))``).
"""

import tempfile
from pathlib import Path

import numpy as np

from stable_datasets.core.cache import open_cache
from stable_datasets.core.dataset import StableDataset
from stable_datasets.core.schema import ClassLabel, DatasetInfo, Features, Image, Mask
from stable_datasets.loading import Tissue
from stable_datasets.storage import TileStorage
from stable_datasets.transforms import Compose, Flip, Normalize, RandomCrop, RandomResizedCrop


def slides(n: int = 2, height: int = 1024, width: int = 1536, levels: int = 3):
    """``n`` synthetic slides: stained tissue on white glass, a tumor disc as the mask, a pyramid of ``levels``."""
    yy, xx = np.mgrid[:height, :width]
    for i in range(n):
        tissue = ((yy - height * 0.5) / (height * 0.32)) ** 2 + ((xx - width * 0.5) / (width * 0.3)) ** 2 < 1
        stain = np.stack(
            [170 + 50 * np.sin(xx / 71.0 + i), 90 + 60 * np.cos(yy / 53.0), 150 + 60 * np.sin((xx + yy) / 97.0)], -1
        )
        rgb = np.where(tissue[..., None], stain, 255).clip(0, 255).astype(np.uint8)
        tumor = (((yy - height * 0.5) ** 2 + (xx - width * 0.45) ** 2) < (height * 0.15) ** 2).astype(np.uint8)
        yield (
            f"slide_{i}",
            {
                "image": [rgb[:: 2**k, :: 2**k] for k in range(levels)],  # finest level first
                "mask": [tumor[:: 2**k, :: 2**k] for k in range(levels)],
                "label": i % 2,
                "mpp": 0.5,  # microns per pixel at level 0
            },
        )


def main() -> None:
    features = Features({"image": Image(), "mask": Mask(), "label": ClassLabel(names=["normal", "tumor"])})
    storage = TileStorage(tile=256, min_tissue=0.05)  # 256 px tiles of every level with at least 5% tissue
    path = Path(tempfile.mkdtemp()) / "slides"

    # 1) the store: one row per tile and level, with the tissue fraction, the JPEG tile and the lossless mask tile
    applied = storage.apply(features)
    meta = storage.write(slides(), features, str(path))
    opened = open_cache(meta.cache_dir, applied)
    ds = StableDataset(
        features=applied, info=DatasetInfo(features=applied), backend=opened.backend, num_rows=opened.num_rows,
        storage=opened.storage,
    )  # fmt: skip
    print(f"{len(ds)} tiles; columns: {list(ds.features)}")
    print("tissue fraction of the first tiles:", np.round(ds.column("tissue")[:8], 2).tolist())

    # 2) tiles of tissue, not glass, at 1 micron per pixel (level 1): a crop decodes only the MCUs it covers
    loader = ds.loader(
        16,
        transforms=Compose(RandomCrop(96), Flip(), Normalize()),
        mpp=1.0,
        sampler=Tissue(min_fraction=0.5),
        batches=4,
    )
    batch = next(iter(loader))
    print("image batch:", tuple(batch["image"].shape), "from tile rows", batch["sample_idx"][:6].tolist())
    print(loader.explain(analyze=True))

    # 3) the same tiles with their masks: one spatial crop of both, nearest for the mask
    paired = ds.loader(
        16,
        transforms=Compose(
            RandomResizedCrop(96, source=["image", "mask"], interpolation={"mask": "nearest"}),
            Flip(source=["image", "mask"]),
        ),
        level=0,
        sampler=Tissue(min_fraction=0.5),
        batches=4,
    )
    batch = next(iter(paired))
    print(
        "paired batch:",
        tuple(batch["image"].shape),
        tuple(batch["mask"].shape),
        "mask values",
        batch["mask"].unique().tolist(),
    )


if __name__ == "__main__":
    main()
