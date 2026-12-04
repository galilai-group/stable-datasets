"""Volume example: chunked 3D volumes, aligned masks, and foreground-centred crops. Runs offline on synthetic data."""

import tempfile

import numpy as np

import stable_datasets.transforms as T
from stable_datasets.core.schema import DatasetInfo, DatasetSource, Features, Value, Version, Volume
from stable_datasets.core.splits import Split, SplitGenerator
from stable_datasets.core.utils import BaseDatasetBuilder
from stable_datasets.loading import Foreground
from stable_datasets.storage import VolumeStorage


class Lesions(BaseDatasetBuilder):
    """Synthetic CT-like volumes of different shapes, each with a small spherical "lesion" (class 1 or 2)."""

    VERSION = Version("1.0.0")

    SOURCE = DatasetSource(homepage="https://example.com/lesions", assets={}, license="CC0", citation="synthetic")

    def _info(self):
        return DatasetInfo(
            features=Features(
                {"image": Volume("float32"), "mask": Volume("uint8", kind="label"), "id": Value("int64")}
            ),
            supervised_keys=("image", "mask"),
        )

    def _candidate_splits(self):
        return [Split.TRAIN]

    def _split_generators(self):
        return [SplitGenerator(name=Split.TRAIN, gen_kwargs={})]

    def _iter_examples(self):
        rng = np.random.default_rng(0)
        for i in range(8):
            shape = (48 + 4 * i, 64, 56)
            zz, yy, xx = np.indices(shape)
            centre = [rng.integers(12, s - 12) for s in shape]
            ball = (zz - centre[0]) ** 2 + (yy - centre[1]) ** 2 + (xx - centre[2]) ** 2 < 8**2
            mask = ball.astype(np.uint8) * (1 + i % 2)
            image = rng.normal(size=shape).astype(np.float32) + 3.0 * ball
            yield i, {"image": image, "mask": mask, "id": i}


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        # 1) volumes are stored as 32-voxel zstd chunks (a spacing=... would also resample them while writing)
        ds = Lesions(
            split="train",
            storage=VolumeStorage(chunk=32, compression="zstd"),
            processed_cache_dir=f"{tmp}/cache",
            download_dir=f"{tmp}/dl",
        )
        print(ds.storage, "| volume:", ds[0]["image"].shape, ds[0]["image"].dtype)

        # 2) a loader reads only the chunks a crop touches, the image and its mask cropped at the same place
        crop = T.Compose(T.RandomCrop((24, 24, 24), source=["image", "mask"]), T.Normalize(mean=0.0, std=2.0))
        batch = next(iter(ds.loader(4, transforms=crop, shuffle=True, seed=0)))
        print("random crops:", tuple(batch["image"].shape), tuple(batch["mask"].shape))

        # 3) Foreground centres a crop on a lesion voxel with probability p; batch["label"] is that class (-1: random)
        loader = ds.loader(256, transforms=crop, sampler=Foreground(classes=[1, 2], p=0.33), seed=0)
        batch = next(iter(loader))
        print(f"crops centred on a lesion: {(batch['label'] >= 0).float().mean().item():.2f}")


if __name__ == "__main__":
    main()
