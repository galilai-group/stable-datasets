"""Offline clip-storage example: encode two synthetic videos, store them as MP4 and restart-JPEG, load clips.

Needs ``ffmpeg`` on PATH. Runs with no download and no GPU; the fused fast paths are picked per device.
"""

import subprocess
import tempfile
from pathlib import Path

from stable_datasets.core.schema import DatasetInfo, DatasetSource, Features, Value, Version, Video, VideoStorage
from stable_datasets.core.splits import SplitGenerator
from stable_datasets.core.utils import BaseDatasetBuilder
from stable_datasets.loading import ClipWindows
from stable_datasets.transforms import Compose, PatchMask, RandomResizedCrop


class Toy(BaseDatasetBuilder):
    VERSION = Version("0.1.0")
    SOURCE = DatasetSource(homepage="https://example.com", assets={}, citation="synthetic")
    PATHS: list[Path] = []

    def _info(self):
        return DatasetInfo(features=Features({"video": Video(), "label": Value("int64")}))

    def _split_generators(self):
        return [SplitGenerator(name="train", gen_kwargs={})]

    def _iter_examples(self):
        for i, p in enumerate(self.PATHS):
            yield str(i), {"video": str(p), "label": i}


def main() -> None:
    root = Path(tempfile.mkdtemp())
    for i, size in enumerate(["320x240", "240x320"]):
        path = root / f"v{i}.mp4"
        subprocess.run(
            ["ffmpeg", "-loglevel", "error", "-y", "-f", "lavfi", "-i", f"testsrc2=size={size}:rate=30",
             "-t", "3", "-pix_fmt", "yuv420p", str(path)],
            check=True,
        )  # fmt: skip
        Toy.PATHS.append(path)

    crop = RandomResizedCrop((32, 32), scale=(0.4, 1.0))
    for codec in ("h264", "jpeg"):
        ds = Toy(
            split="train", processed_cache_dir=root / codec, storage=VideoStorage(codec=codec, fps=7.5, short_edge=96)
        )
        clips = ds.loader(2, frames=8, transforms=crop, shuffle=True)
        print(codec, "dense clips:", tuple(next(iter(clips))["video"].shape))

        windows = ClipWindows(8, mode="uniform", clips=2)
        tokens = ds.loader(
            2,
            windows=windows,
            transforms=Compose(crop, PatchMask(patch_size=16, tubelet_size=2, num_keep=3)),
        )
        print(codec, "tubelet loader:")
        print(tokens.explain())


if __name__ == "__main__":
    main()
