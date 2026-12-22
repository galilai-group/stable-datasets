import os
import tarfile
from pathlib import Path

from stable_datasets.core.schema import ClassLabel, DatasetInfo, DatasetSource, DownloadInfo, Features, Value, Version
from stable_datasets.core.schema import Image as ImageFeature
from stable_datasets.core.utils import BaseDatasetBuilder

from .tiny_imagenet import TinyImagenet


class TinyImagenetC(BaseDatasetBuilder):
    """
    Tiny ImageNet-C dataset for image classification tasks with corruptions applied.
    """

    VERSION = Version("1.0.0")

    SOURCE = DatasetSource(
        homepage="https://zenodo.org/records/2536630",
        assets={
            "test": DownloadInfo(url="https://zenodo.org/records/2536630/files/Tiny-ImageNet-C.tar?download=1"),
        },
        citation="""@article{hendrycks2019robustness,
                        title={Benchmarking Neural Network Robustness to Common Corruptions and Perturbations},
                        author={Dan Hendrycks and Thomas Dietterich},
                        journal={Proceedings of the International Conference on Learning Representations},
                        year={2019}}""",
        license="CC BY 4.0",
    )

    def _info(self):
        return DatasetInfo(
            description="""The Tiny ImageNet-C dataset applies multiple corruptions to the Tiny ImageNet images. It
            includes 200 classes and various corruption levels.""",
            features=Features(
                {
                    "image": ImageFeature(),
                    "label": ClassLabel(names=TinyImagenet._labels()),
                    "corruption_name": Value("string"),
                    "corruption_level": Value("int32"),
                }
            ),
        )

    def _iter_examples(self, data_path, split=None):
        data_path = Path(data_path)

        # Default BaseDatasetBuilder flow: data_path is the downloaded .tar asset.
        extract_dir = data_path.with_suffix("")
        extract_dir.mkdir(parents=True, exist_ok=True)
        with tarfile.open(data_path, "r:") as tar:
            tar.extractall(path=extract_dir)
        base_path = extract_dir / "Tiny-ImageNet-C"

        if split == "test":
            corruption_types = [
                "gaussian_noise",
                "shot_noise",
                "impulse_noise",
                "defocus_blur",
                "glass_blur",
                "motion_blur",
                "zoom_blur",
                "snow",
                "frost",
                "fog",
                "brightness",
                "contrast",
                "elastic_transform",
                "pixelate",
                "jpeg_compression",
            ]

            for corruption_name in corruption_types:
                for level in range(1, 6):
                    corruption_dir = os.path.join(base_path, corruption_name, str(level))

                    if not os.path.isdir(corruption_dir):
                        continue

                    # Each corruption/level folder contains subfolders per label (e.g., n01443537)
                    for label_dir in sorted(os.listdir(corruption_dir)):
                        label_path = os.path.join(corruption_dir, label_dir)
                        if not os.path.isdir(label_path):
                            continue
                        for image_file in sorted(os.listdir(label_path)):
                            image_path = os.path.join(label_path, image_file)
                            label_str = label_dir
                            yield (
                                f"{corruption_name}_{level}_{label_dir}_{image_file}",
                                {
                                    "image": image_path,
                                    "label": label_str,
                                    "corruption_name": corruption_name,
                                    "corruption_level": level,
                                },
                            )
        else:
            raise ValueError(f"Unknown split: {split} | expected 'test'")
