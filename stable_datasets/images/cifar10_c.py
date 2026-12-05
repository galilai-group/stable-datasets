import tarfile
from io import BytesIO

import numpy as np
from loguru import logger as logging
from PIL import Image as PILImage

from stable_datasets.core.schema import ClassLabel, DatasetInfo, DatasetSource, DownloadInfo, Features, Value, Version
from stable_datasets.core.schema import Image as ImageFeature
from stable_datasets.core.utils import BaseDatasetBuilder


class CIFAR10C(BaseDatasetBuilder):
    """CIFAR-10-C dataset with corrupted CIFAR-10 images."""

    VERSION = Version("1.0.0")

    # Single source-of-truth for dataset provenance + download locations.
    SOURCE = DatasetSource(
        homepage="https://zenodo.org/records/2535967",
        assets={
            "test": DownloadInfo(url="https://zenodo.org/records/2535967/files/CIFAR-10-C.tar?download=1"),
        },
        citation="""@article{hendrycks2019robustness,
                        title={Benchmarking Neural Network Robustness to Common Corruptions and Perturbations},
                        author={Dan Hendrycks and Thomas Dietterich},
                        journal={Proceedings of the International Conference on Learning Representations},
                        year={2019}}""",
    )

    def _info(self):
        return DatasetInfo(
            description="""CIFAR-10-C is a corrupted version of the CIFAR-10 dataset, with 19 different types of
                           corruptions applied to the images. The dataset consists of 10 classes and 5 levels
                           of severity per corruption type.""",
            features=Features(
                {
                    "image": ImageFeature(),
                    "label": ClassLabel(
                        names=[
                            "airplane",
                            "automobile",
                            "bird",
                            "cat",
                            "deer",
                            "dog",
                            "frog",
                            "horse",
                            "ship",
                            "truck",
                        ]
                    ),
                    "corruption_name": Value("string"),
                    "corruption_level": Value("int32"),
                }
            ),
            supervised_keys=("image", "label"),
            homepage=self.SOURCE["homepage"],
            license="CC BY 4.0",
            citation=self.SOURCE["citation"],
        )

    def _iter_examples(self, data_path, split, corruptions=None):
        """Generates corrupted CIFAR-10-C examples.

        Note: split parameter is unused as CIFAR-10-C only contains a test split.
        """
        with tarfile.open(data_path, "r") as tar:
            # Load labels
            array_file = BytesIO()
            array_file.write(tar.extractfile("CIFAR-10-C/labels.npy").read())
            array_file.seek(0)
            labels = np.load(array_file)

            # Determine corruptions to load
            if isinstance(corruptions, str):
                corruptions = [corruptions]
            elif corruptions is None:
                corruptions = self._corruptions()
            images, labels_list, corruption_names, corruption_levels = [], [], [], []

            # Load corrupted images for each specified corruption type
            for corruption in corruptions:
                assert corruption in self._corruptions(), f"Unknown corruption type: {corruption}"
                logging.info(f"Loading corruption: {corruption}")

                array_file = BytesIO()
                array_file.write(tar.extractfile(f"CIFAR-10-C/{corruption}.npy").read())
                array_file.seek(0)
                corrupted_images = np.load(array_file)

                for level in range(1, 6):  # Each corruption has 5 levels
                    start_idx = (level - 1) * 10000
                    end_idx = level * 10000
                    images.extend(corrupted_images[start_idx:end_idx])
                    labels_list.extend(labels)  # Extend labels accordingly
                    corruption_names.extend([corruption] * 10000)
                    corruption_levels.extend([level] * 10000)

            # Generate examples
            for idx, (image, label, corruption_name, corruption_level) in enumerate(
                zip(images, labels_list, corruption_names, corruption_levels)
            ):
                yield (
                    idx,
                    {
                        "image": PILImage.fromarray(image),
                        "label": int(label),
                        "corruption_name": corruption_name,
                        "corruption_level": corruption_level,
                    },
                )

    @staticmethod
    def _corruptions():
        """Returns the list of available corruption types for CIFAR-10-C."""
        return [
            "zoom_blur",
            "speckle_noise",
            "spatter",
            "snow",
            "shot_noise",
            "saturate",
            "pixelate",
            "motion_blur",
            "jpeg_compression",
            "impulse_noise",
            "glass_blur",
            "gaussian_noise",
            "gaussian_blur",
            "frost",
            "fog",
            "elastic_transform",
            "defocus_blur",
            "contrast",
            "brightness",
        ]
