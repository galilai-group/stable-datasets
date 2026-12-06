"""Shared reader for CIFAR-10-C and CIFAR-100-C (Hendrycks & Dietterich, 2019).

Both archives hold one ``{corruption}.npy`` per corruption (5 severity levels of 10,000 images each, stacked) and a
``labels.npy`` with the 10,000 test labels.
"""

from __future__ import annotations

import io
import tarfile

import numpy as np
from loguru import logger as logging
from PIL import Image as PILImage

from stable_datasets.core.schema import ClassLabel, Features, Value
from stable_datasets.core.schema import Image as ImageFeature


CIFAR_C_CITATION = """@article{hendrycks2019robustness,
    title={Benchmarking Neural Network Robustness to Common Corruptions and Perturbations},
    author={Dan Hendrycks and Thomas Dietterich},
    journal={Proceedings of the International Conference on Learning Representations},
    year={2019}}"""

CORRUPTIONS = [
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

_LEVELS = 5
_IMAGES_PER_LEVEL = 10000


def cifar_c_features(label_names: list[str]) -> Features:
    return Features(
        {
            "image": ImageFeature(),
            "label": ClassLabel(names=label_names),
            "corruption_name": Value("string"),
            "corruption_level": Value("int32"),
        }
    )


def _load_npy(tar: tarfile.TarFile, member: str) -> np.ndarray:
    return np.load(io.BytesIO(tar.extractfile(member).read()))


def iter_cifar_c_examples(data_path, archive_dir: str, corruptions=None):
    """Yield ``(index, example)`` for every (corruption, severity level, image) in the archive.

    ``archive_dir`` is the top-level folder of the tar (``"CIFAR-10-C"`` or ``"CIFAR-100-C"``).
    """
    if isinstance(corruptions, str):
        corruptions = [corruptions]
    elif corruptions is None:
        corruptions = CORRUPTIONS
    unknown = [c for c in corruptions if c not in CORRUPTIONS]
    if unknown:
        raise ValueError(f"Unknown corruption type(s) {unknown}; expected a subset of {CORRUPTIONS}.")

    idx = 0
    with tarfile.open(data_path, "r") as tar:
        labels = _load_npy(tar, f"{archive_dir}/labels.npy")
        for corruption in corruptions:
            logging.info(f"Loading corruption: {corruption}")
            corrupted = _load_npy(tar, f"{archive_dir}/{corruption}.npy")
            for level in range(1, _LEVELS + 1):
                block = corrupted[(level - 1) * _IMAGES_PER_LEVEL : level * _IMAGES_PER_LEVEL]
                for image, label in zip(block, labels):
                    yield (
                        idx,
                        {
                            "image": PILImage.fromarray(image),
                            "label": int(label),
                            "corruption_name": corruption,
                            "corruption_level": level,
                        },
                    )
                    idx += 1
