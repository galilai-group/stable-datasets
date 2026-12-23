"""Shared label sets, array validation and annotation loading for the CIFAR family."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np


CIFAR10_LABELS = [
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

CIFAR100_LABELS = [
    "apple",
    "aquarium_fish",
    "baby",
    "bear",
    "beaver",
    "bed",
    "bee",
    "beetle",
    "bicycle",
    "bottle",
    "bowl",
    "boy",
    "bridge",
    "bus",
    "butterfly",
    "camel",
    "can",
    "castle",
    "caterpillar",
    "cattle",
    "chair",
    "chimpanzee",
    "clock",
    "cloud",
    "cockroach",
    "couch",
    "crab",
    "crocodile",
    "cup",
    "dinosaur",
    "dolphin",
    "elephant",
    "flatfish",
    "forest",
    "fox",
    "girl",
    "hamster",
    "house",
    "kangaroo",
    "keyboard",
    "lamp",
    "lawn_mower",
    "leopard",
    "lion",
    "lizard",
    "lobster",
    "man",
    "maple_tree",
    "motorcycle",
    "mountain",
    "mouse",
    "mushroom",
    "oak_tree",
    "orange",
    "orchid",
    "otter",
    "palm_tree",
    "pear",
    "pickup_truck",
    "pine_tree",
    "plain",
    "plate",
    "poppy",
    "porcupine",
    "possum",
    "rabbit",
    "raccoon",
    "ray",
    "road",
    "rocket",
    "rose",
    "sea",
    "seal",
    "shark",
    "shrew",
    "skunk",
    "skyscraper",
    "snail",
    "snake",
    "spider",
    "squirrel",
    "streetcar",
    "sunflower",
    "sweet_pepper",
    "table",
    "tank",
    "telephone",
    "television",
    "tiger",
    "tractor",
    "train",
    "trout",
    "tulip",
    "turtle",
    "wardrobe",
    "whale",
    "willow_tree",
    "wolf",
    "woman",
    "worm",
]

CIFAR100_SUPERCLASSES = [
    "aquatic_mammals",
    "fish",
    "flowers",
    "food_containers",
    "fruit_and_vegetables",
    "household_electrical_devices",
    "household_furniture",
    "insects",
    "large_carnivores",
    "large_man-made_outdoor_things",
    "large_natural_outdoor_scenes",
    "large_omnivores_and_herbivores",
    "medium_mammals",
    "non-insect_invertebrates",
    "people",
    "reptiles",
    "small_mammals",
    "trees",
    "vehicles_1",
    "vehicles_2",
]


def validate_cifar10_arrays(images: np.ndarray, labels: np.ndarray, *, dataset_name: str) -> None:
    """Validate the image and label contract shared by CIFAR-10 variants."""
    if images.ndim != 4 or images.shape[1:] != (32, 32, 3):
        raise ValueError(f"{dataset_name} images must have shape (N, 32, 32, 3), got {images.shape}.")
    if images.dtype != np.uint8:
        raise ValueError(f"{dataset_name} images must use uint8 pixels, got {images.dtype}.")
    if labels.ndim != 1 or len(images) != len(labels):
        raise ValueError(
            f"{dataset_name} labels must be a one-dimensional array matching the image count; "
            f"got {labels.shape} for {len(images)} images."
        )
    if not np.issubdtype(labels.dtype, np.integer):
        raise ValueError(f"{dataset_name} labels must be integers, got {labels.dtype}.")
    if np.any((labels < 0) | (labels >= len(CIFAR10_LABELS))):
        raise ValueError(f"{dataset_name} labels must be in [0, {len(CIFAR10_LABELS) - 1}].")


CIFAR_N_CITATION = """
@inproceedings{wei2022learning,
  title={Learning with Noisy Labels Revisited: A Study Using Real-World Human
  Annotations},
  author={Jiaheng Wei and Zhaowei Zhu and Hao Cheng and Tongliang Liu and Gang
  Niu and Yang Liu},
  booktitle={International Conference on Learning Representations},
  year={2022},
  url={https://openreview.net/forum?id=TBWA6PLJZQm}
}
"""

CLEAN_LABEL_FIELD = "clean_label"


def load_noisy_annotations(path, field_names, expected_count, num_classes):
    """Load and validate the CIFAR-N human annotation ``.pt`` file, returning ``{field: int64 array}``."""
    import torch  # the annotations are a torch pickle; torch is optional for the rest of the library

    try:
        annotations = torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:  # PyTorch versions before weights_only was added
        annotations = torch.load(path, map_location="cpu")

    if not isinstance(annotations, Mapping):
        raise ValueError(f"CIFAR-N annotations at {path!s} must contain a mapping.")

    result = {}
    for field_name in field_names:
        if field_name not in annotations:
            raise ValueError(f"CIFAR-N annotation file {path!s} is missing required field {field_name!r}.")
        values = np.asarray(annotations[field_name])
        if values.ndim != 1:
            raise ValueError(f"CIFAR-N field {field_name!r} must be one-dimensional, got shape {values.shape}.")
        if len(values) != expected_count:
            raise ValueError(
                f"CIFAR-N field {field_name!r} has {len(values)} labels, but CIFAR has {expected_count} training images."
            )
        if not np.issubdtype(values.dtype, np.integer):
            raise ValueError(f"CIFAR-N field {field_name!r} must contain integer labels, got {values.dtype}.")
        if np.any(values < 0) or np.any(values >= num_classes):
            raise ValueError(f"CIFAR-N field {field_name!r} contains labels outside [0, {num_classes}).")
        result[field_name] = values.astype(np.int64, copy=False)
    return result


def verify_clean_labels(annotations, clean_labels):
    if not np.array_equal(annotations[CLEAN_LABEL_FIELD], clean_labels):
        raise ValueError(
            "CIFAR-N clean_label annotations do not match the CIFAR training labels in Python batch order."
        )
