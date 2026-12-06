"""Shared checks for the image-classification download tests.

Every ``test_<dataset>.py`` that downloads a real dataset states only what is specific to it (split sizes, image
shape, class count) and leaves the rest of the contract to :func:`assert_image_classification`.
"""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from stable_datasets import StableDataset, StableDatasetDict


def assert_pil_image(image, *, shape=None, channels=None, mode=None, size=None):
    """Check ``image`` is an 8-bit PIL image. ``shape`` is the exact numpy shape, ``channels`` the number of
    colour channels of an (H, W, C) image, ``mode`` the PIL mode and ``size`` the PIL (width, height)."""
    assert isinstance(image, Image.Image), f"Expected a PIL image, got {type(image)}."
    pixels = np.asarray(image)
    assert pixels.dtype == np.uint8, f"Expected uint8 pixels, got {pixels.dtype}."
    if shape is not None:
        assert pixels.shape == tuple(shape), f"Expected image shape {tuple(shape)}, got {pixels.shape}."
    if channels is not None:
        assert pixels.ndim == 3 and pixels.shape[2] == channels, f"Expected {channels} channels, got {pixels.shape}."
    if mode is not None:
        assert image.mode == mode, f"Expected mode {mode}, got {image.mode}."
    if size is not None:
        assert image.size == tuple(size), f"Expected image size {tuple(size)}, got {image.size}."


def assert_class_label(label, num_classes):
    assert isinstance(label, int | np.integer), f"Label should be an integer, got {type(label)}."
    assert 0 <= label < num_classes, f"Label should be in [0, {num_classes}), got {label}."


def assert_image_classification(
    cls,
    splits,
    *,
    num_classes=None,
    shape=None,
    channels=None,
    mode=None,
    size=None,
    keys=("image", "label"),
    class_names=None,
    min_distinct_labels=None,
    extra=None,
    load_kwargs=None,
):
    """Download ``cls`` and check each split in ``splits`` (``{name: expected_size}``; a size of ``None`` only
    requires the split to be non-empty), then validate the first sample of the first split.

    ``extra(first_split_dataset, first_sample)`` runs the dataset-specific checks that remain.
    """
    load_kwargs = load_kwargs or {}
    datasets = {name: cls(split=name, **load_kwargs) for name in splits}
    for name, expected in splits.items():
        if expected is None:
            assert len(datasets[name]) > 0, f"Expected a non-empty {name} split."
        else:
            assert len(datasets[name]) == expected, f"Expected {expected} {name} samples, got {len(datasets[name])}."
        assert set(datasets[name][0]) == set(keys), f"{name}: expected keys {set(keys)}, got {set(datasets[name][0])}."

    dataset = datasets[next(iter(splits))]
    sample = dataset[0]
    assert_pil_image(sample["image"], shape=shape, channels=channels, mode=mode, size=size)
    if num_classes is not None:
        assert_class_label(sample["label"], num_classes)
    if class_names is not None:
        assert dataset.info.features["label"].names == list(class_names)
    if min_distinct_labels is not None:
        step = max(len(dataset) // 10, 1)
        distinct = {dataset[i]["label"] for i in range(0, len(dataset), step)}
        assert len(distinct) >= min_distinct_labels, f"Expected {min_distinct_labels}+ classes, got {distinct}."
    if extra is not None:
        extra(dataset, sample)


def assert_dsprites_factors(dataset, sample):
    """The six dSprites factor indices and values, shared by every dSprites variant."""
    classes, values = sample["label"], sample["label_values"]
    assert len(classes) == 6 and len(values) == 6
    assert [sample[name] for name in ("color", "shape", "scale", "orientation", "posX", "posY")] == classes
    assert [0 <= c < n for c, n in zip(classes, (1, 3, 6, 40, 32, 32))] == [True] * 6
    assert sample["colorValue"] == 1.0
    assert sample["shapeValue"] in (1.0, 2.0, 3.0)
    assert 0.5 <= sample["scaleValue"] <= 1
    assert 0 <= sample["orientationValue"] <= 2 * np.pi
    assert 0 <= sample["posXValue"] <= 1 and 0 <= sample["posYValue"] <= 1


SPLIT_KWARGS = [{}, {"split": None}, {"split": "train"}]
UNKNOWN_SPLITS = ["test", "validation", "archive"]


def assert_single_train_split_contract(cls, cache_kwargs, expected_len, split_kwargs):
    """A train-only builder returns a ``StableDatasetDict`` for no/``None`` split and a ``StableDataset`` for ``train``."""
    result = cls(**cache_kwargs, **split_kwargs)
    if split_kwargs.get("split") is None:
        assert isinstance(result, StableDatasetDict)
        assert set(result) == {"train"}
        result = result["train"]
    assert isinstance(result, StableDataset)
    assert len(result) == expected_len


def assert_unknown_split_rejected(cls, split, cache_kwargs):
    """With a warm cache, an unknown split gets the base class error and never touches the raw archive."""
    with pytest.raises(ValueError, match=f"Split '{split}' not found. Available: \\['train'\\]"):
        cls(split=split, **cache_kwargs)
