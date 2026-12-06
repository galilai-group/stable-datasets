from pathlib import Path

import numpy as np
import pytest

from stable_datasets.core import utils
from stable_datasets.images import CIFAR10_2
from stable_datasets.tests.images._contract import (
    assert_cache_reopens_offline,
    assert_image_classification,
    offline_kwargs,
)


CIFAR10_CLASSES = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]


def test_cifar10_2_public_release():
    for split, size in [("train", 10000), ("test", 2000)]:
        per_class = size // 10

        def balanced(dataset, sample, per_class=per_class):
            assert np.array_equal(np.bincount(dataset.column("label"), minlength=10), [per_class] * 10)

        assert_image_classification(
            CIFAR10_2, {split: size}, shape=(32, 32, 3), num_classes=10, class_names=CIFAR10_CLASSES, extra=balanced
        )


def test_cifar10_2_reopens_cache_without_downloading(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    train_images = np.arange(4 * 32 * 32 * 3, dtype=np.uint8).reshape(4, 32, 32, 3)
    test_images = np.full((2, 32, 32, 3), 42, dtype=np.uint8)
    train_path, test_path = tmp_path / "train.npz", tmp_path / "test.npz"
    np.savez(train_path, images=train_images, labels=np.array([0, 1, 2, 3]))
    np.savez(test_path, images=test_images, labels=np.array([0, 9]))
    monkeypatch.setattr(utils, "bulk_download", lambda *args, **kwargs: [train_path, test_path])
    built = CIFAR10_2(split=None, **offline_kwargs(tmp_path))
    for index, label in enumerate([0, 1, 2, 3]):
        np.testing.assert_array_equal(np.asarray(built["train"][index]["image"]), train_images[index])
        assert built["train"][index]["label"] == label
    assert [built["test"][i]["label"] for i in range(2)] == [0, 9]
    assert_cache_reopens_offline(CIFAR10_2, offline_kwargs(tmp_path), monkeypatch, splits=("train", "test"))


@pytest.mark.parametrize("missing", ["images", "labels"])
def test_cifar10_2_rejects_missing_required_arrays(tmp_path: Path, missing: str):
    arrays = {"images": np.zeros((1, 32, 32, 3), dtype=np.uint8), "labels": np.array([0])}
    del arrays[missing]
    path = tmp_path / "invalid.npz"
    np.savez(path, **arrays)

    instance = object.__new__(CIFAR10_2)
    with pytest.raises(ValueError, match="must contain 'images' and 'labels'"):
        list(instance._iter_examples(path, "test"))


@pytest.mark.parametrize(
    "images, labels, message",
    [
        (np.zeros((2, 32, 32, 3), dtype=np.float32), np.array([0, 1]), "uint8"),
        (np.zeros((2, 32, 32, 3), dtype=np.uint8), np.array([0, 10]), "labels must be in"),
    ],
    ids=["pixel-dtype", "label-range"],
)
def test_cifar10_2_rejects_invalid_arrays(tmp_path: Path, images: np.ndarray, labels: np.ndarray, message: str):
    path = tmp_path / "invalid.npz"
    np.savez(path, images=images, labels=labels)

    instance = object.__new__(CIFAR10_2)
    with pytest.raises(ValueError, match=message):
        list(instance._iter_examples(path, "test"))
