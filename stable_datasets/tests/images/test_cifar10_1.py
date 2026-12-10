from pathlib import Path

import numpy as np
import pytest

from stable_datasets.images import CIFAR10_1
from stable_datasets.tests.images._contract import (
    assert_cache_reopens_offline,
    assert_image_classification,
    offline_kwargs,
    patch_download,
)


DOWNLOAD = "stable_datasets.images.cifar10_1.bulk_download"
CIFAR10_CLASSES = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]


def test_cifar10_1_public_release():
    def balanced(dataset, sample):
        assert np.array_equal(np.bincount(dataset.column("label"), minlength=10), [200] * 10)

    assert_image_classification(
        CIFAR10_1, {"test": 2000}, shape=(32, 32, 3), num_classes=10, class_names=CIFAR10_CLASSES, extra=balanced
    )


def test_cifar10_1_reopens_cache_without_downloading(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    images = np.arange(3 * 32 * 32 * 3, dtype=np.uint8).reshape(3, 32, 32, 3)
    labels = [0, 4, 9]
    images_path, labels_path = tmp_path / "images.npy", tmp_path / "labels.npy"
    np.save(images_path, images)
    np.save(labels_path, np.array(labels))
    patch_download(monkeypatch, [images_path, labels_path], target=DOWNLOAD)
    built = CIFAR10_1(split=None, **offline_kwargs(tmp_path))["test"]
    for index, label in enumerate(labels):
        np.testing.assert_array_equal(np.asarray(built[index]["image"]), images[index])
        assert built[index]["label"] == label
    assert_cache_reopens_offline(
        CIFAR10_1, offline_kwargs(tmp_path), monkeypatch, splits=("test",), unknown="train", forbid=[DOWNLOAD]
    )


@pytest.mark.parametrize(
    "images, labels, message",
    [
        (np.zeros((2, 32, 32), dtype=np.uint8), np.array([0, 1]), "shape"),
        (np.zeros((2, 31, 32, 3), dtype=np.uint8), np.array([0, 1]), "shape"),
        (np.zeros((2, 32, 32, 3), dtype=np.float32), np.array([0, 1]), "uint8"),
        (np.zeros((2, 32, 32, 3), dtype=np.uint8), np.array([[0], [1]]), "one-dimensional"),
        (np.zeros((2, 32, 32, 3), dtype=np.uint8), np.array([0]), "matching the image count"),
        (np.zeros((2, 32, 32, 3), dtype=np.uint8), np.array([0.0, 1.0]), "integers"),
        (np.zeros((2, 32, 32, 3), dtype=np.uint8), np.array([-1, 1]), "labels must be in"),
        (np.zeros((2, 32, 32, 3), dtype=np.uint8), np.array([0, 10]), "labels must be in"),
    ],
    ids=[
        "image-rank",
        "image-shape",
        "pixel-dtype",
        "label-rank",
        "label-count",
        "label-dtype",
        "negative-label",
        "label-10",
    ],
)
def test_cifar10_1_rejects_invalid_arrays(tmp_path: Path, images: np.ndarray, labels: np.ndarray, message: str):
    images_path = tmp_path / "images.npy"
    labels_path = tmp_path / "labels.npy"
    np.save(images_path, images)
    np.save(labels_path, labels)

    instance = object.__new__(CIFAR10_1)
    with pytest.raises(ValueError, match=message):
        list(instance._iter_examples(images_path, labels_path))
