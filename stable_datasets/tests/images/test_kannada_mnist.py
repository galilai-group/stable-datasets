import gzip
import struct

import numpy as np
import pytest

from stable_datasets.images import KannadaMNIST
from stable_datasets.tests.images._contract import (
    assert_cache_reopens_offline,
    assert_image_classification,
    offline_kwargs,
    patch_download,
)


DOWNLOAD = "stable_datasets.images._idx.bulk_download"


def _idx_pair(tmp_path, images=None, labels=None):
    if images is None:
        images = struct.pack(">IIII", 2051, 2, 28, 28) + bytes([17]) * 784 + bytes([219]) * 784
    if labels is None:
        labels = struct.pack(">II", 2049, 2) + bytes([3, 9])
    tmp_path.mkdir(parents=True, exist_ok=True)
    paths = [tmp_path / "images.gz", tmp_path / "labels.gz"]
    for path, data in zip(paths, [images, labels]):
        with gzip.open(path, "wb") as stream:
            stream.write(data)
    return paths


def test_idx_pixels_and_labels(tmp_path):
    images, labels = _idx_pair(tmp_path)
    builder = object.__new__(KannadaMNIST)
    rows = list(builder._iter_examples(images, labels, "train"))
    assert [key for key, _ in rows] == [0, 1]
    assert [row["label"] for _, row in rows] == [3, 9]
    assert np.all(rows[0][1]["image"] == 17)
    assert np.all(rows[1][1]["image"] == 219)
    assert rows[0][1]["image"].dtype == np.uint8
    assert rows[0][1]["image"].shape == (28, 28)


@pytest.mark.parametrize(
    ("images", "labels", "message"),
    [
        (b"bad", None, "header"),
        (struct.pack(">IIII", 2051, 0, 28, 28), struct.pack(">II", 2049, 0), "nonzero"),
        (None, b"bad", "header"),
        (struct.pack(">IIII", 0, 2, 28, 28) + bytes(1568), None, "magic"),
        (struct.pack(">IIII", 2051, 2, 27, 28) + bytes(1512), None, "dimensions"),
        (None, struct.pack(">II", 0, 2) + bytes(2), "magic"),
        (None, struct.pack(">II", 2049, 1) + bytes(1), "counts"),
        (struct.pack(">IIII", 2051, 2, 28, 28) + bytes(1567), None, "length"),
        (None, struct.pack(">II", 2049, 2) + bytes(3), "length"),
        (None, struct.pack(">II", 2049, 2) + bytes([0, 10]), "digits"),
    ],
)
def test_invalid_idx(tmp_path, images, labels, message):
    paths = _idx_pair(tmp_path, images, labels)
    with pytest.raises(ValueError, match=message):
        list(object.__new__(KannadaMNIST)._iter_examples(*paths, "train"))


def test_cache_roundtrip(tmp_path, monkeypatch):
    images, labels = _idx_pair(tmp_path / "train")
    test_images, test_labels = _idx_pair(
        tmp_path / "test",
        images=struct.pack(">IIII", 2051, 2, 28, 28) + bytes([41]) * 784 + bytes([72]) * 784,
        labels=struct.pack(">II", 2049, 2) + bytes([1, 2]),
    )
    requested = patch_download(monkeypatch, [images, labels, test_images, test_labels], target=DOWNLOAD)
    ds = KannadaMNIST(**offline_kwargs(tmp_path))
    assert len(requested) == 4
    assert [ds["train"][i]["label"] for i in range(2)] == [3, 9]
    assert [ds["test"][i]["label"] for i in range(2)] == [1, 2]
    assert np.all(np.array(ds["test"][1]["image"]) == 72)
    assert_cache_reopens_offline(
        KannadaMNIST, offline_kwargs(tmp_path), monkeypatch, splits=("train", "test"), forbid=[DOWNLOAD]
    )


def test_official_splits():
    def per_class(size):
        def check(dataset, sample):
            assert np.array_equal(np.bincount(dataset.column("label"), minlength=10), np.full(10, size // 10))

        return check

    assert_image_classification(
        KannadaMNIST, {"train": 60000}, num_classes=10, shape=(28, 28), mode="L", extra=per_class(60000)
    )
    assert_image_classification(
        KannadaMNIST, {"test": 10000}, num_classes=10, shape=(28, 28), mode="L", extra=per_class(10000)
    )


def test_unknown_split_is_rejected(tmp_path):
    paths = _idx_pair(tmp_path)
    with pytest.raises(ValueError, match="Unknown Kannada-MNIST split"):
        list(object.__new__(KannadaMNIST)._iter_examples(*paths, "validation"))
