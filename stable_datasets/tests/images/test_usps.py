"""USPS: LIBSVM parsing of tiny local BZ2 files, plus the real dataset."""

import bz2

import numpy as np
import pytest

from stable_datasets.images import USPS
from stable_datasets.tests.images._contract import (
    assert_cache_reopens_offline,
    assert_image_classification,
    builder_instance,
    offline_kwargs,
    patch_download,
)


def _write_bz2(path, text):
    with bz2.open(path, "wt", encoding="ascii") as stream:
        stream.write(text)
    return path


def _dense_row(label, values):
    return str(label) + " " + " ".join(f"{index}:{value}" for index, value in enumerate(values, start=1)) + "\n"


def _rows(path):
    return list(builder_instance(USPS)._iter_examples(path, "train"))


FIRST_IMAGE = np.zeros((16, 16), dtype=np.uint8)
FIRST_IMAGE[0, :4] = [0, 127, 255, 191]  # -1, 0, 1, 0.5 scaled to 0..255


@pytest.fixture
def archives(tmp_path):
    train = _write_bz2(tmp_path / "usps.bz2", _dense_row(1, [-1, 0, 1, 0.5] + [-1] * 252) + _dense_row(10, [1] * 256))
    test = _write_bz2(tmp_path / "usps.t.bz2", _dense_row(5, [0] * 256))
    return train, test


def test_dense_samples(archives):
    rows = _rows(archives[0])
    assert [key for key, _ in rows] == [0, 1]
    assert [sample["label"] for _, sample in rows] == [0, 9]
    np.testing.assert_array_equal(rows[0][1]["image"], FIRST_IMAGE)
    np.testing.assert_array_equal(rows[1][1]["image"], np.full((16, 16), 255, dtype=np.uint8))


def test_sparse_and_unordered_features(tmp_path):
    ((_, sample),) = _rows(_write_bz2(tmp_path / "sparse.bz2", "2 256:1 17:-1 1:0.5\n"))
    assert sample["label"] == 1
    # Omitted LIBSVM features are zero before scaling (127 after scaling).
    expected = np.full((16, 16), 127, dtype=np.uint8)
    expected[0, 0], expected[1, 0], expected[15, 15] = 191, 0, 255
    np.testing.assert_array_equal(sample["image"], expected)


def test_label_mapping(tmp_path):
    path = _write_bz2(tmp_path / "labels.bz2", "".join(f"{label} 1:-1\n" for label in range(1, 11)))
    assert [sample["label"] for _, sample in _rows(path)] == list(range(10))


@pytest.mark.parametrize(
    "bad_row",
    ["0 1:0", "11 1:0", "x 1:0", "1 0:0", "1 257:0", "1 1:0 1:1", "1 1:nan", "1 1:1.01", "1 1", "1 x:0", ""],
)
def test_invalid_samples(tmp_path, bad_row):
    # The error is on line 2, to verify the diagnostic identifies its location.
    path = _write_bz2(tmp_path / "bad.bz2", "1 1:0\n" + bad_row + "\n")
    with pytest.raises(ValueError, match="Invalid USPS sample at line 2"):
        _rows(path)


def test_loading_and_cache_reuse(archives, tmp_path, monkeypatch):
    requested = patch_download(monkeypatch, list(archives))
    datasets = USPS(**offline_kwargs(tmp_path))
    assert len(requested) == 2
    assert [len(datasets["train"]), len(datasets["test"])] == [2, 1]
    assert [datasets["train"][i]["label"] for i in range(2)] == [0, 9] and datasets["test"][0]["label"] == 4
    np.testing.assert_array_equal(np.asarray(datasets["train"][0]["image"]), FIRST_IMAGE)
    assert_cache_reopens_offline(USPS, offline_kwargs(tmp_path), monkeypatch, splits=("train", "test"))


def test_usps_real_data():
    assert_image_classification(
        USPS,
        {"train": 7291, "test": 2007},
        num_classes=10,
        shape=(16, 16),
        mode="L",
        class_names=[str(i) for i in range(10)],
        all_classes=True,
    )
