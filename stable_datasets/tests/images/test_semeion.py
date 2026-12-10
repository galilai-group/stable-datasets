"""Semeion: parsing of a synthetic 1593-row data file, plus the real dataset."""

import numpy as np
import pytest

from stable_datasets.images import Semeion
from stable_datasets.tests.images._contract import assert_image_classification


def _make_row(index):
    """256 pixels (the binary row index in the first 11) followed by a 10-way one-hot label."""
    pixels = np.zeros(256, dtype=np.int32)
    for bit in range(11):
        pixels[bit] = (index >> bit) & 1
    labels = np.zeros(10, dtype=np.int32)
    labels[index % 10] = 1
    return " ".join(map(str, np.concatenate([pixels, labels])))


@pytest.fixture
def data_file(tmp_path):
    path = tmp_path / "semeion.data"
    path.write_text("\n".join(_make_row(index) for index in range(1593)) + "\n", encoding="ascii")
    return path


def _load_rows(path, split):
    return list(object.__new__(Semeion)._iter_examples(path, split=split))


def test_split_sizes_labels_and_pixels(data_file):
    train, test = _load_rows(data_file, "train"), _load_rows(data_file, "test")
    assert (len(train), len(test)) == (1274, 319)
    assert _load_rows(data_file, "train")[0][0] == train[0][0], "the split is reproducible"
    keys = [key for key, _ in train + test]
    assert len(keys) == len(set(keys))
    assert sorted(sample["label"] for _, sample in train + test) == sorted(index % 10 for index in range(1593))
    images = [np.asarray(sample["image"]) for _, sample in train + test]
    assert all(image.shape == (16, 16) and set(np.unique(image).tolist()) <= {0, 1, 255} for image in images)
    assert not {i.tobytes() for i in images[: len(train)]} & {i.tobytes() for i in images[len(train) :]}, (
        "no image appears in both splits"
    )


@pytest.mark.parametrize("shape", [(20, 266), (1593, 265), (1593, 267)])
def test_invalid_data_shape(tmp_path, shape):
    path = tmp_path / "invalid.data"
    np.savetxt(path, np.zeros(shape, dtype=np.float32), fmt="%.0f")
    with pytest.raises(ValueError, match="Unexpected Semeion shape"):
        _load_rows(path, "train")


def test_real_data():
    assert_image_classification(
        Semeion,
        {"train": 1274, "test": 319},
        num_classes=10,
        shape=(16, 16),
        mode="L",
        class_names=[str(i) for i in range(10)],
        all_classes=True,
    )
