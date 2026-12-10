import io
from collections import Counter

import numpy as np
import pytest
from PIL import Image

from stable_datasets.images import MNISTM
from stable_datasets.tests.images._contract import (
    assert_image_classification,
    offline_kwargs,
    patch_download,
    write_tar,
)


# Synthetic mnist_m.tar.gz files with the layout of the original release.


def _fake_split(n, seed):
    rng = np.random.default_rng(seed)
    images = rng.integers(0, 256, size=(n, 32, 32, 3), dtype=np.uint8)
    return images, rng.integers(0, 10, size=(n,)).tolist()


def _png(array):
    buffer = io.BytesIO()
    Image.fromarray(array).save(buffer, format="PNG")
    return buffer.getvalue()


def _write_fake_release(path, splits, labels_text=None, extra_files=None):
    """Write a fake mnist_m.tar.gz from ``{split: (images, labels)}``; ``labels_text`` overrides a split's labels file."""
    labels_text = labels_text or {}
    entries = {"mnist_m/": None}
    for split, (images, labels) in splits.items():
        names = [f"{i:08d}.png" for i in range(len(labels))]
        entries[f"mnist_m/mnist_m_{split}_labels.txt"] = labels_text.get(
            split, "".join(f"{n} {y}\n" for n, y in zip(names, labels))
        ).encode()
        entries[f"mnist_m/mnist_m_{split}/"] = None
        entries.update({f"mnist_m/mnist_m_{split}/{n}": _png(image) for n, image in zip(names, images)})
    entries.update(extra_files or {})
    return write_tar(path, entries, "w:gz")


def test_fake_round_trip_and_archive_spec(tmp_path, monkeypatch):
    splits = {"train": _fake_split(12, seed=0), "test": _fake_split(5, seed=1)}
    junk = {"mnist_m/mnist_m_train/._00000000.png": b"resource fork", "mnist_m/README": b"not an image"}
    archive = _write_fake_release(tmp_path / "mnist_m.tar.gz", splits, extra_files=junk)
    requested = patch_download(monkeypatch, archive)
    ds = MNISTM(split=None, **offline_kwargs(tmp_path))

    (info,) = requested
    assert info.filename == "mnist_m.tar.gz"
    assert info.checksum == "sha256:022d6584383f38fce6f53ca1387dcac9a51986cee5e4d231544546ec103501a6"
    for split, (images, labels) in splits.items():
        assert len(ds[split]) == len(labels)
        for i, label in enumerate(labels):
            sample = ds[split][i]
            assert sample["image"].mode == "RGB" and sample["label"] == label
            np.testing.assert_array_equal(np.asarray(sample["image"]), images[i])


def _read(tmp_path, splits, split="test", **kwargs):
    path = _write_fake_release(tmp_path / "mnist_m.tar.gz", splits, **kwargs)
    return MNISTM._read_split(path, split)


@pytest.mark.parametrize(
    "labels_text",
    ["00000000.png 0\n00000001.png 1\n", "00000000.png 0\n00000001.png 1\n00000002.png 2\n00000003.png 3\n"],
    ids=["unlabeled-image", "missing-image"],
)
def test_rejects_labels_not_matching_images(tmp_path, labels_text):
    with pytest.raises(ValueError, match="must match one to one"):
        _read(tmp_path, {"test": _fake_split(3, seed=0)}, labels_text={"test": labels_text})


@pytest.mark.parametrize("label", ["10", "-1", "x"])
def test_rejects_invalid_labels(tmp_path, label):
    with pytest.raises(ValueError, match="Invalid label"):
        _read(tmp_path, {"test": _fake_split(1, seed=0)}, labels_text={"test": f"00000000.png {label}\n"})


def test_rejects_missing_labels_file(tmp_path):
    with pytest.raises(ValueError, match="mnist_m_test_labels.txt not found"):
        _read(tmp_path, {"train": _fake_split(1, seed=0)})


@pytest.mark.parametrize(
    "image", [np.zeros((32, 32), dtype=np.uint8), np.zeros((28, 28, 3), dtype=np.uint8)], ids=["grayscale", "28x28"]
)
def test_rejects_unexpected_images(tmp_path, monkeypatch, image):
    splits = {"train": ([image], [0]), "test": ([image], [0])}
    patch_download(monkeypatch, _write_fake_release(tmp_path / "mnist_m.tar.gz", splits))
    with pytest.raises(ValueError, match="Expected a 32x32 RGB image"):
        MNISTM(split=None, **offline_kwargs(tmp_path))


def test_mnist_m_dataset():
    def per_class_counts(dataset, sample):
        assert Counter(dataset.column("label")) == {
            0: 5825, 1: 6640, 2: 5853, 3: 6028, 4: 5746, 5: 5331, 6: 5812, 7: 6158, 8: 5757, 9: 5851
        }  # fmt: skip

    assert_image_classification(
        MNISTM,
        {"train": 59001, "test": 9001},
        num_classes=10,
        shape=(32, 32, 3),
        class_names=[str(i) for i in range(10)],
        extra=per_class_counts,
    )
