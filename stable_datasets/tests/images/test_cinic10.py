import numpy as np

from stable_datasets.images import CINIC10
from stable_datasets.tests.images._contract import image_bytes, offline_kwargs, patch_download, write_tar


def _write_synthetic_archive(path):
    """Write a tiny archive with the CINIC-10 layout, including a top-level file the builder must skip."""
    return write_tar(
        path,
        {
            "README.md": b"not an image",
            "train/airplane/cifar10-train-1.png": image_bytes("RGB", (32, 32), "PNG", color=(255, 0, 0)),
            "train/airplane/n02691156_1.png": image_bytes("RGB", (32, 32), "PNG", color=(0, 255, 0)),
            "train/truck/n04467665_2.png": image_bytes("L", (32, 32), "PNG", color=128),  # grayscale ImageNet image
            "valid/cat/cifar10-test-7.png": image_bytes("RGB", (32, 32), "PNG", color=(0, 0, 255)),
            "test/ship/n04147183_3.png": image_bytes("RGB", (32, 32), "PNG", color=(9, 9, 9)),
            "test/ship/cifar10-test-8.png": image_bytes("RGB", (32, 32), "PNG", color=(8, 8, 8)),
        },
        "w:gz",
    )


def test_cinic10_parses_archive_layout(tmp_path, monkeypatch):
    patch_download(monkeypatch, _write_synthetic_archive(tmp_path / "CINIC-10.tar.gz"))

    ds = CINIC10(**offline_kwargs(tmp_path))
    assert {name: len(split) for name, split in ds.items()} == {"train": 3, "validation": 1, "test": 2}

    train = ds["train"]
    names = train.features["label"].names
    rows = sorted((names[train[i]["label"]], train[i]["origin"], train[i]["image"].mode) for i in range(len(train)))
    assert rows == [("airplane", 0, "RGB"), ("airplane", 1, "RGB"), ("truck", 1, "RGB")]

    # The grayscale source image is stored as a 3-channel image with the same gray value.
    truck = next(train[i] for i in range(len(train)) if names[train[i]["label"]] == "truck")
    assert np.array(truck["image"]).shape == (32, 32, 3)
    assert np.unique(np.array(truck["image"])).tolist() == [128]

    validation = ds["validation"]
    assert validation.features["label"].names[validation[0]["label"]] == "cat"
    assert validation[0]["origin"] == 0
    assert sorted(ds["test"][i]["origin"] for i in range(2)) == [0, 1]


def test_cinic10_dataset():
    train = CINIC10(split="train")
    assert len(train) == 90000, f"Expected 90000 training samples, got {len(train)}."

    sample = train[0]
    assert set(sample.keys()) == {"image", "label", "origin"}
    assert np.array(sample["image"]).shape == (32, 32, 3)
    assert train.features["origin"].names == ["cifar10", "imagenet"]

    # Every split has 9,000 images per class, 20,000 from CIFAR-10 and 70,000 from ImageNet.
    for split in ("train", "validation", "test"):
        ds = CINIC10(split=split)
        assert ds.num_rows == 90000, f"{split}: expected 90000 rows, got {ds.num_rows}"
        labels = ds.column("label")
        origins = ds.column("origin")
        assert np.bincount(labels, minlength=10).tolist() == [9000] * 10, split
        assert np.bincount(origins, minlength=2).tolist() == [20000, 70000], split
