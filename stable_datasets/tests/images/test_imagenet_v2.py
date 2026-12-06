"""ImageNetV2: class-folder parsing on a tiny fake copy of the real archive layout."""

import io
from collections import Counter

import numpy as np
import pytest
from PIL import Image

from stable_datasets.images import ImageNetV2
from stable_datasets.tests.images._contract import (
    assert_cache_reopens_offline,
    build_all,
    builder_instance,
    image_bytes,
    offline_kwargs,
    patch_download,
    write_tar,
)


BASE_URL = "https://huggingface.co/datasets/vaishaal/ImageNetV2/resolve/main"
TOP_DIR = "imagenetv2-matched-frequency-format-val"

# One image per class folder, so the label identifies the source file. Folder names are ImageNet-1K class indices.
SOURCE_IMAGES = {
    0: image_bytes("RGB", (16, 12), seed=0),
    1: image_bytes("L", (10, 14), seed=1),
    999: image_bytes("CMYK", (9, 7), seed=2),
}


def test_fake_build_labels_pixels_and_cache(tmp_path, monkeypatch):
    entries = {f"{TOP_DIR}/": None}
    for label, data in SOURCE_IMAGES.items():
        entries[f"{TOP_DIR}/{label}/"] = None
        entries[f"{TOP_DIR}/{label}/{label:04d}abcdef.jpeg"] = data
    # Like the real files: an uncompressed tar behind a .tar.gz name.
    archive_path = write_tar(tmp_path / "imagenetv2-matched-frequency.tar.gz", entries)
    requested = patch_download(monkeypatch, archive_path)
    ds = build_all(ImageNetV2(split="test", **offline_kwargs(tmp_path)))
    assert len(requested) == 1

    assert sorted(ds.column("label")) == [0, 1, 999]
    raw = ds.with_format("raw")
    assert {raw[i]["label"]: raw[i]["image"] for i in range(len(raw))}[0] == SOURCE_IMAGES[0], "RGB JPEG is unchanged"
    for i in range(len(ds)):
        sample = ds[i]
        expected = Image.open(io.BytesIO(SOURCE_IMAGES[sample["label"]])).convert("RGB")
        assert sample["image"].mode == "RGB"
        np.testing.assert_array_equal(np.asarray(sample["image"]), np.asarray(expected))

    assert_cache_reopens_offline(ImageNetV2, offline_kwargs(tmp_path), monkeypatch, splits=("test",))


@pytest.mark.parametrize("folder", ["n01440764", "1000", "-1"])
def test_unexpected_class_folder_raises(tmp_path, folder):
    archive_path = write_tar(tmp_path / "bad.tar.gz", {f"{TOP_DIR}/{folder}/img.jpeg": SOURCE_IMAGES[0]})
    with pytest.raises(ValueError, match="class folder"):
        list(builder_instance(ImageNetV2)._iter_examples(data_path=archive_path, split="test"))


@pytest.mark.parametrize(
    "config_name, archive",
    [
        ("matched-frequency", "imagenetv2-matched-frequency.tar.gz"),
        ("threshold-0.7", "imagenetv2-threshold0.7.tar.gz"),
        ("top-images", "imagenetv2-top-images.tar.gz"),
    ],
)
def test_config_selects_archive(config_name, archive):
    assets = builder_instance(ImageNetV2, config_name=config_name)._source()["assets"]
    assert list(assets) == ["test"] and assets["test"].url == f"{BASE_URL}/{archive}"


def test_unknown_config_raises():
    with pytest.raises(ValueError, match="Unknown config"):
        builder_instance(ImageNetV2, config_name="matched_frequency")


@pytest.mark.parametrize("config_name", ["matched-frequency", "threshold-0.7", "top-images"])
def test_imagenet_v2_real_dataset(config_name):
    ds = ImageNetV2(split="test", config_name=config_name)
    assert Counter(ds.column("label")) == dict.fromkeys(range(1000), 10)
    assert all(sample["image"].mode == "RGB" for sample in ds)
