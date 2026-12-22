"""ImageNet-Sketch: wnid folder parsing and RGB handling on a tiny zip with the layout of the real archive."""

import io
from collections import Counter

import numpy as np
import pytest
from PIL import Image

from stable_datasets.images import ImageNetSketch
from stable_datasets.images._imagenet_wnids import WNID_TO_IDX
from stable_datasets.tests.images._contract import (
    assert_cache_reopens_offline,
    build_all,
    builder_instance,
    image_bytes,
    offline_kwargs,
    patch_download,
    write_zip,
)


# One RGB JPEG that must pass through unchanged, and two files that need conversion.
RGB_JPEG = image_bytes("RGB", (16, 12), seed=0)
RGBA_PNG = image_bytes("RGBA", (10, 14), "PNG", seed=1)
GRAY_JPEG = image_bytes("L", (12, 8), seed=2)

# Written out of name order, to check that rows come out sorted by entry name.
FAKE_ENTRIES = {
    "sketch/n15075141/c.JPEG": GRAY_JPEG,
    "sketch/": None,
    "sketch/n01440764/": None,
    "sketch/n01440764/a.JPEG": RGB_JPEG,
    "sketch/n01443537/b.JPEG": RGBA_PNG,
}
EXPECTED_ROWS = [
    ("sketch/n01440764/a.JPEG", "n01440764", RGB_JPEG),
    ("sketch/n01443537/b.JPEG", "n01443537", RGBA_PNG),
    ("sketch/n15075141/c.JPEG", "n15075141", GRAY_JPEG),
]


def _keys(path):
    return [key for key, _ in builder_instance(ImageNetSketch)._iter_examples(data_path=path, split="test")]


def test_fake_build_labels_images_and_cache(tmp_path, monkeypatch):
    requested = patch_download(monkeypatch, write_zip(tmp_path / "ImageNet-Sketch.zip", FAKE_ENTRIES))
    ds = build_all(ImageNetSketch(split="test", **offline_kwargs(tmp_path)))
    (info,) = requested
    assert info.url == "https://huggingface.co/datasets/songweig/imagenet_sketch/resolve/main/data/ImageNet-Sketch.zip"

    assert len(ds) == len(EXPECTED_ROWS), "folder entries are skipped"
    labels = [ds[i]["label"] for i in range(len(ds))]
    assert labels == [WNID_TO_IDX[wnid] for _, wnid, _ in EXPECTED_ROWS]
    raw = ds.with_format("raw")
    assert raw[0]["image"] == RGB_JPEG, "an RGB JPEG is stored byte-identical"
    for i in (1, 2):
        assert Image.open(io.BytesIO(raw[i]["image"])).format == "PNG"
        expected = Image.open(io.BytesIO(EXPECTED_ROWS[i][2])).convert("RGB")
        assert ds[i]["image"].mode == "RGB"
        np.testing.assert_array_equal(np.asarray(ds[i]["image"]), np.asarray(expected))

    assert_cache_reopens_offline(ImageNetSketch, offline_kwargs(tmp_path), monkeypatch, splits=("test",))


def test_order_does_not_depend_on_archive_order(tmp_path):
    forward = write_zip(tmp_path / "forward.zip", FAKE_ENTRIES)
    backward = write_zip(tmp_path / "backward.zip", dict(reversed(FAKE_ENTRIES.items())))
    assert _keys(forward) == [entry for entry, _, _ in EXPECTED_ROWS] == _keys(backward)


def test_unknown_class_folder_raises(tmp_path):
    zip_path = write_zip(tmp_path / "bad.zip", {"sketch/n99999999/a.JPEG": RGB_JPEG})
    with pytest.raises(ValueError, match="sketch/n99999999/a.JPEG"):
        _keys(zip_path)


def test_imagenet_sketch_real_dataset():
    ds = ImageNetSketch(split="test")
    assert len(ds) == 50889  # the README says 50,000; the released archive has 50,889
    counts = Counter(ds.column("label"))
    assert set(counts) == set(range(1000)) and set(counts.values()) == {50, 51}
    assert all(ds[i]["image"].mode == "RGB" for i in range(0, len(ds), 500))
