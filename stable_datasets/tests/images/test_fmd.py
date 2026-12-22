"""FMD: image/mask pairing and archive validation on a fake release, plus the public download."""

import hashlib
import io
import zipfile
from collections import Counter

import numpy as np
import pytest
from PIL import Image as PILImage

from stable_datasets import StableDataset, StableDatasetDict
from stable_datasets.images import FMD, fmd
from stable_datasets.images.fmd import FMD_CLASS_NAMES
from stable_datasets.tests.images._contract import (
    assert_cache_reopens_offline,
    assert_unbuilt,
    build_all,
    forbid_download,
    image_bytes,
    offline_kwargs,
    patch_download,
    write_zip,
)


def _encoded(pixels):
    buffer = io.BytesIO()
    PILImage.fromarray(pixels).save(buffer, format="JPEG", quality=93, subsampling=0)
    data = buffer.getvalue()
    with PILImage.open(io.BytesIO(data)) as decoded:
        return data, (decoded.mode, np.array(decoded))


@pytest.fixture
def release(tmp_path):
    ids = ["fabric/Same.jpg", "foliage/Same.jpg", "water/space name.JPG", "wood/Binary.jpg"]
    pixels = np.arange(3 * 5 * 3, dtype=np.uint8).reshape(3, 5, 3) * 5
    gray = np.arange(15, dtype=np.uint8).reshape(3, 5) * 13
    masks = [gray, pixels, np.full((3, 5, 3), 255, dtype=np.uint8), np.full((3, 5), 255, dtype=np.uint8)]
    entries = [("image/", b""), ("mask/", b""), ("image/fabric/", b"")]
    expected = {}
    for index, image_id in enumerate(ids):
        photo, image_expected = _encoded(pixels + index * 7)
        mask, mask_expected = _encoded(masks[index])
        expected[image_id] = {"image": image_expected, "mask": mask_expected}
        entries.extend([("image/" + image_id, photo), ("mask/" + image_id, mask)])
    # Invalid image bytes here must never be decoded or counted as photos.
    entries.extend(
        (name, b"ancillary")
        for name in (
            "image/fabric/normalizeImage.m",
            "image/foliage/Thumbs.db",
            "image/.DS_Store",
            "__MACOSX/image/fabric/._Same.jpg",
            "thumbnails/fabric/Same.jpg",
        )
    )
    path = write_zip(tmp_path / "FMD.zip", entries)
    return path, entries, expected


def _load(monkeypatch, tmp_path, archive_path, *, split="train"):
    patch_download(monkeypatch, archive_path)
    return build_all(FMD(split=split, **offline_kwargs(tmp_path)))


def test_pairs_keep_original_pixels_modes_and_labels(monkeypatch, tmp_path, release):
    archive_path, _, expected = release
    dataset = _load(monkeypatch, tmp_path, archive_path)
    assert [row["image_id"] for row in dataset] == sorted(expected)
    for row in dataset:
        assert set(row) == {"image", "label", "image_id", "mask"}
        assert row["label"] == FMD_CLASS_NAMES.index(row["image_id"].split("/")[0])
        mode, pixels = expected[row["image_id"]]["image"]
        assert row["image"].mode == mode and row["image"].size == (5, 3)
        np.testing.assert_array_equal(np.array(row["image"]), pixels)
        np.testing.assert_array_equal(row["mask"], expected[row["image_id"]]["mask"][1])
    assert dataset[0]["mask"].ndim == 2 and dataset[1]["mask"].shape == (3, 5, 3)


def test_warm_cache_and_unknown_splits(monkeypatch, tmp_path, release):
    _load(monkeypatch, tmp_path, release[0])
    assert_cache_reopens_offline(FMD, offline_kwargs(tmp_path), monkeypatch, forbid=[(fmd.zipfile, "ZipFile")])


@pytest.mark.parametrize(
    ("name", "message"),
    [
        ("../image/fabric/extra.jpg", "unsafe path"),
        ("/image/fabric/extra.jpg", "unsafe path"),
        ("image\\fabric\\extra.jpg", "unsafe path"),
        ("image/unknown/extra.jpg", "unknown class"),
        ("image/Fabric/extra.jpg", "unknown class"),
        ("mask/fabric/nested/extra.jpg", "expected mask/class/image.jpg"),
        ("image/fabric/extra.png", "expected image/class/image.jpg"),
    ],
)
def test_bad_archive_paths(monkeypatch, tmp_path, release, name, message):
    archive_path, entries, _ = release
    write_zip(archive_path, entries + [(name, b"invalid")])
    with pytest.raises(ValueError, match=message):
        _load(monkeypatch, tmp_path, archive_path)
    assert_unbuilt(tmp_path)


def test_symlink_entry_fails(monkeypatch, tmp_path, release):
    archive_path, entries, _ = release
    member = zipfile.ZipInfo("image/fabric/link.jpg")
    member.create_system = 3
    member.external_attr = (0o120000 | 0o644) << 16
    write_zip(archive_path, entries + [(member, b"somewhere")])
    with pytest.raises(ValueError, match="links and special entries"):
        _load(monkeypatch, tmp_path, archive_path)


@pytest.mark.parametrize("root", ["image", "mask"])
def test_duplicate_archive_member_fails(monkeypatch, tmp_path, release, root):
    archive_path, entries, _ = release
    with pytest.warns(UserWarning, match="Duplicate name"):
        write_zip(archive_path, entries + [(root + "/fabric/Same.jpg", b"duplicate")])
    with pytest.raises(ValueError, match="duplicate member"):
        _load(monkeypatch, tmp_path, archive_path)


@pytest.mark.parametrize("missing_root", ["image", "mask"])
def test_pairing_requires_same_id(monkeypatch, tmp_path, release, missing_root):
    archive_path, entries, _ = release
    write_zip(archive_path, [(name, data) for name, data in entries if name != missing_root + "/fabric/Same.jpg"])
    error, message = (
        (FileNotFoundError, "missing masks") if missing_root == "mask" else (ValueError, "matching photos")
    )
    with pytest.raises(error, match=message):
        _load(monkeypatch, tmp_path, archive_path)


def test_mask_filename_case_is_not_normalized(monkeypatch, tmp_path, release):
    archive_path, entries, _ = release
    write_zip(archive_path, [("mask/fabric/same.jpg" if n == "mask/fabric/Same.jpg" else n, d) for n, d in entries])
    with pytest.raises(FileNotFoundError, match="fabric/Same.jpg"):
        _load(monkeypatch, tmp_path, archive_path)


def _replace(entries, name, data):
    return [(n, data if n == name else d) for n, d in entries]


@pytest.mark.parametrize("root", ["image", "mask"])
def test_corrupt_photo_or_mask_fails(monkeypatch, tmp_path, release, root):
    archive_path, entries, _ = release
    write_zip(archive_path, _replace(entries, root + "/fabric/Same.jpg", b"broken"))
    with pytest.raises(ValueError, match=f"cannot decode {root}"):
        _load(monkeypatch, tmp_path, archive_path)
    assert_unbuilt(tmp_path)


def test_mask_size_mismatch_fails_without_resize(monkeypatch, tmp_path, release):
    archive_path, entries, _ = release
    write_zip(archive_path, _replace(entries, "mask/fabric/Same.jpg", _encoded(np.zeros((4, 5), dtype=np.uint8))[0]))
    with pytest.raises(ValueError, match="image/mask size mismatch"):
        _load(monkeypatch, tmp_path, archive_path)


@pytest.mark.parametrize("mode", ["P", "RGBA", "1"])
def test_unsupported_mask_modes_fail_without_conversion(monkeypatch, tmp_path, release, mode):
    archive_path, entries, _ = release
    write_zip(archive_path, _replace(entries, "mask/fabric/Same.jpg", image_bytes(mode, (5, 3), "PNG")))
    with pytest.raises(ValueError, match="unsupported mask mode"):
        _load(monkeypatch, tmp_path, archive_path)


def test_grayscale_photo_converts_to_rgb_but_mask_stays_l(monkeypatch, tmp_path, release):
    archive_path, entries, _ = release
    photo, (_, pixels) = _encoded(np.arange(15, dtype=np.uint8).reshape(3, 5) * 13)
    write_zip(archive_path, _replace(entries, "image/fabric/Same.jpg", photo))
    dataset = _load(monkeypatch, tmp_path, archive_path)
    assert dataset[0]["image"].mode == "RGB" and dataset[0]["mask"].ndim == 2
    np.testing.assert_array_equal(np.array(dataset[0]["image"]), np.repeat(pixels[:, :, None], 3, axis=2))


def test_empty_archive_has_no_silent_empty_dataset(monkeypatch, tmp_path):
    archive_path = write_zip(tmp_path / "FMD.zip", [("thumbnails/example.jpg", b"ignored")])
    with pytest.raises(ValueError, match="contains no photos"):
        _load(monkeypatch, tmp_path, archive_path)


def test_fmd_public_release(monkeypatch, tmp_path):
    """Download the public release through the builder and check every record."""
    download_dir = tmp_path / "downloads"
    processed_cache_dir = tmp_path / "processed"
    assert not download_dir.exists() and not processed_cache_dir.exists()
    datasets = FMD(processed_cache_dir=processed_cache_dir, download_dir=download_dir)
    assert isinstance(datasets, StableDatasetDict)
    assert set(datasets) == {"train"}
    dataset = datasets["train"]
    assert isinstance(dataset, StableDataset)
    assert len(dataset) == 1000
    archives = list(download_dir.glob("*.zip"))
    assert len(archives) == 1
    archive_path = archives[0]
    with archive_path.open("rb") as stream:
        fingerprint = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            fingerprint.update(block)
    assert "sha256:" + fingerprint.hexdigest() == FMD.SOURCE.assets["train"].checksum
    labels, modes = Counter(), Counter()
    nonbinary, unequal_channels = 0, 0
    with zipfile.ZipFile(archive_path) as archive:
        photos = {
            name.removeprefix("image/")
            for name in archive.namelist()
            if name.startswith("image/") and name.endswith(".jpg")
        }
        actual = set()
        for index, row in enumerate(dataset):
            assert set(row) == {"image", "label", "image_id", "mask"}
            image_id = row["image_id"]
            assert isinstance(image_id, str)
            assert image_id not in actual
            actual.add(image_id)
            labels[image_id.split("/")[0]] += 1
            assert row["label"] == FMD_CLASS_NAMES.index(image_id.split("/")[0])
            assert isinstance(row["label"], int) and 0 <= row["label"] < 10
            assert row["image"].mode == "RGB"
            assert row["image"].size == (512, 384)
            assert row["mask"].shape[:2] == (384, 512)
            assert isinstance(row["image"], PILImage.Image)
            with PILImage.open(io.BytesIO(archive.read("image/" + image_id))) as source:
                np.testing.assert_array_equal(np.array(row["image"]), np.array(source.convert("RGB")))
            assert dataset.with_format("raw")[index]["image"].startswith(b"\x89PNG\r\n\x1a\n")
            with PILImage.open(io.BytesIO(archive.read("mask/" + image_id))) as source:
                np.testing.assert_array_equal(row["mask"], np.array(source))
                modes[source.mode] += 1
            assert dataset.with_format("raw")[index]["mask"].startswith(b"\x89PNG\r\n\x1a\n")
            mask = row["mask"]
            nonbinary += int(np.any((mask != 0) & (mask != 255)))
            unequal_channels += int(mask.ndim == 3 and np.any(mask != mask[..., :1]))
        assert actual == photos
    assert labels == dict.fromkeys(FMD_CLASS_NAMES, 100)
    assert modes == {"RGB": 743, "L": 257}
    assert nonbinary == 653
    assert unequal_channels == 142
    forbid_download(monkeypatch, (fmd.zipfile, "ZipFile"))
    warm = FMD(split="train", processed_cache_dir=processed_cache_dir, download_dir=download_dir)
    assert len(warm) == 1000
    for before, after in zip(dataset.with_format("raw"), warm.with_format("raw")):
        assert before == after
