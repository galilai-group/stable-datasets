"""TF Flowers: tar parsing, LICENSE attribution and archive validation on a fake release, plus the public download."""

import hashlib
import io
import tarfile
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
from PIL import Image as PILImage

from stable_datasets import StableDataset, StableDatasetDict
from stable_datasets.images import tf_flowers
from stable_datasets.images.tf_flowers import TFFLOWERS_CLASS_NAMES, TFFlowers
from stable_datasets.tests.images._contract import (
    assert_cache_reopens_offline,
    assert_unbuilt,
    build_all,
    forbid_download,
    offline_kwargs,
    patch_download,
    write_tar,
)


LICENSE_HEADER = (
    "All images in this archive are licensed under the Creative Commons By-Attribution License, available at:\n"
    "https://creativecommons.org/licenses/by/2.0/\n"
    "The photographers are listed below, thanks to all of them for making their work available, "
    "and please be sure to credit them for any use as per the license."
)
ARCHIVE_SHA256 = "4c54ace7911aaffe13a365c34f650e71dd5bf1be0a58b464e5a7183e3e595d9c"
RAW_READERS = [
    (tf_flowers, "_verify_archive_checksum"),
    (tf_flowers.tarfile, "open"),
    (tf_flowers.gzip, "open"),
]
REG, DIR = tarfile.REGTYPE, tarfile.DIRTYPE


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _jpeg(pixels):
    buffer = io.BytesIO()
    PILImage.fromarray(pixels).save(buffer, format="JPEG", quality=93, subsampling=0)
    content = buffer.getvalue()
    with PILImage.open(io.BytesIO(content)) as image:
        return content, np.array(image.convert("RGB"))


def _license(credits):
    return (LICENSE_HEADER + "\n\n" + "\n".join(credits) + "\n").encode("utf-8")


def _write_tar(path, entries):
    return write_tar(path, entries, "w:gz")


@pytest.fixture
def release(tmp_path):
    # A conflicting duplicate under both original class labels, spaces/case, and the profile-link attribution format.
    image_ids = ["roses/15922772266.jpg", "tulips/15922772266.jpg", "daisy/Space Name.JPG", "dandelion/123_m.jpg"]
    pixels = np.arange(3 * 5 * 3, dtype=np.uint8).reshape(3, 5, 3) * 5
    gray = np.arange(15, dtype=np.uint8).reshape(3, 5) * 13
    expected, credits = {}, []
    entries = [("flower_photos", b"", DIR), ("flower_photos/roses/", b"", DIR)]
    for index, image_id in enumerate(image_ids):
        content, decoded = _jpeg(gray if index == 3 else pixels)
        credit = (
            f"{image_id} CC-BY https://www.flickr.com/photos/example/ - by Photographer  Heart \u2665"
            if index == 3
            else f"{image_id} CC-BY by Photographer  Name - https://www.flickr.com/photos/example/{index + 1}/"
        )
        expected[image_id] = decoded
        credits.append(credit)
        entries.append(("flower_photos/" + image_id, content, REG))
    # The real LICENSE is in the middle of the archive, not before every photograph.
    entries.insert(4, ("flower_photos/LICENSE.txt", _license(credits), REG))
    entries.append(("flower_photos/README.txt", b"not an image", REG))
    archive_path = _write_tar(tmp_path / "flower_photos.tgz", entries)
    return archive_path, entries, expected, dict(zip(image_ids, credits))


def _load(monkeypatch, tmp_path, archive_path, *, checksum=None, split="train"):
    # Only the raw download boundary and the expected checksum change; the real parser, encoding and cache run.
    monkeypatch.setattr(TFFlowers.SOURCE.assets["train"], "checksum", "sha256:" + (checksum or _sha256(archive_path)))
    patch_download(monkeypatch, archive_path)
    return build_all(TFFlowers(split=split, **offline_kwargs(tmp_path)))


def test_pixels_attribution_and_original_labels(monkeypatch, tmp_path, release):
    archive_path, _, expected, credits = release
    real_open, archive_modes = tarfile.open, []

    def counted_open(*args, **kwargs):
        archive_modes.append(kwargs.get("mode"))
        return real_open(*args, **kwargs)

    monkeypatch.setattr(tf_flowers.tarfile, "open", counted_open)
    datasets = _load(monkeypatch, tmp_path, archive_path, split=None)
    dataset = datasets["train"]
    assert archive_modes == ["r|", "r|gz"], "checksum pass, then one streaming pass"
    assert [row["image_id"] for row in dataset] == list(expected)
    for row in dataset:
        assert set(row) == {"image", "label", "image_id", "attribution"}
        assert row["label"] == TFFLOWERS_CLASS_NAMES.index(row["image_id"].split("/")[0])
        assert row["attribution"] == credits[row["image_id"]]
        assert row["image"].mode == "RGB" and row["image"].size == (5, 3)
        np.testing.assert_array_equal(np.array(row["image"]), expected[row["image_id"]])
    # Byte/pixel duplicates with different labels remain two distinct records.
    assert dataset[0]["label"] == 4 and dataset[1]["label"] == 2
    np.testing.assert_array_equal(np.array(dataset[0]["image"]), np.array(dataset[1]["image"]))
    assert "/example/ - by Photographer  Heart \u2665" in dataset[3]["attribution"]


def test_warm_cache_and_unknown_splits(monkeypatch, tmp_path, release):
    _load(monkeypatch, tmp_path, release[0])
    assert_cache_reopens_offline(TFFlowers, offline_kwargs(tmp_path), monkeypatch, forbid=RAW_READERS)


def test_single_optional_dot_archive_prefix(monkeypatch, tmp_path, release):
    archive_path, entries, expected, _ = release
    _write_tar(archive_path, [("./" + name, data, kind) for name, data, kind in entries])
    dataset = _load(monkeypatch, tmp_path, archive_path)
    assert [row["image_id"] for row in dataset] == list(expected)


def test_completed_raw_file_is_rehashed_before_parsing(monkeypatch, tmp_path, release):
    with pytest.raises(ValueError, match="archive checksum mismatch"):
        _load(monkeypatch, tmp_path, release[0], checksum="0" * 64)
    assert_unbuilt(tmp_path)


@pytest.mark.parametrize(
    ("name", "kind", "message"),
    [
        ("/flower_photos/roses/extra.jpg", REG, "unsafe path"),
        ("flower_photos/../roses/extra.jpg", REG, "unsafe path"),
        ("flower_photos/roses\\extra.jpg", REG, "unsafe path"),
        ("other/roses/extra.jpg", REG, "expected flower_photos archive prefix"),
        ("flower_photos/lily/extra.jpg", REG, "unknown class"),
        ("flower_photos/Roses/extra.jpg", REG, "unknown class"),
        ("flower_photos/roses/nested/extra.jpg", REG, "expected class/image.jpg"),
        ("flower_photos/roses/extra.png", REG, "expected class/image.jpg"),
        ("./flower_photos/roses/15922772266.jpg", REG, "duplicate canonical member"),
        ("flower_photos/LICENSE.txt", REG, "duplicate canonical member"),
        ("flower_photos/roses/link.jpg", tarfile.SYMTYPE, "archive links"),
        ("flower_photos/roses/device.jpg", tarfile.CHRTYPE, "unsupported archive entry"),
        ("flower_photos/roses/nested", DIR, "unsupported archive directory"),
    ],
)
def test_invalid_members_fail_before_cache_publication(monkeypatch, tmp_path, release, name, kind, message):
    archive_path, entries, _, _ = release
    _write_tar(archive_path, entries + [(name, b"invalid", kind)])
    with pytest.raises(ValueError, match=message):
        _load(monkeypatch, tmp_path, archive_path)
    assert_unbuilt(tmp_path)


def test_missing_license_is_an_error(monkeypatch, tmp_path, release):
    archive_path, entries, _, _ = release
    _write_tar(archive_path, [row for row in entries if row[0] != "flower_photos/LICENSE.txt"])
    with pytest.raises(FileNotFoundError, match="missing flower_photos/LICENSE.txt"):
        _load(monkeypatch, tmp_path, archive_path)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ("missing", "missing attribution"),
        ("orphan", "attribution without a photo"),
        ("duplicate", "duplicate attribution"),
        ("wrong_case", "missing attribution"),
        ("malformed", "invalid photographer attribution"),
        ("bad_path", "unsafe path"),
        ("header", "unexpected license declaration"),
        ("encoding", "not UTF-8"),
    ],
)
def test_invalid_attribution_fails(monkeypatch, tmp_path, release, change, message):
    archive_path, entries, _, credits = release
    lines = list(credits.values())
    if change == "missing":
        lines.pop()
    elif change == "orphan":
        lines.append("daisy/missing.jpg CC-BY by Author - https://www.flickr.com/photos/example/99/")
    elif change == "duplicate":
        lines.append(lines[0])
    elif change == "wrong_case":
        lines[2] = lines[2].replace("Space Name.JPG", "space name.JPG")
    elif change == "malformed":
        lines[0] = "roses/15922772266.jpg CC-BY nobody"
    elif change == "bad_path":
        lines[0] = "../" + lines[0]
    content = _license(lines)
    if change == "header":
        content = content.replace(b"by/2.0", b"by/4.0")
    elif change == "encoding":
        content += b"\xff"
    _write_tar(archive_path, [(n, content if n == "flower_photos/LICENSE.txt" else d, k) for n, d, k in entries])
    with pytest.raises(ValueError, match=message):
        _load(monkeypatch, tmp_path, archive_path)
    assert_unbuilt(tmp_path)


def test_corrupt_photo_does_not_silently_shrink_collection(monkeypatch, tmp_path, release):
    archive_path, entries, _, _ = release
    _write_tar(archive_path, [(n, b"broken" if n.endswith("daisy/Space Name.JPG") else d, k) for n, d, k in entries])
    with pytest.raises(ValueError, match="cannot decode image 'daisy/Space Name.JPG'"):
        _load(monkeypatch, tmp_path, archive_path)
    assert_unbuilt(tmp_path)


def test_gzip_trailer_is_checked_after_tar_end(monkeypatch, tmp_path, release):
    archive_path = release[0]
    archive_path.write_bytes(archive_path.read_bytes()[:-4])
    with pytest.raises((EOFError, OSError, tarfile.TarError)):
        _load(monkeypatch, tmp_path, archive_path)
    assert_unbuilt(tmp_path)


def test_empty_collection_fails(monkeypatch, tmp_path):
    archive_path = _write_tar(tmp_path / "flower_photos.tgz", [("flower_photos/LICENSE.txt", _license([]), REG)])
    with pytest.raises(ValueError, match="contains no photos"):
        _load(monkeypatch, tmp_path, archive_path)


def test_tf_flowers_public_release(monkeypatch, tmp_path):
    """Download the public release through the builder and check every record."""
    download_dir = tmp_path / "downloads"
    processed_cache_dir = tmp_path / "processed"
    assert not download_dir.exists() and not processed_cache_dir.exists()
    datasets = TFFlowers(processed_cache_dir=processed_cache_dir, download_dir=download_dir)
    assert isinstance(datasets, StableDatasetDict)
    assert set(datasets) == {"train"}
    dataset = datasets["train"]
    assert isinstance(dataset, StableDataset)
    assert len(dataset) == 3670
    archives = list(download_dir.glob("*.tgz"))
    assert len(archives) == 1
    archive_path = archives[0]
    assert archive_path.is_file() and archive_path.stat().st_size == 228813984
    assert _sha256(archive_path) == ARCHIVE_SHA256
    rows = {row["image_id"]: index for index, row in enumerate(dataset.with_format("raw"))}
    assert len(rows) == 3670
    source_ids, counts, credits = [], Counter(), {}
    # Independent source comparison: no builder parsing helper supplies the
    # expected pixels, original labels, or attribution text in this audit.
    with tarfile.open(archive_path, "r|gz") as archive:
        for member in archive:
            if member.name == "flower_photos/LICENSE.txt":
                lines = archive.extractfile(member).read().decode("utf-8").splitlines()
                assert "\n".join(lines[:3]) == LICENSE_HEADER
                credits = {line.split(" CC-BY ", 1)[0]: line for line in lines[3:] if line}
            elif member.isfile() and member.name.endswith(".jpg"):
                image_id = member.name.removeprefix("flower_photos/")
                source_ids.append(image_id)
                row = dataset[rows[image_id]]
                assert set(row) == {"image", "label", "image_id", "attribution"}
                assert isinstance(row["image_id"], str)
                assert isinstance(row["attribution"], str)
                class_name = image_id.split("/")[0]
                counts[class_name] += 1
                assert row["label"] == TFFLOWERS_CLASS_NAMES.index(class_name)
                assert isinstance(row["label"], int) and 0 <= row["label"] < 5
                assert isinstance(row["image"], PILImage.Image)
                assert row["image"].mode == "RGB"
                with PILImage.open(io.BytesIO(archive.extractfile(member).read())) as source:
                    assert row["image"].size == source.size
                    np.testing.assert_array_equal(np.array(row["image"]), np.array(source.convert("RGB")))
                assert dataset.with_format("raw")[rows[image_id]]["image"].startswith(b"\x89PNG\r\n\x1a\n")
    assert source_ids == list(rows)
    assert set(credits) == set(rows)
    assert counts == dict(zip(TFFLOWERS_CLASS_NAMES, [898, 633, 799, 699, 641]))
    assert sum(" CC-BY https://" in line for line in credits.values()) == 9
    for row in dataset.with_format("raw"):
        assert row["attribution"] == credits[row["image_id"]]
    conflict = [dataset[rows[f"{cls}/15922772266_1167a06620.jpg"]] for cls in ("roses", "tulips")]
    assert [row["label"] for row in conflict] == [4, 2]
    np.testing.assert_array_equal(np.array(conflict[0]["image"]), np.array(conflict[1]["image"]))
    forbid_download(monkeypatch, *RAW_READERS)
    warm = TFFlowers(split="train", processed_cache_dir=processed_cache_dir, download_dir=download_dir)
    assert len(warm) == 3670
    for original, cached in zip(dataset.with_format("raw"), warm.with_format("raw")):
        assert original == cached
