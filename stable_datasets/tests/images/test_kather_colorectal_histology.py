"""Kather histology tiles: filename parsing and TIFF -> PNG conversion on a fake archive, plus the public download."""

import io
import zipfile
from collections import Counter

import pytest
from PIL import Image

from stable_datasets import StableDatasetDict
from stable_datasets.core.schema import ClassLabel
from stable_datasets.images import KatherColorectalHistology
from stable_datasets.tests.images._contract import (
    assert_cache_reopens_offline,
    build_all,
    builder_instance,
    offline_kwargs,
    patch_download,
    reverse_zip,
    write_zip,
)


LABELS = ["tumor", "stroma", "complex", "lympho", "debris", "mucosa", "adipose", "empty"]
ROOT = "Kather_texture_2016_image_tiles_5000"
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def _tiff(mode="RGB", **overrides):
    """A non-uniform TIFF, so pixel preservation is observable."""
    color = {"RGB": (17, 35, 91), "L": 73, "RGBA": (17, 35, 91, 127)}[mode]
    corner = {"RGB": (255, 0, 0), "L": 19, "RGBA": (255, 0, 0, 42)}[mode]
    with Image.new(mode, **{"size": (150, 150), **overrides}, color=color) as image:
        image.putpixel((0, 0), corner)
        buffer = io.BytesIO()
        image.save(buffer, format="TIFF")
        return buffer.getvalue()


def _examples(archive_path):
    return list(builder_instance(KatherColorectalHistology)._iter_examples(data_path=archive_path, split="train"))


@pytest.fixture(name="kather_archive")
def kather_archive_path(tmp_path):
    """Every class and filename variant (RGB, L and RGBA tiles), plus irrelevant members."""
    entries = {}
    for index, label in reversed(list(enumerate(LABELS, start=1))):
        source_id = ("CRC-Prim-HE-03_009", "CRC-Prim-HE-02_003b", "CRC-Prim-HE-07")[(index - 1) % 3]
        filename = f"{10000 + index}_{source_id}.tif_Row_301_Col_151.tif"
        entries[f"{ROOT}/{index:02d}_{label.upper()}/{filename}"] = _tiff(("RGB", "L", "RGBA")[(index - 1) % 3])
    entries.update(
        {
            f"{ROOT}/01_TUMOR/": b"",
            f"{ROOT}/01_TUMOR/Thumbs.db": b"not an image",
            f"{ROOT}/09_UNKNOWN/ignored.tif": b"unknown class",
            f"{ROOT}/01_TUMOR/nested/ignored.tif": b"unexpected nesting",
            "other/01_TUMOR/ignored.tif": b"outside the dataset",
            f"__MACOSX/{ROOT}/01_TUMOR/._ignored.tif": b"resource fork",
        }
    )
    return write_zip(tmp_path / "tiles.zip", entries)


def test_fixture_loads_tiles_with_ids_and_reuses_cache(tmp_path, monkeypatch, kather_archive):
    requested = patch_download(monkeypatch, kather_archive)
    dataset = build_all(KatherColorectalHistology(split="train", **offline_kwargs(tmp_path)))
    (spec,) = requested
    assert spec.checksum == "md5:0ddbebfc56344752028fda72602aaade"
    assert spec.url.endswith("/Kather_texture_2016_image_tiles_5000.zip")
    assert isinstance(dataset.features["label"], ClassLabel) and dataset.features["label"].names == LABELS
    assert dataset.info.license == "CC BY 4.0"

    rows = list(dataset.with_format("raw"))
    assert len(rows) == 8
    assert [row["label"] for row in rows] == list(range(8))
    assert [row["source_image_id"] for row in rows[:3]] == [
        "CRC-Prim-HE-03_009",
        "CRC-Prim-HE-02_003b",
        "CRC-Prim-HE-07",
    ]
    assert [row["slide_id"] for row in rows[:3]] == ["CRC-Prim-HE-03", "CRC-Prim-HE-02", "CRC-Prim-HE-07"]
    assert rows[0]["source_image_id"] == rows[3]["source_image_id"], "a source group spans classes"
    for row in rows:
        assert set(row) == {"image", "label", "filename", "source_image_id", "slide_id"}
        assert row["filename"].endswith(".tif") and row["image"].startswith(PNG_SIGNATURE)
    for row in dataset:
        assert row["image"].mode == "RGB" and row["image"].size == (150, 150)

    assert_cache_reopens_offline(KatherColorectalHistology, offline_kwargs(tmp_path), monkeypatch, unknown="test")


def test_png_preserves_pixels(kather_archive):
    with zipfile.ZipFile(kather_archive) as archive:
        for key, example in _examples(kather_archive):
            with (
                Image.open(io.BytesIO(archive.read(key))) as original,
                Image.open(io.BytesIO(example["image"])) as png,
            ):
                assert (original.format, png.format, png.mode) == ("TIFF", "PNG", "RGB")
                assert png.size == original.size == (150, 150)
                assert png.tobytes() == original.convert("RGB").tobytes()


@pytest.mark.parametrize(
    ("source_image_id", "slide_id"),
    [
        ("CRC-Prim-HE-01b", "CRC-Prim-HE-01"),
        ("CRC-Prim-HE-10c", "CRC-Prim-HE-10"),
        ("CRC-Prim-HE-02_copy", "CRC-Prim-HE-02"),
        ("CRC-Prim-HE-07_001_copy", "CRC-Prim-HE-07"),
        ("CRC-Prim-HE-10_002c", "CRC-Prim-HE-10"),
    ],
)
def test_source_filename_variants(tmp_path, source_image_id, slide_id):
    filename = f"10647_{source_image_id}.tif_Row_1_Col_1.tif"
    ((_, example),) = _examples(write_zip(tmp_path / "variant.zip", {f"{ROOT}/01_TUMOR/{filename}": _tiff()}))
    assert (example["filename"], example["source_image_id"], example["slide_id"]) == (
        filename,
        source_image_id,
        slide_id,
    )


def test_order_is_independent_of_zip_order(tmp_path, kather_archive):
    original = _examples(kather_archive)
    assert original == _examples(reverse_zip(kather_archive, tmp_path / "reversed.zip"))
    assert [key for key, _ in original] == sorted(key for key, _ in original)


@pytest.mark.parametrize(
    ("filename", "content", "message"),
    [
        ("invalid.tif", _tiff(), "Cannot identify source image"),
        ("10009_CRC-Prim-HE-03_009.tif_Row_301_Col_151.tif", b"broken TIFF", "Cannot decode Kather image"),
        ("10009_CRC-Prim-HE-03_009.tif_Row_301_Col_151.tif", _tiff(size=(149, 150)), "Expected a 150x150 Kather tile"),
    ],
    ids=["invalid-filename", "corrupt-tiff", "wrong-dimensions"],
)
def test_rejects_invalid_tiles(tmp_path, filename, content, message):
    with pytest.raises(ValueError, match=message):
        _examples(write_zip(tmp_path / "invalid.zip", {f"{ROOT}/01_TUMOR/{filename}": content}))


def test_kather_colorectal_histology_dataset(tmp_path):
    """Validate all 5,000 real tiles; requires downloading the 246 MiB archive."""
    datasets = StableDatasetDict(
        KatherColorectalHistology(
            processed_cache_dir=tmp_path / "processed",
            download_dir=tmp_path / "downloads",
        )
    )
    assert list(datasets) == ["train"]
    dataset = datasets["train"]
    assert len(dataset) == 5000
    assert isinstance(dataset.features["label"], ClassLabel)
    assert dataset.features["label"].names == LABELS
    assert dataset.features["label"].num_classes == 8

    counts = Counter()
    filenames = set()
    sample_indices = {}
    for index, row in enumerate(dataset.with_format("raw")):
        counts[row["label"]] += 1
        filenames.add(row["filename"])
        sample_indices.setdefault(row["label"], index)
        assert all(isinstance(row[key], str) and row[key] for key in ("filename", "source_image_id", "slide_id"))
        assert row["filename"].endswith(".tif")
        assert row["source_image_id"].startswith(row["slide_id"])
        assert f"_{row['source_image_id']}.tif_Row_" in row["filename"]
        assert row["image"].startswith(PNG_SIGNATURE)
        with Image.open(io.BytesIO(row["image"])) as image:
            image.load()
            assert image.format == "PNG"
            assert image.mode == "RGB"
            assert image.size == (150, 150)
    assert counts == dict.fromkeys(range(8), 625)
    assert len(filenames) == 5000
    for index in sample_indices.values():
        image = dataset[index]["image"]
        assert isinstance(image, Image.Image)
        assert image.mode == "RGB"
        assert image.size == (150, 150)
