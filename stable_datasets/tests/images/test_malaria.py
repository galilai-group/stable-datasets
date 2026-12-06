"""Malaria: cell-crop parsing and patient mapping on a fake archive, plus the public download."""

import csv
from collections import Counter

import pytest
from PIL import Image

from stable_datasets import StableDatasetDict
from stable_datasets.images import Malaria
from stable_datasets.tests.images._contract import (
    assert_cache_reopens_offline,
    build_all,
    builder_instance,
    image_bytes,
    offline_kwargs,
    patch_download,
    reverse_zip,
    write_zip,
)


DOWNLOAD = "stable_datasets.images.malaria.bulk_download"
PNG = {"fmt": "PNG"}


def _write_mapping(path, rows, *, quoted=False):
    with path.open("w", encoding="utf-8", newline="") as file:
        for patient_id, filenames in rows:
            if quoted:
                csv.writer(file).writerow([patient_id, repr(filenames), "", ""])
            else:
                file.write(f"{patient_id},{filenames!r},,,\n")


@pytest.fixture(name="malaria_assets")
def malaria_asset_paths(tmp_path):
    parasitized = "C33P1thinF_IMG_20150619_114756a_cell_179.png"
    uninfected = "C33P1thinF_IMG_20150619_114756a_cell_180.png"
    other_parasitized = "C100P61ThinF_IMG_20150918_144104_cell_162.png"
    other_uninfected = "C100P61ThinF_IMG_20150918_144104_cell_128.png"
    members = {
        f"cell_images/Uninfected/{uninfected}": image_bytes("RGBA", (9, 7), **PNG),
        "cell_images/Uninfected/Thumbs.db": b"not an image",
        "cell_images/Parasitized/": b"",
        f"cell_images/Parasitized/{parasitized}": image_bytes("L", (11, 5), **PNG),
        f"other/Parasitized/{parasitized}": b"outside the dataset",
        "cell_images/Unknown/ignored.png": b"unknown class",
        f"cell_images/Parasitized/nested/{parasitized}": b"unexpected nesting",
        f"cell_images/Uninfected/{other_uninfected}": image_bytes(size=(8, 6), **PNG),
        f"cell_images/Parasitized/{other_parasitized}": image_bytes(size=(8, 6), **PNG),
    }
    paths = {
        "images": write_zip(tmp_path / "cell_images.zip", members),
        "patient_mapping_parasitized": tmp_path / "parasitized.csv",
        "patient_mapping_uninfected": tmp_path / "uninfected.csv",
    }
    _write_mapping(
        paths["patient_mapping_parasitized"], [("C33P1thinF", [parasitized]), ("C100P61ThinF", [other_parasitized])]
    )
    _write_mapping(
        paths["patient_mapping_uninfected"],
        [("C33P1thinF", [uninfected]), ("C100P61ThinF", [other_uninfected])],
        quoted=True,
    )
    return paths


def _examples(assets, **overrides):
    return list(builder_instance(Malaria)._iter_examples(path_map={**assets, **overrides}, split="train"))


def test_fixture_builds_sorted_rgb_cells_with_patients_and_reuses_cache(tmp_path, monkeypatch, malaria_assets):
    requested = patch_download(monkeypatch, list(malaria_assets.values()), target=DOWNLOAD)
    ds = build_all(Malaria(split="train", **offline_kwargs(tmp_path)))
    assert len(requested) == 3, "the zip and both patient mappings"
    assert ds.features["label"].names == ["parasitized", "uninfected"]

    rows = list(ds)
    assert len(rows) == 4, "Thumbs.db, unknown classes, nested paths and non-png members are skipped"
    assert [row["label"] for row in rows] == [0, 0, 1, 1]
    assert [row["patient_id"] for row in rows] == ["C100P61ThinF", "C33P1thinF"] * 2
    for row, size in zip(rows, [(8, 6), (11, 5), (8, 6), (9, 7)]):
        assert set(row) == {"image", "label", "filename", "patient_id", "source_image_id"}
        assert isinstance(row["image"], Image.Image) and row["image"].mode == "RGB" and row["image"].size == size
    assert rows[1]["source_image_id"] == rows[3]["source_image_id"] == "C33P1thinF_IMG_20150619_114756a"

    assert_cache_reopens_offline(Malaria, offline_kwargs(tmp_path), monkeypatch, forbid=[DOWNLOAD], unknown="test")


def test_order_is_independent_of_zip_order(tmp_path, malaria_assets):
    original = _examples(malaria_assets)
    reordered = _examples(malaria_assets, images=reverse_zip(malaria_assets["images"], tmp_path / "reversed.zip"))
    assert [key for key, _ in original] == sorted(key for key, _ in original)
    assert [(k, e["image"].tobytes(), e["label"], e["patient_id"]) for k, e in original] == [
        (k, e["image"].tobytes(), e["label"], e["patient_id"]) for k, e in reordered
    ]


@pytest.mark.parametrize("quoted", [False, True])
def test_mapping_reads_padded_lists_and_preserves_ids(tmp_path, quoted):
    path = tmp_path / "mapping.csv"
    _write_mapping(path, [("C33P1thinF", ["first.png", "second.png"])], quoted=quoted)
    assert Malaria._read_patient_mapping(path) == {"first.png": "C33P1thinF", "second.png": "C33P1thinF"}


@pytest.mark.parametrize(
    ("content", "message"),
    [
        ("patient,not a list\n", "Invalid filename list"),
        ("patient,('first.png',)\n", "Invalid patient mapping"),
        (",['first.png']\n", "Invalid patient mapping"),
        ("patient,[123]\n", "Invalid cell filename"),
        ("patient,['']\n", "Invalid cell filename"),
        ("first,['cell.png']\nsecond,['cell.png']\n", "Conflicting patient mappings"),
    ],
)
def test_mapping_rejects_invalid_or_conflicting_rows(tmp_path, content, message):
    path = tmp_path / "mapping.csv"
    path.write_text(content, encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        Malaria._read_patient_mapping(path)


def test_rejects_missing_patient_mapping(malaria_assets):
    _write_mapping(malaria_assets["patient_mapping_parasitized"], [])
    with pytest.raises(ValueError, match="Missing patient mapping.*cell_162.png"):
        _examples(malaria_assets)


@pytest.mark.parametrize(
    ("filename", "content", "message"),
    [
        ("unexpected.png", image_bytes(**PNG), "Cannot identify source image"),
        ("C33P1thinF_IMG_20150619_114756a_cell_179.png", b"broken PNG", "Cannot decode Malaria image"),
    ],
)
def test_rejects_invalid_images(tmp_path, malaria_assets, filename, content, message):
    archive_path = write_zip(tmp_path / "invalid.zip", {f"cell_images/Parasitized/{filename}": content})
    with pytest.raises(ValueError, match=message):
        _examples(malaria_assets, images=archive_path)


def test_malaria_dataset(tmp_path):
    """Validate all 27,558 real cell crops and their NIH patient mappings."""
    ds_all = StableDatasetDict(
        Malaria(
            processed_cache_dir=tmp_path / "processed",
            download_dir=tmp_path / "downloads",
        )
    )
    assert list(ds_all) == ["train"], f"Expected only a train split, got {list(ds_all)}."
    ds = ds_all["train"]
    assert len(ds) == 27558, f"Expected 27558 cell crops, got {len(ds)}."
    assert ds.features["label"].names == [
        "parasitized",
        "uninfected",
    ], f"Expected label names ['parasitized', 'uninfected'], got {ds.features['label'].names}."

    counts = Counter()
    filenames = set()
    patient_ids = set()
    sample_indices = {}
    for index, row in enumerate(ds.with_format("raw")):
        counts[row["label"]] += 1
        filenames.add(row["filename"])
        patient_ids.add(row["patient_id"])
        sample_indices.setdefault(row["label"], index)
        assert isinstance(row["image"], bytes), (
            f"Raw image at index {index} should be bytes, got {type(row['image'])}."
        )
        metadata = {key: row[key] for key in ("filename", "patient_id", "source_image_id")}
        assert all(isinstance(row[key], str) and row[key] for key in metadata), (
            f"Row {index} has missing string metadata: {metadata}."
        )
    assert counts == {
        0: 13779,
        1: 13779,
    }, f"Expected 13779 examples per class, got {dict(counts)}."
    assert len(filenames) == len(ds), f"Expected {len(ds)} unique filenames, got {len(filenames)}."
    assert 100 < len(patient_ids) < 300, f"Expected about 200 unique patient IDs, got {len(patient_ids)}."

    for index in sample_indices.values():
        image = ds[index]["image"]
        assert isinstance(image, Image.Image), (
            f"Decoded image at index {index} should be a PIL image, got {type(image)}."
        )
        mode_message = f"Decoded image at index {index} should be RGB, got {image.mode}."
        assert image.mode == "RGB", mode_message
        assert image.width > 0 and image.height > 0, (
            f"Decoded image at index {index} should have a positive size, got {image.size}."
        )
