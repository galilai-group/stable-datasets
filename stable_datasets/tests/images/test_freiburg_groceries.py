"""Offline fixtures and released-data checks for Freiburg Groceries."""

from collections import Counter

import pytest
from PIL import Image

from stable_datasets.images import FreiburgGroceries
from stable_datasets.tests.images._contract import (
    assert_cache_reopens_offline,
    builder_instance,
    image_bytes,
    offline_kwargs,
    patch_download,
    write_tar,
)


MODULE_DOWNLOAD = "stable_datasets.images.freiburg_groceries.bulk_download"
PREFIX = f"freiburg_groceries_dataset-{FreiburgGroceries.SPLITS_REVISION}"


@pytest.fixture
def groceries_archives(tmp_path):
    images = {}
    for label, name in enumerate(FreiburgGroceries.LABELS):
        for index in range(6):
            images[f"images/{name}/{name}{index:04d}.png"] = image_bytes("RGB", fmt="PNG", color=(label, index, 123))
    annotations = {
        f"{PREFIX}/classid.txt": "".join(f"{name} {i}\n" for i, name in enumerate(FreiburgGroceries.LABELS)).encode()
    }
    for fold in range(5):
        for split, index in (("train", fold), ("test", fold + 1)):
            rows = [f"{name}/{name}{index:04d}.png {label}\n" for label, name in enumerate(FreiburgGroceries.LABELS)]
            if split == "train":
                rows.append(f"CANDY/CANDY{(fold + 2) % 6:04d}.png 0\n")
                rows *= 2
            annotations[f"{PREFIX}/splits/{split}{fold}.txt"] = "".join(rows).encode()
    return [
        write_tar(tmp_path / "images.tar", images),
        write_tar(tmp_path / "annotations.tar.gz", annotations, "w:gz"),
    ]


def test_freiburg_all_configs(groceries_archives, tmp_path, monkeypatch):
    calls = patch_download(monkeypatch, groceries_archives, target=MODULE_DOWNLOAD)
    kwargs = offline_kwargs(tmp_path)
    for fold in range(5):
        ds = FreiburgGroceries(config_name=f"split{fold}", **kwargs)
        assert set(ds) == {"train", "test"}
        assert len(ds["train"]) == 26 and len(ds["test"]) == 25
        assert ds["train"].features["label"].names == list(FreiburgGroceries.LABELS)
        for split, index in (("train", fold), ("test", fold + 1)):
            for i, row in enumerate(ds[split]):
                label = i if i < 25 else 0
                name = FreiburgGroceries.LABELS[label]
                image_index = index if i < 25 else (fold + 2) % 6
                assert set(row) == {"image", "label", "image_id"}
                assert row["label"] == label
                assert row["image_id"] == f"{name}/{name}{image_index:04d}.png"
                assert row["image"].getpixel((0, 0)) == (label, image_index, 123)
        train_ids = [row["image_id"] for row in ds["train"]]
        assert len(set(train_ids)) == 26
        assert Counter(row["label"] for row in ds["train"]) == Counter({0: 2, **dict.fromkeys(range(1, 25), 1)})
        assert not set(train_ids) & {row["image_id"] for row in ds["test"]}
    assert len(calls) == 5 * 2, "one two-asset download per config"
    for fold in range(5):
        assert_cache_reopens_offline(
            FreiburgGroceries,
            {"config_name": f"split{fold}", **kwargs},
            monkeypatch,
            splits=("train", "test"),
            forbid=(MODULE_DOWNLOAD,),
        )
    with pytest.raises(ValueError, match="Unknown config"):
        FreiburgGroceries(config_name="split5", **kwargs)


@pytest.mark.parametrize(
    "text",
    ["", "CANDY/a.png", "../CANDY0000.png 0", "CANDY/CANDY0000.png 25", "TEA/TEA0000.png 0", "CANDY//CANDY0000.png 0"],
)
def test_freiburg_bad_manifest(text):
    with pytest.raises(ValueError):
        FreiburgGroceries._parse_manifest(text)


@pytest.mark.parametrize("problem", ["labels", "overlap", "duplicate", "conflicting_label"])
def test_freiburg_bad_partitions(tmp_path, problem):
    labels = "\n".join(f"{name} {i}" for i, name in enumerate(FreiburgGroceries.LABELS))
    train = b"CANDY/CANDY0000.png 0\n"
    if problem == "conflicting_label":
        train += b"CANDY/CANDY0000.png 1\n"
    test = "CANDY/CANDY0000.png 0\n" if problem == "overlap" else "CANDY/CANDY0001.png 0\n"
    if problem == "duplicate":
        test *= 2
    path = write_tar(
        tmp_path / "bad.tar",
        {
            f"{PREFIX}/classid.txt": ("wrong" if problem == "labels" else labels).encode(),
            f"{PREFIX}/splits/train0.txt": train,
            f"{PREFIX}/splits/test0.txt": test.encode(),
        },
    )
    builder = builder_instance(FreiburgGroceries)
    with pytest.raises(
        ValueError,
        match={
            "labels": "mapping",
            "overlap": "overlap",
            "duplicate": "Duplicate",
            "conflicting_label": "path and label disagree",
        }[problem],
    ):
        builder._read_partitions(path)


def test_freiburg_missing_image(groceries_archives):
    with pytest.raises(ValueError, match="Missing regular"):
        list(builder_instance(FreiburgGroceries)._iter_examples(groceries_archives[0], [("CANDY/CANDY9999.png", 0)]))


def test_freiburg_released_folds(tmp_path):
    """Load all released folds, including their natural class imbalance."""
    processed = tmp_path / "processed"
    expected_counts = ((3929, 1018), (3989, 958), (3962, 977), (3937, 995), (3943, 999))
    expected_train_ranges = ((76, 288), (76, 281), (76, 297), (83, 297), (77, 297))
    for fold, (train_count, test_count) in enumerate(expected_counts):
        ds = FreiburgGroceries(config_name=f"split{fold}", processed_cache_dir=processed)
        assert (len(ds["train"]), len(ds["test"])) == (train_count, test_count)
        split_ids = {}
        for split in ("train", "test"):
            assert ds[split].features["label"].names == list(FreiburgGroceries.LABELS)
            ids, labels = set(), Counter()
            for row in ds[split]:
                assert set(row) == {"image", "label", "image_id"}
                assert isinstance(row["image"], Image.Image)
                assert row["image"].mode == "RGB" and row["image"].size == (256, 256)
                assert row["image_id"].split("/")[0] == FreiburgGroceries.LABELS[row["label"]]
                ids.add(row["image_id"])
                labels[row["label"]] += 1
            assert len(ids) == len(ds[split]) and set(labels) == set(range(25))
            if split == "train":
                assert (min(labels.values()), max(labels.values())) == expected_train_ranges[fold]
            split_ids[split] = ids
        assert split_ids["train"].isdisjoint(split_ids["test"])
