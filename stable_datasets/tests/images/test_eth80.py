"""ETH-80 parsing, instance isolation, cache and real-data loading tests."""

from collections import Counter
from itertools import combinations

import numpy as np
import pytest
from PIL import Image

from stable_datasets.images import ETH80
from stable_datasets.tests.images._contract import (
    assert_cache_reopens_offline,
    builder_instance,
    image_bytes,
    offline_kwargs,
    patch_download,
    write_tar,
)


SPLIT_SIZES = {"train": 1968, "validation": 656, "test": 656}
VIEW_KEYS = {"image", "label", "object_id", "instance_id", "view_id", "image_id"}


@pytest.fixture
def eth80_archive(tmp_path):
    entries = {}
    for label, category in enumerate(ETH80.LABELS):
        for instance in ETH80.INSTANCE_IDS[category]:
            for view in range(41):
                name = f"{category}{instance}-{view:03d}-000.png"
                png = image_bytes("RGBA", fmt="PNG", color=(label, instance, view, 255))
                entries[f"eth80-cropped256/{category}{instance}/{name}"] = png
    entries["eth80-cropped256/apple1/maps/apple1-000-000-map.png"] = b"not an image"
    return write_tar(tmp_path / "eth80.tgz", entries, "w:gz")


def assert_instance_isolation(datasets, labels, instance_ids):
    """Rows are identified consistently, every object keeps all 41 views, and no object or image crosses splits."""
    ids, objects = {}, {}
    for split, ds in datasets.items():
        assert ds.features["label"].names == list(labels)
        ids[split], objects[split] = set(), set()
        counts = Counter()
        for row in ds:
            assert set(row) == VIEW_KEYS and row["image"].mode == "RGB"
            category = labels[row["label"]]
            assert row["instance_id"] in instance_ids[category][ETH80.SPLIT_SLICES[split]]
            assert row["object_id"] == f"{category}{row['instance_id']}"
            assert row["image_id"] == f"{row['object_id']}-{row['view_id']}.png"
            ids[split].add(row["image_id"])
            objects[split].add(row["object_id"])
            counts[row["object_id"]] += 1
        assert set(counts.values()) == {41}
    for a, b in combinations(datasets, 2):
        assert not ids[a] & ids[b] and not objects[a] & objects[b]
    assert sum(map(len, ids.values())) == 3280
    return objects


def test_eth80_end_to_end(eth80_archive, tmp_path, monkeypatch):
    calls = patch_download(monkeypatch, eth80_archive)
    kwargs = offline_kwargs(tmp_path)
    datasets = ETH80(**kwargs)
    assert len(calls) == 1
    assert {split: len(ds) for split, ds in datasets.items()} == SPLIT_SIZES
    objects = assert_instance_isolation(datasets, ETH80.LABELS, ETH80.INSTANCE_IDS)
    assert {x for x in objects["test"] if x.startswith("car")} == {"car12", "car14"}
    for row in datasets["train"].select(range(0, 300, 41)):
        assert row["image"].getpixel((0, 0)) == (row["label"], row["instance_id"], int(row["view_id"].split("-")[0]))
    assert_cache_reopens_offline(ETH80, kwargs, monkeypatch, splits=tuple(SPLIT_SIZES), unknown="invalid")


def test_eth80_real_dataset(tmp_path):
    datasets = ETH80(processed_cache_dir=tmp_path / "processed")
    assert {split: len(ds) for split, ds in datasets.items()} == SPLIT_SIZES
    labels = ["apple", "car", "cow", "cup", "dog", "horse", "pear", "tomato"]
    instance_ids = {
        label: (1, 2, 3, 5, 6, 7, 9, 11, 12, 14) if label == "car" else tuple(range(1, 11)) for label in labels
    }
    assert_instance_isolation(datasets, labels, instance_ids)
    sample = datasets["train"][0]
    assert np.asarray(sample["image"]).shape == (256, 256, 3) and isinstance(sample["image"], Image.Image)
    for split, ds in datasets.items():
        assert Counter(ds.column("label")) == dict.fromkeys(range(8), SPLIT_SIZES[split] // 8)


@pytest.mark.parametrize(
    "names,error",
    [
        (["eth80-cropped256/apple1/apple1-000-000.png"], "Incomplete"),
        (["eth80-cropped256/apple1/broken.png"], "Malformed"),
        (["eth80-cropped256/apple2/apple1-000-000.png"], "Unexpected"),
        (["eth80-cropped256/apple1/apple1-000-000.png"] * 2, "Duplicate"),
    ],
)
def test_eth80_rejects_invalid_archives(tmp_path, names, error):
    path = write_tar(tmp_path / "bad.tgz", [(name, b"unused", None) for name in names], "w:gz")
    builder = builder_instance(ETH80)
    with pytest.raises(ValueError, match=error):
        list(builder._iter_examples(path, "train"))
