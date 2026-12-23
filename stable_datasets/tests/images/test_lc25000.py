import csv
import hashlib
import io
from collections import Counter

import pytest

from stable_datasets.images import LC25000, lc25000
from stable_datasets.images.lc25000 import split_groups
from stable_datasets.tests.images._contract import assert_image_classification, image_bytes, write_zip


EXPECTED_LABEL_COUNTS = {
    "train": {0: 3993, 1: 3980, 2: 3973, 3: 4020, 4: 3974},
    "test": {0: 1007, 1: 1020, 2: 1027, 3: 980, 4: 1026},
}
EXPECTED_GROUP_COUNTS = {"train": 996, "test": 250}
# SHA-256 of the sorted test group ids joined by commas, so any change to the split fails the test.
EXPECTED_TEST_GROUPS_SHA256 = "ed51e8fdc7795a7d12abde4b14f32edcfd5000a1db7522fff8f56e16a97d6540"
FAKE_LABELS = ["colon_aca", "lung_n"]


def synthetic_group_rows():
    """Two classes with 10 groups each and 3 copies per group. The hundreds digit of a group id is its class."""
    return [
        {"filename": f"{label}{group}_{copy}.jpeg", "label": label, "group_id": str(label_index * 100 + group)}
        for label_index, label in enumerate(FAKE_LABELS)
        for group in range(10)
        for copy in range(3)
    ]


@pytest.fixture
def fake_build(tmp_path, monkeypatch):
    """Run the generator on a fake image zip and group zip. Return its examples and the source bytes."""
    group_rows = synthetic_group_rows()
    source_bytes = {}
    for index, row in enumerate(group_rows):
        tissue = row["label"].split("_")[0]
        name = f"lung_colon_image_set/{tissue}_image_sets/{row['label']}/{row['filename']}"
        source_bytes[name] = image_bytes(seed=index)
    images_path = write_zip(
        tmp_path / "lc25000.zip",
        {
            **source_bytes,
            "lung_colon_image_set/README.txt": b"not an image",
            "lung_colon_image_set/colon_image_sets/colon_aca/Thumbs.db": b"not an image",
        },
    )
    groups_csv = io.StringIO()
    writer = csv.DictWriter(groups_csv, fieldnames=["filename", "label", "group_id"])
    writer.writeheader()
    writer.writerows(group_rows)
    groups_path = write_zip(
        tmp_path / "lc25000_clean_groups.zip", {lc25000.GROUPS_FILE: groups_csv.getvalue().encode()}
    )
    monkeypatch.setattr(lc25000, "download", lambda *args, **kwargs: groups_path)

    builder = object.__new__(LC25000)
    examples = {split: dict(builder._iter_examples(images_path, split)) for split in ["train", "test"]}
    return examples, source_bytes


def test_split_groups_keeps_each_group_in_one_split():
    group_split = split_groups(synthetic_group_rows())
    assert len(group_split) == 20
    test_groups_per_label = Counter(group_id // 100 for group_id, split in group_split.items() if split == "test")
    assert test_groups_per_label == {0: 2, 1: 2}
    assert split_groups(list(reversed(synthetic_group_rows()))) == group_split


def test_split_groups_is_pinned():
    group_split = split_groups(synthetic_group_rows())
    assert sorted(group_id for group_id, split in group_split.items() if split == "test") == [7, 8, 107, 108]


def test_fake_build_labels_splits_and_bytes(fake_build):
    examples, source_bytes = fake_build
    assert set(examples["train"]).isdisjoint(examples["test"])
    assert set(examples["train"]) | set(examples["test"]) == set(source_bytes), "non-image files are skipped"
    train_groups = {example["group_id"] for example in examples["train"].values()}
    test_groups = {example["group_id"] for example in examples["test"].values()}
    assert train_groups.isdisjoint(test_groups) and test_groups == {7, 8, 107, 108}
    for split_examples in examples.values():
        for name, example in split_examples.items():
            assert example["label"] == name.split("/")[-2]
            assert example["image"] == source_bytes[name], "JPEG bytes are stored unchanged"


@pytest.mark.parametrize("split", ["train", "test"])
def test_lc25000_dataset(split):
    expected_counts = EXPECTED_LABEL_COUNTS[split]

    def counts_and_groups(dataset, sample):
        assert set(sample) == {"image", "label", "group_id"} and isinstance(sample["group_id"], int)
        assert dict(Counter(dataset.column("label"))) == expected_counts
        assert len(set(dataset.column("group_id"))) == EXPECTED_GROUP_COUNTS[split]

    assert_image_classification(
        LC25000,
        {split: sum(expected_counts.values())},
        num_classes=5,
        shape=(768, 768, 3),
        keys=("image", "label", "group_id"),
        class_names=["colon_aca", "colon_n", "lung_aca", "lung_n", "lung_scc"],
        extra=counts_and_groups,
    )


def test_lc25000_splits_are_disjoint_complete_and_pinned():
    train_groups = LC25000(split="train").column("group_id")
    test_groups = LC25000(split="test").column("group_id")
    assert set(train_groups).isdisjoint(test_groups)
    assert len(train_groups) + len(test_groups) == 25000
    test_group_ids = ",".join(str(group_id) for group_id in sorted(set(test_groups)))
    assert hashlib.sha256(test_group_ids.encode()).hexdigest() == EXPECTED_TEST_GROUPS_SHA256
