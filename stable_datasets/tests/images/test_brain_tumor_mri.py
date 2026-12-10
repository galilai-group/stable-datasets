from collections import Counter

import pytest

from stable_datasets.images import BrainTumorMRI
from stable_datasets.tests.images._contract import assert_image_classification, image_bytes, write_zip


IMAGES_PER_CLASS = {"train": 1400, "test": 400}
LABELS = ["glioma", "meningioma", "notumor", "pituitary"]


@pytest.fixture
def fake_build(tmp_path):
    """Run the generator on a fake zip with the real folder layout. Return its examples and the source bytes."""
    source_bytes = {}
    for folder_index, folder in enumerate(["Training", "Testing"]):
        for label_index, label in enumerate(LABELS):
            for image_index in range(2):
                # The builder matches the extension case insensitively, so include one upper case name.
                extension = "JPG" if image_index == 1 else "jpg"
                name = f"{folder}/{label}/{folder[:2]}-{label[:2]}_{image_index}.{extension}"
                source_bytes[name] = image_bytes(color=(folder_index * 120, label_index * 60, image_index * 200))
    archive_path = write_zip(
        tmp_path / "brain_tumor_mri.zip",
        {**source_bytes, "README.md": b"not an image", "Training/glioma/notes.txt": b"not an image"},
    )
    builder = object.__new__(BrainTumorMRI)
    examples = {split: dict(builder._iter_examples(archive_path, split)) for split in ["train", "test"]}
    return examples, source_bytes


def test_fake_build_follows_published_folders(fake_build):
    examples, source_bytes = fake_build
    assert all(name.startswith("Training/") for name in examples["train"])
    assert all(name.startswith("Testing/") for name in examples["test"])
    assert set(examples["train"]) | set(examples["test"]) == set(source_bytes), "non-image files are skipped"
    for split_examples in examples.values():
        for name, example in split_examples.items():
            assert example["label"] == name.split("/")[1]
            assert example["image"] == source_bytes[name], "JPEG bytes are stored unchanged"


@pytest.mark.parametrize("split", ["train", "test"])
def test_brain_tumor_mri_dataset(split):
    per_class = IMAGES_PER_CLASS[split]

    def balanced(dataset, sample):
        assert dict(Counter(dataset.column("label"))) == dict.fromkeys(range(4), per_class)

    assert_image_classification(
        BrainTumorMRI, {split: 4 * per_class}, num_classes=4, class_names=LABELS, extra=balanced
    )
