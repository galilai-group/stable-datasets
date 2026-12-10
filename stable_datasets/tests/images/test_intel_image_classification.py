import io
import zipfile

import pytest
from PIL import Image

from stable_datasets.core.splits import Split
from stable_datasets.images.intel_image_classification import IntelImageClassification
from stable_datasets.tests.images._contract import builder_instance, image_bytes, write_zip


COUNTS = {Split.TRAIN: 108, Split.VALIDATION: 12, Split.TEST: 18}


def _builder():
    return builder_instance(IntelImageClassification)


@pytest.fixture
def intel_archive(tmp_path):
    jpeg = image_bytes(color="green")
    entries = {"seg_pred/seg_pred/unlabeled.jpg": jpeg}  # prediction images have no class labels
    for label in IntelImageClassification.CLASS_NAMES:
        entries.update({f"seg_train/seg_train/{label}/{i}.jpg": jpeg for i in range(20)})
        entries.update({f"seg_test/seg_test/{label}/{i}.jpg": jpeg for i in range(3)})
    return write_zip(tmp_path / "intel.zip", entries)


def test_split_members_are_deterministic_disjoint_and_sized(intel_archive):
    with zipfile.ZipFile(intel_archive) as archive:
        splits = IntelImageClassification._split_members(archive)
        assert splits == IntelImageClassification._split_members(archive)
    assert {split: len(members) for split, members in splits.items()} == COUNTS
    assert len({m for members in splits.values() for m in members}) == sum(COUNTS.values())


@pytest.mark.parametrize(("split", "expected_count"), COUNTS.items())
def test_iter_examples(intel_archive, split, expected_count):
    examples = list(_builder()._iter_examples(data_path=intel_archive, split=split))
    assert len(examples) == expected_count
    for key, example in examples:
        assert key.endswith(".jpg") and 0 <= example["label"] < 6
        with Image.open(io.BytesIO(example["image"])) as image:
            assert image.size == (8, 8)


def test_unknown_split(intel_archive):
    with pytest.raises(ValueError, match="Unknown Intel"):
        list(_builder()._iter_examples(data_path=intel_archive, split="invalid"))


def test_empty_archive(tmp_path):
    archive_path = write_zip(tmp_path / "empty.zip", {"README.txt": b"empty"})
    with pytest.raises(ValueError, match="No Intel"):
        list(_builder()._iter_examples(data_path=archive_path, split=Split.TRAIN))


@pytest.fixture(scope="module")
def real_intel_dataset(tmp_path_factory):
    """Exercise the public loader, real Kaggle archive and fresh processed caches."""
    return IntelImageClassification(
        split=None,
        download_dir=tmp_path_factory.mktemp("intel-downloads"),
        processed_cache_dir=tmp_path_factory.mktemp("intel-processed"),
    )


def test_real_intel_dataset(real_intel_dataset):
    expected_counts = {Split.TRAIN: 12632, Split.VALIDATION: 1402, Split.TEST: 3000}
    expected_labels = ["buildings", "forest", "glacier", "mountain", "sea", "street"]
    assert set(real_intel_dataset) == set(expected_counts)
    for split, count in expected_counts.items():
        dataset = real_intel_dataset[split]
        assert len(dataset) == count
        assert dataset.info.features["label"].names == expected_labels
        assert set(dataset.column("label")) == set(range(6))
        for index in (0, count // 2, count - 1):
            sample = dataset[index]
            assert set(sample) == {"image", "label"}
            assert isinstance(sample["image"], Image.Image)
            assert sample["image"].mode == "RGB"
            assert min(sample["image"].size) > 0
            assert isinstance(sample["label"], int)
            assert 0 <= sample["label"] < 6

    archives = list(real_intel_dataset._stable_datasets_download_dir.glob("intel-image-classification.*.zip"))
    assert len(archives) == 1
    with zipfile.ZipFile(archives[0]) as archive:
        names = archive.namelist()
        assert any(name.startswith("seg_pred/") for name in names)
        official_test = {name for name in names if name.startswith("seg_test/") and name.endswith(".jpg")}
        splits = IntelImageClassification._split_members(archive)
    assert len(official_test) == 3000
    assert set(splits[Split.TEST]) == official_test
    assert all(not name.startswith("seg_pred/") for members in splits.values() for name in members)


def test_real_intel_cache_reopens_offline(real_intel_dataset, monkeypatch):
    def unexpected_download(*args, **kwargs):
        pytest.fail("A processed-cache hit should not download the dataset")

    monkeypatch.setattr("stable_datasets.core.utils.bulk_download", unexpected_download)
    reloaded = IntelImageClassification(
        split=Split.TEST,
        processed_cache_dir=real_intel_dataset._stable_datasets_processed_cache_dir,
    )
    assert len(reloaded) == 3000
    assert reloaded[0]["image"].mode == "RGB"
