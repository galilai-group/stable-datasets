"""Integration test using the official full-resolution Imagewoof archive."""

from stable_datasets.images import Imagewoof
from stable_datasets.tests.images._contract import assert_image_classification


def test_imagewoof_dataset() -> None:
    # The source archive's val directory is exposed as validation, not test. Full-resolution images vary in size.
    assert_image_classification(Imagewoof, {"train": 9025, "validation": 3929}, num_classes=10, channels=3, mode="RGB")
