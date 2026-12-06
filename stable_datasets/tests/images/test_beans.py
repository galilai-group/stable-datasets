import pytest

from stable_datasets.images import Beans
from stable_datasets.tests.images._contract import assert_image_classification


@pytest.mark.skip(reason="Beans dataset host (storage.googleapis.com/ibean/) is down")
def test_beans_dataset():
    assert_image_classification(
        Beans,
        {"train": None, "validation": None, "test": None},
        num_classes=3,
        channels=3,
        class_names=["healthy", "angular_leaf_spot", "bean_rust"],
    )
