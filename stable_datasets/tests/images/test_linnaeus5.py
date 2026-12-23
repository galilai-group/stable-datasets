from stable_datasets.images import Linnaeus5
from stable_datasets.tests.images._contract import assert_image_classification


def test_linnaeus5_dataset():
    assert_image_classification(
        Linnaeus5,
        {"train": 6000, "test": 2000},
        num_classes=5,
        shape=(256, 256, 3),
    )
