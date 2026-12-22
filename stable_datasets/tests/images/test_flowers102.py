from stable_datasets.images import Flowers102
from stable_datasets.tests.images._contract import assert_image_classification


def test_flowers102_dataset():
    assert_image_classification(
        Flowers102,
        {"train": 1020, "validation": 1020, "test": 6149},
        num_classes=102,
        channels=3,
    )
