from stable_datasets.images import Food101
from stable_datasets.tests.images._contract import assert_image_classification


def test_food101_dataset():
    assert_image_classification(
        Food101,
        {"train": 75750, "test": 25250},
        num_classes=101,
        channels=3,
    )
