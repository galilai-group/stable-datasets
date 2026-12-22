from stable_datasets.images import TinyImagenet
from stable_datasets.tests.images._contract import assert_image_classification


def test_tiny_imagenet_dataset():
    assert_image_classification(
        TinyImagenet,
        {"train": 100000, "validation": 10000, "test": 10000},
        num_classes=200,
        shape=(64, 64, 3),
    )
