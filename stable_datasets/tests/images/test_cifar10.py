from stable_datasets.images import CIFAR10
from stable_datasets.tests.images._contract import assert_image_classification


def test_cifar10_dataset():
    assert_image_classification(
        CIFAR10,
        {"train": 50000, "test": 10000},
        num_classes=10,
        shape=(32, 32, 3),
    )
