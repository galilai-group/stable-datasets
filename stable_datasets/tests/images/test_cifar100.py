from stable_datasets.images import CIFAR100
from stable_datasets.tests.images._contract import assert_class_label, assert_image_classification


def test_cifar100_dataset():
    assert_image_classification(
        CIFAR100,
        {"train": 50000, "test": 10000},
        keys=["image", "label", "superclass"],
        num_classes=100,
        shape=(32, 32, 3),
        extra=lambda dataset, sample: assert_class_label(sample["superclass"], 20),
    )
