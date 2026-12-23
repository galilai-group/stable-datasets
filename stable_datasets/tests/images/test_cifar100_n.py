from stable_datasets.images import CIFAR100N
from stable_datasets.tests.images._contract import assert_class_label, assert_image_classification


def test_cifar100n_dataset():
    def superclass_and_noisy_label(dataset, sample):
        assert_class_label(sample["superclass"], 20)
        assert_class_label(sample["noisy_label"], 100)
        assert CIFAR100N(split="test")[0]["noisy_label"] is None, "The test split has no annotations."

    assert_image_classification(
        CIFAR100N,
        {"train": 50000, "test": 10000},
        keys=["image", "label", "superclass", "noisy_label"],
        num_classes=100,
        shape=(32, 32, 3),
        extra=superclass_and_noisy_label,
    )
