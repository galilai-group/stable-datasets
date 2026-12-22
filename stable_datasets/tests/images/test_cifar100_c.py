from stable_datasets.images import CIFAR100C
from stable_datasets.images._cifar_c import CORRUPTIONS
from stable_datasets.tests.images._contract import assert_image_classification


def test_cifar100_c_dataset():
    def corruption_metadata(dataset, sample):
        assert sample["corruption_name"] in CORRUPTIONS
        assert 1 <= sample["corruption_level"] <= 5

    assert_image_classification(
        CIFAR100C,
        {"test": 19 * 5 * 10000},
        keys=["image", "label", "corruption_name", "corruption_level"],
        num_classes=100,
        shape=(32, 32, 3),
        extra=corruption_metadata,
    )
