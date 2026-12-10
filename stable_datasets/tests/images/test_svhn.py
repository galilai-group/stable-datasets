from stable_datasets.images import SVHN
from stable_datasets.tests.images._contract import assert_image_classification


def test_svhn_dataset():
    assert_image_classification(
        SVHN,
        {"train": 73257, "test": 26032},
        num_classes=10,
        shape=(32, 32, 3),
    )
