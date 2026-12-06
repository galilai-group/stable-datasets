from stable_datasets.images import CUB200
from stable_datasets.tests.images._contract import assert_image_classification


def test_cub200_dataset():
    assert_image_classification(
        CUB200,
        {"train": 5994, "test": 5794},
        num_classes=200,
        channels=3,
    )
