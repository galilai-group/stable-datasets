from stable_datasets.images import DTD
from stable_datasets.tests.images._contract import assert_image_classification


def test_dtd_dataset():
    assert_image_classification(
        DTD,
        {"train": 1880, "test": 1880, "validation": 1880},
        num_classes=47,
        channels=3,
    )
