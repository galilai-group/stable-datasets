from stable_datasets.images import BelgiumTSC
from stable_datasets.tests.images._contract import assert_image_classification


def test_belgium_tsc_dataset():
    assert_image_classification(
        BelgiumTSC,
        {"train": 4575, "test": 2520},
        num_classes=62,
        channels=3,
    )
