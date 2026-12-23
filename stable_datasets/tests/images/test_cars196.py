from stable_datasets.images import Cars196
from stable_datasets.tests.images._contract import assert_image_classification


def test_cars196_dataset():
    assert_image_classification(
        Cars196,
        {"train": 8144, "test": 8041},
        num_classes=196,
        channels=3,
    )
