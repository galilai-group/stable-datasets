from stable_datasets.images import Caltech256
from stable_datasets.tests.images._contract import assert_image_classification


def test_caltech256_dataset():
    assert_image_classification(
        Caltech256,
        {"train": 30607},
        num_classes=257,
        channels=3,
        mode="RGB",
    )
