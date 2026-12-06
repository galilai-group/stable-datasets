import pytest

from stable_datasets.images import Country211
from stable_datasets.tests.images._contract import assert_image_classification


pytestmark = pytest.mark.large


def test_country211_dataset():
    assert_image_classification(
        Country211,
        {"train": 31650, "test": 21100, "valid": 10550},
        num_classes=212,
        channels=3,
    )
