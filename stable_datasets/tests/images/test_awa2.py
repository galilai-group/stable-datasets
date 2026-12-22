import pytest

from stable_datasets.images import AWA2
from stable_datasets.tests.images._contract import assert_image_classification


pytestmark = pytest.mark.large


def test_awa2_dataset():
    assert_image_classification(
        AWA2,
        {"train": None},
        num_classes=50,
        channels=3,
    )
