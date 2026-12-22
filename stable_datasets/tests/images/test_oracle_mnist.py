import numpy as np
import pytest

from stable_datasets.images import OracleMNIST
from stable_datasets.tests.images._contract import assert_image_classification


CLASS_NAMES = ["big", "sun", "moon", "cattle", "next", "field", "not", "arrow", "time", "wood"]


@pytest.mark.parametrize(
    "split, expected_num_samples, expected_counts",
    [
        ("train", 27222, [2433, 2765, 2668, 2614, 2610, 2328, 2710, 2360, 3335, 3399]),
        ("test", 3000, [300] * 10),
    ],
)
def test_oracle_mnist_dataset(split, expected_num_samples, expected_counts):
    def check_counts(dataset, sample):
        assert np.bincount(dataset.column("label"), minlength=10).tolist() == expected_counts

    assert_image_classification(
        OracleMNIST,
        {split: expected_num_samples},
        num_classes=10,
        shape=(28, 28),
        size=(28, 28),
        class_names=CLASS_NAMES,
        extra=check_counts,
    )
