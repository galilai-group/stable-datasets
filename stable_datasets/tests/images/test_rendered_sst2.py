import numpy as np
import pytest

from stable_datasets.images import RenderedSST2
from stable_datasets.tests.images._contract import assert_image_classification


@pytest.mark.parametrize(
    "split, expected_num_samples, expected_counts",
    [
        ("train", 6920, [3310, 3610]),
        ("validation", 872, [428, 444]),
        ("test", 1821, [912, 909]),
    ],
)
def test_rendered_sst2_dataset(split, expected_num_samples, expected_counts):
    def class_counts(dataset, sample):
        counts = np.bincount(dataset.column("label"), minlength=2).tolist()
        assert counts == expected_counts, f"Expected {split} class counts {expected_counts}, got {counts}."

    assert_image_classification(
        RenderedSST2,
        {split: expected_num_samples},
        num_classes=2,
        shape=(448, 448, 3),
        size=(448, 448),
        mode="RGB",
        class_names=["negative", "positive"],
        extra=class_counts,
    )
