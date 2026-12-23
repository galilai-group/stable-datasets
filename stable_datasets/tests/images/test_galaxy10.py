import numpy as np

from stable_datasets.images import Galaxy10Decal
from stable_datasets.tests.images._contract import assert_image_classification


CLASS_NAMES = [
    "Disturbed Galaxies",
    "Merging Galaxies",
    "Round Smooth Galaxies",
    "In-between Round Smooth Galaxies",
    "Cigar Shaped Smooth Galaxies",
    "Barred Spiral Galaxies",
    "Unbarred Tight Spiral Galaxies",
    "Unbarred Loose Spiral Galaxies",
    "Edge-on Galaxies without Bulge",
    "Edge-on Galaxies with Bulge",
]


def _check_astronomical_metadata(dataset, sample):
    for field in ("ra", "dec", "redshift", "pxscale"):
        assert isinstance(sample[field], float | np.floating), f"{field} should be a float."
    assert 0 <= sample["ra"] <= 360 and -90 <= sample["dec"] <= 90
    # Some galaxies have no redshift (NaN), and small negative values are measurement error.
    assert np.isnan(sample["redshift"]) or sample["redshift"] >= -0.01
    assert sample["pxscale"] > 0


def test_galaxy10_dataset():
    assert_image_classification(
        Galaxy10Decal,
        {"train": 17736},
        num_classes=10,
        shape=(256, 256, 3),
        keys=("image", "label", "ra", "dec", "redshift", "pxscale"),
        class_names=CLASS_NAMES,
        extra=_check_astronomical_metadata,
    )
