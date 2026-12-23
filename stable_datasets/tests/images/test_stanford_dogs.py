import io

import numpy as np
import pytest
from PIL import Image

from stable_datasets.images import StanfordDogs
from stable_datasets.images.stanford_dogs import _to_rgb_bytes
from stable_datasets.tests.images._contract import assert_image_classification, image_bytes


NUM_CLASSES = 120


def test_to_rgb_bytes_keeps_rgb_unchanged():
    rgb = image_bytes("RGB")
    assert _to_rgb_bytes(rgb) is rgb


# RGBA/PNG is the real case: the archive's one non-RGB file is an RGBA PNG named .jpg.
@pytest.mark.parametrize(("mode", "fmt"), [("L", "JPEG"), ("CMYK", "JPEG"), ("RGBA", "PNG")])
def test_to_rgb_bytes_converts_non_rgb(mode, fmt):
    converted = Image.open(io.BytesIO(_to_rgb_bytes(image_bytes(mode, fmt=fmt))))
    assert converted.mode == "RGB", f"Expected RGB after conversion from {mode} {fmt}, got {converted.mode}."


def _check_train(dataset, sample):
    assert (np.bincount(dataset.column("label"), minlength=NUM_CLASSES) == 100).all(), "Expected 100 images per class."
    names = dataset.info.features["label"].names
    assert len(names) == NUM_CLASSES and names[0] == "Chihuahua" and names[-1] == "African_hunting_dog"


def test_stanford_dogs_dataset():
    assert_image_classification(
        StanfordDogs, {"train": 12000}, num_classes=NUM_CLASSES, channels=3, extra=_check_train
    )
    dogs_test = StanfordDogs(split="test")
    assert len(dogs_test) == 8580
    assert set(dogs_test.column("label")) == set(range(NUM_CLASSES))
    # Every stored image is RGB (the archive has one RGBA PNG); read only each header to stay light on memory.
    for ds in (StanfordDogs(split="train"), dogs_test):
        for raw_bytes in ds.column("image"):
            assert Image.open(io.BytesIO(raw_bytes)).mode == "RGB"
