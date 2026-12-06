from stable_datasets.images import DSpritesNoise
from stable_datasets.tests.images._contract import assert_dsprites_factors, assert_image_classification


def test_dsprites_noise_dataset():
    assert_image_classification(
        DSpritesNoise,
        {"train": 737280},
        keys=[
            "image",
            "index",
            "label",
            "label_values",
            "color",
            "shape",
            "scale",
            "orientation",
            "posX",
            "posY",
            "colorValue",
            "shapeValue",
            "scaleValue",
            "orientationValue",
            "posXValue",
            "posYValue",
        ],
        shape=(64, 64, 3),
        extra=assert_dsprites_factors,
    )
