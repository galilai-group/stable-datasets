from stable_datasets.images import DSpritesScream
from stable_datasets.tests.images._contract import assert_dsprites_factors, assert_image_classification


def test_dsprites_scream_dataset():
    assert_image_classification(
        DSpritesScream,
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
