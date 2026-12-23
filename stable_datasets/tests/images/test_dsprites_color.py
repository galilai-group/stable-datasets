from stable_datasets.images import DSpritesColor
from stable_datasets.tests.images._contract import assert_dsprites_factors, assert_image_classification


def test_dsprites_color_dataset():
    def factors_and_color(dataset, sample):
        assert_dsprites_factors(dataset, sample)
        assert len(sample["colorRGB"]) == 3 and all(0.5 <= c <= 1.0 for c in sample["colorRGB"])

    assert_image_classification(
        DSpritesColor,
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
            "colorRGB",
            "shapeValue",
            "scaleValue",
            "orientationValue",
            "posXValue",
            "posYValue",
        ],
        shape=(64, 64, 3),
        extra=factors_and_color,
    )
