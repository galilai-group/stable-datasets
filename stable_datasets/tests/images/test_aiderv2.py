from stable_datasets.images import AIDERv2
from stable_datasets.tests.images._contract import assert_image_classification


def test_aiderv2():
    assert_image_classification(
        AIDERv2,
        {"train": 13399, "validation": 1670, "test": 1654},
        num_classes=4,
        channels=3,
        mode="RGB",
        size=(224, 224),
        class_names=["Earthquake", "Flood", "Normal", "Wildfire"],
    )
