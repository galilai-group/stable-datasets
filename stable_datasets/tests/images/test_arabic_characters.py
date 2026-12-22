from stable_datasets.images import ArabicCharacters
from stable_datasets.tests.images._contract import assert_image_classification


def test_arabic_characters_dataset():
    assert_image_classification(
        ArabicCharacters,
        {"train": 13440, "test": 3360},
        num_classes=28,
        shape=(32, 32),
    )
