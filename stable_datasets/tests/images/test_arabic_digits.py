from stable_datasets.images import ArabicDigits
from stable_datasets.tests.images._contract import assert_image_classification


def test_arabic_digits_dataset():
    assert_image_classification(
        ArabicDigits,
        {"train": 60000, "test": 10000},
        num_classes=10,
        shape=(28, 28),
    )
