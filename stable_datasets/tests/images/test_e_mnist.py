from stable_datasets.images import EMNIST
from stable_datasets.tests.images._contract import assert_image_classification


def test_emnist_digits_dataset():
    """The 'digits' configuration mimics MNIST (0-9) with many more samples."""
    assert_image_classification(
        EMNIST,
        {"train": 240000, "test": 40000},
        num_classes=10,
        shape=(28, 28),
        load_kwargs={"config_name": "digits"},
    )


def test_emnist_letters_dataset():
    """The 'letters' configuration is re-indexed to 0-25 (the source labels 1-26)."""
    train = EMNIST(config_name="letters", split="train")
    assert len(train) == 124800
    labels = [train[i]["label"] for i in range(100)]
    assert 0 <= min(labels) and max(labels) <= 25, "Label indexing fix might be missing."
    assert len(EMNIST(config_name="letters", split="test")) == 20800
