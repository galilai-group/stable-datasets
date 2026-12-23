from stable_datasets.images import NotMNIST
from stable_datasets.tests.images._contract import assert_image_classification


def test_not_mnist_dataset():
    assert_image_classification(
        NotMNIST,
        {"train": 60000, "test": 10000},
        num_classes=10,
        shape=(28, 28),
    )
