import numpy as np
import pytest

from stable_datasets.images import MNISTC
from stable_datasets.tests.images._contract import assert_image_classification


@pytest.mark.parametrize("config_name", ["shot_noise", "canny_edges", "identity"])
def test_mnist_c_dataset(config_name):
    assert_image_classification(
        MNISTC,
        {"train": 60000, "test": 10000},
        num_classes=10,
        shape=(28, 28),
        mode="L",
        class_names=[str(i) for i in range(10)],
        all_classes=True,
        load_kwargs={"config_name": config_name},
    )


def test_mnist_c_corruptions_share_labels_but_differ_from_identity():
    """Corruptions are applied to the same MNIST images in the same order as the clean reference."""
    clean = MNISTC(config_name="identity", split="test")
    corrupted = MNISTC(config_name="canny_edges", split="test")
    np.testing.assert_array_equal(clean.column("label"), corrupted.column("label"))

    clean_images = np.stack([np.array(clean[i]["image"]) for i in range(16)])
    corrupted_images = np.stack([np.array(corrupted[i]["image"]) for i in range(16)])
    assert not np.array_equal(clean_images, corrupted_images), "Corrupted images should differ from identity."
