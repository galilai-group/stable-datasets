import numpy as np

from stable_datasets.core.utils import download
from stable_datasets.images import Optdigits
from stable_datasets.tests.images._contract import assert_image_classification


def test_optdigits_dataset():
    """Validate the UCI Optdigits dataset and its official splits."""
    for split, size in (("train", 3823), ("test", 1797)):
        assert_image_classification(
            Optdigits, {split: size}, num_classes=10, shape=(8, 8), mode="L", size=(8, 8), all_classes=True
        )


def test_optdigits_source_consistency():
    """Compare all 5,620 examples against cached UCI source files."""

    for split, expected_count in [
        ("train", 3823),
        ("test", 1797),
    ]:
        source_info = Optdigits.SOURCE["assets"][split]
        source_path = download(source_info)

        source_data = np.loadtxt(
            source_path,
            delimiter=",",
            dtype=np.int32,
        )

        dataset = Optdigits(split=split)

        assert source_data.shape == (expected_count, 65)
        assert len(dataset) == expected_count

        for index in range(expected_count):
            raw_pixels = source_data[index, :-1].reshape(8, 8)

            expected_image = np.rint(raw_pixels * (255.0 / 16.0)).astype(np.uint8)

            sample = dataset[index]

            np.testing.assert_array_equal(
                np.asarray(sample["image"]),
                expected_image,
            )
            assert int(sample["label"]) == int(source_data[index, -1])
