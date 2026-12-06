from collections import Counter

import numpy as np

from stable_datasets.core.utils import download
from stable_datasets.images import OlivettiFaces
from stable_datasets.tests.images._contract import assert_image_classification


def _check_balanced(per_class):
    def check(dataset, sample):
        counts = Counter(dataset.column("label"))
        assert all(counts[label] == per_class for label in range(40))

    return check


def test_olivetti_faces_dataset():
    """Validate the Olivetti Faces dataset and its splits (8 train and 2 test images of each identity)."""
    for split, size, per_class in (("train", 320, 8), ("test", 80, 2)):
        assert_image_classification(
            OlivettiFaces,
            {split: size},
            num_classes=40,
            shape=(64, 64),
            mode="L",
            size=(64, 64),
            all_classes=True,
            extra=_check_balanced(per_class),
        )


def test_olivetti_faces_source_consistency():
    """Compare all 400 examples against the cached original MAT file."""
    from scipy.io import loadmat

    source_info = OlivettiFaces.SOURCE["assets"]["train"]
    source_path = download(source_info)

    raw_faces = loadmat(source_path)["faces"]
    assert raw_faces.shape == (4096, 400)

    expected_images = raw_faces.T.copy().reshape(400, 64, 64).transpose(0, 2, 1)

    train_ds = OlivettiFaces(split="train")
    test_ds = OlivettiFaces(split="test")

    train_indices = set()
    test_indices = set()

    for identity in range(40):
        for position in range(10):
            source_index = identity * 10 + position

            if position < 8:
                sample = train_ds[identity * 8 + position]
                train_indices.add(source_index)
            else:
                sample = test_ds[identity * 2 + position - 8]
                test_indices.add(source_index)

            np.testing.assert_array_equal(
                np.asarray(sample["image"]),
                expected_images[source_index],
            )
            assert int(sample["label"]) == identity

    assert len(train_indices) == 320
    assert len(test_indices) == 80
    assert train_indices.isdisjoint(test_indices)
    assert train_indices | test_indices == set(range(400))
