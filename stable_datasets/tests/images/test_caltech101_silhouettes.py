import numpy as np

from stable_datasets.images import Caltech101Silhouettes
from stable_datasets.tests.images._contract import assert_image_classification


EXPECTED_SIZES = {"train": 4100, "validation": 2264, "test": 2307}


def test_caltech101_silhouettes_dataset():
    def silhouette_content(train, sample):
        images = np.stack([np.array(train[i]["image"]) for i in range(64)])
        assert set(np.unique(images).tolist()) == {0, 255}, "Silhouettes should be binary {0, 255}."
        assert images.mean() > 127, "Expected white background (255) to dominate; images may be inverted."

        # Rows 11-16 of image row 15 are the silhouette's stem; a transposed reshape would move it.
        stem_row = np.array(sample["image"])[15]
        assert (stem_row[11:17] == 0).all() and (stem_row[:11] == 255).all() and (stem_row[17:] == 255).all(), (
            "Images appear transposed; expected Fortran-order reshape."
        )

        for name in EXPECTED_SIZES:
            labels = Caltech101Silhouettes(split=name).column("label")
            assert labels.min() == 0 and labels.max() == 100, f"{name}: labels should span 0-100."
        train_labels = train.column("label")
        assert len(np.unique(train_labels)) == 101, "Expected all 101 classes in the train split."
        assert np.bincount(train_labels).max() == 100, "Train split caps each class at 100 instances."

        names = train.info.features["label"].names
        assert len(names) == 101
        assert names[0] == "Airplanes Side 2" and names[-1] == "yin yang"
        assert names[sample["label"]] == "lamp", "Expected the first train sample to be a lamp."

    assert_image_classification(
        Caltech101Silhouettes,
        EXPECTED_SIZES,
        num_classes=101,
        shape=(28, 28),
        mode="L",
        extra=silhouette_content,
    )
