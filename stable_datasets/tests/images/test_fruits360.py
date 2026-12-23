from stable_datasets.images import Fruits360
from stable_datasets.tests.images._contract import assert_image_classification


def test_fruits360_dataset():
    def unique_class_names(dataset, sample):
        # Case-variant upstream folders are merged into one class.
        names = dataset.info.features["label"].names
        assert len(names) == 274
        assert len({name.lower() for name in names}) == 274, "Class names should be unique ignoring case."

    assert_image_classification(
        Fruits360,
        {"train": 147416, "test": 49106},
        num_classes=274,
        shape=(100, 100, 3),
        extra=unique_class_names,
    )
