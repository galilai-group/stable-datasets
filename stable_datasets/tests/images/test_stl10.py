from stable_datasets.images import STL10
from stable_datasets.tests.images._contract import assert_image_classification


def test_stl10_dataset():
    def unlabeled_split_has_label_minus_one(dataset, sample):
        assert STL10(split="unlabeled")[0]["label"] == -1

    assert_image_classification(
        STL10,
        {"train": 5000, "test": 8000, "unlabeled": 100000},
        num_classes=10,
        shape=(96, 96, 3),
        extra=unlabeled_split_has_label_minus_one,
    )
