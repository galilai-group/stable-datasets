from stable_datasets.images import BeeDataset
from stable_datasets.tests.images._contract import assert_image_classification


LABELS = ["varroa", "pollen", "wasps", "cooling"]


def test_bee_dataset():
    def binary_labels(dataset, sample):
        for name in LABELS:
            assert sample[name] in (0, 1), f"Label '{name}' should be 0 or 1, got {sample[name]}."
            assert dataset.info.features[name].dtype == "int32"

    assert_image_classification(
        BeeDataset,
        {"train": 7490},
        keys=["image", *LABELS],
        shape=(300, 150, 3),
        mode="RGB",
        size=(150, 300),
        extra=binary_labels,
    )
