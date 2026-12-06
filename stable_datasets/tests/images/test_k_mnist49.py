from stable_datasets.images import KMNIST49
from stable_datasets.tests.images._contract import assert_image_classification


NUM_CLASSES = 49


def _check_class_names(train, sample):
    names = train.info.features["label"].names
    # Index 48 is the hiragana iteration mark (U+309D).
    assert len(names) == NUM_CLASSES
    assert names[0] == "a" and names[47] == "n" and names[48] == "iteration_mark"


def test_kmnist49_dataset():
    assert_image_classification(
        KMNIST49,
        {"train": 232365, "test": 38547},
        num_classes=NUM_CLASSES,
        shape=(28, 28),
        extra=_check_class_names,
    )
    assert set(KMNIST49(split="test").column("label").tolist()) == set(range(NUM_CLASSES))
