from collections import Counter

from stable_datasets.images import PatternNet
from stable_datasets.images.patternnet import CLASS_NAMES
from stable_datasets.tests.images._contract import assert_image_classification


def test_patternnet_dataset():
    """Download PatternNet and check split sizes, per-class counts, and that the source JPEG is stored unchanged."""

    def check(dataset, sample):
        assert sample["image"].format == "JPEG", "Expected the source JPEG to be stored unchanged."
        assert Counter(dataset.column("label")) == dict.fromkeys(range(38), 640)

    assert_image_classification(
        PatternNet,
        {"train": 24320, "test": 6080},
        num_classes=38,
        shape=(256, 256, 3),
        class_names=CLASS_NAMES,
        extra=check,
    )
    assert Counter(PatternNet(split="test").column("label")) == dict.fromkeys(range(38), 160)
