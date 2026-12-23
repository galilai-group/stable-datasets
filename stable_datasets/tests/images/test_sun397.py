import pytest

from stable_datasets.images import SUN397
from stable_datasets.tests.images._contract import assert_class_label, assert_pil_image


pytestmark = pytest.mark.large


def test_sun397_dataset():
    sun397 = SUN397(split="train")
    partition_01 = SUN397("partition_01")
    assert len(sun397) == 108754
    assert len(partition_01["train"]) == len(partition_01["test"]) == 50 * 397

    test_samples = [
        sun397[0],
        sun397[len(sun397) // 2],
        sun397[len(sun397) - 1],
        *(partition_01[split][i] for split in ("train", "test") for i in (0, 25 * 397, 50 * 397 - 1)),
    ]
    for sample in test_samples:
        assert set(sample) == {"image", "label"}
        assert_pil_image(sample["image"], channels=3, mode="RGB")
        assert_class_label(sample["label"], 397)
