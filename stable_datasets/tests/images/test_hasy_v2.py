import numpy as np

from stable_datasets.images import HASYv2
from stable_datasets.tests.images._contract import assert_image_classification


def test_hasy_v2_fold1_integrity():
    """The default benchmark split: 'fold-1' is the default config and covers every sample once."""
    assert_image_classification(HASYv2, {"train": None, "test": None}, num_classes=369, shape=(32, 32, 3))
    train, test = HASYv2(config_name="fold-1", split="train"), HASYv2(config_name="fold-1", split="test")
    assert len(train) + len(test) == 168233
    assert train.info.config_name == "fold-1" == HASYv2(split="train").info.config_name


def test_hasy_v2_fold_switching():
    """A different fold is a different train/test partition of the same samples."""
    fold1 = HASYv2(config_name="fold-1", split="test")
    fold5 = HASYv2(config_name="fold-5", split="test")
    assert fold5.info.config_name == "fold-5" and len(fold5) > 10000
    if len(fold1) == len(fold5):
        first, other = fold1[0], fold5[0]
        assert (
            first["label"] != other["label"]
            or np.array(first["image"]).tobytes() != np.array(other["image"]).tobytes()
        )
