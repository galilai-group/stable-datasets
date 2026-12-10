import numpy as np
from PIL import Image

from stable_datasets.images import Shapes3D


FACTORS = ("floor", "wall", "object", "scale", "shape", "orientation")
FACTOR_SIZES = (10, 10, 10, 8, 4, 15)


def test_shapes3d_dataset():
    train = Shapes3D(split="train")
    assert len(train) == 10 * 10 * 10 * 8 * 4 * 15

    sample = train[0]
    assert set(sample) == {"image", "label", "label_index", *FACTORS, *(f"{name}_idx" for name in FACTORS)}
    assert isinstance(sample["image"], Image.Image)
    assert np.array(sample["image"]).shape == (64, 64, 3)
    assert len(sample["label"]) == len(sample["label_index"]) == 6
    for i, (name, size) in enumerate(zip(FACTORS, FACTOR_SIZES)):
        assert sample["label"][i] == sample[name]
        assert sample["label_index"][i] == sample[f"{name}_idx"]
        assert 0 <= sample[f"{name}_idx"] < size
