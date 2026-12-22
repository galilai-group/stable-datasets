import numpy as np
from PIL import Image

from stable_datasets.images import SmallNORB


FACTORS = ("category", "instance", "elevation", "azimuth", "lighting")
FACTOR_SIZES = (5, 10, 9, 18, 6)


def test_smallnorb_dataset():
    train = SmallNORB(split="train")
    assert len(train) == 24300

    sample = train[0]
    assert set(sample) == {"left_image", "right_image", "label", *FACTORS}
    for side in ("left_image", "right_image"):
        assert isinstance(sample[side], Image.Image)
        pixels = np.array(sample[side])
        assert pixels.shape == (96, 96) and pixels.dtype == np.uint8
    assert len(sample["label"]) == 5
    for i, (name, size) in enumerate(zip(FACTORS, FACTOR_SIZES)):
        assert 0 <= sample[name] < size
        assert sample["label"][i] == sample[name]
