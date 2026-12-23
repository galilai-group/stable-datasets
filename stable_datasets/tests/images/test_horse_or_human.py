import pytest
import requests
from PIL import Image

from stable_datasets.images import HorseOrHuman
from stable_datasets.tests.images._contract import assert_image_classification, image_bytes, write_zip


def _png(mode="RGB", color=(255, 0, 0)):
    return image_bytes(mode, (300, 300), "PNG", color={"RGB": color, "RGBA": (255, 0, 0, 128), "L": 128}[mode])


def _rows(path, split="train"):
    return list(object.__new__(HorseOrHuman)._iter_examples(path, split=split))


@pytest.fixture
def archive(tmp_path):
    return write_zip(
        tmp_path / "horse_or_human.zip",
        {
            "horses/horse01.png": _png(color=(255, 0, 0)),
            "horses/horse02.png": _png(color=(0, 255, 0)),
            "humans/human01.png": _png(color=(0, 0, 255)),
        },
    )


@pytest.mark.parametrize("split", ["train", "test"])
def test_local_zip_labels_and_pixels(archive, split):
    rows = _rows(archive, split)
    assert [sample["label"] for _, sample in rows] == [0, 0, 1]
    assert len({key for key, _ in rows}) == 3
    for (_, sample), color in zip(rows, [(255, 0, 0), (0, 255, 0), (0, 0, 255)]):
        assert set(sample) == {"image", "label"}
        assert isinstance(sample["image"], Image.Image) and sample["image"].mode == "RGB"
        assert sample["image"].getpixel((0, 0)) == color


@pytest.mark.parametrize("split", ["validation", "invalid", "", None])
def test_invalid_splits(archive, split):
    with pytest.raises(ValueError, match="Unknown split"):
        _rows(archive, split)


@pytest.mark.parametrize("mode", ["L", "RGBA"])
def test_rgb_conversion(tmp_path, mode):
    ((_, sample),) = _rows(write_zip(tmp_path / "images.zip", {"horses/sample.png": _png(mode)}))
    assert sample["image"].mode == "RGB" and sample["image"].size == (300, 300)


def test_ignores_non_images_and_unknown_classes(tmp_path):
    path = write_zip(
        tmp_path / "images.zip",
        {
            "README.txt": b"Example dataset",
            "horses/notes.txt": b"Not an image",
            "horses/horse.png": _png(),
            "cats/cat.png": _png(),
            "humans/human.png": _png(),
        },
    )
    assert [sample["label"] for _, sample in _rows(path)] == [0, 1]


_HORSE_OR_HUMAN_TRAIN_URL = "https://storage.googleapis.com/learning-datasets/horse-or-human.zip"


def test_real_data():
    try:
        head = requests.head(_HORSE_OR_HUMAN_TRAIN_URL, timeout=30)
        if head.status_code in (403, 404):
            pytest.skip(f"upstream dataset unavailable (HTTP {head.status_code})")
    except requests.RequestException as exc:
        pytest.skip(f"upstream dataset unreachable: {exc}")

    assert_image_classification(
        HorseOrHuman,
        {"train": 1027, "test": 256},
        num_classes=2,
        shape=(300, 300, 3),
        mode="RGB",
        class_names=["horses", "humans"],
        all_classes=True,
    )
