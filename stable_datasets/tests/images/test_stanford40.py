import io
import zipfile
from collections import Counter

import pytest
from PIL import Image

from stable_datasets.images.stanford40 import Stanford40, _to_rgb_bytes
from stable_datasets.tests.images._contract import (
    assert_cache_reopens_offline,
    assert_image_classification,
    builder_instance,
    image_bytes,
    offline_kwargs,
    patch_download,
    write_zip,
)


DOWNLOAD = "stable_datasets.images.stanford40.bulk_download"


def _builder():
    return builder_instance(Stanford40)


def _write_splits(path, train, test):
    return write_zip(
        path, {"ImageSplits/train.txt": "\n".join(train) + "\n", "ImageSplits/test.txt": "\n".join(test) + "\n"}
    )


@pytest.fixture
def archives(tmp_path):
    # The split order differs from both alphabetical and archive order.
    train = ["writing_on_a_book_001.jpg", "applauding_001.jpg"]
    sizes = {"applauding_001.jpg": (11, 7), "applauding_002.jpg": (9, 5), "writing_on_a_book_001.jpg": (13, 8)}
    images = write_zip(
        tmp_path / "images.zip",
        {f"JPEGImages/{name}": image_bytes(size=size, color=(50, 100, 150)) for name, size in sizes.items()},
    )
    return images, _write_splits(tmp_path / "splits.zip", train, ["applauding_002.jpg"])


def test_examples_follow_split_order_and_labels(archives):
    train = list(_builder()._iter_examples(*archives, split="train"))
    test = list(_builder()._iter_examples(*archives, split="test"))
    assert [key for key, _ in train] == ["writing_on_a_book_001.jpg", "applauding_001.jpg"]
    assert [sample["label"] for _, sample in train] == [39, 0]
    assert [(key, sample["label"]) for key, sample in test] == [("applauding_002.jpg", 0)]
    for (_, sample), size in zip(train + test, [(13, 8), (11, 7), (9, 5)]):
        with Image.open(io.BytesIO(sample["image"])) as image:
            assert (image.size, image.mode) == (size, "RGB")


@pytest.mark.parametrize(
    "train,test,error",
    [
        ([], ["applauding_002.jpg"], "Empty"),
        (["applauding_001.jpg"] * 2, ["applauding_002.jpg"], "Duplicate"),
        (["applauding_001.jpg"], ["applauding_001.jpg"], "overlap"),
        (["../applauding_001.jpg"], ["applauding_002.jpg"], "filename"),
        (["applauding_001.png"], ["applauding_002.jpg"], "filename"),
        (["unknown_action_001.jpg"], ["applauding_002.jpg"], "action"),
        (["applauding_bad.jpg"], ["applauding_002.jpg"], "index"),
    ],
)
def test_invalid_split_contents(tmp_path, train, test, error):
    path = _write_splits(tmp_path / "bad.zip", train, test)
    with zipfile.ZipFile(path) as archive, pytest.raises(ValueError, match=error):
        _builder()._read_splits(archive)


def test_rgb_jpeg_bytes_are_kept_unchanged():
    data = image_bytes(size=(6, 4))
    assert _to_rgb_bytes(data) is data


@pytest.mark.parametrize("mode,color", [("L", 128), ("CMYK", (0, 50, 100, 0))])
def test_non_rgb_images_are_converted_to_rgb(tmp_path, mode, color):
    images = write_zip(
        tmp_path / "images.zip",
        {
            "JPEGImages/feeding_a_horse_191.jpg": image_bytes(mode, (7, 5), color=color),
            "JPEGImages/applauding_001.jpg": image_bytes(size=(7, 5)),
        },
    )
    splits = _write_splits(tmp_path / "splits.zip", ["feeding_a_horse_191.jpg"], ["applauding_001.jpg"])
    ((_, sample),) = _builder()._iter_examples(images, splits, "train")
    with Image.open(io.BytesIO(sample["image"])) as image:
        assert (image.mode, image.size) == ("RGB", (7, 5))
    assert sample["label"] == 9


def test_missing_image(archives, tmp_path):
    splits = _write_splits(tmp_path / "missing.zip", ["applauding_999.jpg"], ["applauding_002.jpg"])
    with pytest.raises(KeyError, match="applauding_999.jpg"):
        list(_builder()._iter_examples(archives[0], splits, "train"))


def test_loading_and_cache_reuse(archives, tmp_path, monkeypatch):
    requested = patch_download(monkeypatch, list(archives), target=DOWNLOAD)
    datasets = Stanford40(**offline_kwargs(tmp_path))
    assert len(requested) == 2
    assert {name: len(ds) for name, ds in datasets.items()} == {"train": 2, "test": 1}
    assert [datasets["train"][i]["label"] for i in range(2)] == [39, 0]
    assert_cache_reopens_offline(
        Stanford40, offline_kwargs(tmp_path), monkeypatch, splits=("train", "test"), forbid=[DOWNLOAD]
    )


def test_stanford40_real_data():
    def balanced_train(dataset, sample):
        assert set(Counter(dataset.column("label")).values()) == {100}

    assert_image_classification(
        Stanford40,
        {"train": 4000, "test": 5532},
        num_classes=40,
        mode="RGB",
        all_classes=True,
        extra=balanced_train,
    )
