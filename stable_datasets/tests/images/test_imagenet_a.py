"""ImageNet-A: class list consistency with ImageNet-1K and folder parsing on a tiny fake tar."""

import pytest
from PIL import Image

from stable_datasets.images import ImageNetA
from stable_datasets.images._imagenet_wnids import IN1K_CLASSES, WNID_TO_IDX
from stable_datasets.images.imagenet_a import IMAGENET_A_CLASS_NAMES, IMAGENET_A_TO_IN1K, IMAGENET_A_WNIDS
from stable_datasets.tests.images._contract import (
    assert_image_classification,
    builder_instance,
    image_bytes,
    offline_kwargs,
    patch_download,
    write_tar,
)


def test_class_lists_match_imagenet_1k():
    assert len(IMAGENET_A_WNIDS) == len(set(IMAGENET_A_WNIDS)) == 200
    assert len(IMAGENET_A_CLASS_NAMES) == len(set(IMAGENET_A_CLASS_NAMES)) == 200
    wnids = set(IMAGENET_A_WNIDS)
    assert IMAGENET_A_WNIDS == [wnid for wnid in IN1K_CLASSES if wnid in wnids], "ImageNet-1K order"
    assert IMAGENET_A_TO_IN1K == [WNID_TO_IDX[wnid] for wnid in IMAGENET_A_WNIDS]
    assert (IMAGENET_A_CLASS_NAMES[0], IMAGENET_A_TO_IN1K[0]) == ("stingray", 6)
    assert (IMAGENET_A_CLASS_NAMES[-1], IMAGENET_A_TO_IN1K[-1]) == ("acorn", 988)


def test_iter_examples_on_fake_archive(tmp_path, monkeypatch):
    tar_path = write_tar(
        tmp_path / "imagenet-a.tar",
        {
            "imagenet-a/": None,
            "imagenet-a/README.txt": b"not an image",
            "imagenet-a/n01498041/": None,
            # The file name says "balloon", but the folder (stingray) is the true class.
            "imagenet-a/n01498041/0.003001_balloon _ balloon_0.4695473.jpg": image_bytes(),
            "imagenet-a/n01498041/0.004515_bear _ bear_0.8238403.JPEG": image_bytes(),
            "imagenet-a/n12267677/": None,
            "imagenet-a/n12267677/0.001987_unicycle _ unicycle_0.34870127.jpeg": image_bytes(),
            "imagenet-a/n12267677/0.002000_grayscale _ acorn_0.5.jpg": image_bytes("L"),
        },
    )
    patch_download(monkeypatch, tar_path)
    samples = list(ImageNetA(split="test", **offline_kwargs(tmp_path)))
    assert len(samples) == 4, "folders and README.txt are skipped; .jpg, .JPEG and .jpeg are all kept"
    assert all(isinstance(s["image"], Image.Image) and s["image"].mode == "RGB" for s in samples)
    assert sorted(s["label"] for s in samples) == [0, 0, 199, 199], "labels come from the folder"
    assert sorted(s["image"].format for s in samples) == ["JPEG", "JPEG", "JPEG", "PNG"], (
        "only the grayscale one is re-encoded"
    )


def test_unknown_class_folder_fails_loudly(tmp_path):
    tar_path = write_tar(tmp_path / "imagenet-a.tar", {"imagenet-a/n99999999/image.jpg": image_bytes()})
    with pytest.raises(KeyError):
        list(builder_instance(ImageNetA)._iter_examples(data_path=tar_path, split="test"))


def test_imagenet_a_real_dataset():
    def every_class_appears(dataset, sample):
        assert set(dataset.column("label")) == set(range(200))

    assert_image_classification(ImageNetA, {"test": 7500}, num_classes=200, channels=3, extra=every_class_appears)
    assert list(ImageNetA(split=None)) == ["test"]
