"""ImageNet-R: class list consistency with ImageNet-1K and folder parsing on a tiny fake tar."""

import pytest
from PIL import Image

from stable_datasets.images import ImageNetR
from stable_datasets.images._imagenet_wnids import IN1K_CLASSES, WNID_TO_IDX
from stable_datasets.images.imagenet_r import IMAGENET_R_CLASS_NAMES, IMAGENET_R_TO_IN1K, IMAGENET_R_WNIDS
from stable_datasets.tests.images._contract import (
    assert_image_classification,
    builder_instance,
    image_bytes,
    offline_kwargs,
    patch_download,
    write_tar,
)


def test_class_lists_match_imagenet_1k():
    assert len(IMAGENET_R_WNIDS) == len(set(IMAGENET_R_WNIDS)) == 200
    assert len(IMAGENET_R_CLASS_NAMES) == len(set(IMAGENET_R_CLASS_NAMES)) == 200
    wnids = set(IMAGENET_R_WNIDS)
    assert IMAGENET_R_WNIDS == [wnid for wnid in IN1K_CLASSES if wnid in wnids], "ImageNet-1K order"
    assert IMAGENET_R_TO_IN1K == [WNID_TO_IDX[wnid] for wnid in IMAGENET_R_WNIDS]
    assert (IMAGENET_R_CLASS_NAMES[0], IMAGENET_R_TO_IN1K[0]) == ("goldfish", 1)
    assert (IMAGENET_R_CLASS_NAMES[-1], IMAGENET_R_TO_IN1K[-1]) == ("acorn", 988)


def test_iter_examples_on_fake_archive(tmp_path, monkeypatch):
    tar_path = write_tar(
        tmp_path / "imagenet-r.tar",
        {
            "imagenet-r/": None,
            "imagenet-r/README.txt": b"not an image",
            # File names start with the search query used to collect the image (a style hint, not the class).
            "imagenet-r/n01443537/": None,
            "imagenet-r/n01443537/cartoon_12.jpg": image_bytes(),
            "imagenet-r/n01443537/sketch_0.jpg": image_bytes("L"),
            "imagenet-r/n12267677/": None,
            "imagenet-r/n12267677/deviantart_22.jpg": image_bytes(),
            # Two real CMYK images carry a 1.8 MB color profile, over PIL's 1 MB limit for reading PNGs.
            "imagenet-r/n12267677/misc_13.jpg": image_bytes("CMYK", icc_profile=bytes(2 * 1024 * 1024)),
            "imagenet-r/n12267677/toy_7.JPEG": image_bytes(),
        },
    )
    patch_download(monkeypatch, tar_path)
    samples = list(ImageNetR(split="test", **offline_kwargs(tmp_path)))
    assert len(samples) == 5, "folders and README.txt are skipped"
    assert all(isinstance(s["image"], Image.Image) and s["image"].mode == "RGB" for s in samples)
    assert sorted(s["label"] for s in samples) == [0, 0, 199, 199, 199], "labels come from the folder"
    assert sorted(s["image"].format for s in samples) == ["JPEG", "JPEG", "JPEG", "PNG", "PNG"]
    assert all("icc_profile" not in s["image"].info for s in samples), "converted images drop the old profile"


def test_unknown_class_folder_fails_loudly(tmp_path):
    tar_path = write_tar(tmp_path / "imagenet-r.tar", {"imagenet-r/n99999999/image.jpg": image_bytes()})
    with pytest.raises(KeyError):
        list(builder_instance(ImageNetR)._iter_examples(data_path=tar_path, split="test"))


def test_imagenet_r_real_dataset():
    def every_class_appears(dataset, sample):
        assert set(dataset.column("label")) == set(range(200))

    assert_image_classification(ImageNetR, {"test": 30000}, num_classes=200, channels=3, extra=every_class_appears)
    assert list(ImageNetR(split=None)) == ["test"]
