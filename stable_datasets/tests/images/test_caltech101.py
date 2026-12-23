import hashlib
import io
import zipfile
from collections import Counter

import numpy as np
import pytest
from PIL import Image

from stable_datasets.images import Caltech101
from stable_datasets.images.caltech101 import BACKGROUND_CLASS, TRAIN_IMAGES_PER_CLASS
from stable_datasets.tests.images._contract import (
    assert_image_classification,
    image_bytes,
    offline_kwargs,
    patch_download,
    write_tar,
    write_zip,
)


# A tiny archive with the layout of the real caltech-101.zip: a zip holding a gzipped tar of the class folders.
FAKE_CLASS_SIZES = {"Faces": 31, "Leopards": 33, "accordion": 35}
FAKE_BACKGROUND_SIZE = 4
GRAYSCALE_FILE = ("accordion", "image_0007.jpg")


def _pixel_hash(image):
    arr = np.asarray(image)
    return hashlib.sha1(arr.tobytes() + str(arr.shape).encode()).hexdigest()


def _write_fake_archive(path):
    """Write a fake caltech-101.zip and return ``{(class, file): rgb_pixel_hash}`` for every image in it."""
    sizes = {**FAKE_CLASS_SIZES, BACKGROUND_CLASS: FAKE_BACKGROUND_SIZE}
    hashes, tar_entries = {}, {}
    for class_name, size in sizes.items():
        for i in range(1, size + 1):
            file_name = f"image_{i:04d}.jpg"
            mode = "L" if (class_name, file_name) == GRAYSCALE_FILE else "RGB"
            data = image_bytes(mode, (16, 12), seed=len(hashes))
            tar_entries[f"101_ObjectCategories/{class_name}/{file_name}"] = data
            hashes[(class_name, file_name)] = _pixel_hash(Image.open(io.BytesIO(data)).convert("RGB"))
    # Junk the builder must skip.
    tar_entries[f"101_ObjectCategories/{BACKGROUND_CLASS}/tmp"] = b"not an image"
    tar_entries["101_ObjectCategories/Faces/._image_0001.jpg"] = b"resource fork"
    inner = write_tar(path.with_suffix(".tar.gz"), tar_entries, "w:gz").read_bytes()
    write_zip(
        path,
        {
            "caltech-101/": None,
            "__MACOSX/._caltech-101": b"junk",
            "caltech-101/101_ObjectCategories.tar.gz": inner,
            # Same suffix as the real inner tar; the builder must not pick this one.
            "__MACOSX/caltech-101/._101_ObjectCategories.tar.gz": b"junk",
            "caltech-101/Annotations.tar": b"",
        },
    )
    return hashes


def _rows(ds):
    names = ds.features["label"].names
    return [
        (_pixel_hash(ds[i]["image"]), names[ds[i]["label"]], ds[i]["image"].mode, ds[i]["image"].size)
        for i in range(len(ds))
    ]


@pytest.fixture(scope="module")
def fake_build(tmp_path_factory):
    root = tmp_path_factory.mktemp("caltech101")
    archive_path = root / "caltech-101.zip"
    hashes = _write_fake_archive(archive_path)
    with pytest.MonkeyPatch.context() as mp:
        requested = patch_download(mp, archive_path)
        mp.setattr(Caltech101, "_labels", staticmethod(lambda: sorted(FAKE_CLASS_SIZES)))
        ds = Caltech101(split=None, **offline_kwargs(root))
        rows = {split: _rows(ds[split]) for split in ("train", "test")}
    return {"rows": rows, "hashes": hashes, "requested": requested}


def test_fake_build_splits_labels_and_images(fake_build):
    rows, hashes = fake_build["rows"], fake_build["hashes"]
    n_train = TRAIN_IMAGES_PER_CLASS
    train_counts = Counter(name for _, name, _, _ in rows["train"])
    test_counts = Counter(name for _, name, _, _ in rows["test"])
    assert train_counts == dict.fromkeys(FAKE_CLASS_SIZES, n_train)
    assert test_counts == {name: size - n_train for name, size in FAKE_CLASS_SIZES.items()}

    train = [h for h, *_ in rows["train"]]
    test = [h for h, *_ in rows["test"]]
    expected = {h for (class_name, _), h in hashes.items() if class_name != BACKGROUND_CLASS}
    assert not set(train) & set(test) and len(set(train)) == len(train)
    assert set(train) | set(test) == expected, "disjoint, covering, and the background class is excluded"

    class_of_hash = {h: class_name for (class_name, _), h in hashes.items()}
    assert all(class_of_hash[h] == name for split_rows in rows.values() for h, name, _, _ in split_rows)
    assert all(mode == "RGB" and size == (16, 12) for split_rows in rows.values() for _, _, mode, size in split_rows)
    assert hashes[GRAYSCALE_FILE] in set(train) | set(test), "the grayscale source is converted, not dropped"


def test_fake_build_follows_seeded_split_and_requests_archive_once(fake_build):
    expected = Caltech101._split_files(k for k in fake_build["hashes"] if k[0] != BACKGROUND_CLASS)
    for split in ("train", "test"):
        assert [h for h, *_ in fake_build["rows"][split]] == [fake_build["hashes"][key] for key in expected[split]]
    (info,) = fake_build["requested"]
    assert info.filename == "caltech-101.zip"
    assert info.checksum == "sha256:331234750fc7f77520e50d9565e8b6907b03565e30320da1401130db08c61f91"


def _keys(sizes):
    return [(c, f"image_{i:04d}.jpg") for c, n in sizes.items() for i in range(1, n + 1)]


def test_split_files_is_independent_of_key_order():
    keys = _keys({"b": 40, "a": 31, "c": 100})
    assert Caltech101._split_files(keys) == Caltech101._split_files(reversed(keys))


def test_split_files_is_pinned():
    # Guards against silently changing the published split (seed, sort order, or shuffle procedure).
    splits = Caltech101._split_files(_keys({"a": 35}))
    assert splits["test"] == [("a", f"image_{i:04d}.jpg") for i in (3, 17, 25, 27, 31)]


def test_split_files_rejects_classes_without_test_images():
    with pytest.raises(ValueError, match="need more than 30"):
        Caltech101._split_files(_keys({"a": 31, "b": TRAIN_IMAGES_PER_CLASS}))


def test_inner_tar_must_exist(tmp_path):
    path = write_zip(tmp_path / "bad.zip", {"__MACOSX/caltech-101/._101_ObjectCategories.tar.gz": b"junk"})
    with zipfile.ZipFile(path) as zf, pytest.raises(ValueError, match="exactly one"):
        Caltech101._inner_tar_name(zf)


def test_caltech101_dataset():
    def every_class_has_30_train_images(dataset, sample):
        assert Counter(dataset.column("label")) == dict.fromkeys(range(101), TRAIN_IMAGES_PER_CLASS)

    assert_image_classification(
        Caltech101,
        {"train": 3030, "test": 5647},
        num_classes=101,
        channels=3,
        extra=every_class_has_30_train_images,
    )
    assert set(Caltech101(split="test").column("label")) == set(range(101))
