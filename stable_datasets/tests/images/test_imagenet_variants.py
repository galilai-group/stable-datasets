"""ImageNet-1K / 100 / 10: label mapping and streaming of tiny synthetic train, val and devkit archives."""

import io

import numpy as np
from scipy.io import savemat

from stable_datasets.images._imagenet_wnids import IN1K_CLASSES, WNID_TO_IDX
from stable_datasets.images.imagenet_1k import ImageNet1K
from stable_datasets.images.imagenet_10 import Imagenette
from stable_datasets.images.imagenet_100 import IN100_CLASSES, ImageNet100
from stable_datasets.tests.images._contract import image_bytes, write_tar


DEVKIT_FIELDS = [
    "ILSVRC2012_ID",
    "WNID",
    "words",
    "gloss",
    "num_children",
    "children",
    "wordnet_height",
    "num_train_images",
]


def _train_tar(path, wnids, images_per_class=2):
    """An outer tar holding one inner tar of JPEGs per wnid."""
    entries = {}
    for idx, wnid in enumerate(wnids):
        inner = io.BytesIO()
        write_tar(inner, {f"{wnid}_{j}.JPEG": image_bytes(color=(idx % 256, j, 0)) for j in range(images_per_class)})
        entries[f"{wnid}.tar"] = inner.getvalue()
    return write_tar(path, entries)


def _val_tar(path, num_files):
    return write_tar(
        path, {f"ILSVRC2012_val_{i:08d}.JPEG": image_bytes(color=(i % 256, 0, 0)) for i in range(1, num_files + 1)}
    )


def _devkit(path, ilsvrc_id_to_wnid, val_ground_truth_ids):
    """A minimal devkit .tar.gz with meta.mat and the validation ground truth."""
    synsets = np.zeros((len(ilsvrc_id_to_wnid),), dtype=[(name, "O") for name in DEVKIT_FIELDS])
    for i, sid in enumerate(sorted(ilsvrc_id_to_wnid)):
        values = (sid, ilsvrc_id_to_wnid[sid], "", "", 0, np.zeros((0,), dtype=np.int32), 0, 0)
        for name, value in zip(DEVKIT_FIELDS, values):
            synsets[i][name] = value
    meta = io.BytesIO()
    savemat(meta, {"synsets": synsets})
    truth = "\n".join(map(str, val_ground_truth_ids)).encode()
    return write_tar(
        path,
        {
            "ILSVRC2012_devkit_t12/data/meta.mat": meta.getvalue(),
            "ILSVRC2012_devkit_t12/data/ILSVRC2012_validation_ground_truth.txt": truth,
        },
        "w:gz",
    )


def _patch_downloads(monkeypatch, module, asset_to_path):
    """Dispatch the module's ``download`` by a substring of the asset URL."""

    def fake_download(info, dest_folder=None, **kwargs):
        url = info["url"] if isinstance(info, dict) else getattr(info, "url", str(info))
        for asset_name, path in asset_to_path.items():
            if asset_name in url:
                return path
        raise AssertionError(f"unexpected download url: {url}")

    monkeypatch.setattr(f"{module}.download", fake_download)


def _patch_imagenet(monkeypatch, tmp_path, *, train_wnids, val_wnids=(), val_ids=None):
    """Synthetic train/val/devkit archives; ImageNet100 inherits its generators from the imagenet_1k module."""
    val_ids = val_ids or {i + 1: wnid for i, wnid in enumerate(val_wnids)}
    _patch_downloads(
        monkeypatch,
        "stable_datasets.images.imagenet_1k",
        {
            "ILSVRC2012_img_train": _train_tar(tmp_path / "train.tar", train_wnids, images_per_class=2),
            "ILSVRC2012_img_val": _val_tar(tmp_path / "val.tar", len(val_wnids)),
            "devkit": _devkit(tmp_path / "devkit.tar.gz", val_ids or {1: train_wnids[0]}, list(val_ids)),
        },
    )


def _labels(ds):
    return sorted(ds[i]["label"] for i in range(len(ds)))


def test_imagenet_1k_train_labels_are_canonical_sorted_wnid_indices(tmp_path, monkeypatch):
    _patch_imagenet(monkeypatch, tmp_path, train_wnids=["n01440764", "n01443537"])
    ds = ImageNet1K(split="train", streaming=True, processed_cache_dir=tmp_path / "processed")
    assert len(ds) == 4
    assert set(_labels(ds)) == {WNID_TO_IDX["n01440764"], WNID_TO_IDX["n01443537"]} == {0, 1}


def test_imagenet_1k_val_labels_come_from_devkit_ground_truth(tmp_path, monkeypatch):
    wnids = ["n01440764", "n01443537", "n01484850", "n01491361"]
    # Arbitrary ILSVRC ids (not 0..N-1), to check the id parsing.
    ids = dict(zip([17, 88, 213, 999], wnids))
    _patch_imagenet(monkeypatch, tmp_path, train_wnids=wnids[:1], val_wnids=wnids, val_ids=ids)
    ds = ImageNet1K(split="validation", streaming=True, processed_cache_dir=tmp_path / "processed")
    assert _labels(ds) == sorted(WNID_TO_IDX[w] for w in wnids)


def test_imagenet_100_train_keeps_only_in_bucket_wnids(tmp_path, monkeypatch):
    in_bucket = IN100_CLASSES[:3]
    _patch_imagenet(monkeypatch, tmp_path, train_wnids=in_bucket + [IN1K_CLASSES[100], IN1K_CLASSES[500]])
    ds = ImageNet100(split="train", streaming=True, processed_cache_dir=tmp_path / "processed")
    assert _labels(ds) == [0, 0, 1, 1, 2, 2]


def test_imagenet_100_val_keeps_only_in_bucket_wnids(tmp_path, monkeypatch):
    in_bucket = IN100_CLASSES[:3]
    _patch_imagenet(monkeypatch, tmp_path, train_wnids=in_bucket[:1], val_wnids=in_bucket + [IN1K_CLASSES[500]])
    ds = ImageNet100(split="validation", streaming=True, processed_cache_dir=tmp_path / "processed")
    assert _labels(ds) == [0, 1, 2]


def test_imagenet_10_train_and_validation(tmp_path, monkeypatch):
    entries = {
        f"imagenette2/{split}/{cls}/{cls}_{split}.JPEG": image_bytes()
        for split in ("train", "val")
        for cls in ("n01440764", "n02102040")
    }
    tar_path = write_tar(tmp_path / "imagenette2.tgz", entries, "w:gz")
    monkeypatch.setattr("stable_datasets.images.imagenet_10.download", lambda *a, **k: tar_path)
    for split in ("train", "validation"):
        ds = Imagenette(split=split, streaming=False, processed_cache_dir=tmp_path / f"processed_{split}")
        assert len(ds) == 2 and all(0 <= label < 10 for label in _labels(ds))
