"""CAMELYON16 builder on synthetic pyramidal TIFFs laid out like the challenge download."""

# ruff: noqa: E402  (the imports follow the importorskip checks)

import numpy as np
import pytest


pytest.importorskip("numba")
tifffile = pytest.importorskip("tifffile")
pytest.importorskip("imagecodecs")

from stable_datasets.images import CAMELYON16
from stable_datasets.storage import TileStorage


def _pyramid(path, seed, *, mask=False, size=(256, 320)):
    """A two-level pyramidal TIFF: tissue-colored blobs on white glass, or a 0/1 mask of the blob."""
    yy, xx = np.mgrid[: size[0], : size[1]]
    blob = ((yy - size[0] / 2) ** 2 + (xx - size[1] / 2) ** 2) < (size[0] / 3) ** 2
    if mask:
        level = blob.astype(np.uint8)
    else:
        stain = np.stack(
            [160 + 40 * np.sin(xx / 19 + seed), 80 + 40 * np.cos(yy / 13), 170 + 30 * np.sin(yy / 29)], -1
        )
        level = np.where(blob[..., None], stain, 255).astype(np.uint8)
    with tifffile.TiffWriter(path) as tw:
        for k in range(2):
            tw.write(
                np.ascontiguousarray(level[:: 2**k, :: 2**k]),
                tile=(64, 64),
                compression="jpeg" if not mask else "zlib",
                photometric="minisblack" if mask else "rgb",
                subfiletype=0 if k == 0 else 1,
            )


@pytest.fixture
def download_dir(tmp_path):
    root = tmp_path / "raw" / "camelyon16"
    (root / "training" / "normal").mkdir(parents=True)
    (root / "training" / "tumor").mkdir(parents=True)
    (root / "testing" / "images").mkdir(parents=True)
    _pyramid(root / "training" / "normal" / "normal_001.tif", 0)
    _pyramid(root / "training" / "normal" / "normal_002.tif", 1)
    _pyramid(root / "training" / "tumor" / "tumor_001.tif", 2)
    _pyramid(root / "training" / "tumor" / "tumor_001_mask.tif", 2, mask=True)
    _pyramid(root / "testing" / "images" / "test_001.tif", 3)
    _pyramid(root / "testing" / "images" / "test_002.tif", 4)
    (root / "testing" / "reference.csv").write_text("test_001,Normal,\ntest_002,Tumor,Macro\n")
    return tmp_path / "raw"


def _build(download_dir, tmp_path, **kw):
    storage = TileStorage(tile=64, levels=(0, 1), min_tissue=0.1)
    ds = CAMELYON16(download_dir=download_dir, processed_cache_dir=tmp_path / "processed", storage=storage, **kw)
    return ds.download()


def test_builds_tiles_with_labels_masks_and_tissue(download_dir, tmp_path):
    ds = _build(download_dir, tmp_path, split="train")
    assert {"slide", "level", "mpp", "tissue", "image", "mask", "label"} <= set(ds.features)
    slide, label, level, tissue = (np.asarray(ds.column(c)) for c in ("slide", "label", "level", "tissue"))
    assert set(slide) == {"normal_001", "normal_002", "tumor_001"} and (tissue >= 0.1).all() and {0, 1} == set(level)
    assert all(
        label[slide == name].tolist() == [int(name.startswith("tumor"))] * (slide == name).sum() for name in set(slide)
    )
    has_tumor = [int(np.asarray(ds[i]["mask"]).any()) for i in range(len(ds))]
    assert all(t == 0 for t, s in zip(has_tumor, slide) if s != "tumor_001") and any(has_tumor)


def test_test_split_takes_its_labels_from_the_reference_csv(download_dir, tmp_path):
    ds = _build(download_dir, tmp_path, split="test")
    slide, label = np.asarray(ds.column("slide")), np.asarray(ds.column("label"))
    assert set(label[slide == "test_001"]) == {0} and set(label[slide == "test_002"]) == {1}


def test_a_missing_download_explains_where_to_put_it(tmp_path):
    with pytest.raises(FileNotFoundError, match=r"downloaded manually.*camelyon16"):
        _build(tmp_path / "empty", tmp_path, split="train")


def test_test_split_needs_the_reference_csv(download_dir, tmp_path):
    (download_dir / "camelyon16" / "testing" / "reference.csv").unlink()
    with pytest.raises(FileNotFoundError, match="reference.csv"):
        _build(download_dir, tmp_path, split="test")
