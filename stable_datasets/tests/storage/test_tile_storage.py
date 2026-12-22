"""``TileStorage``: slides as a grid of restart-coded JPEG tiles per pyramid level, with aligned lossless mask tiles and
a tissue fraction per tile."""

# ruff: noqa: E402  (the imports follow the importorskip checks)

from __future__ import annotations

import io

import numpy as np
import pytest


pytest.importorskip("numba")
tifffile = pytest.importorskip("tifffile")
pytest.importorskip("imagecodecs")
from PIL import Image as PILImage

from stable_datasets.codecs import ImagePrep, jpeg_restart
from stable_datasets.core.cache import open_cache
from stable_datasets.core.dataset import StableDataset
from stable_datasets.core.schema import ClassLabel, DatasetInfo, Features, Image, Mask
from stable_datasets.loading import SamplingIndex, Tissue
from stable_datasets.storage import TileStorage
from stable_datasets.storage._slides import OpenSlideSlide, TiffSlide, open_slide


FEATURES = Features({"image": Image(), "mask": Mask(), "label": ClassLabel(names=["normal", "tumor"])})
IMAGE_ONLY = Features({"image": Image(), "label": ClassLabel(names=["normal", "tumor"])})


@pytest.fixture(autouse=True)
def _index_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("SDS_INDEX_DIR", str(tmp_path / "index"))


def slide_arrays(height=192, width=256, seed=0, levels=3):
    """A pyramid (finest first) of a smooth stained blob on white glass, and its mask (a disc inside the blob)."""
    yy, xx = np.mgrid[:height, :width]
    inside = ((yy - height * 0.5) / (height * 0.3)) ** 2 + ((xx - width * 0.5) / (width * 0.27)) ** 2 < 1
    stain = np.stack(
        [
            170 + 50 * np.sin(xx / 23.0 + seed),
            90 + 60 * np.cos(yy / 17.0 + seed),
            150 + 60 * np.sin((xx + yy) / 31.0),
        ],
        -1,
    ).clip(0, 255)
    rgb = np.where(inside[..., None], stain, 255).astype(np.uint8)
    mask = (((yy - height * 0.5) ** 2 + (xx - width * 0.45) ** 2) < (height * 0.15) ** 2).astype(np.uint8) * (
        1 + seed % 2
    )
    return [rgb[:: 2**k, :: 2**k] for k in range(levels)], [mask[:: 2**k, :: 2**k] for k in range(levels)]


def slides(n=2, **kw):
    out = []
    for i in range(n):
        rgb, mask = slide_arrays(seed=i, **kw)
        out.append((f"slide{i}", {"image": rgb, "mask": mask, "label": i % 2, "mpp": 0.25}))
    return out


def build(tmp_path, storage, examples=None, features=FEATURES) -> StableDataset:
    examples = slides() if examples is None else examples
    applied = storage.apply(features)
    meta = storage.write(iter(examples), features, str(tmp_path / "store"))
    opened = open_cache(meta.cache_dir, applied)
    return StableDataset(
        features=applied,
        info=DatasetInfo(features=applied),
        backend=opened.backend,
        num_rows=opened.num_rows,
        storage=opened.storage,
    )


def decode(data: bytes) -> np.ndarray:
    return np.asarray(PILImage.open(io.BytesIO(data)).convert("RGB"))


def restart_coded(data: bytes) -> bool:
    buf = np.frombuffer(data, np.uint8)
    off = np.array([0, len(buf)], np.int64)
    _, _, ok = jpeg_restart.segment_lengths(buf, off, jpeg_restart.probe(buf, off))
    return bool(ok.all())


def columns(ds, *names):
    return [np.asarray(ds.column(name)) for name in names]


# -- the layout -------------------------------------------------------------------------------------------------------


def test_rows_are_the_tile_grid_of_every_level(tmp_path):
    ds = build(tmp_path, TileStorage(tile=64))
    level, row, col, y, x, h, w, mpp, slide = columns(
        ds, "level", "row", "col", "y", "x", "height", "width", "mpp", "slide"
    )
    expected = {0: (192, 256), 1: (96, 128), 2: (48, 64)}
    assert len(ds) == 2 * sum(-(-hh // 64) * -(-ww // 64) for hh, ww in expected.values())
    for k, (hh, ww) in expected.items():
        at = (level == k) & (slide == "slide0")
        assert at.sum() == -(-hh // 64) * -(-ww // 64)
        assert (y[at] == row[at] * 64).all() and (x[at] == col[at] * 64).all()
        assert (h[at] == np.minimum(64, hh - y[at])).all() and (w[at] == np.minimum(64, ww - x[at])).all()
        np.testing.assert_allclose(mpp[at], 0.25 * 2**k)
    row0 = ds[0]
    assert row0["slide"] == "slide0" and row0["label"] == 0 and ds[len(ds) - 1]["label"] == 1


def test_levels_option_keeps_only_those_levels(tmp_path):
    ds = build(tmp_path, TileStorage(tile=64, levels=(1,)))
    assert set(ds.column("level")) == {1}
    with pytest.raises(ValueError, match="has 3 levels; TileStorage keeps levels \\[5\\]"):
        build(tmp_path / "bad", TileStorage(tile=64, levels=(5,)))


def test_tiles_are_restart_coded_jpeg_and_match_the_source_pixels(tmp_path):
    ds = build(tmp_path, TileStorage(tile=64, quality=95))
    level, y, x, h, w = columns(ds, "level", "y", "x", "height", "width")
    stored = ds.column("image")
    pyramids = [slide_arrays(seed=i)[0] for i in range(2)]
    for i in range(0, len(ds), 5):
        pixels = decode(stored[i])
        expected = pyramids[0 if i < len(ds) // 2 else 1][level[i]][y[i] : y[i] + h[i], x[i] : x[i] + w[i]]
        assert restart_coded(stored[i]) and pixels.shape == expected.shape
        assert np.abs(pixels.astype(int) - expected).mean() < 3


def test_tissue_fraction_separates_glass_from_stained_tissue(tmp_path):
    ds = build(tmp_path, TileStorage(tile=64))
    tissue = np.asarray(ds.column("tissue"))
    assert tissue.min() == 0 and tissue.max() > 0.9
    stored = ds.column("image")
    for i in range(len(ds)):
        white = decode(stored[i]).min() >= 250
        assert tissue[i] == 0 if white else tissue[i] > 0


def test_min_tissue_leaves_glass_tiles_out(tmp_path):
    every = build(tmp_path / "all", TileStorage(tile=64))
    tissue_only = build(tmp_path / "tissue", TileStorage(tile=64, min_tissue=0.2))
    assert 0 < len(tissue_only) < len(every)
    assert np.asarray(tissue_only.column("tissue")).min() >= 0.2


# -- masks -------------------------------------------------------------------------------------------------------------


def test_mask_tiles_are_lossless_and_on_the_same_grid(tmp_path):
    ds = build(tmp_path, TileStorage(tile=64))
    level, y, x, h, w, slide = columns(ds, "level", "y", "x", "height", "width", "slide")
    stored = ds.column("mask")
    for s, seed in (("slide0", 0), ("slide1", 1)):
        _, masks = slide_arrays(seed=seed)
        for k, full in enumerate(masks):
            rebuilt = np.zeros_like(full)
            for i in np.flatnonzero((slide == s) & (level == k)):
                tile = np.asarray(PILImage.open(io.BytesIO(stored[i])))
                assert tile.shape == (h[i], w[i]) and tile.dtype == np.uint8
                rebuilt[y[i] : y[i] + h[i], x[i] : x[i] + w[i]] = tile
            assert np.array_equal(rebuilt, full), "every mask pixel survives, label values included"


def test_wide_mask_labels_are_preserved(tmp_path):
    rgb, _ = slide_arrays()
    mask = (np.arange(192 * 256).reshape(192, 256) % 1000).astype(np.uint16)
    storage = TileStorage(tile=64, levels=(0,))
    ds = build(tmp_path, storage, [("s", {"image": rgb, "mask": [mask], "label": 0})])
    rebuilt = np.zeros_like(mask)
    for i in range(len(ds)):
        y, x = ds[i]["y"], ds[i]["x"]
        tile = np.asarray(PILImage.open(io.BytesIO(ds.column("mask")[i])))
        rebuilt[y : y + tile.shape[0], x : x + tile.shape[1]] = tile
    assert np.array_equal(rebuilt, mask)


def _palette_mask(height=192, width=256):
    """Class IDs 0..2 as a mode-P image whose palette colours are nowhere near the IDs."""
    ids = (np.arange(height * width).reshape(height, width) // 7 % 3).astype(np.uint8)
    im = PILImage.fromarray(ids, mode="P")
    im.putpalette([200, 10, 30, 20, 220, 40, 60, 70, 250] + [0] * (256 * 3 - 9))
    return ids, im


def _stitched_mask(ds, shape):
    rebuilt = np.zeros(shape, np.uint8)
    stored = ds.column("mask")
    for i in range(len(ds)):
        y, x = ds[i]["y"], ds[i]["x"]
        tile = np.asarray(PILImage.open(io.BytesIO(stored[i])))
        assert tile.ndim == 2, "a class-ID mask tile has one channel, not palette colours"
        rebuilt[y : y + tile.shape[0], x : x + tile.shape[1]] = tile
    return rebuilt


@pytest.mark.parametrize("as_path", [False, True], ids=["pil_object", "png_path"])
def test_palette_masks_keep_their_class_ids(tmp_path, as_path):
    rgb, _ = slide_arrays()
    ids, im = _palette_mask()
    if as_path:
        im.save(tmp_path / "mask.png")
    mask = str(tmp_path / "mask.png") if as_path else im
    ds = build(tmp_path, TileStorage(tile=64, levels=(0,)), [("s", {"image": rgb, "mask": mask, "label": 0})])
    assert np.array_equal(_stitched_mask(ds, ids.shape), ids)
    assert set(np.unique(_stitched_mask(ds, ids.shape)).tolist()) == {0, 1, 2}


def test_bilevel_and_grey_pil_masks_keep_their_values(tmp_path):
    rgb, _ = slide_arrays()
    grey = (np.arange(192 * 256).reshape(192, 256) % 5 * 40).astype(np.uint8)
    ds = build(
        tmp_path,
        TileStorage(tile=64, levels=(0,)),
        [("s", {"image": rgb, "mask": PILImage.fromarray(grey), "label": 0})],
    )
    assert np.array_equal(_stitched_mask(ds, grey.shape), grey)


def test_a_colour_mask_is_rejected_instead_of_stored_as_rgb(tmp_path):
    rgb, _ = slide_arrays()
    colour = PILImage.fromarray(rgb[0])
    with pytest.raises(ValueError, match="one class ID per pixel"):
        build(tmp_path, TileStorage(tile=64, levels=(0,)), [("s", {"image": rgb, "mask": colour, "label": 0})])
    colour.save(tmp_path / "colour.png")
    with pytest.raises(ValueError, match="one class ID per pixel"):
        build(tmp_path / "b", TileStorage(tile=64, levels=(0,)), [("s", {"image": rgb, "mask": str(tmp_path / "colour.png"), "label": 0})])  # fmt: skip


def test_a_slide_without_a_mask_gets_an_all_zero_one(tmp_path):
    rgb, _ = slide_arrays()
    ds = build(tmp_path, TileStorage(tile=64, levels=(0,)), [("s", {"image": rgb, "mask": None, "label": 0})])
    assert all(not np.asarray(PILImage.open(io.BytesIO(m))).any() for m in ds.column("mask"))


# -- readers -------------------------------------------------------------------------------------------------------------


def write_tiff(path, subsampling):
    """The pyramid of slide_arrays as a tiled, JPEG-compressed, pyramidal TIFF (64 px tiles; 1 micron per pixel)."""
    levels, _ = slide_arrays(256, 384)
    with tifffile.TiffWriter(path) as tw:
        for k, level in enumerate(levels):
            tw.write(
                np.ascontiguousarray(level),
                tile=(64, 64),
                compression="jpeg",
                photometric="rgb",
                subsampling=subsampling,
                subfiletype=0 if k == 0 else 1,
                resolution=(1e4 / 2**k, 1e4 / 2**k),
                resolutionunit="CENTIMETER",
            )
    return path


@pytest.fixture
def tiff_slide(tmp_path):
    """JPEG tiles with full-resolution chroma (4:4:4): every decoder agrees pixel for pixel."""
    return write_tiff(tmp_path / "slide.tif", (1, 1))


@pytest.fixture
def tiff_slide_420(tmp_path):
    """JPEG tiles with 4:2:0 chroma, as scanners write them."""
    return write_tiff(tmp_path / "slide420.tif", (2, 2))


def test_every_reader_returns_the_same_region(tiff_slide):
    levels = [tifffile.imread(tiff_slide, series=0, level=k) for k in range(3)]
    readers = [TiffSlide(tiff_slide), open_slide(levels), open_slide(tiff_slide, "pil")]
    if _has_openslide():
        readers.append(OpenSlideSlide(tiff_slide))
    for reader in readers:
        assert reader.levels == [(256, 384), (128, 192), (64, 96)]
        for k, (y, x, h, w) in enumerate([(0, 0, 64, 64), (30, 50, 40, 70), (0, 32, 64, 64)]):
            assert np.array_equal(reader.read(k, y, x, h, w), levels[k][y : y + h, x : x + w])


def _has_openslide() -> bool:
    try:
        import openslide  # noqa: F401
    except (ImportError, OSError):
        return False
    return True


def test_a_tiff_is_written_as_tiles_through_every_reader(tiff_slide, tmp_path):
    reference = tifffile.imread(tiff_slide, series=0, level=1)
    decoded = {}
    for reader in ("tifffile", "pil", "auto") + (("openslide",) if _has_openslide() else ()):
        storage = TileStorage(tile=64, levels=(1,), quality=100, reader=reader)
        ds = build(tmp_path / reader, storage, [("s", {"image": str(tiff_slide), "mask": None, "label": 0})])
        out = np.zeros_like(reference)
        for i in range(len(ds)):
            y, x, h, w = (ds[i][k] for k in ("y", "x", "height", "width"))
            out[y : y + h, x : x + w] = decode(ds.column("image")[i])
        decoded[reader] = out
        assert np.abs(out.astype(int) - reference).mean() < 2
    assert np.array_equal(decoded["tifffile"], reference), "tiles on the source grid are re-coded, not re-encoded"


# -- the lossless transcode --------------------------------------------------------------------------------------------


def source_tile(path, level, index):
    tif = tifffile.TiffFile(path)
    page = tif.series[0].levels[level].pages[0]
    tif.filehandle.seek(page.dataoffsets[index])
    return tif.filehandle.read(page.databytecounts[index])


@pytest.mark.parametrize("fixture", ["tiff_slide", "tiff_slide_420"])
def test_source_jpeg_tiles_on_the_grid_are_recoded_bit_for_bit(fixture, request, tmp_path):
    tiff_slide = request.getfixturevalue(fixture)
    ds = build(tmp_path, TileStorage(tile=64), [("s", {"image": str(tiff_slide), "mask": None, "label": 0})])
    level, row, col, h, w = columns(ds, "level", "row", "col", "height", "width")
    stored = ds.column("image")
    across = {0: 6, 1: 3, 2: 2}
    full = 0
    for i in range(len(ds)):
        if (h[i], w[i]) != (64, 64):
            continue
        source = source_tile(tiff_slide, level[i], row[i] * across[level[i]] + col[i])
        assert stored[i] == ImagePrep().recode(source) and restart_coded(stored[i])
        assert np.array_equal(decode(stored[i]), decode(source)), "re-coding leaves every pixel as it was"
        full += 1
    assert full > 0


def test_tiles_off_the_source_grid_are_encoded_once(tiff_slide, tmp_path):
    ds = build(
        tmp_path, TileStorage(tile=32, levels=(0,)), [("s", {"image": str(tiff_slide), "mask": None, "label": 0})]
    )
    reference = tifffile.imread(tiff_slide, series=0, level=0)
    on_tissue = np.flatnonzero(np.asarray(ds.column("tissue")) > 0.5)
    assert len(on_tissue)
    for i in on_tissue[::5]:
        y, x = ds[int(i)]["y"], ds[int(i)]["x"]
        pixels = decode(ds.column("image")[i])
        assert restart_coded(ds.column("image")[i])
        assert 0 < np.abs(pixels.astype(int) - reference[y : y + 32, x : x + 32]).mean() < 3, "encoded, once"


# -- the planner: decoded patches, selective decode ---------------------------------------------------------------------


def lossless_store(tiff_slide, tmp_path, *, tile=64, **kw):
    return build(tmp_path, TileStorage(tile=tile, **kw), [("s", {"image": str(tiff_slide), "mask": None, "label": 1})])


@pytest.mark.parametrize("reference", [True, False])
# -- the Tissue sampler -----------------------------------------------------------------------------------------------


def tissue_index(n=2000, seed=0):
    tissue = np.random.default_rng(seed).random(n).astype(np.float32) ** 2
    return SamplingIndex(np.arange(n), tissue=tissue)


def test_tissue_sampler_draws_only_tiles_at_the_target_coverage():
    index = tissue_index()
    rows = Tissue(min_fraction=0.5).draw(np.random.default_rng(0), index, 5000)
    assert (index.tissue[rows] >= 0.5).all() and 0.5 < index.tissue[rows].mean() < 1
    assert len(np.unique(rows)) > 0.9 * (index.tissue >= 0.5).sum(), "uniform over every qualifying tile"


def test_tissue_sampler_keeps_a_share_of_background():
    index = tissue_index()
    rows = Tissue(min_fraction=0.5, background=0.2).draw(np.random.default_rng(1), index, 20000)
    share = (index.tissue[rows] < 0.5).mean()
    assert share == pytest.approx(0.2, abs=0.02)
