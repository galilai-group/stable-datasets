"""``TileStorage``: slides as a grid of restart-coded JPEG tiles per pyramid level, with aligned lossless mask tiles and
a tissue fraction per tile, read back through ``PlanLoader`` (partial-MCU decode, ``Tissue`` sampling, paired image +
mask views)."""

# ruff: noqa: E402  (the imports follow the importorskip checks)

from __future__ import annotations

import ast
import io
import json
import sys
from pathlib import Path

import numpy as np
import pytest


pytest.importorskip("numba")
torch = pytest.importorskip("torch")
tifffile = pytest.importorskip("tifffile")
pytest.importorskip("imagecodecs")
from PIL import Image as PILImage

import stable_datasets.transforms as T
from stable_datasets.codecs import ImagePrep, jpeg_restart
from stable_datasets.core.cache import open_cache
from stable_datasets.core.dataset import StableDataset
from stable_datasets.core.schema import ClassLabel, DatasetInfo, Features, Image, Mask
from stable_datasets.loading import PlanLoader, SamplingIndex, Tissue, coerce_sampler
from stable_datasets.storage import TileStorage, layout_class
from stable_datasets.storage._slides import ArraySlide, OpenSlideSlide, TiffSlide, open_slide, otsu, saturation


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


def test_layout_is_registered_by_name_and_round_trips_its_settings(tmp_path):
    assert layout_class("tiles") is TileStorage
    storage = TileStorage(tile=64, levels=(1, 0), quality=80, min_tissue=0.1, saturation=30, reader="pil")
    assert storage.levels == (0, 1)
    ds = build(tmp_path, storage)
    meta = json.loads((tmp_path / "store" / "_metadata.json").read_text())
    assert meta["layout"] == "tiles"
    assert meta["tiles"] == {
        "tile": 64,
        "levels": [0, 1],
        "quality": 80,
        "min_tissue": 0.1,
        "saturation": 30,
        "reader": "pil",
    }
    assert ds.storage == storage


def test_settings_are_validated():
    with pytest.raises(ValueError, match="multiple of 16"):
        TileStorage(tile=100)
    with pytest.raises(ValueError, match="min_tissue"):
        TileStorage(min_tissue=2)
    with pytest.raises(ValueError, match="quality"):
        TileStorage(quality=0)
    with pytest.raises(ValueError, match="reader must be"):
        TileStorage(reader="gdal")
    with pytest.raises(ValueError, match="levels"):
        TileStorage(levels=())


def test_settings_are_part_of_the_features_fingerprint():
    a, b = TileStorage(tile=64).apply(FEATURES), TileStorage(tile=128).apply(FEATURES)
    assert a.fingerprint_data() != b.fingerprint_data()
    assert TileStorage(tile=64).apply(a) is a, "applying twice changes nothing"


def test_apply_names_the_tile_columns_and_keeps_the_rest():
    applied = TileStorage().apply(FEATURES)
    assert list(applied) == [
        *("slide", "level", "mpp", "row", "col", "y", "x", "height", "width", "tissue"),
        *("image", "mask", "label"),
    ]
    with pytest.raises(ValueError, match="Image column named 'image'"):
        TileStorage().apply(Features({"label": ClassLabel(names=["a"])}))
    with pytest.raises(ValueError, match="already has \\['level'\\]"):
        TileStorage().apply(Features({"image": Image(), "level": ClassLabel(names=["a"])}))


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


def test_saturation_threshold_helpers():
    flat = np.zeros(256, np.int64)
    flat[10], flat[200] = 500, 500
    assert 10 <= otsu(flat) < 200
    grey = np.full((4, 4, 3), 120, np.uint8)
    assert saturation(grey).max() == 0 and saturation(np.zeros((2, 2, 3), np.uint8)).max() == 0
    assert saturation(np.array([[[200, 50, 50]]], np.uint8))[0, 0] == 191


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


def test_mask_levels_must_match_the_slide(tmp_path):
    rgb, mask = slide_arrays()
    with pytest.raises(ValueError, match="no level of size"):
        build(tmp_path, TileStorage(tile=64), [("s", {"image": rgb, "mask": mask[:1], "label": 0})])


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


def test_tiff_slide_reads_the_resolution_tags(tiff_slide):
    slide = TiffSlide(tiff_slide)
    assert slide.mpp == pytest.approx(1.0) and slide.downsample(2) == 4


def test_slides_open_from_arrays_pil_images_and_levels():
    rgb, _ = slide_arrays()
    assert open_slide(rgb[0]).levels == [(192, 256)]
    assert open_slide(PILImage.fromarray(rgb[0])).levels == [(192, 256)]
    assert open_slide(rgb).levels == [(192, 256), (96, 128), (48, 64)]
    assert isinstance(open_slide(ArraySlide(rgb)), ArraySlide)
    with pytest.raises(TypeError, match="cannot open a slide"):
        open_slide(3.5)
    with pytest.raises(ValueError, match="reader must be"):
        open_slide("x.tif", "gdal")


def test_missing_readers_raise_a_clear_import_error(tiff_slide, monkeypatch):
    monkeypatch.setitem(sys.modules, "tifffile", None)
    monkeypatch.setitem(sys.modules, "openslide", None)
    with pytest.raises(ImportError, match="pip install tifffile"):
        open_slide(tiff_slide, "tifffile")
    with pytest.raises(ImportError, match="openslide-python"):
        open_slide(tiff_slide, "openslide")
    with pytest.raises(ImportError, match="needs OpenSlide or tifffile"):
        open_slide(tiff_slide.with_suffix(".svs"))
    assert open_slide(tiff_slide).levels[0] == (256, 384), "auto falls back to Pillow for a TIFF"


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


def test_image_prep_takes_arrays_and_pil_images_without_a_png_detour():
    rgb, _ = slide_arrays()
    from_array, from_pil = (
        ImagePrep(quality=90)(rgb[0][:64, :64]),
        ImagePrep(quality=90)(PILImage.fromarray(rgb[0][:64, :64])),
    )
    assert from_array == from_pil and restart_coded(from_array)


# -- the planner: decoded patches, selective decode ---------------------------------------------------------------------


def lossless_store(tiff_slide, tmp_path, *, tile=64, **kw):
    return build(tmp_path, TileStorage(tile=tile, **kw), [("s", {"image": str(tiff_slide), "mask": None, "label": 1})])


def test_loader_is_a_plan_loader_in_codec_plan_mode_with_fast_paths(tiff_slide, tmp_path):
    ds = lossless_store(tiff_slide, tmp_path)
    loader = ds.loader(4, transforms=T.Compose(T.RandomCrop(32), T.Normalize()))
    assert isinstance(loader, PlanLoader)
    text = str(loader.explain())
    assert "mode='codec-plan'" in text and "backend='jpeg-restart'" in text
    assert "site-1 decode FAST[jpeg_restart.cpu_canvas]" in text and "partial_decode=True" in text


@pytest.mark.parametrize("reference", [True, False])
def test_decoded_patches_equal_the_region_read_at_the_same_level(tiff_slide, tmp_path, reference):
    ds = lossless_store(tiff_slide, tmp_path)
    level, y, x = columns(ds, "level", "y", "x")
    openslide_slide = OpenSlideSlide(tiff_slide) if _has_openslide() else None
    for lv in (0, 1, 2):
        direct = tifffile.imread(tiff_slide, series=0, level=lv)
        loader = ds.loader(6, transforms=T.Compose(T.CenterCrop(32)), level=lv, reference=reference, batches=1, seed=1)
        for batch in loader:
            for patch, rec in zip(batch["image"].numpy(), batch["record"].tolist()):
                y0, x0 = y[rec] + 16, x[rec] + 16
                assert level[rec] == lv
                expected = direct[y0 : y0 + 32, x0 : x0 + 32].transpose(2, 0, 1)
                error = np.abs(patch.astype(int) - expected)
                assert error.max() == 0 if reference else (error.mean() < 0.5 and error.max() <= 12)
                if openslide_slide is not None:
                    assert np.array_equal(openslide_slide.read(lv, y0, x0, 32, 32).transpose(2, 0, 1), expected)


def test_chroma_upsampling_is_the_only_difference_from_a_whole_tile_decoder(tiff_slide_420, tmp_path):
    ds = lossless_store(tiff_slide_420, tmp_path, levels=(0,))
    direct = tifffile.imread(tiff_slide_420, series=0, level=0)
    batch = next(iter(ds.loader(8, transforms=T.Compose(T.CenterCrop(32)), level=0, batches=1, seed=1)))
    for patch, rec in zip(batch["image"].numpy(), batch["record"].tolist()):
        y0, x0 = ds[rec]["y"] + 16, ds[rec]["x"] + 16
        assert np.abs(patch.astype(int) - direct[y0 : y0 + 32, x0 : x0 + 32].transpose(2, 0, 1)).mean() < 2


def test_a_crop_reads_and_decodes_only_the_mcus_it_touches(tiff_slide, tmp_path):
    ds = lossless_store(tiff_slide, tmp_path, levels=(0,), tile=128)
    loader = ds.loader(8, transforms=T.Compose(T.RandomCrop(16)), level=0, batches=1, seed=3)
    stats = loader.explain(analyze=True).analyze
    assert stats.total_mcus == stats.samples * 8 * 8
    assert stats.decoded_mcus <= stats.samples * 4, "a 16 px crop touches at most 2 x 2 of a tile's 8 x 8 MCUs"
    assert stats.bytes_read < stats.full_record_bytes // 2


def test_only_the_tiles_sampled_are_read(tiff_slide, tmp_path):
    ds = lossless_store(tiff_slide, tmp_path, tile=128)
    level, tissue = columns(ds, "level", "tissue")
    loader = ds.loader(4, transforms=T.Compose(T.RandomCrop(16)), level=0, sampler=Tissue(0.1), batches=1, seed=0)
    plan = loader.planner.plan(np.random.default_rng(5), 64)
    assert set(plan.record) <= set(np.flatnonzero((level == 0) & (tissue >= 0.1)))
    stored = ds.column("image")
    assert plan.reads.size.sum() < 0.35 * sum(len(stored[r]) for r in plan.record)


@pytest.mark.parametrize("workers", [0, 2])
def test_preemption_resume_is_bit_exact_for_tissue_and_epoch_samplers(tiff_slide, tmp_path, workers):
    from stable_datasets.loading import EpochSampler

    ds = lossless_store(tiff_slide, tmp_path)
    tf = T.Compose(T.RandomResizedCrop(24, scale=(0.3, 0.9)), T.Flip(p=0.5), T.Normalize())
    makers = [
        lambda: ds.loader(3, transforms=tf, level=0, sampler=Tissue(0.3), batches=5, seed=7, workers=workers),
        lambda: ds.loader(
            4, transforms=tf, level=0, sampler=EpochSampler(shuffle=True, seed=2), seed=7, workers=workers
        ),
    ]
    for make in makers:
        ref = list(make())
        first = make()
        it = iter(first)
        head = [next(it), next(it)]
        state = first.state_dict()
        first.close()
        resumed = make()
        resumed.load_state_dict(state)
        got = head + list(resumed)
        resumed.close()
        assert len(got) == len(ref)
        for a, b in zip(got, ref):
            assert torch.equal(a["image"], b["image"]) and torch.equal(a["record"], b["record"])


def test_loader_is_seed_deterministic_and_worker_invariant(tiff_slide, tmp_path):
    ds = lossless_store(tiff_slide, tmp_path)
    tf = T.Compose(T.RandomResizedCrop(24, scale=(0.3, 0.9)), T.Flip(p=0.5), T.Normalize())
    make = lambda **kw: list(ds.loader(4, transforms=tf, level=0, sampler=Tissue(0.3), batches=3, seed=7, **kw))  # noqa: E731
    first, again = make(), make()
    assert all(
        torch.equal(a["image"], b["image"]) and torch.equal(a["record"], b["record"]) for a, b in zip(first, again)
    )
    parallel = make(workers=2)
    assert all(torch.equal(a["image"], b["image"]) for a, b in zip(first, parallel))


def test_loader_without_a_sampler_visits_each_tile_once_per_epoch(tmp_path):
    ds = build(tmp_path, TileStorage(tile=64, levels=(0,)))
    batches = list(ds.loader(5, transforms=T.Compose(T.CenterCrop(32)), level=0, shuffle=True, seed=2))
    records = torch.cat([b["record"] for b in batches]).tolist()
    full = [i for i in range(len(ds)) if (ds[i]["height"], ds[i]["width"]) == (64, 64)]
    assert sorted(records) == full
    assert all(b["label"].tolist() == [ds[r]["label"] for r in b["record"].tolist()] for b in batches)


def test_level_mpp_and_partial_tile_selection(tmp_path):
    ds = build(tmp_path, TileStorage(tile=64))
    tf = T.Compose(T.CenterCrop(16))
    level, mpp, h, w = columns(ds, "level", "mpp", "height", "width")

    def records(**kw):
        return set(torch.cat([b["record"] for b in ds.loader(4, transforms=tf, **kw)]).tolist())

    assert records() == records(level=0) == set(np.flatnonzero((level == 0) & (h == 64) & (w == 64)))
    assert records(mpp=0.5) == records(level=1)
    assert records(mpp=0.52) == records(level=1), "within 10% of a stored level"
    assert records(level=0, full_tiles=False) == set(np.flatnonzero(level == 0))
    with pytest.raises(TypeError, match="level or mpp"):
        ds.loader(4, transforms=tf, level=0, mpp=0.5)
    with pytest.raises(ValueError, match=r"no full tiles at mpp 3.0.*stored \(level, mpp\): \[\(0, 0.25\)"):
        ds.loader(4, transforms=tf, mpp=3.0)


def test_loader_over_a_selected_view_addresses_the_physical_records(tmp_path):
    ds = build(tmp_path, TileStorage(tile=64, levels=(0,)))
    first_slide = np.flatnonzero(np.asarray(ds.column("slide")) == "slide1")
    view = ds.select(first_slide.tolist())
    batches = list(view.loader(4, transforms=T.Compose(T.CenterCrop(16)), level=0))
    records = torch.cat([b["record"] for b in batches]).tolist()
    assert records and set(records) <= set(first_slide.tolist())
    assert all(b["label"].tolist() == [1] * len(b["label"]) for b in batches)


def test_planner_pack_index_is_shared_and_rebuilt_for_a_rewritten_store(tmp_path):
    ds = build(tmp_path, TileStorage(tile=64, levels=(0,)))
    list(ds.loader(4, transforms=T.Compose(T.CenterCrop(16)), level=0))
    store = tmp_path / "store"
    (blob,) = store.glob("_pack.image.*.bin")
    assert blob.stat().st_size == sum(len(b) for b in ds.column("image"))
    indexes = list((tmp_path / "index").glob("*/meta.json"))
    assert len(indexes) == 1 and json.loads(indexes[0].read_text())["files"] == [str(blob)]
    stamp = blob.stat().st_mtime_ns
    list(ds.loader(4, transforms=T.Compose(T.CenterCrop(16)), level=0))
    assert blob.stat().st_mtime_ns == stamp and len(list(store.glob("_pack.image.*.bin"))) == 1


# -- paired image + mask views -----------------------------------------------------------------------------------------


PAIRED = T.Compose(
    T.RandomResizedCrop(24, scale=(0.3, 0.9), source=["image", "mask"], interpolation={"mask": "nearest"}),
    T.Flip(p=0.5, source=["image", "mask"]),
)


def test_paired_loader_runs_the_fused_paired_spatial_view(tmp_path):
    ds = build(tmp_path, TileStorage(tile=64, levels=(0,)))
    loader = ds.loader(4, transforms=PAIRED, level=0, sampler=Tissue(0.2), batches=2, seed=1)
    text = str(loader.explain())
    assert "site-2 view: FAST[img2d.paired_spatial.cpu]" in text
    for batch in loader:
        assert batch["image"].shape == (4, 3, 24, 24) and batch["image"].dtype == torch.float32
        assert batch["mask"].shape == (4, 24, 24) and batch["mask"].dtype == torch.uint8
        for mask, label in zip(batch["mask"], batch["label"].tolist()):
            assert set(mask.unique().tolist()) <= {0, label + 1}, "nearest sampling invents no labels"


def test_paired_fused_view_equals_the_reference_view(tmp_path):
    ds = build(tmp_path, TileStorage(tile=64, levels=(0,)))
    fused = list(ds.loader(4, transforms=PAIRED, level=0, sampler=Tissue(0.2), batches=3, seed=4))
    reference = list(ds.loader(4, transforms=PAIRED, level=0, sampler=Tissue(0.2), batches=3, seed=4, reference=True))
    for a, b in zip(fused, reference):
        assert torch.allclose(a["image"], b["image"], atol=1e-3) and torch.equal(a["mask"], b["mask"])


def test_paired_crop_is_the_same_pixels_of_image_and_mask(tmp_path):
    (rgb, *_), (source_mask, *_) = slide_arrays()
    ds = build(
        tmp_path,
        TileStorage(tile=64, levels=(0,), quality=100),
        [("s", {"image": rgb, "mask": source_mask, "label": 1})],
    )
    crop = T.Compose(T.CenterCrop(32, source=["image", "mask"]))
    every_tile = coerce_sampler("sequential", num_samples=len(ds))
    batch = next(iter(ds.loader(len(ds), transforms=crop, level=0, sampler=every_tile, batches=1)))
    assert batch["mask"].shape == (len(ds), 32, 32)
    seen_mask = False
    for rec, (image, mask) in enumerate(zip(batch["image"].numpy(), batch["mask"].numpy())):
        y, x = ds[rec]["y"] + 16, ds[rec]["x"] + 16
        assert np.array_equal(mask, source_mask[y : y + 32, x : x + 32]), "mask crop is the source's, pixel for pixel"
        expected = rgb[y : y + 32, x : x + 32].transpose(2, 0, 1) / 255.0
        assert np.abs(image - expected).mean() < 0.02
        seen_mask |= bool(mask.any())
    assert seen_mask


def test_masks_need_a_mask_column(tmp_path):
    rgb, _ = slide_arrays()
    ds = build(tmp_path, TileStorage(tile=64, levels=(0,)), [("s", {"image": rgb, "label": 0})], features=IMAGE_ONLY)
    with pytest.raises(ValueError, match="no mask column"):
        ds.loader(2, transforms=PAIRED, level=0)
    with pytest.raises(ValueError, match="dct_scale applies to the planner path"):
        build(tmp_path / "m", TileStorage(tile=64, levels=(0,))).loader(2, transforms=PAIRED, level=0, dct_scale="1/2")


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


def test_tissue_sampler_is_seeded_and_validated():
    index = tissue_index()
    a = Tissue(0.3, 0.1).draw(np.random.default_rng(3), index, 100)
    b = Tissue(0.3, 0.1).draw(np.random.default_rng(3), index, 100)
    assert np.array_equal(a, b) and repr(Tissue(0.3, 0.1)) == "Tissue(min_fraction=0.3, background=0.1)"
    with pytest.raises(ValueError, match="tissue column"):
        Tissue().draw(np.random.default_rng(0), SamplingIndex.whole(10), 4)
    with pytest.raises(ValueError, match="no row has 100% tissue"):
        Tissue(1.0).draw(np.random.default_rng(0), SamplingIndex(np.arange(3), tissue=np.zeros(3)), 4)
    with pytest.raises(ValueError, match="min_fraction"):
        Tissue(min_fraction=1.5)
    with pytest.raises(ValueError, match="background"):
        Tissue(background=-0.1)
    with pytest.raises(ValueError, match="tissue fractions"):
        SamplingIndex(np.arange(2), tissue=np.array([0.5, 1.5]))
    assert isinstance(coerce_sampler("tissue"), Tissue)


def test_tissue_index_round_trips_through_lance(tmp_path):
    index = tissue_index(50)
    index.write_lance(str(tmp_path / "index"))
    again = SamplingIndex.read_lance(str(tmp_path / "index"))
    assert np.array_equal(again.tissue, index.tissue) and np.array_equal(again.record, index.record)


def test_tissue_loader_samples_tissue_not_glass(tmp_path):
    ds = build(tmp_path, TileStorage(tile=64, levels=(0,)))
    tissue = np.asarray(ds.column("tissue"))
    tf = T.Compose(T.CenterCrop(32))

    def measured(sampler):
        got = []
        for batch in ds.loader(16, transforms=tf, level=0, sampler=sampler, batches=6, seed=0):
            got += [float((saturation(p.permute(1, 2, 0).numpy()) > 15).mean()) for p in batch["image"]]
        return np.mean(got)

    assert measured(Tissue(0.6)) > 0.5 > measured(coerce_sampler("uniform"))
    full = np.flatnonzero(tissue >= 0.6)
    drawn = [
        r
        for b in ds.loader(16, transforms=tf, level=0, sampler=Tissue(0.6), batches=4, seed=1)
        for r in b["record"].tolist()
    ]
    assert set(drawn) <= set(full.tolist())


# -- the Arrow boundary ------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "path",
    ["storage/tiles.py", "storage/_slides.py", "storage/packed.py", "loading/sampling.py", "images/camelyon16.py"],
)
def test_tile_modules_never_import_arrow_or_lance(path):
    root = Path(__file__).parents[2]
    tree = ast.parse((root / path).read_text())
    imported = {
        (n.module or "").split(".")[0] if isinstance(n, ast.ImportFrom) else a.name.split(".")[0]
        for n in ast.walk(tree)
        if isinstance(n, ast.Import | ast.ImportFrom)
        for a in (n.names if isinstance(n, ast.Import) else [None])
        if not (isinstance(n, ast.ImportFrom) and n.level)
    }
    assert not imported & {"pyarrow", "lance"}, "Arrow stays inside rows.py and lance_arrays.py (ruff TID251)"
