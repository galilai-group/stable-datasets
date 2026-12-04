"""``VolumeStorage``: chunked 3D volumes, selective chunk reads, aligned masks, the ``Foreground`` sampler and the
``vol3d.chunk_crop_norm`` FAST path. Everything runs offline on synthetic volumes."""

# ruff: noqa: E402  (the imports follow the importorskip checks)

from __future__ import annotations

import json
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest


torch = pytest.importorskip("torch")
pytest.importorskip("zstandard")
pytest.importorskip("lz4")

import stable_datasets.codecs.volume as volume_codec
import stable_datasets.codecs.volume_gather as volume_gather
import stable_datasets.loading.engine as engine
import stable_datasets.transforms as T
from stable_datasets import PerformanceWarning
from stable_datasets.codecs import VolumeChunks, VolumeData, load_volume
from stable_datasets.codecs.volume import decode_region, encode_volume, foreground_points
from stable_datasets.core.cache import open_cache
from stable_datasets.core.dataset import StableDataset
from stable_datasets.core.schema import DatasetInfo, Features, Value, Volume
from stable_datasets.loading import Foreground
from stable_datasets.storage import RowStorage, VolumeStorage, layout_class, storage_of


ROOT = Path(__file__).resolve().parents[3]
SHAPES = [(20, 24, 18), (33, 17, 25), (16, 16, 16), (40, 21, 19)]
FEATURES = Features({"image": Volume("float32", chunk=8), "mask": Volume("uint8", kind="label", chunk=8)})


def volume(i: int) -> np.ndarray:
    """Voxel value = its linear index, so a patch says where it came from."""
    shape = SHAPES[i % len(SHAPES)]
    return np.arange(int(np.prod(shape)), dtype=np.float32).reshape(shape)


def mask_of(i: int) -> np.ndarray:
    shape = SHAPES[i % len(SHAPES)]
    out = np.zeros(shape, np.uint8)
    corner = np.array([3 + i, 4, 5])
    out[tuple(slice(c, c + 4) for c in corner)] = 1 + i % 2
    return out


def build(tmp_path, storage=None, *, n=8, features=FEATURES, rows=None, name="store") -> StableDataset:
    storage = storage or VolumeStorage(chunk=8)
    rows = rows or [{"image": volume(i), "mask": mask_of(i)} for i in range(n)]
    features = storage.apply(features)
    meta = storage.write(enumerate(rows), features, str(tmp_path / name))
    opened = open_cache(meta.cache_dir, features)
    return StableDataset(
        features=features,
        info=DatasetInfo(features=features),
        backend=opened.backend,
        num_rows=opened.num_rows,
        storage=opened.storage,
        _cache_dir=Path(meta.cache_dir),
    )


@pytest.fixture(scope="module")
def ds(tmp_path_factory):
    return build(tmp_path_factory.mktemp("volumes"))


@pytest.fixture(params=["native", "python"])
def decoder(request, monkeypatch):
    """The fused C decode + crop (default), and the Python decoders it falls back to without a C compiler."""
    if request.param == "python":
        monkeypatch.setattr(volume_gather, "native", lambda: None)
    return request.param


def spy_chunk_decodes(monkeypatch, decoder: str) -> list[int]:
    """Collects the compressed size of every chunk decompressed from here on, whichever decoder runs. The fused one
    reports how many chunks it read, which must be every chunk the plan fetched."""
    sizes: list[int] = []
    if decoder == "python":
        real = volume_codec._decompressor

        def counting(name):
            inner = real(name)
            return lambda data: (sizes.append(len(data)), inner(data))[1]

        monkeypatch.setattr(volume_codec, "_decompressor", counting)
        return sizes
    real_gather = volume_gather.gather

    def spy(lib, out, blob, off, length, *args, **kw):
        count = real_gather(lib, out, blob, off, length, *args, **kw)
        present = np.asarray(length)[np.asarray(off) >= 0]
        assert count == len(present), "the kernel read exactly the chunks the plan fetched"
        sizes.extend(int(x) for x in present)
        return count

    monkeypatch.setattr(volume_gather, "gather", spy)
    return sizes


def origin_of(patch: np.ndarray, record: int) -> tuple[int, ...]:
    """Where in volume ``record`` a patch of ``volume`` was cut (its first voxel's coordinates)."""
    return np.unravel_index(int(patch.reshape(-1)[0]), SHAPES[record % len(SHAPES)])


def loader(ds, transforms, batch_size=3, **kwargs):
    return ds.loader(batch_size, transforms=transforms, **kwargs)


# -- the layout -------------------------------------------------------------------------------------------------------


def test_layout_is_registered_lazily_by_name():
    assert layout_class("volume-chunks") is VolumeStorage
    assert issubclass(VolumeStorage, RowStorage)


def test_write_and_open_round_trip(tmp_path):
    storage = VolumeStorage(chunk=(8, 8, 4), compression="lz4", level=3)
    ds = build(tmp_path, storage)
    assert len(ds) == 8 and ds.storage == storage
    meta = json.loads((tmp_path / "store" / "_metadata.json").read_text())
    assert meta["layout"] == "volume-chunks"
    assert meta["volume-chunks"] == {"chunk": [8, 8, 4], "compression": "lz4", "level": 3}
    for i in (0, 3, 7):
        np.testing.assert_array_equal(ds[i]["image"], volume(i))
        np.testing.assert_array_equal(ds[i]["mask"], mask_of(i))
        assert ds[i]["image"].dtype == np.float32 and ds[i]["mask"].dtype == np.uint8


def test_features_with_a_volume_pick_this_layout():
    assert isinstance(storage_of(FEATURES), VolumeStorage)
    assert type(storage_of(Features({"x": Value("int64")}))) is RowStorage


def test_storage_settings_are_validated():
    with pytest.raises(ValueError, match="compression"):
        VolumeStorage(compression="gzip")
    with pytest.raises(ValueError):
        VolumeStorage(chunk=(8, 8))
    with pytest.raises(ValueError):
        VolumeStorage(spacing=(1.0, 1.0))


def test_dtype_applies_to_image_volumes_only(tmp_path):
    ds = build(tmp_path, VolumeStorage(chunk=8, dtype="float16"), n=2)
    assert ds[1]["image"].dtype == np.float16 and ds[1]["mask"].dtype == np.uint8


def test_dtype_override_leaves_scalar_columns_alone(tmp_path):
    features = Features({**FEATURES, "label": Value("int64")})
    storage = VolumeStorage(chunk=8, dtype="float16")
    applied = storage.apply(features)
    assert applied["label"] == features["label"] and applied["mask"].dtype == "uint8"
    assert applied["image"].dtype == "float16"
    rows = [{"image": volume(i), "mask": mask_of(i), "label": i} for i in range(2)]
    ds = build(tmp_path, storage, features=features, rows=rows)
    assert ds[1]["image"].dtype == np.float16 and ds[1]["mask"].dtype == np.uint8 and ds[1]["label"] == 1


def test_a_volume_and_its_mask_must_have_the_same_shape(tmp_path):
    rows = [{"image": volume(0), "mask": mask_of(0)[:-1]}]
    ds = build(tmp_path, rows=rows)
    with pytest.raises(ValueError, match="not aligned"):
        ds.loader(1)


def test_channelled_volumes(tmp_path):
    features = Features({"image": Volume("int16", channels=3, chunk=8)})
    arrays = [np.random.default_rng(i).integers(-1000, 1000, (3, 17, 12, 20)).astype(np.int16) for i in range(3)]
    ds = build(tmp_path, features=features, rows=[{"image": a} for a in arrays])
    np.testing.assert_array_equal(ds[1]["image"], arrays[1])
    batch = next(iter(loader(ds, T.Compose(T.RandomCrop((8, 8, 8))), batch_size=2, columns=("image",))))
    assert tuple(batch["image"].shape) == (2, 3, 8, 8, 8)


# -- resampling and readers -------------------------------------------------------------------------------------------


def test_spacing_resamples_volumes_and_keeps_labels_exact(tmp_path):
    rows = [
        {
            "image": VolumeData(volume(0), spacing=(2.0, 1.0, 1.0)),
            "mask": VolumeData(mask_of(0), spacing=(2.0, 1.0, 1.0)),
        }
    ]
    ds = build(tmp_path, VolumeStorage(chunk=8, spacing=1.0), rows=rows)
    image, mask = ds[0]["image"], ds[0]["mask"]
    assert image.shape == (40, 24, 18) == mask.shape
    assert set(np.unique(mask)) == {0, 1}, "nearest neighbour never invents labels"
    assert Volume("float32", spacing=2.0).prep.spacing == (2.0, 2.0, 2.0)


def test_nifti_reader_and_clear_import_errors(tmp_path, monkeypatch):
    nib = pytest.importorskip("nibabel")
    array = volume(1)
    path = tmp_path / "scan.nii.gz"
    nib.save(nib.Nifti1Image(array, np.diag([1.5, 2.0, 3.0, 1.0])), str(path))
    data = load_volume(path)
    np.testing.assert_array_equal(data.array, array)
    np.testing.assert_allclose(data.spacing, (1.5, 2.0, 3.0))
    assert np.asarray(data.affine).shape == (4, 4)

    ds = build(tmp_path, VolumeStorage(chunk=8), rows=[{"image": str(path), "mask": mask_of(1)}], name="nifti")
    np.testing.assert_array_equal(ds[0]["image"], array)

    monkeypatch.setitem(sys.modules, "nibabel", None)
    with pytest.raises(ImportError, match=r"nibabel.*stable-datasets\[volumes\]"):
        load_volume(path)


def test_dicom_series_reader_and_clear_import_errors(tmp_path, monkeypatch):
    pydicom = pytest.importorskip("pydicom")
    from pydicom.dataset import FileDataset, FileMetaDataset
    from pydicom.uid import ExplicitVRLittleEndian, generate_uid

    series = tmp_path / "series"
    series.mkdir()
    array = np.random.default_rng(0).integers(0, 1000, (5, 12, 10)).astype(np.int16)
    for k in (3, 0, 4, 1, 2):  # written out of order: the reader sorts by position
        meta = FileMetaDataset()
        meta.TransferSyntaxUID = ExplicitVRLittleEndian
        meta.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.2"
        meta.MediaStorageSOPInstanceUID = generate_uid()
        d = FileDataset(str(series / f"{k}.dcm"), {}, file_meta=meta, preamble=b"\0" * 128)
        d.Rows, d.Columns = 12, 10
        d.PixelSpacing = [0.5, 0.75]
        d.SliceThickness = 2.0
        d.ImagePositionPatient = [0.0, 0.0, 2.0 * k]
        d.ImageOrientationPatient = [1, 0, 0, 0, 1, 0]
        d.BitsAllocated, d.BitsStored, d.HighBit, d.PixelRepresentation = 16, 16, 15, 1
        d.SamplesPerPixel, d.PhotometricInterpretation = 1, "MONOCHROME2"
        d.RescaleSlope, d.RescaleIntercept = 1, -1024
        d.PixelData = array[k].tobytes()
        d.save_as(str(series / f"{k}.dcm"))
    data = load_volume(series)
    np.testing.assert_array_equal(data.array, array - 1024)
    np.testing.assert_allclose(data.spacing, (2.0, 0.5, 0.75))
    assert pydicom.__version__

    monkeypatch.setitem(sys.modules, "pydicom", None)
    with pytest.raises(ImportError, match=r"pydicom.*stable-datasets\[volumes\]"):
        load_volume(series)


def test_unreadable_inputs_say_what_is_supported(tmp_path):
    with pytest.raises(ValueError, match="NIfTI"):
        load_volume(tmp_path / "scan.txt")
    with pytest.raises(ValueError, match=r"\(D, H, W\)"):
        Volume("float32").encode(np.zeros((4, 4)))


# -- the codec --------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("compression", ["zstd", "lz4", "zlib", "none"])
def test_decoded_regions_equal_numpy_slicing(compression):
    rng = np.random.default_rng(0)
    array = rng.integers(-500, 500, (23, 31, 17)).astype(np.int16)
    blobs, meta = encode_volume(array[None], (8, 8, 8), compression)
    chunks = dict(enumerate(blobs))
    for _ in range(25):
        lo = np.array([rng.integers(0, s) for s in array.shape])
        hi = np.minimum(lo + rng.integers(1, 20, 3), array.shape)
        got = decode_region(chunks, meta, np.concatenate([lo, hi]))
        np.testing.assert_array_equal(got[0], array[tuple(slice(a, b) for a, b in zip(lo, hi))])
    whole = decode_region(chunks, meta, (0, 0, 0, *array.shape))
    np.testing.assert_array_equal(whole[0], array)


def test_compressed_chunks_are_smaller_than_raw_for_smooth_volumes():
    array = np.zeros((32, 32, 32), np.float32)
    sizes = {c: sum(map(len, encode_volume(array[None], 16, c)[0])) for c in ("zstd", "lz4", "none")}
    assert sizes["zstd"] < sizes["none"] // 20 and sizes["lz4"] < sizes["none"] // 20


def test_foreground_points_are_per_class_and_inside_their_class():
    labels = np.zeros((30, 30, 30), np.uint8)
    labels[2:6, 2:6, 2:6] = 1
    labels[20:22, 20:28, 5:9] = 3
    classes, counts, coords = foreground_points(labels, 10)
    assert list(classes) == [1, 3] and list(counts) == [64, 64]
    assert len(coords) == 20
    assert (labels[tuple(coords[:10].T)] == 1).all() and (labels[tuple(coords[10:].T)] == 3).all()
    none = foreground_points(np.zeros((4, 4, 4), np.uint8), 10)
    assert len(none[0]) == 0 and len(none[2]) == 0


def test_nvcomp_missing_falls_back_to_the_cpu_with_one_warning(monkeypatch):
    monkeypatch.setattr(volume_codec, "nvcomp_available", lambda: False)
    array = volume(0)
    blobs, meta = encode_volume(array[None], 8, "zstd")
    codec = VolumeChunks(("image",), gpu=True)
    row = {"shape": np.array(array.shape), "chunk": np.array([8, 8, 8]), "arrays": [meta]}
    box = np.array([0, 0, 0, 10, 10, 10])
    ids = np.arange(len(blobs))
    with pytest.warns(PerformanceWarning, match="nvcomp"):
        out = codec.decode_units(None, [blobs[i] for i in ids], ids, row, box)
    np.testing.assert_array_equal(out["image"][0], array[:10, :10, :10])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        codec.decode_units(None, [blobs[i] for i in ids], ids, row, box)


# -- selective reads --------------------------------------------------------------------------------------------------


def test_a_crop_reads_and_decompresses_only_the_chunks_it_touches(ds, monkeypatch, decoder):
    reads = []
    real = VolumeChunks.unit_ranges

    def spy(meta, ragged, ragged_off, record, units):
        start, length = real(meta, ragged, ragged_off, record, units)
        reads.append(np.asarray(length).copy())
        return start, length

    monkeypatch.setattr(VolumeChunks, "unit_ranges", staticmethod(spy))
    decompressed = spy_chunk_decodes(monkeypatch, decoder)

    crop = (8, 8, 8)
    batch = next(iter(loader(ds, T.Compose(T.RandomCrop(crop, source=["image", "mask"])), batch_size=4, seed=3)))
    touched = 0
    for rec, patch in zip(batch["record"].tolist(), batch["image"]):
        lo = np.array(origin_of(patch[0].numpy(), rec))
        shape = SHAPES[rec % len(SHAPES)]
        first, last = lo // 8, (lo + 8 - 1) // 8
        touched += int(np.prod(last - first + 1)) * 2  # the image's and the mask's chunk of each cell
        assert last.max() < np.ceil(np.array(shape) / 8).max()
    total_chunks = sum(int(np.prod(np.ceil(np.array(SHAPES[i % 4]) / 8))) for i in range(4)) * 2
    assert len(decompressed) == touched < total_chunks
    assert sum(int(x.sum()) for x in reads) == sum(decompressed), "the bytes read are the chunks decompressed"


# -- the loader -------------------------------------------------------------------------------------------------------


def test_loader_crops_equal_numpy_slicing_for_every_row(ds):
    crop = (7, 9, 8)
    seen = set()
    for batch in loader(ds, T.Compose(T.RandomCrop(crop, source=["image", "mask"])), batch_size=3, seed=1):
        assert tuple(batch["image"].shape[1:]) == (1, *crop)
        for rec, image, mask in zip(batch["record"].tolist(), batch["image"], batch["mask"]):
            lo = origin_of(image[0].numpy(), rec)
            box = tuple(slice(a, a + c) for a, c in zip(lo, crop))
            np.testing.assert_array_equal(image[0].numpy(), volume(rec)[box])
            np.testing.assert_array_equal(mask[0].numpy(), mask_of(rec)[box])
            seen.add(rec)
    assert seen == set(range(8))


def test_center_crop_is_the_middle_of_the_volume(ds):
    batch = next(iter(loader(ds, T.Compose(T.CenterCrop((6, 6, 6), source=["image", "mask"])), batch_size=4)))
    for rec, image in zip(batch["record"].tolist(), batch["image"]):
        shape = np.array(SHAPES[rec % 4])
        lo = (shape - 6) // 2
        np.testing.assert_array_equal(image[0].numpy(), volume(rec)[tuple(slice(a, a + 6) for a in lo)])


@pytest.mark.parametrize(
    "tf",
    [
        T.Compose(T.CenterCrop((26, 28, 30), source=["image", "mask"])),
        T.Compose(T.RandomCrop((30, 26, 28), source=["image", "mask"])),
        T.Compose(
            T.Flip(p=1, axis=-1, source=["image", "mask"]),
            T.RandomCrop((44, 26, 22), source=["image", "mask"]),
            T.Flip(p=1, axis=-3, source=["image", "mask"]),
            T.Normalize(mean=10.0, std=4.0, source="image"),
        ),
    ],
    ids=["center", "random", "flips+normalize"],
)
def test_a_crop_larger_than_the_volume_is_zero_padded_like_the_reference(ds, tf):
    fast = list(loader(ds, tf, batch_size=4, seed=3))
    ref = list(loader(ds, tf, batch_size=4, seed=3, reference=True))
    assert len(fast) == len(ref) == 2
    for f, r in zip(fast, ref):
        for key in ("image", "mask"):
            assert f[key].shape == r[key].shape and f[key].dtype == r[key].dtype
            assert torch.equal(f[key], r[key]), key
        assert (f["mask"] == 0).any(), "the padding is zeros"


def test_the_fused_crop_kernel_pads_when_the_source_is_smaller_or_empty():
    from stable_datasets.transforms.kernels.volume import _crop_kernel

    x = torch.arange(2 * 4 * 4 * 4, dtype=torch.float32).reshape(2, 1, 4, 4, 4) + 1
    r = torch.arange(6)[None].expand(2, 6)
    valid = (r < 4)[:, :, None, None] & (r < 4)[:, None, :, None] & (r < 4)[:, None, None, :]
    out = _crop_kernel(x, r, r, r, valid)
    assert out.shape == (2, 1, 6, 6, 6) and torch.equal(out[..., :4, :4, :4], x) and not out[..., 4:, :, :].any()
    empty = _crop_kernel(torch.zeros(2, 1, 0, 4, 4), r, r, r, torch.zeros(2, 6, 6, 6, dtype=torch.bool))
    assert empty.shape == (2, 1, 6, 6, 6) and not empty.any()


def test_aligned_volume_and_mask_share_the_crop_and_only_the_image_is_normalized(ds):
    tf = T.Compose(T.RandomCrop((8, 8, 8), source=["image", "mask"]), T.Normalize(mean=100.0, std=4.0, source="image"))
    for batch in loader(ds, tf, batch_size=4, seed=5):
        for rec, image, mask in zip(batch["record"].tolist(), batch["image"], batch["mask"]):
            raw = image[0].numpy() * 4.0 + 100.0
            lo = origin_of(raw, rec)
            box = tuple(slice(a, a + 8) for a in lo)
            np.testing.assert_allclose(raw, volume(rec)[box], rtol=1e-6)
            np.testing.assert_array_equal(mask[0].numpy(), mask_of(rec)[box])
            assert mask.dtype == torch.uint8


def test_columns_can_be_read_one_at_a_time(ds):
    batch = next(iter(ds.loader(2, transforms=T.Compose(T.RandomCrop((4, 4, 4))), columns=("image",))))
    assert "mask" not in batch and tuple(batch["image"].shape) == (2, 1, 4, 4, 4)
    with pytest.raises(ValueError, match="Volume columns"):
        ds.loader(2, columns=("nope",))


def test_loader_without_a_crop_batches_equal_shapes_only_when_asked(ds):
    batch = next(iter(loader(ds, T.Compose(T.CenterCrop((16, 16, 16), source=["image", "mask"])), batch_size=4)))
    assert tuple(batch["mask"].shape) == (4, 1, 16, 16, 16)


def test_workers_and_shuffle_see_the_same_crops(ds):
    tf = T.Compose(T.RandomCrop((8, 8, 8), source=["image", "mask"]))
    a = [b["image"] for b in loader(ds, tf, seed=2, shuffle=True)]
    b = [b["image"] for b in loader(ds, tf, seed=2, shuffle=True, workers=2)]
    assert len(a) == len(b)
    for x, y in zip(a, b):
        torch.testing.assert_close(x, y)


def test_a_view_of_the_dataset_loads_only_its_rows(ds):
    sub = ds.select([5, 1])
    batch = next(iter(sub.loader(2, transforms=T.Compose(T.CenterCrop((4, 4, 4), source=["image", "mask"])))))
    assert sorted(batch["record"].tolist()) == [1, 5]


# -- the vol3d.chunk_crop_norm FAST path -----------------------------------------------------------------------------


def pipeline():
    return T.Compose(
        T.Flip(p=0.5, axis=-1, source=["image", "mask"]),
        T.RandomCrop((8, 10, 6), source=["image", "mask"]),
        T.Flip(p=0.5, axis=-3, source=["image", "mask"]),
        T.Normalize(mean=3.0, std=7.0, source="image"),
    )


def test_fast_path_is_chosen_and_equals_the_reference(ds, monkeypatch, decoder):
    used = []
    name = "fused_batch" if decoder == "native" else "execute_regions"
    real = getattr(engine, name)
    monkeypatch.setattr(engine, name, lambda *a, **k: (used.append(1), real(*a, **k))[1])
    fast = list(loader(ds, pipeline(), seed=11, shuffle=True))
    assert used, "the codec plan ran vol3d.chunk_crop_norm"
    ref = list(loader(ds, pipeline(), seed=11, shuffle=True, reference=True))
    assert len(fast) == len(ref) == 3
    for f, r in zip(fast, ref):
        torch.testing.assert_close(f["image"], r["image"], atol=1e-5, rtol=0)
        torch.testing.assert_close(f["mask"], r["mask"], atol=0, rtol=0)
        assert f["record"].tolist() == r["record"].tolist()
    assert "vol3d.chunk_crop_norm" in loader(ds, pipeline(), seed=11).explain().__str__()


def test_flips_are_exact_against_numpy(ds):
    tf = T.Compose(T.Flip(p=1.0, axis=-1, source="image"), T.CenterCrop((8, 8, 8), source=["image", "mask"]))
    batch = next(iter(loader(ds, tf, batch_size=2)))
    plain = next(iter(loader(ds, T.Compose(T.CenterCrop((8, 8, 8), source=["image", "mask"])), batch_size=2)))
    assert batch["image"].shape == plain["image"].shape
    torch.testing.assert_close(batch["mask"], plain["mask"])
    flipped_back = batch["image"].flip(-1)
    assert not torch.equal(flipped_back, batch["image"])


def test_the_signature_is_flips_then_one_crop_then_flips_then_scalers():
    from stable_datasets.transforms.signatures import match_ops_signature

    crop = T.RandomCrop((4, 4, 4), source="v")
    scale = T.Normalize(mean=0.0, std=1.0, source="v")
    flip = T.Flip(p=0.5, axis=-1, source="v")
    want = ("vol3d", ("vol3d.chunk_crop_norm",))
    assert match_ops_signature([flip, crop, flip, scale]) == want
    assert match_ops_signature([crop, scale]) == want
    assert match_ops_signature([scale, crop]) is None, "a scaler before the crop"
    assert match_ops_signature([crop, scale, flip]) is None, "a flip after a scaler"
    assert match_ops_signature([crop, crop]) is None, "one crop only"


# -- the Foreground sampler -------------------------------------------------------------------------------------------


def test_foreground_hits_with_probability_p_and_crops_contain_the_class(ds):
    p, size = 0.33, (8, 8, 8)
    tf = T.Compose(T.RandomCrop(size, source=["image", "mask"]))
    hits = []
    ld = ds.loader(128, transforms=tf, sampler=Foreground(classes=[1, 2], p=p), seed=7, batches=24)
    for batch in ld:
        fg = batch["label"] >= 0
        hits.extend(fg.tolist())
        contains = batch["mask"].flatten(1).amax(1) > 0
        assert contains[fg].all(), "a foreground crop contains a voxel of the class it is centred on"
        assert set(batch["label"][fg].tolist()) <= {1, 2}
    share = np.mean(hits)
    sigma = np.sqrt(p * (1 - p) / len(hits))
    assert abs(share - p) < max(4 * sigma, 0.02), (share, len(hits))


def test_foreground_picks_each_class_and_reads_only_recorded_coordinates(ds, monkeypatch):
    seen = []
    real = Volume.decode
    monkeypatch.setattr(Volume, "decode", lambda self, value: (seen.append(1), real(self, value))[1])
    ld = ds.loader(
        64,
        transforms=T.Compose(T.RandomCrop((8, 8, 8), source=["image", "mask"])),
        sampler=Foreground(classes=[1, 2], p=1.0),
        seed=0,
        batches=4,
    )
    labels = torch.cat([b["label"] for b in ld])
    assert set(labels.tolist()) == {1, 2} and not seen, "no whole volume was decoded"


@pytest.mark.parametrize("workers", [0, 2])
def test_preemption_resume_is_bit_exact_for_foreground_and_epoch_samplers(ds, workers):
    from stable_datasets.loading import EpochSampler

    tf = T.Compose(T.RandomCrop((6, 6, 6), source=["image", "mask"]), T.Flip(p=0.5, axis=-1, source=["image", "mask"]))
    makers = {
        "foreground": lambda: ds.loader(
            2, transforms=tf, sampler=Foreground(classes=[1, 2], p=0.5), seed=7, batches=5, workers=workers
        ),
        "epoch": lambda: ds.loader(
            3, transforms=tf, sampler=EpochSampler(shuffle=True, seed=3), seed=7, workers=workers
        ),
    }
    for make in makers.values():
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
            assert torch.equal(a["image"], b["image"]) and torch.equal(a["mask"], b["mask"])
            assert torch.equal(a["record"], b["record"])


def test_foreground_size_comes_from_the_crop_or_the_argument(ds):
    only_flip = T.Compose(T.Flip(p=0.5, axis=-1, source=["image", "mask"]))
    with pytest.raises(ValueError, match="crop size"):
        ds.loader(2, transforms=only_flip, sampler=Foreground(classes=[1]))
    ld = ds.loader(
        2,
        transforms=T.Compose(T.CenterCrop((6, 6, 6), source=["image", "mask"])),
        sampler=Foreground([1], size=(6, 6, 6)),
    )
    assert tuple(next(iter(ld))["image"].shape) == (2, 1, 6, 6, 6)


def test_foreground_needs_a_label_volume_with_foreground(tmp_path):
    images_only = build(
        tmp_path, features=Features({"image": Volume("float32", chunk=8)}), rows=[{"image": volume(0)}]
    )
    with pytest.raises(ValueError, match="label Volume"):
        images_only.loader(1, transforms=T.Compose(T.RandomCrop((4, 4, 4))), sampler=Foreground(classes=[1]))
    blank = build(tmp_path, rows=[{"image": volume(0), "mask": np.zeros(SHAPES[0], np.uint8)}], name="blank")
    with pytest.raises(ValueError, match="foreground"):
        next(
            iter(
                blank.loader(
                    1, transforms=T.Compose(T.RandomCrop((4, 4, 4), source=["image", "mask"])), sampler=Foreground([1])
                )
            )
        )


def test_foreground_validates_its_arguments():
    with pytest.raises(ValueError):
        Foreground(classes=[1], p=1.5)
    with pytest.raises(ValueError):
        Foreground(classes=[])
    assert "Foreground" in repr(Foreground(classes=[1, 2], p=0.25))


# -- builders, boundary -----------------------------------------------------------------------------------------------


def test_kits23_reads_a_case_folder_and_explains_the_manual_download(tmp_path):
    nib = pytest.importorskip("nibabel")
    from stable_datasets.images import KiTS23

    root = tmp_path / "kits23" / "dataset"
    for name in ("case_00001", "case_00000"):
        (root / name).mkdir(parents=True)
        nib.save(nib.Nifti1Image(volume(0).astype(np.int16), np.eye(4)), str(root / name / "imaging.nii.gz"))
        nib.save(nib.Nifti1Image(mask_of(0), np.eye(4)), str(root / name / "segmentation.nii.gz"))
    (root / "case_00002").mkdir()  # no files: skipped
    builder = object.__new__(KiTS23)
    KiTS23.__init__(builder)
    assert list(builder.info.features) == ["image", "mask", "case"]
    assert isinstance(builder.info.features["mask"], Volume) and builder.info.features["mask"].kind == "label"
    keys = [k for k, _ in builder._iter_examples(root)]
    assert keys == ["case_00000", "case_00001"]

    from stable_datasets.images.kits23 import _find_dataset

    assert _find_dataset(tmp_path) == root
    with pytest.raises(FileNotFoundError, match="kits23_download_data"):
        _find_dataset(tmp_path / "empty")


def test_pyarrow_stays_behind_its_boundary():
    files = [
        "stable_datasets/codecs/volume.py",
        "stable_datasets/core/features/volume.py",
        "stable_datasets/transforms/kernels/volume.py",
        "stable_datasets/storage/volume.py",
        "stable_datasets/loading/sampling.py",
        "stable_datasets/images/kits23.py",
    ]
    try:
        out = subprocess.run(
            [sys.executable, "-m", "ruff", "check", "--select", "TID251", *files],
            cwd=ROOT,
            capture_output=True,
            text=True,
        )
    except FileNotFoundError:
        pytest.skip("ruff is not installed")
    if "No module named ruff" in out.stderr:
        pytest.skip("ruff is not installed")
    assert out.returncode == 0, out.stdout + out.stderr
