"""``VolumeStorage``: chunked 3D volumes, aligned masks and the volume readers. Everything runs offline."""

# ruff: noqa: E402  (the imports follow the importorskip checks)

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest


pytest.importorskip("zstandard")
pytest.importorskip("lz4")

import stable_datasets.codecs.volume as volume_codec
import stable_datasets.codecs.volume_gather as volume_gather
from stable_datasets import PerformanceWarning
from stable_datasets.codecs import VolumeChunks, VolumeData, load_volume
from stable_datasets.codecs.volume import decode_region, encode_volume, foreground_points
from stable_datasets.core.cache import open_cache
from stable_datasets.core.dataset import StableDataset
from stable_datasets.core.schema import DatasetInfo, Features, Volume
from stable_datasets.storage import VolumeStorage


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


# -- the layout -------------------------------------------------------------------------------------------------------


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


def test_a_volume_and_its_mask_must_have_the_same_shape(tmp_path):
    rows = [{"image": volume(0), "mask": mask_of(0)[:-1]}]
    ds = build(tmp_path, rows=rows)
    with pytest.raises(ValueError, match="not aligned"):
        next(iter(ds.decode_loader(1)))


def test_channelled_volumes(tmp_path):
    features = Features({"image": Volume("int16", channels=3, chunk=8)})
    arrays = [np.random.default_rng(i).integers(-1000, 1000, (3, 17, 12, 20)).astype(np.int16) for i in range(3)]
    ds = build(tmp_path, features=features, rows=[{"image": a} for a in arrays])
    np.testing.assert_array_equal(ds[1]["image"], arrays[1])
    batch = next(iter(ds.decode_loader(2, columns=("image",))))
    assert tuple(np.asarray(batch["image"]).shape) == (2, 3, 17, 12, 20)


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
