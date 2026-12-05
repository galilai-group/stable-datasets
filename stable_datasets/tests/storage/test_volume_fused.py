"""The fused native volume decode (``fused_batch``: chunks -> crop + flips + cast/normalize + cubelet gather in one C pass)
equals the reference chain for every dtype, compression, chunk grid, flip and mask the kernel takes, and everything it
does not take falls back to the torch kernels. Offline, synthetic volumes."""

# ruff: noqa: E402  (the imports follow the importorskip checks)

from __future__ import annotations

import numpy as np
import pytest


torch = pytest.importorskip("torch")
pytest.importorskip("zstandard")
pytest.importorskip("lz4")

import stable_datasets.codecs.volume_gather as volume_gather
import stable_datasets.loading.engine as engine
import stable_datasets.transforms as T
from stable_datasets.core.schema import Features, Volume
from stable_datasets.storage import VolumeStorage
from stable_datasets.tests.storage.test_volume_storage import build
from stable_datasets.transforms.kernels.volume import fused_batch


pytestmark = pytest.mark.skipif(volume_gather.native() is None, reason="needs the C helper (a C compiler)")

SHAPES = [(40, 37, 33), (33, 45, 41), (48, 40, 36), (36, 36, 50)]
CROP = (24, 16, 16)


def voxels(shape, i, dtype, channels=None) -> np.ndarray:
    n = int(np.prod(shape)) * (channels or 1)
    full = (np.arange(n) * 7 + 13 * i) % 251
    if np.dtype(dtype).kind == "f":
        full = full.astype(np.float64) - 100.0
        full = full + (np.arange(n) % 5) * 0.25
    return full.astype(dtype).reshape(*((channels,) if channels else ()), *shape)


def make(tmp_path_factory, *, dtype="float32", compression="zstd", chunk=8, channels=None, masks=False, n=4, name="f"):
    feats = {"image": Volume(dtype, channels=channels, chunk=chunk)}
    if masks:
        feats["mask"] = Volume("uint8", kind="label", chunk=chunk)
    rows = []
    for i in range(n):
        shape = SHAPES[i % len(SHAPES)]
        row = {"image": voxels(shape, i, dtype, channels)}
        if masks:
            row["mask"] = (np.arange(int(np.prod(shape))) % (3 + i)).astype(np.uint8).reshape(shape)
        rows.append(row)
    return build(
        tmp_path_factory.mktemp(name),
        VolumeStorage(chunk=chunk, compression=compression),
        n=n,
        features=Features(feats),
        rows=rows,
        name=name,
    )


def batches(ds, tf, **kw):
    return list(ds.loader(4, transforms=tf, seed=7, shuffle=True, **kw))


def assert_same(got, ref, keys, *, atol=0.0):
    assert len(got) == len(ref) > 0
    for a, b in zip(got, ref):
        assert a["record"].tolist() == b["record"].tolist()
        for k in keys:
            assert a[k].dtype == b[k].dtype and a[k].shape == b[k].shape, (k, a[k].dtype, b[k].dtype)
            torch.testing.assert_close(a[k], b[k], atol=atol, rtol=0)


def dense_pipeline(sources="image"):
    return T.Compose(
        T.Flip(p=0.5, axis=-1, source=sources),
        T.RandomCrop(CROP, source=sources),
        T.Flip(p=0.5, axis=-3, source=sources),
        T.Flip(p=0.5, axis=-2, source=sources),
        T.Normalize(mean=40.0, std=25.0, source="image"),
    )


def sparse_pipeline(patch=8, **mask):
    return T.Compose(
        T.RandomCrop(CROP, source="image"),
        T.Flip(p=0.5, axis=-1, source="image"),
        T.Flip(p=0.5, axis=-3, source="image"),
        T.Normalize(mean=40.0, std=25.0, source="image"),
        T.PatchMask3D(patch, mask_target="idx", **mask),
    )


@pytest.fixture
def fused_calls(monkeypatch):
    calls = []
    real = engine.fused_batch

    def spy(*a, **k):
        out = real(*a, **k)
        calls.append(out is not None)
        return out

    monkeypatch.setattr(engine, "fused_batch", spy)
    return calls


CASES = [
    ("float32", "none", 8),
    ("float32", "zstd", 8),
    ("float32", "lz4", (8, 8, 4)),
    ("float32", "zlib", 16),
    ("float16", "zstd", 8),
    ("float16", "none", (4, 8, 8)),
    ("int16", "zstd", 8),
    ("uint8", "none", 8),
    ("uint8", "lz4", 16),
]


@pytest.mark.parametrize(("dtype", "compression", "chunk"), CASES)
def test_dense_crop_flip_normalize_equals_the_reference(tmp_path_factory, fused_calls, dtype, compression, chunk):
    ds = make(tmp_path_factory, dtype=dtype, compression=compression, chunk=chunk, masks=True)
    tf = dense_pipeline(["image", "mask"])
    got = batches(ds, tf)
    assert fused_calls and all(fused_calls), "every batch ran the fused kernel"
    ref = batches(ds, tf, reference=True)
    float_out = got[0]["image"].dtype == torch.float32
    assert_same(got, ref, ["image", "mask"], atol=1e-5 if float_out else 0.0)


@pytest.mark.parametrize(("dtype", "compression", "chunk"), CASES[:6])
def test_sparse_patches_equal_the_reference(tmp_path_factory, fused_calls, dtype, compression, chunk):
    ds = make(tmp_path_factory, dtype=dtype, compression=compression, chunk=chunk, channels=2)
    tf = sparse_pipeline(keep_ratio=0.25)
    got = batches(ds, tf)
    assert fused_calls and all(fused_calls)
    ref = batches(ds, tf, reference=True)
    float_out = got[0]["image"].dtype == torch.float32
    assert_same(got, ref, ["image", "idx"], atol=1e-5 if float_out else 0.0)
    assert tuple(got[0]["image"].shape) == (4, 3, 2 * 8 * 8 * 8), "12 cubelets, 3 kept, 2 channels each"


def test_sparse_block_masks_unflattened_tokens_and_a_mask_beside_the_image(tmp_path_factory, fused_calls):
    ds = make(tmp_path_factory, masks=True, chunk=8)
    tf = T.Compose(
        T.RandomCrop(CROP, source=["image", "mask"]),
        T.Flip(p=0.5, axis=-2, source=["image", "mask"]),
        T.Normalize(mean=40.0, std=25.0, source="image"),
        T.PatchMask3D(8, num_keep=4, block_size=(1, 2, 2), flatten=False, mask_target="idx", source="image"),
    )
    got = batches(ds, tf)
    assert fused_calls and all(fused_calls)
    ref = batches(ds, tf, reference=True)
    assert_same(got, ref, ["image", "mask", "idx"], atol=1e-5)
    assert got[0]["image"].ndim == 6 and got[0]["mask"].shape[-3:] == CROP


def test_a_second_scaler_runs_after_the_kernel(tmp_path_factory, fused_calls):
    ds = make(tmp_path_factory, channels=2)
    tf = T.Compose(
        T.RandomCrop(CROP, source="image"),
        T.Normalize(mean=10.0, std=5.0, source="image"),
        T.Normalize(mean=-1.0, std=3.0, source="image"),
    )
    got = batches(ds, tf)
    assert fused_calls and all(fused_calls)
    assert_same(got, batches(ds, tf, reference=True), ["image"], atol=1e-5)


def test_without_the_c_helper_the_torch_kernels_give_the_same_batches(tmp_path_factory, monkeypatch):
    ds = make(tmp_path_factory, masks=True, compression="lz4")
    fused = batches(ds, dense_pipeline(["image", "mask"]))
    sparse = batches(ds, sparse_pipeline(keep_ratio=0.25))
    monkeypatch.setattr(volume_gather, "native", lambda: None)
    plain = batches(ds, dense_pipeline(["image", "mask"]))
    plain_sparse = batches(ds, sparse_pipeline(keep_ratio=0.25))
    assert_same(fused, plain, ["image", "mask"], atol=1e-5)
    assert_same(sparse, plain_sparse, ["image", "idx"], atol=1e-5)


def test_a_crop_past_the_volume_is_not_taken_by_the_kernel(tmp_path_factory, fused_calls):
    ds = make(tmp_path_factory)
    tf = T.Compose(T.RandomCrop((64, 64, 64), source="image"))
    got = batches(ds, tf)
    assert not any(fused_calls)
    assert_same(got, batches(ds, tf, reference=True), ["image"])
    assert tuple(got[0]["image"].shape[-3:]) == (64, 64, 64)


def test_the_kernel_refuses_a_raw_chunk_shorter_than_its_decoded_size():
    """A truncated raw chunk is an error, never an over-read of the bytes after it."""
    lib = volume_gather.native()
    vol = np.arange(64, dtype=np.float32).reshape(4, 4, 4)
    blob = np.frombuffer(vol.tobytes(), np.uint8)
    off, length = np.zeros(1, np.int64), np.array([vol.nbytes - 4], np.int64)
    out = torch.zeros((1, 4, 4, 4))
    spec = volume_gather.GatherSpec((4, 4, 4), (4, 4, 4), 1, 4, 4, (4, 4, 4), (0, 0, 0), (1, 1, 1), 64)
    args = (np.zeros((1, 3), np.int64), np.zeros(1, np.int64))
    with pytest.raises(RuntimeError, match="shorter than its decoded size"):
        volume_gather.gather(lib, out, blob, off, length, spec, *args)
    length[0] = vol.nbytes
    assert volume_gather.gather(lib, out, blob, off, length, spec, *args) == 1
    np.testing.assert_array_equal(out[0].numpy(), vol)


def test_the_kernel_zeroes_a_missing_chunk_and_a_window_past_the_volume():
    """Chunks the plan did not fetch read as zeros and voxels outside the volume are zero: nothing is left uninitialised."""
    lib = volume_gather.native()
    shape, chunk = (8, 8, 8), (4, 4, 4)
    vol = np.arange(512, dtype=np.float32).reshape(shape)
    blobs, off, length = [], np.full(8, -1, np.int64), np.zeros(8, np.int64)
    at = 0
    for cell in range(8):
        if cell == 3:  # chunk (0, 1, 1) is absent
            continue
        z, y, x = np.unravel_index(cell, (2, 2, 2))
        raw = np.ascontiguousarray(vol[z * 4 : z * 4 + 4, y * 4 : y * 4 + 4, x * 4 : x * 4 + 4]).tobytes()
        off[cell], length[cell] = at, len(raw)
        blobs.append(raw)
        at += len(raw)
    blob = np.frombuffer(b"".join(blobs), np.uint8)
    out = torch.full((1, 8, 8, 8), 123.0)
    spec = volume_gather.GatherSpec(shape, chunk, 1, 4, 4, (8, 8, 8), (0, 0, 0), (1, 1, 1), 512)
    got = volume_gather.gather(lib, out, blob, off, length, spec, np.zeros((1, 3), np.int64), np.zeros(1, np.int64))
    assert got == 7
    want = vol.copy()
    want[0:4, 4:8, 4:8] = 0.0
    np.testing.assert_array_equal(out[0].numpy(), want)
    shifted = volume_gather.GatherSpec(shape, chunk, 1, 4, 4, (8, 8, 8), (-3, 0, 20), (1, 1, -1), 512)
    out.fill_(123.0)
    volume_gather.gather(lib, out, blob, off, length, shifted, np.zeros((1, 3), np.int64), np.zeros(1, np.int64))
    ref = np.zeros((8, 8, 8), np.float32)
    for jz in range(8):
        for jx in range(8):
            vz, vx = -3 + jz, 20 - jx
            if 0 <= vz < 8 and 0 <= vx < 8:
                ref[jz, :, jx] = vol[vz, :, vx]
    zz, yy, xx = np.indices((8, 8, 8))
    src_z, src_x = -3 + zz, 20 - xx
    in_missing = (src_z >= 0) & (src_z < 4) & (yy >= 4) & (src_x >= 4) & (src_x < 8)
    ref[in_missing] = 0.0
    np.testing.assert_array_equal(out[0].numpy(), ref)


def test_fused_batch_declines_a_pipeline_it_does_not_know(tmp_path_factory):
    ds = make(tmp_path_factory)
    loader = ds.loader(4, transforms=T.Compose(T.RandomCrop(CROP, source="image"), T.Normalize(40.0, 25.0)), seed=1)
    planner = loader.planner
    plan = planner.plan(np.random.default_rng(0), 4)
    assert fused_batch(plan, planner, np.zeros(1, np.uint8), np.zeros(0, np.int64), None, plan.params) is None


@pytest.fixture
def seen_buffers(monkeypatch):
    kinds = []
    real = engine.fused_batch

    def spy(plan, planner, buf, *a, **k):
        kinds.append(type(buf).__name__)
        return real(plan, planner, buf, *a, **k)

    monkeypatch.setattr(engine, "fused_batch", spy)
    return kinds


@pytest.mark.parametrize("compression", ["none", "zstd"])
def test_raw_and_zstd_chunks_are_read_in_place_from_the_mapped_files(tmp_path_factory, seen_buffers, compression):
    ds = make(tmp_path_factory, compression=compression, masks=True)
    tf = dense_pipeline(["image", "mask"])
    got = batches(ds, tf)
    assert seen_buffers and set(seen_buffers) == {"MappedBytes"}
    assert_same(got, batches(ds, tf, reference=True), ["image", "mask"], atol=1e-5)


def test_chunks_that_need_a_python_decompressor_are_read_into_a_buffer(tmp_path_factory, seen_buffers):
    ds = make(tmp_path_factory, compression="lz4")
    tf = dense_pipeline()
    got = batches(ds, tf)
    assert seen_buffers and set(seen_buffers) == {"ndarray"}
    assert_same(got, batches(ds, tf, reference=True), ["image"], atol=1e-5)


def test_a_source_that_cannot_map_falls_back_to_reads(tmp_path_factory, seen_buffers, monkeypatch):
    from stable_datasets.storage.sources import LocalSource

    ds = make(tmp_path_factory, compression="none")
    monkeypatch.setattr(LocalSource, "map_ranges", lambda self, *a: None)
    tf = sparse_pipeline(keep_ratio=0.25)
    got = batches(ds, tf)
    assert seen_buffers and set(seen_buffers) == {"ndarray"}
    assert_same(got, batches(ds, tf, reference=True), ["image", "idx"], atol=1e-5)


def test_without_the_c_helper_nothing_is_mapped(tmp_path_factory, seen_buffers, monkeypatch):
    ds = make(tmp_path_factory, compression="none")
    tf = dense_pipeline()
    monkeypatch.setattr(volume_gather, "native", lambda: None)  # no C helper: nothing is mapped, the torch kernels run
    got = batches(ds, tf)
    assert "MappedBytes" not in seen_buffers
    assert_same(got, batches(ds, tf, reference=True), ["image"], atol=1e-5)


def test_spawned_workers_map_their_own_files_and_give_the_same_batches(tmp_path_factory):
    ds = make(tmp_path_factory, compression="none", masks=True)
    tf = dense_pipeline(["image", "mask"])
    assert_same(batches(ds, tf, workers=2), batches(ds, tf), ["image", "mask"], atol=0.0)
