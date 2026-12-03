"""3D volumetric patch masking on ``VolumeStorage``: MAE random and I-JEPA block ``PatchMask3D`` with chunk skipping (Site 1)
and the fused ``vol3d.sparse_patches`` kernel (Site 2). Everything runs offline on synthetic volumes; a voxel's value is
its linear index so a token says exactly where it came from. The GPU tests need CUDA and are skipped without one."""

# ruff: noqa: E402  (the imports follow the importorskip checks)

from __future__ import annotations

import numpy as np
import pytest


torch = pytest.importorskip("torch")
pytest.importorskip("zstandard")
pytest.importorskip("lz4")

import stable_datasets.codecs.volume as volume_codec
import stable_datasets.transforms as T
from stable_datasets.codecs import VolumeChunks
from stable_datasets.fast import registry, select_view_fast
from stable_datasets.fast.views import execute_view_fast_dict
from stable_datasets.loading import EpochSampler
from stable_datasets.schema import Features, Volume
from stable_datasets.storage import VolumeStorage
from stable_datasets.tests.loading.test_cuda_stages import fake_cuda  # noqa: F401  (a pytest fixture)
from stable_datasets.tests.storage.test_volume_storage import build
from stable_datasets.transforms import compile_pipeline
from stable_datasets.transforms.signatures import match_ops_signature


SPARSE = ("vol3d", ("vol3d.sparse_patches",))
DENSE = ("vol3d", ("vol3d.chunk_crop_norm",))
CHUNK = 8
# Every shape minus the 32-voxel crop is a multiple of 16, so a CenterCrop starts on the 8-voxel chunk grid.
ALIGNED = [(48, 48, 48), (64, 64, 64), (48, 64, 48), (64, 48, 64)]
UNALIGNED = [(45, 50, 41), (60, 47, 52), (38, 38, 55), (49, 61, 43)]
needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")


def vol(shape, i, channels=None) -> np.ndarray:
    n = int(np.prod(shape)) * (channels or 1)
    full = (np.arange(n, dtype=np.float32) + 7 * i).reshape(*((channels,) if channels else ()), *shape)
    return full


def mask_vol(shape, i) -> np.ndarray:
    return (np.arange(int(np.prod(shape))) % (3 + i)).astype(np.uint8).reshape(shape)


def make(tmp_path_factory, shapes, *, channels=None, masks=False, n=4, name="v"):
    feats = {"image": Volume("float32", channels=channels, chunk=CHUNK)}
    if masks:
        feats["mask"] = Volume("uint8", kind="label", chunk=CHUNK)
    rows = []
    for i in range(n):
        shape = shapes[i % len(shapes)]
        row = {"image": vol(shape, i, channels)}
        if masks:
            row["mask"] = mask_vol(shape, i)
        rows.append(row)
    return build(
        tmp_path_factory.mktemp(name), VolumeStorage(chunk=CHUNK), n=n, features=Features(feats), rows=rows, name=name
    )


@pytest.fixture(scope="module")
def aligned(tmp_path_factory):
    return make(tmp_path_factory, ALIGNED, name="aligned")


@pytest.fixture(scope="module")
def unaligned(tmp_path_factory):
    return make(tmp_path_factory, UNALIGNED, name="unaligned", n=6)


@pytest.fixture(scope="module")
def paired(tmp_path_factory):
    return make(tmp_path_factory, UNALIGNED, masks=True, name="paired", n=6)


@pytest.fixture(scope="module")
def two_channel(tmp_path_factory):
    return make(tmp_path_factory, UNALIGNED, channels=2, name="two_channel", n=6)


@pytest.fixture(scope="module")
def uniform(tmp_path_factory):
    return make(tmp_path_factory, [(48, 48, 48)], name="uniform", n=4)


def loader(ds, tf, batch_size=4, **kw):
    return ds.loader(batch_size, transforms=tf, **kw)


def analyze(ds, tf, batch_size=4, **kw):
    return loader(ds, tf, batch_size, **kw).explain(analyze=True, batches=1).analyze


def assert_batches_equal(got, ref, *, keys, atol=0.0):
    assert len(got) == len(ref) > 0
    for a, b in zip(got, ref):
        assert a["record"].tolist() == b["record"].tolist()
        for k in keys:
            assert a[k].dtype == b[k].dtype and a[k].shape == b[k].shape, k
            torch.testing.assert_close(a[k], b[k], atol=atol, rtol=0)


def patchify(volume: np.ndarray, patch, idx) -> np.ndarray:
    """``volume`` ``(C, D, H, W)`` kept patches ``idx`` as ``(S, C * prod(patch))`` tokens."""
    grid = tuple(s // p for s, p in zip(volume.shape[1:], patch))
    out = []
    for flat in idx:
        coord = np.unravel_index(int(flat), grid)
        sl = tuple(slice(c * p, (c + 1) * p) for c, p in zip(coord, patch))
        out.append(volume[(slice(None), *sl)].reshape(-1))
    return np.stack(out)


# -- Site 1: only the chunks a kept cubelet touches are read -----------------------------------------------------------


def centre_pipeline(**mask):
    return T.Compose(T.CenterCrop((32, 32, 32), source="image"), T.PatchMask3D(8, mask_target="idx", **mask))


def test_mae_random_masking_is_exact_and_matches_the_dense_crop(aligned):
    tf = centre_pipeline(keep_ratio=0.25)
    (batch,) = list(loader(aligned, tf, seed=3))
    assert tuple(batch["image"].shape) == (4, 16, 512) and tuple(batch["idx"].shape) == (4, 16)
    for rec, tokens, idx in zip(batch["record"].tolist(), batch["image"], batch["idx"]):
        shape = ALIGNED[rec]
        lo = [(s - 32) // 2 for s in shape]
        crop = vol(shape, rec)[tuple(slice(a, a + 32) for a in lo)][None]
        np.testing.assert_array_equal(tokens.numpy(), patchify(crop, (8, 8, 8), idx.tolist()))
        assert idx.tolist() == sorted(set(idx.tolist()))


def test_aligned_random_masking_decodes_exactly_the_chunks_of_the_kept_patches(aligned, monkeypatch):
    decompressed = []
    real = volume_codec._decompressor
    monkeypatch.setattr(
        volume_codec,
        "_decompressor",
        lambda name: lambda d, inner=real(name): (decompressed.append(len(d)), inner(d))[1],
    )
    got = analyze(aligned, centre_pipeline(keep_ratio=0.25), seed=3)
    assert got.decoded_units == 4 * 16, "one 8-voxel chunk per kept 8-voxel patch, nothing else"
    assert len(decompressed) == got.decoded_units
    dense = analyze(aligned, T.Compose(T.CenterCrop((32, 32, 32), source="image")), seed=3)
    assert dense.decoded_units == 4 * 64 > got.decoded_units
    assert got.unit_ratio == pytest.approx(got.decoded_units / got.total_units)
    assert got.unit_ratio < dense.unit_ratio and got.byte_ratio < dense.byte_ratio
    assert 0 < got.byte_ratio and got.bytes_read < dense.bytes_read / 3


def test_block_masking_reads_whole_blocks_of_chunks_only(aligned):
    block = analyze(aligned, centre_pipeline(num_keep=16, block_size=2), seed=5)
    assert block.decoded_units == 4 * 16, "2 kept 2x2x2 blocks = 16 aligned chunks per sample"
    dense = analyze(aligned, T.Compose(T.CenterCrop((32, 32, 32), source="image")), seed=5)
    assert block.decoded_units < dense.decoded_units
    (batch,) = list(loader(aligned, centre_pipeline(num_keep=16, block_size=2), seed=5))
    for idx in batch["idx"].tolist():
        coords = np.stack(np.unravel_index(idx, (4, 4, 4)), 1)
        assert len({tuple(c // 2) for c in coords}) == 2, "two 2x2x2 blocks of patches"


def test_fine_patches_inside_a_chunk_share_its_read(aligned):
    """4-voxel patches on 8-voxel chunks: a chunk is skipped only when none of its 8 patches is kept."""
    fine = T.Compose(T.CenterCrop((32, 32, 32), source="image"), T.PatchMask3D(4, num_keep=16))
    block = T.Compose(T.CenterCrop((32, 32, 32), source="image"), T.PatchMask3D(4, num_keep=16, block_size=2))
    scattered, aligned_blocks = analyze(aligned, fine, seed=1), analyze(aligned, block, seed=1)
    assert aligned_blocks.decoded_units < scattered.decoded_units <= 4 * 64
    assert aligned_blocks.decoded_units == 4 * 2, "16 patches = 2 blocks = 2 chunks per sample"
    assert scattered.decoded_units > aligned_blocks.decoded_units


def test_random_crop_unaligned_reads_fewer_chunks_than_the_dense_crop(unaligned, monkeypatch):
    reads = []
    real = VolumeChunks.unit_ranges

    def spy(meta, ragged, ragged_off, record, units):
        start, length = real(meta, ragged, ragged_off, record, units)
        reads.append(len(length))
        return start, length

    monkeypatch.setattr(VolumeChunks, "unit_ranges", staticmethod(spy))
    crop = T.RandomCrop((32, 32, 32), source="image")
    sparse = T.Compose(crop, T.Flip(p=0.5, axis=-1, source="image"), T.PatchMask3D(8, num_keep=12))
    got = analyze(unaligned, sparse, batch_size=6, seed=2)
    dense = analyze(unaligned, T.Compose(crop, T.Flip(p=0.5, axis=-1, source="image")), batch_size=6, seed=2)
    assert got.decoded_units < dense.decoded_units
    assert got.bytes_read < dense.bytes_read
    assert reads and reads[0] == got.decoded_units, "units_ranges was asked for the kept chunks only"


def test_a_keep_ratio_of_one_reads_the_whole_crop(aligned):
    got = analyze(aligned, centre_pipeline(keep_ratio=1.0), seed=3)
    assert (
        got.decoded_units
        == analyze(aligned, T.Compose(T.CenterCrop((32, 32, 32), source="image")), seed=3).decoded_units
    )


# -- FAST (Site 1 + Site 2) equals the reference -----------------------------------------------------------------------


def aug_pipeline(**mask):
    return T.Compose(
        T.Flip(p=0.5, axis=-2, source="image"),
        T.RandomCrop((24, 32, 32), source="image"),
        T.Flip(p=0.5, axis=-1, source="image"),
        T.Flip(p=0.5, axis=-3, source="image"),
        T.Normalize(mean=3.0, std=7.0, source="image"),
        T.PatchMask3D((8, 8, 8), mask_target="idx", **mask),
    )


@pytest.mark.parametrize("mask", [{"keep_ratio": 0.3}, {"num_keep": 20, "block_size": (1, 2, 2)}, {"num_keep": 6}])
@pytest.mark.parametrize("flatten", [True, False])
def test_fast_equals_reference_with_flips_crop_and_scaler(unaligned, mask, flatten):
    tf = aug_pipeline(flatten=flatten, **mask)
    ld = loader(unaligned, tf, batch_size=3, seed=11, shuffle=True)
    assert ld.view_fast is not None and ld.view_fast.name.startswith("vol3d.sparse_patches")
    fast = list(ld)
    ref = list(loader(unaligned, tf, batch_size=3, seed=11, shuffle=True, reference=True))
    assert_batches_equal(fast, ref, keys=("image", "idx"), atol=1e-5)
    shape = tuple(fast[0]["image"].shape)
    assert shape[:2] == (3, fast[0]["idx"].shape[1])
    assert shape[2:] == ((512,) if flatten else (1, 8, 8, 8))


@pytest.mark.parametrize("mask", [{"keep_ratio": 0.3}, {"num_keep": 12, "block_size": (1, 2, 2)}])
def test_the_reference_chain_on_the_sparse_decode_equals_the_full_decode(unaligned, mask):
    """Without the fused kernel the chain runs on the bounding box of the kept chunks (origin-aware crop and mask)."""
    tf = aug_pipeline(**mask)
    sparse_ref = list(loader(unaligned, tf, batch_size=3, seed=4, disable={"fused_views"}))
    full_ref = list(loader(unaligned, tf, batch_size=3, seed=4, reference=True))
    assert_batches_equal(sparse_ref, full_ref, keys=("image", "idx"))


def test_a_mask_that_opens_the_chain_reads_only_its_chunks(uniform):
    """No crop: no fused kernel, but the planner still skips chunks and the reference chain restores the extent."""
    tf = T.Compose(T.Normalize(mean=2.0, std=5.0, source="image"), T.PatchMask3D(8, num_keep=10, mask_target="idx"))
    assert match_ops_signature(tf.ops) is None
    got = list(loader(uniform, tf, seed=6))
    ref = list(loader(uniform, tf, seed=6, reference=True))
    assert_batches_equal(got, ref, keys=("image", "idx"))
    stats = analyze(uniform, tf, seed=6)
    assert (
        stats.decoded_units
        == 4 * 10
        < analyze(uniform, T.Compose(T.Normalize(mean=2.0, std=5.0)), seed=6).decoded_units
    )


def test_multi_channel_volumes_unflattened_and_channels_last(two_channel):
    tf = T.Compose(
        T.RandomCrop((16, 24, 16), source="image"),
        T.Normalize(mean=(1.0, -2.0), std=(3.0, 0.5), channel_axis=-4, source="image"),
        T.PatchMask3D(8, num_keep=5, flatten=False, mask_target="idx"),
    )
    fast = list(loader(two_channel, tf, batch_size=3, seed=9))
    ref = list(loader(two_channel, tf, batch_size=3, seed=9, reference=True))
    assert fast[0]["image"].shape == (3, 5, 2, 8, 8, 8)
    assert_batches_equal(fast, ref, keys=("image", "idx"), atol=1e-5)
    last = list(loader(two_channel, tf, batch_size=3, seed=9, layout="NHWC"))
    for a, b in zip(last, fast):
        assert tuple(a["image"].shape) == (3, 5, 8, 8, 8, 2)
        torch.testing.assert_close(a["image"], b["image"].permute(0, 1, 3, 4, 5, 2))


def test_an_aligned_mask_array_is_cropped_densely_next_to_the_masked_image(paired):
    tf = T.Compose(
        T.RandomCrop((32, 32, 32), source=["image", "mask"]),
        T.Flip(p=0.5, axis=-1, source=["image", "mask"]),
        T.Normalize(mean=1.0, std=2.0, source="image"),
        T.PatchMask3D(8, num_keep=8, source="image", mask_target="idx"),
    )
    assert match_ops_signature(tf.ops) == SPARSE
    fast = list(loader(paired, tf, batch_size=3, seed=8))
    ref = list(loader(paired, tf, batch_size=3, seed=8, reference=True))
    assert_batches_equal(fast, ref, keys=("image", "mask", "idx"), atol=1e-5)
    assert fast[0]["mask"].dtype == torch.uint8 and tuple(fast[0]["mask"].shape) == (3, 1, 32, 32, 32)
    assert fast[0]["mask"].flatten(1).amax(1).gt(0).all(), "the mask crop carries real labels"
    sparse_units = analyze(paired, tf, batch_size=3, seed=8).decoded_units
    dense_units = analyze(paired, T.Compose(tf.ops[0], tf.ops[1]), batch_size=3, seed=8).decoded_units
    assert sparse_units == dense_units, "the mask array needs the whole crop, and arrays share one chunk plan"


def test_the_target_key_can_differ_from_the_source(unaligned):
    tf = T.Compose(
        T.RandomCrop((16, 16, 16), source="image"),
        T.Normalize(mean=1.0, std=2.0, source="image", target="scaled"),
        T.PatchMask3D(8, num_keep=3, source="scaled", target="tokens"),
    )
    assert match_ops_signature(tf.ops) == SPARSE
    fast = list(loader(unaligned, tf, batch_size=3, seed=1))
    ref = list(loader(unaligned, tf, batch_size=3, seed=1, reference=True))
    assert_batches_equal(fast, ref, keys=("tokens",), atol=1e-5)
    assert tuple(fast[0]["tokens"].shape) == (3, 3, 512)


# -- determinism: counter RNG, EpochSampler, preemption resume ---------------------------------------------------------


@pytest.mark.parametrize("workers", [0, 2])
def test_preemption_resume_is_bit_exact(unaligned, workers):
    tf = aug_pipeline(keep_ratio=0.3)

    def make():
        return unaligned.loader(2, transforms=tf, sampler=EpochSampler(shuffle=True, seed=3), seed=7, workers=workers)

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
    assert len(got) == len(ref) > 2
    for a, b in zip(got, ref):
        assert torch.equal(a["image"], b["image"]) and torch.equal(a["idx"], b["idx"])
        assert torch.equal(a["record"], b["record"])


def test_masks_do_not_depend_on_the_batch_composition(unaligned):
    tf = aug_pipeline(keep_ratio=0.3)
    by_row = {}
    for batch_size in (2, 3):
        for b in loader(unaligned, tf, batch_size=batch_size, seed=5):
            for rec, idx, img in zip(b["record"].tolist(), b["idx"], b["image"]):
                by_row.setdefault(rec, []).append((idx, img))
    assert by_row and all(len(v) == 2 for v in by_row.values())
    for (i0, x0), (i1, x1) in by_row.values():
        assert torch.equal(i0, i1) and torch.equal(x0, x1)


def test_explain_names_the_fused_path_and_the_sparse_decode(aligned):
    report = loader(aligned, centre_pipeline(keep_ratio=0.25)).explain()
    text = str(report)
    assert "vol3d.sparse_patches" in text and "sparse_patches (CenterCrop <- PatchMask)" in text
    assert "PatchMask3D" in text
    branch = report.transform.branches[0] if hasattr(report, "transform") else None
    assert branch is None or branch.fast_view_signature == SPARSE[1]


# -- signatures --------------------------------------------------------------------------------------------------------


def test_signature_takes_the_mask_only_last_after_one_crop():
    crop = T.RandomCrop((16, 16, 16), source="v")
    flip = T.Flip(p=0.5, axis=-1, source="v")
    scale = T.Normalize(mean=0.0, std=1.0, source="v")
    pm = T.PatchMask3D(8, source="v")
    assert match_ops_signature([flip, crop, flip, scale, pm]) == SPARSE
    assert match_ops_signature([crop, pm]) == SPARSE
    assert match_ops_signature([crop, scale]) == DENSE
    assert match_ops_signature([pm]) is None, "a mask without a crop has no fused kernel"
    assert match_ops_signature([crop, pm, scale]) is None, "the mask is the last op"
    assert match_ops_signature([pm, crop]) is None
    assert match_ops_signature([crop, T.PatchMask2D(8, source="v")]) is None, "a 2D mask is not a cubelet mask"
    assert match_ops_signature([crop, T.PatchMask3D(8, source="other")]) is None, "it patchifies the crop's stream"
    assert match_ops_signature([crop, T.PatchMask((8, 8, 8), source="v")]) == SPARSE, (
        "the dimension comes from the size"
    )


# -- Site 2 on its own: CPU kernel, then the CUDA entry on CPU tensors and on a real GPU -------------------------------


def _whole_batch(device, channels=2):
    g = torch.Generator().manual_seed(0)
    return {
        "volume": torch.randn(3, channels, 30, 26, 34, generator=g).to(device),
        "label": torch.tensor([0, 1, 2], device=device),
    }


def _kernel_pipeline(**mask):
    return T.Compose(
        T.Flip(p=0.5, axis=-1, source="volume"),
        T.RandomCrop((16, 24, 16), source="volume"),
        T.Flip(p=0.5, axis=-3, source="volume"),
        T.Normalize(mean=(0.1, -0.2), std=(1.5, 0.7), channel_axis=-4, source="volume"),
        T.PatchMask3D(8, source="volume", mask_target="keep", **mask),
    )


def _check_kernel(device, mask, tensors="cpu"):
    tf = _kernel_pipeline(**mask)
    sel, _, plan = select_view_fast(tf, device=device, modality="vol3d", reference=False)
    assert sel is not None and sel.matched and (sel.codec, sel.signature) == SPARSE and plan.matched_all
    assert sel.name == f"vol3d.sparse_patches.{'cpu' if device == 'cpu' else 'gpu'}"
    batch = _whole_batch(tensors)
    compiled = compile_pipeline(tf, input_keys=list(batch), warn_fusion_breaks=False)
    params = compiled.draw(np.random.default_rng(4), {"volume": np.tile([30, 26, 34], (3, 1))})
    ref = compiled.apply_batch(batch, params, reference=True)
    out = compiled.apply_batch(batch, params)
    direct = execute_view_fast_dict(batch, plan, params, device=device, reference=False)
    for got in (out, direct):
        torch.testing.assert_close(got["volume"], ref["volume"], atol=1e-5, rtol=0)
        assert torch.equal(got["keep"], ref["keep"]) and got["keep"].device == got["volume"].device
        assert torch.equal(got["label"], batch["label"])
    assert tuple(ref["volume"].shape)[0] == 3 and ref["volume"].shape[2] == 2 * 512
    return out


@pytest.mark.parametrize("mask", [{"keep_ratio": 0.4}, {"num_keep": 8, "block_size": (1, 1, 2)}])
def test_cpu_kernel_equals_reference_on_whole_volumes(mask):
    _check_kernel("cpu", mask)


@pytest.mark.parametrize("mask", [{"keep_ratio": 0.4}, {"num_keep": 8, "block_size": (1, 1, 2)}])
def test_cuda_entry_equals_reference_with_fake_cuda(fake_cuda, mask):  # noqa: F811
    _check_kernel("cuda", mask)


def test_cuda_entry_is_registered_next_to_the_cpu_one():
    registry.ensure_builtin_fast_paths()
    devices = {e.device for e in registry.list_fast(stage="view") if e.signature == SPARSE[1]}
    assert devices == {"cpu", "cuda"}


@pytest.mark.parametrize("workers", [0, 2])
def test_cuda_loader_matches_the_cpu_loader_with_fake_cuda(fake_cuda, aligned, workers):  # noqa: F811
    tf = centre_pipeline(keep_ratio=0.25)
    cpu = list(loader(aligned, tf, seed=3, device="cpu"))
    cuda = list(loader(aligned, tf, seed=3, device="cuda", workers=workers, pin_memory=False))
    assert_batches_equal(cuda, cpu, keys=("image", "idx"))


@pytest.mark.gpu
@needs_cuda
@pytest.mark.parametrize("mask", [{"keep_ratio": 0.4}, {"num_keep": 8, "block_size": (1, 1, 2)}])
def test_gpu_kernel_equals_reference_on_a_real_device(mask):
    out = _check_kernel("cuda", mask, tensors="cuda")
    assert out["volume"].is_cuda


@pytest.mark.gpu
@needs_cuda
def test_gpu_loader_matches_the_cpu_loader_and_skips_chunks(aligned):
    tf = centre_pipeline(keep_ratio=0.25)
    cpu = list(loader(aligned, tf, seed=3, device="cpu"))
    gpu = list(loader(aligned, tf, seed=3, device="cuda", workers=0))
    assert gpu[0]["image"].is_cuda
    assert_batches_equal(
        [{k: (v.cpu() if hasattr(v, "cpu") else v) for k, v in b.items()} for b in gpu],
        cpu,
        keys=("image", "idx"),
        atol=1e-5,
    )
    assert analyze(aligned, tf, seed=3, device="cuda").decoded_units == 4 * 16
