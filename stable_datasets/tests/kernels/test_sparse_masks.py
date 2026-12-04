"""Sparse masking beyond 2D patches: video tubelets (``video.sparse_patches``) and 1D patch / block masks (``ts1d``).

Fused FAST paths (CPU here, CUDA and JAX in their own sections) match ``reference=True`` exactly on identical params.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

import stable_datasets.transforms as T
from stable_datasets.core.schema import Features, Sequence, Value, Video
from stable_datasets.transforms import compile_pipeline
from stable_datasets.transforms.kernels import select_view_fast


needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")

VIDEO = Features({"video": Video(), "label": Value("int64")})
SERIES = Features({"series": Sequence(Sequence(Value("float32"))), "label": Value("int64")})


def _clips(b=3, frames=8, h=40, w=48, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"video": torch.randint(0, 256, (b, frames, 3, h, w), generator=g, dtype=torch.uint8)}


def _windows(b=4, t=96, c=5, seed=1):
    g = torch.Generator().manual_seed(seed)
    return {"series": torch.randn(b, t, c, generator=g)}


def _tubelet_tf(**kw):
    return T.Compose(
        T.RandomResizedCrop(16, scale=(0.5, 1.0)),
        T.Flip(p=0.5),
        T.Normalize(),
        T.PatchMask(8, keep_ratio=0.5, tubelet_size=2, mask_target="keep_idx", **kw),
    )


def _series_tf(**kw):
    return T.Compose(
        T.InstanceNorm1D(),
        T.PatchMask1D(16, mask_target="keep_idx", **kw),
    )


def _run(tf, features, batch, *, reference, backend="torch", seed=7):
    compiled = compile_pipeline(tf, features=features, warn_fusion_breaks=False)
    return compiled.apply_batch(batch, rng=np.random.default_rng(seed), reference=reference, backend=backend)


# ---- tubelets ------------------------------------------------------------------------------------------------
def test_tubelet_pipeline_matches_video_sparse_patches_signature():
    tf = T.resolve_sources(_tubelet_tf(), features=VIDEO)
    sel, _, plan = select_view_fast(tf, device="cpu", modality="video")
    assert sel is not None and sel.matched and sel.name.startswith("video.sparse_patches")
    assert plan.branches[0].signature[0] == "video.sparse_patches"


def test_tubelet_tokens_shape_keep_idx_and_exact_reference_parity():
    batch = _clips()
    fast = _run(_tubelet_tf(), VIDEO, batch, reference=False)
    ref = _run(_tubelet_tf(), VIDEO, batch, reference=True)
    # clip (T=8, 16x16 crop): grid (8/2, 16/8, 16/8) = 16 tubelets, half kept, each tubelet 3 * 2 * 8 * 8 values
    assert tuple(fast["video"].shape) == (3, 8, 3 * 2 * 8 * 8)
    assert tuple(fast["keep_idx"].shape) == (3, 8)
    for row in fast["keep_idx"]:
        assert torch.equal(row, row.unique(sorted=True)) and 0 <= int(row.min()) and int(row.max()) < 16
    assert torch.equal(fast["keep_idx"], ref["keep_idx"])
    assert torch.allclose(fast["video"], ref["video"], atol=1e-5)


def test_tubelet_keep_idx_is_deterministic_per_seed_and_varies_across_samples():
    batch = _clips(b=6)
    a = _run(_tubelet_tf(), VIDEO, batch, reference=False, seed=3)["keep_idx"]
    b = _run(_tubelet_tf(), VIDEO, batch, reference=False, seed=3)["keep_idx"]
    c = _run(_tubelet_tf(), VIDEO, batch, reference=False, seed=4)["keep_idx"]
    assert torch.equal(a, b) and not torch.equal(a, c)
    assert len({tuple(r.tolist()) for r in a}) > 1


def test_tubelet_tokens_are_the_kept_spatiotemporal_blocks_in_c_t_ph_pw_order():
    tf = T.Compose(T.PatchMask(8, keep_ratio=0.25, tubelet_size=2, mask_target="keep_idx"))
    batch = {"video": torch.randint(0, 256, (2, 4, 3, 16, 16), dtype=torch.uint8)}
    out = _run(tf, VIDEO, batch, reference=True)
    idx = out["keep_idx"]
    grid_h = grid_w = 2
    for i in range(2):
        for s, flat in enumerate(idx[i].tolist()):
            gt, rem = divmod(flat, grid_h * grid_w)
            gy, gx = divmod(rem, grid_w)
            block = batch["video"][i, gt * 2 : gt * 2 + 2, :, gy * 8 : gy * 8 + 8, gx * 8 : gx * 8 + 8]
            want = block.permute(1, 0, 2, 3).reshape(-1).float()
            assert torch.equal(out["video"][i, s].float(), want)


def test_tubelet_size_must_divide_the_clip_length():
    tf = T.Compose(T.PatchMask(8, keep_ratio=0.5, tubelet_size=3))
    with pytest.raises(ValueError):
        _run(tf, VIDEO, {"video": torch.zeros(2, 4, 3, 16, 16, dtype=torch.uint8)}, reference=True)


def test_tubelet_regions_and_signature_include_tubelet_size():
    a = T.PatchMask(8, keep_ratio=0.5, tubelet_size=2)
    assert a.signature != T.PatchMask(8, keep_ratio=0.5).signature
    assert a.signature != T.PatchMask(8, keep_ratio=0.5, tubelet_size=4).signature


# ---- 1D patch / block masks -------------------------------------------------------------------------------------
def test_patch_mask_1d_matches_ts1d_signature_and_reference():
    tf = T.resolve_sources(_series_tf(keep_ratio=0.5), features=SERIES)
    sel, _, _ = select_view_fast(tf, device="cpu", modality="series")
    assert sel is not None and sel.matched and sel.name.startswith("ts1d.window_norm_aug")
    batch = _windows()
    fast = _run(_series_tf(keep_ratio=0.5), SERIES, batch, reference=False)
    ref = _run(_series_tf(keep_ratio=0.5), SERIES, batch, reference=True)
    assert tuple(fast["series"].shape) == (4, 3, 5 * 16) and tuple(fast["keep_idx"].shape) == (4, 3)
    assert torch.equal(fast["keep_idx"], ref["keep_idx"])
    assert torch.allclose(fast["series"], ref["series"], atol=1e-5)


def test_patch_mask_1d_tokens_are_the_kept_patches_in_c_t_order():
    tf = T.Compose(T.PatchMask1D(16, keep_ratio=0.5, mask_target="keep_idx"))
    batch = _windows(b=3)
    out = _run(tf, SERIES, batch, reference=False)
    for i in range(3):
        for s, g in enumerate(out["keep_idx"][i].tolist()):
            want = batch["series"][i, g * 16 : (g + 1) * 16].T.reshape(-1)
            assert torch.equal(out["series"][i, s], want)


def test_patch_mask_1d_num_keep_unflattened_and_time_last_layout():
    tf = T.Compose(T.PatchMask1D(16, keep_ratio=None, num_keep=2, flatten=False, mask_target="keep_idx"))
    out = _run(tf, SERIES, _windows(), reference=False)
    assert tuple(out["series"].shape) == (4, 2, 5, 16) and tuple(out["keep_idx"].shape) == (4, 2)
    tf = T.Compose(T.PatchMask1D(16, num_keep=2, time_axis=-1, mask_target="keep_idx"))
    batch = {"series": _windows()["series"].transpose(1, 2).contiguous()}
    out_t = _run(tf, SERIES, batch, reference=False)
    out = _run(T.Compose(T.PatchMask1D(16, num_keep=2, mask_target="keep_idx")), SERIES, _windows(), reference=False)
    assert torch.equal(out_t["series"], out["series"]) and torch.equal(out_t["keep_idx"], out["keep_idx"])


def test_patch_mask_1d_block_size_keeps_contiguous_aligned_runs():
    tf = T.Compose(T.PatchMask1D(8, keep_ratio=0.5, block_size=3, mask_target="keep_idx"))
    batch = {"series": torch.randn(5, 96, 2)}  # 12 patches, 6 kept = 2 blocks of 3
    fast = _run(tf, SERIES, batch, reference=False)
    ref = _run(tf, SERIES, batch, reference=True)
    assert tuple(fast["keep_idx"].shape) == (5, 6)
    for row in fast["keep_idx"].tolist():
        blocks = [row[i : i + 3] for i in range(0, 6, 3)]
        assert all(b[0] % 3 == 0 and b == list(range(b[0], b[0] + 3)) for b in blocks)
    assert torch.equal(fast["keep_idx"], ref["keep_idx"]) and torch.equal(fast["series"], ref["series"])


def test_patch_mask_1d_validates_arguments():
    with pytest.raises(ValueError):
        T.PatchMask1D(16, keep_ratio=None)
    with pytest.raises(ValueError):
        T.PatchMask1D(16, keep_ratio=1.5)
    with pytest.raises(ValueError):
        T.PatchMask1D(16, keep_ratio=None, num_keep=5, block_size=2)
    with pytest.raises(ValueError):
        _run(T.Compose(T.PatchMask1D(16, block_size=5)), SERIES, _windows(), reference=True)


# ---- JAX ---------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("layout", ["NCHW", "NHWC"])
def test_jax_tubelets_match_torch_reference(layout):
    pytest.importorskip("jax")
    batch = _clips()
    ref = _run(_tubelet_tf(), VIDEO, batch, reference=True)
    compiled = compile_pipeline(_tubelet_tf(), features=VIDEO, warn_fusion_breaks=False)
    got = compiled.apply_batch(batch, rng=np.random.default_rng(7), reference=False, backend="jax", layout=layout)
    assert np.array_equal(np.asarray(got["keep_idx"]), ref["keep_idx"].numpy())
    np.testing.assert_allclose(np.asarray(got["video"]), ref["video"].numpy(), atol=1e-3)


@pytest.mark.parametrize("block_size", [None, 2])
def test_jax_patch_mask_1d_matches_torch_reference(block_size):
    pytest.importorskip("jax")
    tf = lambda: _series_tf(keep_ratio=0.5, block_size=block_size)  # noqa: E731
    batch = _windows()
    ref = _run(tf(), SERIES, batch, reference=True)
    got = _run(tf(), SERIES, batch, reference=False, backend="jax")
    assert np.array_equal(np.asarray(got["keep_idx"]), ref["keep_idx"].numpy())
    np.testing.assert_allclose(np.asarray(got["series"]), ref["series"].numpy(), atol=1e-4)


# ---- real CUDA -----------------------------------------------------------------------------------------------------
@needs_cuda
@pytest.mark.gpu
def test_cuda_tubelets_and_patch_mask_1d_match_reference():
    batch = {k: v.cuda() for k, v in _clips().items()}
    fast = _run(_tubelet_tf(), VIDEO, batch, reference=False)
    ref = _run(_tubelet_tf(), VIDEO, {k: v.cpu() for k, v in batch.items()}, reference=True)
    assert fast["video"].is_cuda and torch.equal(fast["keep_idx"].cpu(), ref["keep_idx"])
    assert torch.allclose(fast["video"].cpu(), ref["video"], atol=1e-3)

    series = {"series": _windows()["series"].cuda()}
    f1 = _run(_series_tf(keep_ratio=0.5, block_size=2), SERIES, series, reference=False)
    r1 = _run(_series_tf(keep_ratio=0.5, block_size=2), SERIES, {"series": series["series"].cpu()}, reference=True)
    assert f1["series"].is_cuda and torch.equal(f1["keep_idx"].cpu(), r1["keep_idx"])
    assert torch.allclose(f1["series"].cpu(), r1["series"], atol=1e-4)
