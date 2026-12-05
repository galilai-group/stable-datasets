"""The fused numba CPU view-stage kernels for video clips (``transforms.kernels.views.cpu``): dense clips, kept patches of every frame and
kept tubelets straight from the uint8 clip canvas into the final tensor, against the torch ``roi_align`` path and the
op-by-op reference on the same drawn parameters (within the registry's ``1/255`` view tolerance)."""

from __future__ import annotations

import numpy as np
import pytest
import torch

import stable_datasets.transforms as T
from stable_datasets.core.schema import Features, Value, Video
from stable_datasets.transforms import compile_pipeline
from stable_datasets.transforms.kernels.views import cpu


pytestmark = pytest.mark.skipif(not cpu.AVAILABLE, reason="needs numba")

VIDEO = Features({"video": Video(), "label": Value("int64")})
TOL = 1 / 255 + 1e-6


def _clips(b=3, frames=8, h=40, w=48, seed=0, dtype=torch.uint8):
    g = torch.Generator().manual_seed(seed)
    x = torch.randint(0, 256, (b, frames, 3, h, w), generator=g, dtype=torch.uint8)
    return {"video": x if dtype == torch.uint8 else x.float().div(255.0)}


def _chain(*, pivot=None, patch=None, jitter=True):
    ops = [T.RandomResizedCrop(32, scale=(0.25, 0.9)), T.Flip(p=0.5)]
    if jitter:
        kw = {} if pivot is None else {"contrast_pivot": pivot}
        ops += [T.ColorJitter(0.4, 0.4, 0.4, 0.2, p=1.0, **kw), T.Grayscale(p=0.3), T.Solarize(0.5, p=0.3)]
    ops.append(T.Normalize())
    if patch is not None:
        ops.append(patch)
    return T.Compose(*ops)


def _run(tf, batch, *, reference=False, seed=7):
    compiled = compile_pipeline(tf, features=VIDEO, warn_fusion_breaks=False)
    return compiled.apply_batch(batch, rng=np.random.default_rng(seed), reference=reference, backend="torch")


def _spy(monkeypatch, *names):
    calls = []
    for name in names:
        real = getattr(cpu, name)
        monkeypatch.setattr(cpu, name, lambda *a, _real=real, _n=name, **k: (calls.append(_n), _real(*a, **k))[1])
    return calls


CASES = {
    "dense_frame_pivot": (lambda: _chain(pivot="image"), "dense_clips"),
    "dense_clip_pivot": (lambda: _chain(pivot="view"), "dense_clips"),
    "dense_plain": (lambda: _chain(jitter=False), "dense_clips"),
    "patches": (lambda: _chain(pivot="view", patch=T.PatchMask(8, keep_ratio=0.5)), "sparse_clips"),
    "patches_unflattened": (
        lambda: _chain(pivot="view", patch=T.PatchMask(8, keep_ratio=0.5, flatten=False)),
        "sparse_clips",
    ),
    "tubelets": (lambda: _chain(patch=T.PatchMask(8, keep_ratio=0.5, tubelet_size=2)), "tubelet_tokens"),
    "tubelets_unflattened": (
        lambda: _chain(patch=T.PatchMask(8, keep_ratio=0.5, tubelet_size=2, flatten=False)),
        "tubelet_tokens",
    ),
    "tubelets_no_color": (
        lambda: _chain(jitter=False, patch=T.PatchMask(8, num_keep=5, tubelet_size=4, mask_target="keep_idx")),
        "tubelet_tokens",
    ),
}


@pytest.mark.parametrize("case", sorted(CASES))
@pytest.mark.parametrize("dtype", [torch.uint8, torch.float32])
def test_video_cpu_views_match_the_torch_path_and_the_reference(monkeypatch, case, dtype):
    make, kernel = CASES[case]
    batch = _clips(dtype=dtype)
    calls = _spy(monkeypatch, "dense_clips", "sparse_clips", "tubelet_tokens")
    fast = _run(make(), batch)
    assert kernel in calls, f"{kernel} did not run (ran {calls})"

    monkeypatch.setattr(cpu, "AVAILABLE", False)
    torch_path = _run(make(), batch)
    ref = _run(make(), batch, reference=True)
    for name in fast:
        for other in (torch_path, ref):
            a, b = fast[name], other[name]
            assert a.shape == b.shape and a.dtype == b.dtype, (name, a.shape, b.shape)
            if a.dtype.is_floating_point:
                assert float((a - b).abs().max()) <= TOL, name
            else:
                assert torch.equal(a, b), name


def test_tubelet_contrast_pivots_on_whole_frames_so_it_takes_the_dense_clip_kernel(monkeypatch):
    tf = lambda: _chain(pivot="image", patch=T.PatchMask(8, keep_ratio=0.5, tubelet_size=2))  # noqa: E731
    batch = _clips()
    calls = _spy(monkeypatch, "dense_clips", "tubelet_tokens")
    fast = _run(tf(), batch)
    assert calls == ["tubelet_tokens", "dense_clips"]  # declined (contrast is active), then the dense kernel + gather
    ref = _run(tf(), batch, reference=True)
    assert float((fast["video"] - ref["video"]).abs().max()) <= TOL


def _info(b, out_h, out_w, rng, *, patch_hw=(8, 8), pivot="image", contrast=True):
    box = np.stack(
        [
            rng.uniform(0, 4, b), rng.uniform(0, 6, b), rng.uniform(20, 30, b), rng.uniform(26, 36, b)
        ],
        1,
    ).astype(np.float32)  # fmt: skip
    return {
        "B": b,
        "out_h": out_h,
        "out_w": out_w,
        "boxes": box,
        "flip": rng.random(b) < 0.5,
        "sr": np.full(b, 2, np.int64),
        "jitter": np.stack(
            [rng.uniform(0.6, 1.4, b), rng.uniform(0.6, 1.4, b) if contrast else np.ones(b), rng.uniform(0.6, 1.4, b),
             rng.random(b) < 0.3], 1,
        ).astype(np.float32),
        "hue": rng.uniform(-0.2, 0.2, b).astype(np.float32),
        "has_contrast": contrast,
        "solarize": rng.random(b) < 0.4,
        "sol_thresh": 0.5,
        "apply_norm": True,
        "mean": (0.485, 0.456, 0.406),
        "std": (0.229, 0.224, 0.225),
        "patch_idx": None,
        "patch_hw": patch_hw,
        "contrast_pivot": pivot,
    }  # fmt: skip


def _geometry(b, rng, h, w):
    vh = rng.integers(h - 6, h + 1, b)
    vw = rng.integers(w - 8, w + 1, b)
    return rng.integers(0, h - vh + 1), rng.integers(0, w - vw + 1), vh, vw


def test_clip_kernel_equals_the_image_kernel_on_every_frame_with_per_sample_geometry():
    """A clip's frames share one draw, so the clip kernel (taps computed once per clip) is the image kernel run on
    each frame separately, bit for bit, also on a canvas whose valid regions are offset and smaller than the slot."""
    rng = np.random.default_rng(0)
    b, t, h, w = 4, 5, 44, 52
    canvas = torch.from_numpy(rng.integers(0, 256, (b, t, h, w, 3), dtype=np.uint8))
    geo = _geometry(b, rng, h, w)
    info = _info(b, 24, 24, rng, pivot="image")
    clips = cpu.dense_clips(canvas, geo, True, info)
    assert clips.shape == (b, t, 3, 24, 24)
    for k in range(t):
        frame = cpu.dense_views(canvas[:, k].contiguous(), geo, True, info)
        assert torch.equal(clips[:, k], frame)


def test_clip_pivot_is_the_mean_luma_of_the_whole_clip():
    rng = np.random.default_rng(1)
    b, t, h, w = 3, 4, 40, 40
    canvas = torch.from_numpy(rng.integers(0, 256, (b, t, h, w, 3), dtype=np.uint8))
    geo = _geometry(b, rng, h, w)
    info = _info(b, 16, 16, rng, pivot="view")
    info["apply_norm"], info["hue"], info["solarize"] = False, None, None
    info["jitter"][:, 3] = 0
    info["jitter"][:, 0] = 1.0
    got = cpu.dense_clips(canvas, geo, True, info)
    flat = canvas.reshape(b * t, h, w, 3)
    plain = dict(info, jitter=None, contrast_pivot="image", has_contrast=False)
    base = cpu.dense_views(
        flat, tuple(np.repeat(g, t) for g in geo), True,
        {**plain, "boxes": np.repeat(info["boxes"], t, 0), "flip": np.repeat(info["flip"], t), "sr": np.repeat(info["sr"], t)},
    ).reshape(b, t, 3, 16, 16)  # fmt: skip
    luma = (0.299 * base[:, :, 0] + 0.587 * base[:, :, 1] + 0.114 * base[:, :, 2]).mean(dim=(1, 2, 3), keepdim=True)
    con = torch.as_tensor(info["jitter"][:, 1]).view(b, 1, 1, 1, 1)
    sat = torch.as_tensor(info["jitter"][:, 2]).view(b, 1, 1, 1, 1)
    want = ((base - luma[:, :, None]) * con + luma[:, :, None]).clamp(0, 1)
    lum = 0.299 * want[:, :, 0:1] + 0.587 * want[:, :, 1:2] + 0.114 * want[:, :, 2:3]
    want = ((want - lum) * sat + lum).clamp(0, 1)
    assert float((got - want).abs().max()) <= 1e-5


def test_tubelet_kernel_equals_the_dense_clip_kernel_followed_by_the_gather():
    rng = np.random.default_rng(2)
    b, t, h, w, tt = 3, 8, 44, 52, 2
    canvas = torch.from_numpy(rng.integers(0, 256, (b, t, h, w, 3), dtype=np.uint8))
    geo = _geometry(b, rng, h, w)
    info = _info(b, 24, 32, rng, contrast=False)
    info["jitter"][:, 1] = 1.0
    dense = cpu.dense_clips(canvas, geo, True, info)
    grid = (t // tt, 24 // 8, 32 // 8)
    idx = np.stack([np.sort(rng.choice(np.prod(grid), 7, replace=False)) for _ in range(b)])
    got = cpu.tubelet_tokens(canvas, geo, True, info, idx, tt)
    assert got.shape == (b, 7, 3, tt, 8, 8)
    for i in range(b):
        for s, flat in enumerate(idx[i]):
            g_t, rem = divmod(int(flat), grid[1] * grid[2])
            gy, gx = divmod(rem, grid[2])
            blk = dense[i, g_t * tt : (g_t + 1) * tt, :, gy * 8 : gy * 8 + 8, gx * 8 : gx * 8 + 8]
            assert float((got[i, s] - blk.permute(1, 0, 2, 3)).abs().max()) <= 1e-5


def test_channels_first_clips_and_unsupported_inputs():
    rng = np.random.default_rng(3)
    b, t, h, w = 2, 4, 32, 32
    last = torch.from_numpy(rng.integers(0, 256, (b, t, h, w, 3), dtype=np.uint8))
    geo = _geometry(b, rng, h, w)
    info = _info(b, 16, 16, rng)
    first = last.permute(0, 1, 4, 2, 3).contiguous()
    assert torch.equal(cpu.dense_clips(first, geo, False, info), cpu.dense_clips(last, geo, True, info))
    assert cpu.dense_clips(last[:, :, :, :, :1], geo, True, info) is None
    assert cpu.dense_clips(last.double(), geo, True, info) is None
    assert cpu.dense_clips(last[:, 0], geo, True, info) is None
    assert cpu.dense_clips(last[:0], geo, True, info) is None
    assert cpu.dense_clips(last.numpy(), geo, True, info) is None
    assert (
        cpu.tubelet_tokens(last, geo, True, _info(b, 16, 16, rng, contrast=True), np.zeros((b, 1), np.int64), 2)
        is None
    )


_COLD_CACHE_CHILD = """
import sys
import numpy as np
import torch
import stable_datasets.transforms as T
from stable_datasets.transforms.kernels.views import cpu
from stable_datasets.core.schema import Features, Value, Video
from stable_datasets.transforms import compile_pipeline

g = torch.Generator().manual_seed(0)
x = torch.randint(0, 256, (3, 8, 3, 40, 48), generator=g, dtype=torch.uint8)
tf = T.Compose(
    T.RandomResizedCrop(32, scale=(0.25, 0.9)), T.Flip(p=0.5), T.ColorJitter(0.4, 0.4, 0.4, 0.2, p=1.0), T.Normalize()
)
compiled = compile_pipeline(tf, features=Features({"video": Video(), "label": Value("int64")}), warn_fusion_breaks=False)
out = compiled.apply_batch({"video": x}, rng=np.random.default_rng(7), reference=False, backend="torch")["video"]
np.save(sys.argv[1], out.numpy())
"""


def test_a_cold_numba_cache_gives_the_same_bits_as_a_warm_one(tmp_path):
    """A kernel JIT-compiled in this process and the one a spawned worker loads from the on-disk cache are one machine
    code: the batches must not depend on which process compiled it."""
    import os
    import subprocess
    import sys

    child = tmp_path / "child.py"
    child.write_text(_COLD_CACHE_CHILD)
    outs = []
    for name in ("cold", "cold_again"):
        cache = tmp_path / "cache"
        env = dict(os.environ, NUMBA_CACHE_DIR=str(cache), PYTHONPATH=os.pathsep.join(sys.path))
        subprocess.run([sys.executable, str(child), str(tmp_path / f"{name}.npy")], check=True, env=env)
        outs.append(np.load(tmp_path / f"{name}.npy"))
    assert np.array_equal(outs[0], outs[1]), "the second run loaded the cached kernel and must match the compiling run"
