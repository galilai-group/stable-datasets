"""The fused ``ts1d`` view-stage kernel (``NanFill`` / ``InstanceNorm1D`` / noise / scale / ``PatchMask1D`` in one pass) and
the stateless noise it shares with the reference ops."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

import stable_datasets.transforms.kernels.timeseries as ts_fast
from stable_datasets.transforms import (
    Compose,
    GaussianNoise,
    InstanceNorm1D,
    NanFill,
    PatchMask1D,
    RandomCrop1D,
    RandomScale,
    compile_pipeline,
)
from stable_datasets.transforms.kernels import lookup_fast, select_view_fast
from stable_datasets.transforms.timeseries import _MASK32, _stateless_randn, _stateless_randn_at


def _batch(b=6, t=96, c=5, nans=True, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(b, t, c, generator=g) * 3.0 + 2.0
    if nans:
        x[1, 10:14, 2] = float("nan")
        x[4, 80:90, :] = float("nan")
    return {"series": x}


def _check(chain, batch, *, seed=1, atol=2e-5, patch=False):
    compiled = compile_pipeline(chain, input_keys=list(batch), warn_fusion_breaks=False)
    shapes = {"series": np.full((batch["series"].shape[0], 1), batch["series"].shape[1], np.int64)}
    params = compiled.draw(np.random.default_rng(seed), shapes)
    before = batch["series"].clone()
    ref = compiled.apply_batch(batch, params, reference=True)
    got = compiled.apply_batch(batch, params)
    entry = lookup_fast("view", "ts1d", ("ts1d.window_norm_aug",), "cpu")
    direct = entry.fn(batch, tuple(chain.ops), params)
    for out in (got, direct):
        assert out.keys() == ref.keys()
        for k in ref:
            if ref[k].is_floating_point():
                torch.testing.assert_close(out[k], ref[k], atol=atol, rtol=atol, equal_nan=True)
            else:
                assert torch.equal(out[k], ref[k])
    assert torch.equal(batch["series"].nan_to_num(7.0), before.nan_to_num(7.0)), "the input must not be modified"
    return ref


CHAINS = {
    "norm_noise_scale": lambda: Compose(
        NanFill(0.0),
        InstanceNorm1D(),
        GaussianNoise(0.05, p=0.6),
        RandomScale((0.8, 1.2), p=0.7, per_channel=True),
        warn_fusion_breaks=False,
    ),
    "weights_and_bias": lambda: Compose(
        NanFill(1.5),
        InstanceNorm1D(weight=(1.0, 2.0, 0.5, 1.5, 3.0), bias=0.25),
        RandomScale((0.5, 2.0), p=1.0),
        GaussianNoise((0.01, 0.2), p=1.0),
        warn_fusion_breaks=False,
    ),
    "noise_before_scale": lambda: Compose(
        GaussianNoise(0.3, p=1.0), RandomScale((0.5, 1.5), p=1.0, per_channel=True), warn_fusion_breaks=False
    ),
    "two_noises": lambda: Compose(
        InstanceNorm1D(),
        GaussianNoise(0.1, p=0.5),
        RandomScale((0.9, 1.1), p=1.0),
        GaussianNoise(0.2, p=0.5),
        warn_fusion_breaks=False,
    ),
    "only_normalise": lambda: Compose(NanFill(0.0), InstanceNorm1D(), warn_fusion_breaks=False),
}


@pytest.mark.parametrize("name", CHAINS)
@pytest.mark.parametrize("block_bytes", [1 << 20, 1, 3 * 96 * 5 * 4])
def test_fused_run_matches_the_reference_ops(name, block_bytes, monkeypatch):
    monkeypatch.setattr(ts_fast, "_BLOCK_BYTES", block_bytes)
    _check(CHAINS[name](), _batch())


@pytest.mark.parametrize("flatten", [True, False])
@pytest.mark.parametrize("block_size", [None, 2])
def test_patch_mask_is_fused_after_the_pointwise_ops(flatten, block_size, monkeypatch):
    monkeypatch.setattr(ts_fast, "_BLOCK_BYTES", 2 * 96 * 5 * 4)
    chain = Compose(
        NanFill(0.0),
        InstanceNorm1D(),
        GaussianNoise(0.05, p=0.6),
        RandomScale((0.8, 1.2), p=0.7, per_channel=True),
        PatchMask1D(8, keep_ratio=0.5, block_size=block_size, flatten=flatten, mask_target="keep_idx"),
        warn_fusion_breaks=False,
    )
    ref = _check(chain, _batch())
    assert ref["series"].shape == ((6, 6, 5 * 8) if flatten else (6, 6, 5, 8))
    assert ref["keep_idx"].shape == (6, 6 * (block_size or 1)) or ref["keep_idx"].shape[1] % 6 == 0


def test_patch_mask_without_normalisation_or_noise():
    chain = Compose(PatchMask1D(16, num_keep=3), warn_fusion_breaks=False)
    _check(chain, _batch(t=96))


def test_noise_at_kept_elements_equals_the_dense_noise():
    seeds = torch.tensor([3, 4_000_000, 2**31 - 2], dtype=torch.int64)
    for shape in [(3, 64, 5), (3, 33), (3, 100, 1)]:
        dense = _stateless_randn(shape, seeds, device="cpu", dtype=torch.float32)
        per_sample = int(np.prod(shape[1:]))
        idx = torch.stack([torch.randperm(per_sample)[: min(per_sample, 40)] for _ in range(3)])
        at = _stateless_randn_at(idx, per_sample, seeds, dtype=torch.float32)
        torch.testing.assert_close(at, dense.reshape(3, -1).gather(1, idx), atol=1e-6, rtol=1e-6)


def _noise_with_int64_arithmetic(shape, seeds):
    """The stream as first defined (int64 Murmur3 finalizer, Box-Muller): the contract the int32 version keeps."""

    def mix(z):
        z = ((z ^ (z >> 16)) * 0x85EBCA6B) & _MASK32
        z = ((z ^ (z >> 13)) * 0xC2B2AE35) & _MASK32
        return (z ^ (z >> 16)) & _MASK32

    per = math.prod(shape[1:])
    half = (per + 1) // 2
    idx = (torch.arange(half, dtype=torch.int64) & 0x7FFFFFFF).unsqueeze(0)
    s = (seeds & _MASK32).unsqueeze(1)
    k1 = (s ^ ((idx * 0x9E3779B1) & _MASK32)) & _MASK32
    k2 = (((s + 0x7F4A7C15) & _MASK32) ^ (((idx + half) * 0x85EBCA6B) & _MASK32)) & _MASK32
    u1 = (mix(k1).to(torch.float32) + 0.5) * (1.0 / 4294967296.0)
    u2 = (mix(k2).to(torch.float32) + 0.5) * (1.0 / 4294967296.0)
    r = torch.sqrt(-2.0 * torch.log(u1))
    theta = (2.0 * math.pi) * u2
    return torch.cat([r * torch.cos(theta), r * torch.sin(theta)], dim=1)[:, :per].reshape(shape)


@pytest.mark.parametrize("shape", [(4, 1000, 3), (4, 17), (2, 64, 64)])
def test_noise_stream_is_unchanged_by_the_int32_arithmetic(shape):
    seeds = torch.tensor([5, 123456789, 2**31 - 2, 77], dtype=torch.int64)[: shape[0]]
    got = _stateless_randn(shape, seeds, device="cpu", dtype=torch.float32)
    torch.testing.assert_close(got, _noise_with_int64_arithmetic(shape, seeds), atol=0, rtol=0)
    one = _stateless_randn(shape[1:], seeds[1], device="cpu", dtype=torch.float32)
    torch.testing.assert_close(one, got[1], atol=0, rtol=0)


def test_the_fused_chain_is_a_single_view_entry():
    chain = CHAINS["norm_noise_scale"]()
    top, _, plan = select_view_fast(chain, device="cpu")
    assert top.matched and plan.matched_all and top.name.startswith("ts1d.window_norm_aug")


def test_crop_then_fused_run_matches_the_reference():
    chain = Compose(
        RandomCrop1D(64),
        NanFill(0.0),
        InstanceNorm1D(),
        GaussianNoise(0.1, p=1.0),
        PatchMask1D(16, keep_ratio=0.5, mask_target="keep_idx"),
        warn_fusion_breaks=False,
    )
    _check(chain, _batch(t=96))
