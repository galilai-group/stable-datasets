"""The ``ts1d`` view-stage kernel on a device: its parameters reach it in one copy, a masked window crosses to it as the kept
patches only, and on CUDA the stream is never synchronised."""

from __future__ import annotations

import time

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
from stable_datasets.transforms.kernels import lookup_fast


needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")


def _window(b=8, t=128, c=6, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(b, t, c, generator=g) * 3.0 + 2.0
    x[1, 10:14, 2] = float("nan")
    x[4, 90:100, :] = float("nan")
    return x


def _chain(norm=True, flatten=True, **mask):
    return Compose(
        NanFill(0.0),
        *([InstanceNorm1D(weight=1.5, bias=0.25)] if norm else []),
        GaussianNoise(0.05, p=0.6),
        RandomScale((0.8, 1.2), p=0.7, per_channel=True),
        PatchMask1D(16, keep_ratio=0.25, flatten=flatten, mask_target="keep_idx", **mask),
        warn_fusion_breaks=False,
    )


def _draw(chain, x, seed=1):
    compiled = compile_pipeline(chain, input_keys=["series"], warn_fusion_breaks=False)
    shapes = {"series": np.full((x.shape[0], 1), x.shape[1], np.int64)}
    return compiled.draw(np.random.default_rng(seed), shapes)


def _kernel(device="cpu"):
    return lookup_fast("view", "ts1d", ("ts1d.window_norm_aug",), device).fn


@pytest.mark.parametrize("norm", [True, False])
@pytest.mark.parametrize("flatten", [True, False])
@pytest.mark.parametrize("block_bytes", [1 << 20, 1])
def test_the_kept_patches_and_their_statistics_finish_to_the_same_batch(norm, flatten, block_bytes, monkeypatch):
    monkeypatch.setattr(ts_fast, "_BLOCK_BYTES", block_bytes)
    chain = _chain(norm=norm, flatten=flatten)
    x = _window()
    params = _draw(chain, x)
    ops = tuple(chain.ops)
    whole = _kernel()({"series": x}, ops, params)
    kept, split_params = ts_fast.gather_kept(x, ops, params)
    assert kept.shape[1] == whole["series"].shape[1] * 16 and kept.shape[2] == x.shape[2]
    assert kept.numel() == x.numel() // 4
    got = _kernel()({"series": kept}, ops, split_params)
    torch.testing.assert_close(got["series"], whole["series"], atol=2e-5, rtol=2e-5)
    assert torch.equal(got["keep_idx"], whole["keep_idx"])


@pytest.mark.parametrize(
    "chain",
    [
        Compose(NanFill(0.0), InstanceNorm1D(), warn_fusion_breaks=False),
        Compose(RandomCrop1D(64), NanFill(0.0), PatchMask1D(16, keep_ratio=0.25), warn_fusion_breaks=False),
        Compose(NanFill(0.0), PatchMask1D(16, keep_ratio=0.25), GaussianNoise(0.1, p=1.0), warn_fusion_breaks=False),
    ],
    ids=["no-mask", "crop-in-chain", "mask-not-last"],
)
def test_other_chains_are_not_split(chain):
    x = _window()
    assert ts_fast.gather_kept(x, tuple(chain.ops), _draw(chain, x)) is None


def test_the_split_leaves_the_input_window_alone():
    chain, x = _chain(), _window()
    before = x.clone()
    ts_fast.gather_kept(x, tuple(chain.ops), _draw(chain, x))
    assert torch.equal(x.nan_to_num(7.0), before.nan_to_num(7.0))


class _Transfers:
    """Host-to-device copies and device uploads from Python while a kernel runs (``meta`` stands in for a device)."""

    def __init__(self, monkeypatch):
        self.calls: list[str] = []
        real_to, real_tensor, real_as_tensor = torch.Tensor.to, torch.tensor, torch.as_tensor

        def to(me, *args, **kwargs):
            target = args[0] if args and not isinstance(args[0], torch.dtype) else kwargs.get("device")
            if target is not None and torch.device(target).type == "meta" and me.device.type != "meta":
                self.calls.append("Tensor.to")
            return real_to(me, *args, **kwargs)

        def tensor(*args, **kwargs):
            if kwargs.get("device") is not None and torch.device(kwargs["device"]).type == "meta":
                self.calls.append("torch.tensor")
            return real_tensor(*args, **kwargs)

        def as_tensor(*args, **kwargs):
            if kwargs.get("device") is not None and torch.device(kwargs["device"]).type == "meta":
                self.calls.append("torch.as_tensor")
            return real_as_tensor(*args, **kwargs)

        monkeypatch.setattr(torch.Tensor, "to", to)
        monkeypatch.setattr(torch, "tensor", tensor)
        monkeypatch.setattr(torch, "as_tensor", as_tensor)


@pytest.mark.parametrize("masked", [False, True])
def test_every_parameter_of_the_chain_reaches_the_device_in_one_copy(masked, monkeypatch):
    chain = _chain() if masked else Compose(*_chain().ops[:-1], warn_fusion_breaks=False)
    x = _window()
    params = _draw(chain, x)
    batch = {"series": torch.empty(x.shape, device="meta")}
    transfers = _Transfers(monkeypatch)
    out = ts_fast.window_norm_aug(batch, tuple(chain.ops), params)
    assert out["series"].device.type == "meta"
    assert transfers.calls == ["Tensor.to"], transfers.calls


def test_the_split_chain_uploads_the_statistics_with_the_other_parameters(monkeypatch):
    chain, x = _chain(), _window()
    params = _draw(chain, x)
    kept, split_params = ts_fast.gather_kept(x, tuple(chain.ops), params)
    transfers = _Transfers(monkeypatch)
    ts_fast.window_norm_aug({"series": torch.empty(kept.shape, device="meta")}, tuple(chain.ops), split_params)
    assert transfers.calls == ["Tensor.to"], transfers.calls


def test_the_fused_chain_is_faster_than_the_reference_ops():
    chain = _chain()
    x = torch.randn(64, 1024, 64)
    params = _draw(chain, x)
    compiled = compile_pipeline(chain, input_keys=["series"], warn_fusion_breaks=False)

    def best(reference):
        compiled.apply_batch({"series": x}, params, reference=reference)
        runs = []
        for _ in range(3):
            t0 = time.perf_counter()
            compiled.apply_batch({"series": x}, params, reference=reference)
            runs.append(time.perf_counter() - t0)
        return min(runs)

    assert best(False) < 0.8 * best(True)


@needs_cuda
@pytest.mark.gpu
@pytest.mark.parametrize("masked", [False, True])
def test_the_cuda_chain_never_synchronises_the_stream(masked):
    chain = _chain() if masked else Compose(*_chain().ops[:-1], warn_fusion_breaks=False)
    x = _window(b=16, t=256)
    params = _draw(chain, x)
    ops = tuple(chain.ops)
    want = _kernel()({"series": x}, ops, params)
    split = ts_fast.gather_kept(x, ops, params) if masked else None
    src, p = (split[0], split[1]) if split else (x, params)
    dev = torch.device("cuda")
    src = src.to(dev)
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("error")
    try:
        got = _kernel("cuda")({"series": src}, ops, p)
    finally:
        torch.cuda.set_sync_debug_mode("default")
    torch.cuda.synchronize()
    torch.testing.assert_close(got["series"].cpu(), want["series"], atol=2e-5, rtol=2e-5, equal_nan=True)
