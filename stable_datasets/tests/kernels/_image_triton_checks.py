"""Checks of the fused Triton image kernels against the torch ops they replace, on any device.

``test_image_triton.py`` runs them on the CPU through Triton's interpreter and, on a GPU, on real CUDA tensors.
"""

from __future__ import annotations

from unittest import mock

import numpy as np
import torch

import stable_datasets.transforms as T
from stable_datasets.transforms.kernels import image_triton
from stable_datasets.transforms.ops import _pixel, staged_params
from stable_datasets.transforms.ops.randaugment import _GEOMETRIC, _OPS
from stable_datasets.transforms.timeseries import _stateless_uniform


def images(dtype, shape, device):
    g = torch.Generator().manual_seed(0)
    x = (
        torch.randint(0, 256, shape, dtype=torch.uint8, generator=g)
        if dtype == torch.uint8
        else torch.rand(shape, generator=g)
    )
    return x.to(device)


def torch_only():
    """The multi-pass torch implementations the kernels replace."""
    return mock.patch.object(image_triton, "usable", lambda *args: False)


def check_noise(device):
    for dtype in (torch.uint8, torch.float32):
        for shape in [(5, 3, 24, 20), (6, 1, 7, 5), (6, 3, 1, 1), (2, 3, 65, 33)]:
            for kwargs in [{}, {"mean": 0.1, "clip": True}, {"clip": True}, {"time_axis": 1}]:
                o = T.GaussianNoise((0.05, 0.3), p=0.6, **{"time_axis": None, **kwargs})
                xs = images(dtype, shape, device)
                shapes = np.full((shape[0], 2), shape[2:]) if o.time_axis is None else xs.cpu()
                params = o.draw(np.random.default_rng(3), shapes)
                got = o.apply_batch_tensor(xs, params)
                with torch_only():
                    want = o.apply_batch_tensor(xs, params)
                assert got.dtype == want.dtype == torch.float32
                torch.testing.assert_close(got, want, atol=2e-6, rtol=1e-6)


class _Forced:
    """A generator stand-in whose ``integers`` draw gives every image the same op and sign."""

    def __init__(self, op: int, negative: bool):
        self.pick = 2 * op + int(negative)

    def integers(self, low, high, size):
        return np.full(size, self.pick)


def _compare(got, want, frac, atol):
    """``got`` is ``want`` up to ``atol``, apart from a fraction ``frac`` of the pixels (ties of a resample round the
    other way, which float32 coordinate rounding decides)."""
    assert got.dtype == want.dtype and got.shape == want.shape
    off = (got.float() - want.float()).abs() > atol
    assert off.float().mean() <= frac, (off.float().mean().item(), (got.float() - want.float()).abs().max().item())


def check_randaugment(device):
    """Every op of every round, alone and in a chain, against the torch path (the sort by op) the kernels replace."""
    for dtype in (torch.uint8, torch.float32):
        for shape in [(4, 3, 24, 20), (4, 1, 17, 19)]:
            xs = images(dtype, shape, device)
            for mode, fill in (("bilinear", 0.0), ("nearest", 0.2)):
                o = T.RandAugment(1, 15, interpolation=mode, fill=fill)
                for op, name in enumerate(_OPS):
                    for negative in (False, True):
                        params = o.draw(_Forced(op, negative), np.full((shape[0], 2), shape[2:]))
                        got = o.apply_batch_tensor(xs, params)
                        with torch_only():
                            want = o.apply_batch_tensor(xs, params)
                        resample = name in _GEOMETRIC
                        _compare(
                            got, want,
                            frac=(0.03 if mode == "nearest" else 0.05) if resample else 0.0,
                            atol=(1.0 if dtype == torch.uint8 else 1e-5) if resample else (0.0 if dtype == torch.uint8 else 1e-6),
                        )  # fmt: skip
        for mode in ("bilinear", "nearest"):
            o = T.RandAugment(3, 20, interpolation=mode)
            xs = images(dtype, (64, 3, 24, 20), device)
            params = o.draw(np.random.default_rng(1), np.full((64, 2), (24, 20)))
            assert _pixel.fuses_randaugment(xs)
            got = o.apply_batch_tensor(xs, params)
            with torch_only():
                assert not _pixel.fuses_randaugment(xs)
                want = o.apply_batch_tensor(xs, params)
            _compare(got, want, frac=0.08 if mode == "nearest" else 0.03, atol=1.01 if dtype == torch.uint8 else 1e-4)
            arrays = o.device_arrays(params)
            assert list(arrays) == ["meta"] and arrays["meta"].shape == (64, 3, 8)
            with staged_params({"meta": torch.as_tensor(arrays["meta"], device=device)}):
                assert torch.equal(o.apply_batch_tensor(xs, params), got)


def check_permutation(device):
    for channels in (1, 3, 5):
        for p in (0.7, 1.0):
            xs = images(torch.float32, (7, channels, 6, 4), device)
            o = T.RandomChannelPermutation(p)
            params = o.draw(np.random.default_rng(2), np.full((7, 2), (6, 4)))
            seeds = torch.as_tensor(params["seed"], device=device)
            order = _stateless_uniform((7, channels), seeds, device=device, dtype=torch.float32).argsort(
                dim=1, stable=True
            )
            order[~torch.as_tensor(params["on"], device=device)] = torch.arange(channels, device=device)
            assert params["on"].any() and (params["on"].all() or p < 1)
            assert torch.equal(o.apply_batch_tensor(xs, params), xs[torch.arange(7, device=device)[:, None], order])


WARP_ATOL = {torch.uint8: 1.0, torch.float16: 1e-3, torch.bfloat16: 1e-2, torch.float32: 1e-5}


def warp_input(dtype, shape, device, layout="contiguous"):
    """Random pixels of ``shape = (B, C, H, W)``; ``layout`` makes them channels-last or a crop of a larger image."""
    b, c, h, w = shape
    full = {"contiguous": shape, "channels_last": (b, h, w, c), "crop": (b, c, h + 5, w + 3)}[layout]
    xs = images(torch.float32, full, device)
    xs = xs.mul(255).to(dtype) if dtype == torch.uint8 else xs.to(dtype)
    xs = (
        xs.permute(0, 3, 1, 2)
        if layout == "channels_last"
        else xs[..., 2 : h + 2, 1 : w + 1]
        if layout == "crop"
        else xs
    )
    assert xs.shape == shape and xs.is_contiguous() == (layout == "contiguous")
    return xs


def check_warp_case(x, op, frac=0.0):
    """The Triton warp of ``x`` through the matrices ``op`` draws against the ``grid_sample`` one it replaces: the same
    dtype and shape, and within ``WARP_ATOL`` apart from a fraction ``frac`` of the pixels (nearest-neighbour ties)."""
    params = op.draw(np.random.default_rng(5), np.full((len(x), 2), x.shape[2:]))
    assert image_triton.usable(x, _pixel._WARP_DTYPES)
    got = op.apply_batch_tensor(x, params)
    with torch_only():
        want = op.apply_batch_tensor(x, params)
    _compare(got, want, frac, WARP_ATOL[x.dtype])


def check_warp(device):
    """``RandomRotation`` / ``RandomAffine`` / ``RandomPerspective`` on every dtype, interpolation, fill (none, scalar,
    per channel), batch size, non-square and strided input, and the exact cases (identity, fully outside)."""
    for dtype in WARP_ATOL:
        for mode in ("bilinear", "nearest"):
            frac = 0.08 if mode == "nearest" else 0.0
            for shape, layout, fill in [
                ((5, 3, 24, 20), "contiguous", (0.3, 0.6, 0.9)),
                ((1, 3, 17, 31), "contiguous", 0.0),
                ((2, 1, 13, 29), "contiguous", 0.5),
                ((3, 2, 19, 33), "channels_last", 0.5),
                ((4, 4, 16, 22), "crop", (0.1, 0.4, 0.7, 1.0)),
            ]:
                x = warp_input(dtype, shape, device, layout)
                for op in (
                    T.RandomRotation(40, interpolation=mode, fill=fill),
                    T.RandomAffine(25, (0.2, 0.2), (0.7, 1.4), (-15, 10, -8, 8), interpolation=mode, fill=fill),
                    T.RandomPerspective(0.6, 1.0, interpolation=mode, fill=fill),
                ):
                    check_warp_case(x, op, frac)
            x = warp_input(dtype, (3, 3, 12, 20), device)
            eye = torch.eye(3).repeat(3, 1, 1)
            assert torch.equal(_pixel.warp(x, eye, mode), x)
            away = eye.clone()
            away[:, :, 2] = torch.tensor([100.0, -100.0, 1.0])
            fill = (0.25, 0.5, 1.0)
            want = torch.tensor(fill, device=device).view(1, 3, 1, 1) * (255.0 if dtype == torch.uint8 else 1.0)
            want = want.round() if dtype == torch.uint8 else want
            got = _pixel.warp(x, away, mode, fill)
            assert got.dtype == dtype and (got.float() - want.expand(3, 3, 12, 20)).abs().max() <= WARP_ATOL[dtype]


def run_all(device):
    check_noise(device)
    check_randaugment(device)
    check_permutation(device)
    check_warp(device)
