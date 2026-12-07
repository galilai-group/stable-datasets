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
    return mock.patch.object(image_triton, "usable", lambda x: False)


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


def run_all(device):
    check_noise(device)
    check_randaugment(device)
    check_permutation(device)
