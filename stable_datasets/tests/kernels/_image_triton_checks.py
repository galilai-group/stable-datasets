"""Checks of the fused Triton image kernels against the torch ops they replace, on any device.

``test_image_triton.py`` runs them on the CPU through Triton's interpreter and, on a GPU, on real CUDA tensors.
"""

from __future__ import annotations

from unittest import mock

import numpy as np
import torch

import stable_datasets.transforms as T
from stable_datasets.transforms.kernels import image_triton
from stable_datasets.transforms.ops import _pixel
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


def check_color(device):
    for dtype in (torch.uint8, torch.float32):
        x = images(dtype, (5, 3, 9, 11), device)
        factor = torch.tensor([1.4, 0.6, 1.7, 0.2, 1.0], device=device)
        view = factor.view(5, 1, 1, 1)
        wants = [
            _pixel.brightness(x, view),
            _pixel.saturation(x, view),
            _pixel.contrast(x, view),
            _pixel.posterize(x, 3),
            _pixel.solarize(x, 0.4),
        ]
        for code, want in enumerate(wants):
            meta = torch.stack([torch.full((5,), float(code), device=device), factor], 1)
            got = image_triton.color_ops(x, meta, (0, 5) if code == 2 else (0, 0), 3, 0.4)
            assert got.dtype == x.dtype
            torch.testing.assert_close(got.float(), want.float(), atol=0 if dtype == torch.uint8 else 1e-6, rtol=0)


def check_randaugment(device):
    for dtype in (torch.uint8, torch.float32):
        for mode in ("bilinear", "nearest"):
            o = T.RandAugment(3, 20, interpolation=mode)
            xs = images(dtype, (64, 3, 24, 20), device)
            params = o.draw(np.random.default_rng(1), np.full((64, 2), (24, 20)))
            assert _pixel.fuses_color(xs)
            fused = o.apply_batch_tensor(xs, params)
            with torch_only():
                assert not _pixel.fuses_color(xs)
                plain = o.apply_batch_tensor(xs, params)
            torch.testing.assert_close(fused.float(), plain.float(), atol=0 if dtype == torch.uint8 else 1e-6, rtol=0)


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
    check_color(device)
    check_randaugment(device)
    check_permutation(device)
