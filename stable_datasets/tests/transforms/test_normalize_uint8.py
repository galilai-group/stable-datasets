"""``Normalize`` scales uint8 to ``[0, 1]`` first, on every execution path."""

from __future__ import annotations

import numpy as np
import pytest
import torch

import stable_datasets.transforms as T


def _image(dtype):
    x = torch.arange(256, dtype=torch.uint8).repeat(3, 1).reshape(3, 16, 16)
    return x if dtype == torch.uint8 else x.to(dtype)


def _apply(op, x):
    params = op.draw(np.random.default_rng(0), np.array([x.shape[-2:]]))
    return op.apply(x, params, 0)


def test_uint8_is_scaled_to_the_unit_range_before_normalizing():
    out = _apply(T.Normalize(mean=0.5, std=0.5), _image(torch.uint8))
    assert out.dtype == torch.float32 and out.min() == -1.0 and out.max() == 1.0


def test_uint8_and_its_float_scaling_normalize_identically():
    op = T.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))
    u8 = _apply(op, _image(torch.uint8))
    fl = _apply(op, _image(torch.float32) / 255)
    torch.testing.assert_close(u8, fl, atol=1e-6, rtol=0)


def test_float_and_other_integer_dtypes_are_not_rescaled():
    op = T.Normalize(mean=10.0, std=2.0)
    for dtype in (torch.float32, torch.int16, torch.int32):
        torch.testing.assert_close(_apply(op, _image(dtype)), (_image(torch.float32) - 10.0) / 2.0)


def test_batched_matches_per_sample():
    op = T.Normalize(mean=(0.5, 0.4, 0.3), std=(0.2, 0.3, 0.4))
    params = op.draw(np.random.default_rng(0), np.full((4, 2), 16))
    xs = torch.stack([_image(torch.uint8)] * 4)
    want = torch.stack([op.apply(xs[i], params, i) for i in range(4)])
    torch.testing.assert_close(op.apply_batch_tensor(xs, params), want)


@pytest.mark.parametrize("layout", ["NCHW", "NHWC"])
def test_jax_trailing_matches_the_reference(layout):
    pytest.importorskip("jax")
    from stable_datasets.transforms.kernels.jax import to_jax_array
    from stable_datasets.transforms.kernels.jax.img2d import run_trailing_ops_jax

    op = T.Normalize(mean=(0.5, 0.4, 0.3), std=(0.2, 0.3, 0.4))
    params = op.draw(np.random.default_rng(0), np.full((3, 2), 16))
    xs = torch.stack([_image(torch.uint8)] * 3)
    want = op.apply_batch_tensor(xs, params).numpy()
    arr = xs if layout == "NCHW" else xs.permute(0, 2, 3, 1)
    got = np.asarray(run_trailing_ops_jax([op], [params], to_jax_array(arr.contiguous()), layout=layout))
    if layout == "NHWC":
        got = got.transpose(0, 3, 1, 2)
    np.testing.assert_allclose(got, want, atol=1e-5)
