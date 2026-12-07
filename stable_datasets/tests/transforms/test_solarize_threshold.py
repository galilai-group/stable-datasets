"""``Solarize`` reads ``threshold`` as a fraction of the full range on every dtype and every execution path."""

from __future__ import annotations

import numpy as np
import pytest
import torch

import stable_datasets.transforms as T


LEVELS = torch.arange(256, dtype=torch.uint8)
THRESHOLDS = [0.0, 1 / 255, 0.25, 0.5, 100 / 255, 128 / 255, 200 / 255, 254 / 255, 1.0]


def _image(dtype):
    x = LEVELS.repeat(3, 1).reshape(3, 16, 16)
    return x if dtype == torch.uint8 else x.to(dtype) / 255


@pytest.mark.parametrize("threshold", THRESHOLDS)
def test_uint8_and_float_inputs_invert_the_same_pixels(threshold):
    op = T.Solarize(threshold, p=1.0)
    params = op.draw(np.random.default_rng(0), np.array([[16, 16]]))
    u8 = op.apply(_image(torch.uint8), params, 0)
    fl = op.apply(_image(torch.float32), params, 0)
    assert u8.dtype == torch.uint8 and fl.dtype == torch.float32
    assert torch.equal((fl * 255).round().to(torch.uint8), u8)
    assert (u8 != _image(torch.uint8)).any()


@pytest.mark.parametrize("threshold", THRESHOLDS)
@pytest.mark.parametrize("dtype", [torch.uint8, torch.float32])
def test_batched_matches_per_sample(threshold, dtype):
    op = T.Solarize(threshold, p=0.6)
    params = op.draw(np.random.default_rng(3), np.full((6, 2), 16))
    xs = torch.stack([_image(dtype)] * 6)
    got = op.apply_batch_tensor(xs, params)
    want = torch.stack([op.apply(xs[i], params, i) for i in range(6)])
    assert torch.equal(got, want)


def test_a_uint8_level_is_threshold_over_255_on_every_dtype():
    op = T.Solarize(128 / 255, p=1.0)
    params = op.draw(np.random.default_rng(0), np.array([[16, 16]]))
    out = op.apply(_image(torch.uint8), params, 0)
    flipped = LEVELS.repeat(3, 1).reshape(3, 16, 16)
    assert torch.equal(out, torch.where(flipped >= 128, 255 - flipped, flipped))


@pytest.mark.parametrize("threshold", [-0.1, 1.5, 128, 128.0, float("nan")])
def test_a_threshold_outside_the_unit_range_is_an_error(threshold):
    with pytest.raises(ValueError, match="fraction of the full range"):
        T.Solarize(threshold)


@pytest.mark.parametrize("threshold", [0.5, 128 / 255, 200 / 255])
@pytest.mark.parametrize("layout", ["NCHW", "NHWC"])
def test_jax_matches_the_reference_on_uint8_and_float(threshold, layout):
    pytest.importorskip("jax")
    from stable_datasets.transforms.kernels.jax import to_jax_array
    from stable_datasets.transforms.kernels.jax.img2d import run_trailing_ops_jax

    op = T.Solarize(threshold, p=0.7)
    params = op.draw(np.random.default_rng(1), np.full((5, 2), 16))
    for dtype in (torch.uint8, torch.float32):
        xs = torch.stack([_image(dtype)] * 5)
        want = op.apply_batch_tensor(xs, params)
        arr = xs if layout == "NCHW" else xs.permute(0, 2, 3, 1)
        got = np.asarray(run_trailing_ops_jax([op], [params], to_jax_array(arr.contiguous()), layout=layout))
        if layout == "NHWC":
            got = got.transpose(0, 3, 1, 2)
        assert got.dtype == want.numpy().dtype
        np.testing.assert_array_equal(got, want.numpy())
