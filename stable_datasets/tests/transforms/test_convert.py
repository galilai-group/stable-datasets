"""``ToImage`` and ``RGB``: conversions of decoded pixels, on every input type and execution path."""

from __future__ import annotations

import numpy as np
import pytest
import torch

import stable_datasets.transforms as T
from stable_datasets.transforms.ops import _UnmarkedCallable


RNG = np.random.default_rng(0)


def _hwc(h=6, w=8, c=3):
    return RNG.integers(0, 256, size=(h, w, c), dtype=np.uint8)


def _run(op, x):
    return T.Compose(op)({"image": x}, rng=np.random.default_rng(0))["image"]


# -- ToImage ---------------------------------------------------------------------------------------------------------


def test_a_pil_image_becomes_a_float_chw_tensor_in_the_unit_range():
    pil = pytest.importorskip("PIL.Image")
    arr = _hwc()
    out = _run(T.ToImage(), pil.fromarray(arr))
    assert out.dtype == torch.float32 and tuple(out.shape) == (3, 6, 8)
    torch.testing.assert_close(out, torch.from_numpy(arr).permute(2, 0, 1).float() / 255)


def test_hwc_and_hw_arrays_gain_a_channel_first_layout():
    arr = _hwc(c=4)
    assert tuple(_run(T.ToImage(), arr).shape) == (4, 6, 8)
    assert tuple(_run(T.ToImage(), arr[:, :, 0]).shape) == (1, 6, 8)


def test_uint8_tensors_are_scaled_and_float_tensors_only_cast():
    u8 = torch.arange(256, dtype=torch.uint8).repeat(3, 1).reshape(3, 16, 16)
    out = _run(T.ToImage(), u8)
    assert out.dtype == torch.float32 and out.min() == 0 and out.max() == 1
    f64 = torch.rand(3, 4, 4, dtype=torch.float64)
    got = _run(T.ToImage(), f64)
    assert got.dtype == torch.float32
    torch.testing.assert_close(got, f64.float())


def test_other_dtypes_are_an_error_rather_than_a_guess():
    with pytest.raises(TypeError, match="uint8 or floating-point"):
        _run(T.ToImage(), torch.zeros(3, 4, 4, dtype=torch.int16))


def test_a_batched_tensor_is_converted_at_once_and_matches_per_sample():
    xs = torch.randint(0, 256, (5, 3, 6, 8), dtype=torch.uint8)
    out = T.Compose(T.ToImage()).apply_batch({"image": xs}, rng=np.random.default_rng(0))["image"]
    assert out.dtype == torch.float32 and out.shape == xs.shape
    for i in range(5):
        torch.testing.assert_close(out[i], _run(T.ToImage(), xs[i]))


def test_a_ragged_batch_of_arrays_stays_a_list_of_tensors():
    items = [_hwc(6, 8), _hwc(10, 4), _hwc(6, 8)]
    out = T.Compose(T.ToImage()).apply_batch({"image": items}, rng=np.random.default_rng(0))["image"]
    assert [tuple(t.shape) for t in out] == [(3, 6, 8), (3, 10, 4), (3, 6, 8)]


def test_to_image_then_normalize_gives_the_usual_standardized_tensor():
    arr = _hwc()
    out = _run(T.Compose(T.ToImage(), T.Normalize(mean=0.5, std=0.5)), arr)
    torch.testing.assert_close(out, (torch.from_numpy(arr).permute(2, 0, 1).float() / 255 - 0.5) / 0.5)


# -- RGB -------------------------------------------------------------------------------------------------------------


def test_rgb_repeats_gray_drops_alpha_and_passes_rgb_through():
    gray, rgb, rgba = torch.rand(1, 5, 7), torch.rand(3, 5, 7), torch.rand(4, 5, 7)
    assert torch.equal(_run(T.RGB(), gray), gray.expand(3, 5, 7))
    assert _run(T.RGB(), rgb) is rgb
    assert torch.equal(_run(T.RGB(), rgba), rgba[:3])
    with pytest.raises(ValueError, match="1, 3 or 4 channels"):
        _run(T.RGB(), torch.rand(2, 5, 7))


def test_rgb_converts_a_pil_image_and_keeps_it_a_pil_image():
    pil = pytest.importorskip("PIL.Image")
    out = _run(T.RGB(), pil.fromarray(_hwc(c=4), "RGBA"))
    assert out.mode == "RGB" and out.size == (8, 6)
    assert _run(T.RGB(), pil.fromarray(_hwc(c=1)[:, :, 0], "L")).mode == "RGB"


def test_rgb_on_video_and_batches_acts_on_the_channel_axis():
    video = torch.rand(4, 1, 5, 7)
    assert tuple(_run(T.RGB(), video).shape) == (4, 3, 5, 7)
    batch = torch.rand(2, 4, 5, 7)
    out = T.Compose(T.RGB()).apply_batch({"image": batch}, rng=np.random.default_rng(0))["image"]
    assert torch.equal(out, batch[:, :3])


def test_mixed_channel_batches_of_a_list_are_converted_per_sample():
    items = [torch.rand(1, 5, 7), torch.rand(4, 5, 7), torch.rand(3, 9, 7)]
    out = T.Compose(T.RGB()).apply_batch({"image": items}, rng=np.random.default_rng(0))["image"]
    assert [tuple(t.shape) for t in out] == [(3, 5, 7), (3, 5, 7), (3, 9, 7)]


def test_rgb_then_to_image_on_pil_inputs_is_a_standard_decode_pipeline():
    pil = pytest.importorskip("PIL.Image")
    arr = _hwc(c=4)
    out = _run(T.Compose(T.RGB(), T.ToImage()), pil.fromarray(arr, "RGBA"))
    torch.testing.assert_close(out, torch.from_numpy(arr[:, :, :3]).permute(2, 0, 1).float() / 255)


# -- JAX -------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("layout", ["NCHW", "NHWC"])
def test_jax_trailing_matches_the_reference(layout):
    pytest.importorskip("jax")
    from stable_datasets.transforms.kernels.jax import to_jax_array
    from stable_datasets.transforms.kernels.jax.img2d import run_trailing_ops_jax

    for op, channels in ((T.ToImage(), 3), (T.RGB(), 1), (T.RGB(), 4)):
        xs = torch.randint(0, 256, (3, channels, 6, 8), dtype=torch.uint8)
        want = op.apply_batch_tensor(xs, {}).numpy()
        arr = xs if layout == "NCHW" else xs.permute(0, 2, 3, 1)
        got = np.asarray(run_trailing_ops_jax([op], [{}], to_jax_array(arr.contiguous()), layout=layout))
        if layout == "NHWC":
            got = got.transpose(0, 3, 1, 2)
        assert got.dtype == want.dtype
        np.testing.assert_allclose(got, want, atol=1e-6)


# -- translators -----------------------------------------------------------------------------------------------------


@pytest.fixture(params=["v1", "v2"])
def tv(request):
    pytest.importorskip("torchvision")
    if request.param == "v1":
        import torchvision.transforms as tvt
    else:
        import torchvision.transforms.v2 as tvt
    return tvt


def _lowered(fn):
    (op,) = T.Compose(fn).ops
    return op


def test_torchvision_conversions_lower_to_native_ops(tv):
    assert isinstance(_lowered(tv.ToTensor() if hasattr(tv, "ToTensor") else tv.ToImage()), T.ToImage)
    if tv.__name__.endswith("v2"):
        import torchvision.transforms.v2 as v2
        from torchvision import tv_tensors

        assert isinstance(_lowered(v2.ToImage()), T.ToImage)
        assert isinstance(_lowered(v2.ToDtype(torch.float32, scale=True)), T.ToImage)
        assert isinstance(
            _lowered(v2.ToDtype({tv_tensors.Image: torch.float32, "others": None}, scale=True)), T.ToImage
        )
        assert isinstance(_lowered(v2.RGB()), T.RGB)
        for declined in (
            v2.ToDtype(torch.float32),
            v2.ToDtype(torch.uint8, scale=True),
            v2.ToDtype(torch.float16, scale=True),
        ):
            assert isinstance(_lowered(declined), _UnmarkedCallable)


def test_torchvision_decode_pipeline_matches_torchvision_numerically():
    pytest.importorskip("torchvision")
    pil = pytest.importorskip("PIL.Image")
    import torchvision.transforms.v2 as v2

    ext = v2.Compose(
        [v2.RGB(), v2.ToImage(), v2.ToDtype(torch.float32, scale=True), v2.Normalize([0.5] * 3, [0.25] * 3)]
    )
    image = pil.fromarray(_hwc(c=4), "RGBA")
    got = T.Compose(ext)({"image": image}, rng=np.random.default_rng(0))["image"]
    torch.testing.assert_close(got, ext(image), rtol=0, atol=1e-6)
