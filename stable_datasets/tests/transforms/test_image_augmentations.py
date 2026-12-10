"""Image augmentations (geometric, erasing, pixel ops, image ``GaussianNoise``, ``RandAugment``).

Every op is one class that runs per sample, batched on torch tensors (CPU, and the real GPU wherever there is one; the
CUDA loader path is exercised in ``test_augmentation_loaders``) and natively on JAX arrays. Checked here: single-sample vs batched equivalence, uint8 vs
float handling, agreement with ``torchvision.transforms.v2.functional`` for the same drawn parameters, JAX vs torch,
and the validation / determinism contract.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

import stable_datasets.transforms as T
from stable_datasets.tests.kernels import _image_triton_checks as triton_checks
from stable_datasets.tests.loading.test_cuda_stages import REAL_CUDA, tensor_device  # noqa: F401
from stable_datasets.transforms.kernels import image_triton
from stable_datasets.transforms.ops import _pixel
from stable_datasets.transforms.ops.randaugment import _OPS


tvF = pytest.importorskip("torchvision.transforms.v2.functional")
v2 = pytest.importorskip("torchvision.transforms.v2")
from torchvision.transforms import InterpolationMode  # noqa: E402


H, W, N = 24, 20, 6
SHAPES = np.full((N, 2), (H, W))
MODES = {"bilinear": InterpolationMode.BILINEAR, "nearest": InterpolationMode.NEAREST}


def images(dtype, n=N, c=3, seed=0, device="cpu"):
    g = torch.Generator().manual_seed(seed)
    if dtype == torch.uint8:
        xs = torch.randint(0, 256, (n, c, H, W), dtype=torch.uint8, generator=g)
    else:
        xs = torch.rand((n, c, H, W), generator=g)
    return xs.to(device)


def drawn(op, seed=1, n=N):
    return op.draw(np.random.default_rng(seed), np.full((n, 2), (H, W)))


def close(a, b, *, dtype, frac=0.0, float_tol=1e-4):
    """uint8 within one level, float within ``float_tol``; ``frac`` of pixels may disagree (nearest-neighbour ties)."""
    a, b = torch.as_tensor(np.asarray(a)).float(), torch.as_tensor(np.asarray(b)).float()
    tol = 1.01 if dtype == torch.uint8 else float_tol
    assert a.shape == b.shape
    assert (a - b).abs().gt(tol).float().mean().item() <= frac


GENERIC = {
    "rotation": lambda: T.RandomRotation(30),
    "rotation-nearest": lambda: T.RandomRotation((-20, 45), interpolation="nearest", fill=0.5),
    "affine": lambda: T.RandomAffine(15, (0.2, 0.1), (0.8, 1.3), (-5, 10, -5, 5), p=0.8),
    "perspective": lambda: T.RandomPerspective(0.5, 0.7, fill=(0.2, 0.4, 0.6)),
    "erasing": lambda: T.RandomErasing(0.7),
    "erasing-channels": lambda: T.RandomErasing(0.7, value=(0.1, 0.5, 0.9)),
    "erasing-random": lambda: T.RandomErasing(0.7, value="random"),
    "invert": lambda: T.RandomInvert(0.6),
    "posterize": lambda: T.RandomPosterize(3, 0.6),
    "equalize": lambda: T.RandomEqualize(0.6),
    "autocontrast": lambda: T.RandomAutocontrast(0.6),
    "sharpness": lambda: T.RandomAdjustSharpness(2.5, 0.6),
    "permutation": lambda: T.RandomChannelPermutation(0.6),
    "permutation-all": lambda: T.RandomChannelPermutation(1.0),
    "randaugment": lambda: T.RandAugment(3, 12),
    "randaugment-nearest": lambda: T.RandAugment(2, 20, interpolation="nearest"),
}
NEAREST_TIES = {"rotation-nearest": 0.03, "randaugment-nearest": 0.03, "affine": 0.0}
DTYPES = [torch.uint8, torch.float32]


@pytest.fixture(params=sorted(GENERIC))
def op(request):
    return request.param, GENERIC[request.param]()


# ---------------------------------------------------------------------------------------------------------------
# One class, three execution paths
# ---------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("rows", [1, 2, 4])
@pytest.mark.parametrize("dtype", DTYPES)
def test_cache_blocked_cpu_batch_equals_whole_batch(op, dtype, rows, monkeypatch):
    """The CPU path runs ``rows`` images at a time (the last chunk may be short) and gives the very same batch."""
    _, o = op
    xs, params = images(dtype), drawn(o)
    monkeypatch.setattr(type(o), "block_bytes", None, raising=False)
    whole = o.apply_batch_tensor(xs, params)
    monkeypatch.setattr(type(o), "block_bytes", rows * xs[0].numel() * 4, raising=False)
    assert torch.equal(o.apply_batch_tensor(xs, params), whole)


@pytest.mark.parametrize("dtype", DTYPES)
def test_cache_blocked_noise_equals_whole_batch(dtype, monkeypatch):
    o = T.GaussianNoise((0.05, 0.2), p=0.7, mean=0.1, clip=True, time_axis=None)
    xs, params = images(dtype), drawn(o)
    monkeypatch.setattr(T.GaussianNoise, "block_bytes", None)
    whole = o.apply_batch_tensor(xs, params)
    monkeypatch.setattr(T.GaussianNoise, "block_bytes", 4 * xs[0].numel() * 4)
    assert torch.equal(o.apply_batch_tensor(xs, params), whole)


@pytest.mark.parametrize("dtype", DTYPES)
def test_single_sample_equals_batched(op, dtype, tensor_device):  # noqa: F811
    _, o = op
    xs, params = images(dtype, device=tensor_device), drawn(o)
    batched = o.apply_batch_tensor(xs, params)
    single = torch.stack([o.apply(xs[i], params, i) for i in range(N)])
    assert batched.dtype == xs.dtype and batched.shape == xs.shape and batched.device == xs.device
    if tensor_device != "cpu":
        close(batched.cpu(), single.cpu(), dtype=dtype, frac=0.01, float_tol=1e-3)
    elif dtype == torch.uint8:
        assert torch.equal(batched, single)
    else:
        torch.testing.assert_close(batched, single, atol=1e-6, rtol=0)


@pytest.mark.parametrize("dtype", DTYPES)
def test_batch_on_the_device_matches_the_cpu_batch(op, dtype, tensor_device):  # noqa: F811
    """The CPU run is the reference, so on the CPU this only pins determinism; on a GPU it is the parity check."""
    _, o = op
    params = drawn(o)
    want = o.apply_batch_tensor(images(dtype), params)
    got = o.apply_batch_tensor(images(dtype, device=tensor_device), params)
    assert got.device.type == tensor_device and got.dtype == want.dtype
    close(got.cpu(), want, dtype=dtype, frac=0.01, float_tol=1e-3)


@pytest.mark.parametrize("dtype", DTYPES)
def test_output_keeps_dtype_and_unit_range(op, dtype, tensor_device):  # noqa: F811
    name, o = op
    out = o.apply_batch_tensor(images(dtype, device=tensor_device), drawn(o))
    assert out.dtype == dtype
    if dtype == torch.float32 and name != "erasing-random":
        assert out.min() >= -1e-6 and out.max() <= 1 + 1e-6


@pytest.mark.parametrize("dtype", DTYPES)
def test_jax_matches_torch(op, dtype):
    jnp = pytest.importorskip("jax.numpy")
    name, o = op
    xs, params = images(dtype), drawn(o)
    want = o.apply_batch_tensor(xs, params)
    got = o.apply_batch_jax(jnp.asarray(xs.numpy()), params)
    assert got.dtype == jnp.asarray(xs.numpy()).dtype
    close(got, want, dtype=dtype, frac=NEAREST_TIES.get(name, 0.0))


def test_apply_batch_dispatches_on_the_array_type(op):
    jnp = pytest.importorskip("jax.numpy")
    _, o = op
    xs, params = images(torch.uint8), drawn(o)
    assert isinstance(o.apply_batch_tensor(jnp.asarray(xs.numpy()), params), type(jnp.asarray(0)))
    if not isinstance(o, T.Solarize):
        with pytest.raises(TypeError):
            o.apply(np.zeros((3, H, W), np.uint8), params, 0)


def test_the_same_seed_draws_the_same_parameters_and_pixels(op):
    _, o = op
    xs = images(torch.uint8)
    a, b = drawn(o, seed=5), drawn(o, seed=5)
    assert a.keys() == b.keys() and all(np.array_equal(a[k], b[k]) for k in a)
    assert torch.equal(o.apply_batch_tensor(xs, a), o.apply_batch_tensor(xs, b))


@pytest.mark.parametrize("dtype", DTYPES)
def test_probability_zero_is_identity_and_one_applies_everywhere(dtype, tensor_device):  # noqa: F811
    xs = images(dtype, device=tensor_device)
    for cls, args in [
        (T.RandomRotation, (30,)),
        (T.RandomAffine, (30,)),
        (T.RandomPerspective, (0.5,)),
        (T.RandomErasing, ()),
        (T.RandomInvert, ()),
        (T.RandomPosterize, (2,)),
        (T.RandomEqualize, ()),
        (T.RandomAutocontrast, ()),
        (T.RandomAdjustSharpness, (3.0,)),
        (T.RandomChannelPermutation, ()),
    ]:
        off, on = cls(*args, p=0.0), cls(*args, p=1.0)
        assert torch.equal(off.apply_batch_tensor(xs, drawn(off)), xs), cls.__name__
        assert not torch.equal(on.apply_batch_tensor(xs, drawn(on)), xs), cls.__name__


def test_unselected_rows_are_returned_bit_exact(tensor_device):  # noqa: F811
    xs = images(torch.uint8, device=tensor_device)
    o = T.RandomPosterize(2, 0.5)
    params = drawn(o)
    out = o.apply_batch_tensor(xs, params)
    assert params["on"].any() and not params["on"].all()
    off = ~torch.as_tensor(params["on"]).to(tensor_device)
    assert torch.equal(out[off], xs[off])


@pytest.mark.parametrize("channels", [1, 3])
def test_grayscale_and_rgb_images_work(channels, tensor_device):  # noqa: F811
    xs = images(torch.uint8, c=channels, device=tensor_device)
    for name, make in GENERIC.items():
        o = make()
        if channels == 1 and len(getattr(o, "_channel_values", lambda: ())()) > 1:
            with pytest.raises(ValueError, match="per-channel values"):
                o.apply_batch_tensor(xs, drawn(o))
        else:
            assert o.apply_batch_tensor(xs, drawn(o)).shape == xs.shape, name


def test_source_target_routing_and_params_are_recorded():
    img = images(torch.uint8, n=4)
    batch = {"image": img, "label": torch.arange(4)}
    pipe = T.Compose(
        T.RandomRotation(20, target="rotated"), T.RandomInvert(p=1.0, source="rotated"), record_params=True
    )
    out = pipe.apply_batch(batch, rng=np.random.default_rng(3))
    assert torch.equal(out["image"], img) and out["rotated"].shape == img.shape
    assert not torch.equal(out["rotated"], img) and torch.equal(out["label"], batch["label"])
    assert "_params" in out


# ---------------------------------------------------------------------------------------------------------------
# Agreement with torchvision.transforms.v2.functional on the parameters the op drew
# ---------------------------------------------------------------------------------------------------------------
def _fill(fill, dtype):
    scale = 255.0 if dtype == torch.uint8 else 1.0
    return [float(f) * scale for f in fill]


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("mode", ["bilinear", "nearest"])
def test_rotation_matches_torchvision(dtype, mode):
    o = T.RandomRotation(40, interpolation=mode, fill=(0.3, 0.6, 0.9))
    xs, params = images(dtype), drawn(o)
    out = o.apply_batch_tensor(xs, params)
    for i in range(N):
        ref = tvF.rotate(xs[i], float(params["angle"][i]), MODES[mode], fill=_fill(o.fill * 3, dtype)[:3])
        close(out[i], ref, dtype=dtype, frac=0.03 if mode == "nearest" else 0.0)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("mode", ["bilinear", "nearest"])
def test_affine_matches_torchvision(dtype, mode):
    o = T.RandomAffine(25, (0.2, 0.2), (0.7, 1.4), (-15, 10, -8, 8), interpolation=mode)
    xs, params = images(dtype), drawn(o)
    out = o.apply_batch_tensor(xs, params)
    for i in range(N):
        ref = tvF.affine(
            xs[i],
            float(params["angle"][i]),
            [int(t) for t in params["translate"][i]],
            float(params["scale"][i]),
            [float(s) for s in params["shear"][i]],
            MODES[mode],
            fill=[0.0] * 3,
        )
        close(out[i], ref, dtype=dtype, frac=0.03 if mode == "nearest" else 0.0)


@pytest.mark.parametrize("device", REAL_CUDA)
@pytest.mark.parametrize("batch", [1, 7])
@pytest.mark.parametrize("fill", [0.0, 0.4, (0.1, 0.5, 0.9)])
@pytest.mark.parametrize("mode", ["bilinear", "nearest"])
@pytest.mark.parametrize("dtype", [torch.uint8, torch.float16, torch.bfloat16, torch.float32])
def test_triton_warp_matches_the_grid_sample_warp(dtype, mode, fill, batch, device):
    """On a real GPU the one-kernel warp is the eager ``affine_grid`` + two ``grid_sample`` + blend, pixel for pixel
    (the interpreter run of the same checks is in ``tests/kernels/test_image_triton.py``)."""
    x = triton_checks.warp_input(dtype, (batch, 3, 37, 53), device)
    for o in (
        T.RandomRotation(40, interpolation=mode, fill=fill),
        T.RandomAffine(25, (0.2, 0.2), (0.7, 1.4), (-15, 10, -8, 8), interpolation=mode, fill=fill),
        T.RandomPerspective(0.6, 1.0, interpolation=mode, fill=fill),
    ):
        triton_checks.check_warp_case(x, o, frac=0.02 if mode == "nearest" else 0.0)


@pytest.mark.parametrize("dtype", [torch.uint8, torch.float16, torch.bfloat16, torch.float32, torch.float64])
@pytest.mark.parametrize("projective", [False, True])
def test_warp_is_one_triton_launch_for_the_pixel_dtypes_and_grid_sample_otherwise(dtype, projective, monkeypatch):
    pytest.importorskip("triton")
    calls = []
    monkeypatch.setattr(image_triton, "warp", lambda x, *args: calls.append((x, *args)) or x)
    xs, matrix = images(torch.uint8).to(dtype), np.tile(np.eye(3, dtype=np.float32), (N, 1, 1))
    monkeypatch.delenv("TRITON_INTERPRET", raising=False)
    _pixel.warp(xs, matrix, "nearest", (0.2, 0.4, 0.6), projective=projective)
    assert not calls, "the CPU takes grid_sample unless Triton's interpreter is on"
    monkeypatch.setenv("TRITON_INTERPRET", "1")
    _pixel.warp(xs, matrix, "nearest", (0.2, 0.4, 0.6), projective=projective)
    assert len(calls) == (dtype != torch.float64)
    if calls:
        x, m, fill, nearest, proj = calls[0]
        assert x is xs and m.dtype == torch.float32 and tuple(m.shape) == (N, 3, 3)
        assert (
            fill.dtype == torch.float32
            and fill.tolist() == pytest.approx([0.2, 0.4, 0.6])
            and nearest
            and proj == projective
        )


@pytest.fixture
def spy_warp(monkeypatch):
    """Triton's interpreter on, and the kernel wrapper replaced by one that records its calls."""
    pytest.importorskip("triton")
    monkeypatch.setenv("TRITON_INTERPRET", "1")
    calls = []
    monkeypatch.setattr(image_triton, "warp", lambda x, *args: calls.append(x) or x)
    return calls


def test_warp_stays_on_grid_sample_where_it_must_be_differentiable(spy_warp):
    matrix = torch.eye(3).repeat(N, 1, 1)
    xs = images(torch.float32).requires_grad_()
    out = _pixel.warp(xs, matrix, "bilinear")
    out.sum().backward()
    assert not spy_warp and out.requires_grad and xs.grad is not None
    with torch.no_grad():
        _pixel.warp(xs, matrix, "bilinear")
    assert spy_warp == [xs]


@pytest.mark.parametrize("mode", ["bilinear", "nearest"])
def test_warp_compiles_with_fullgraph_through_grid_sample(spy_warp, mode, monkeypatch):
    xs, matrix = images(torch.float32), drawn(T.RandomAffine(30, (0.2, 0.2)))["matrix"]
    matrix = torch.as_tensor(matrix)
    compiled = torch.compile(lambda x, m: _pixel.warp(x, m, mode, (0.5,), None), backend="eager", fullgraph=True)
    got = compiled(xs, matrix)
    assert not spy_warp
    monkeypatch.delenv("TRITON_INTERPRET")
    torch.testing.assert_close(got, _pixel.warp(xs, matrix, mode, (0.5,), None))


@pytest.mark.parametrize("device", REAL_CUDA)
def test_triton_warp_takes_more_images_than_the_cuda_grid_has_rows(device):
    """``gridDim.y`` stops at 65535: the batch must not sit on it."""
    x = torch.randint(0, 256, (70000, 1, 8, 8), dtype=torch.uint8, device=device)
    o = T.RandomRotation(30)
    params = o.draw(np.random.default_rng(0), np.full((len(x), 2), (8, 8)))
    got = o.apply_batch_tensor(x, params)
    with triton_checks.torch_only():
        want = o.apply_batch_tensor(x, params)
    assert ((got.int() - want.int()).abs() > 1).float().mean() < 1e-3


@pytest.mark.parametrize("dtype", DTYPES)
def test_perspective_matches_torchvision(dtype):
    o = T.RandomPerspective(0.6, 1.0)
    xs, params = images(dtype), drawn(o)
    out = o.apply_batch_tensor(xs, params)
    start = [[0, 0], [W - 1, 0], [W - 1, H - 1], [0, H - 1]]
    for i in range(N):
        end = params["endpoints"][i].reshape(4, 2).tolist()
        ref = tvF.perspective(xs[i], start, end, InterpolationMode.BILINEAR, fill=[0.0] * 3)
        close(out[i], ref, dtype=dtype)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("value", [0.0, 0.25, (0.1, 0.5, 0.9)])
def test_erasing_matches_torchvision(dtype, value):
    o = T.RandomErasing(1.0, value=value)
    xs, params = images(dtype), drawn(o)
    out = o.apply_batch_tensor(xs, params)
    scale = 255.0 if dtype == torch.uint8 else 1.0
    fill = torch.tensor(value if isinstance(value, tuple) else [value] * 3) * scale
    for i in range(N):
        top, left, h, w = (int(v) for v in params["box"][i])
        assert h > 0 and w > 0
        ref = tvF.erase(
            xs[i],
            top,
            left,
            h,
            w,
            fill.round().to(xs.dtype)[:, None, None] if dtype == torch.uint8 else fill.reshape(3, 1, 1),
        )
        close(out[i], ref, dtype=dtype)


def test_erasing_box_respects_scale_and_ratio_and_random_value_varies():
    o = T.RandomErasing(1.0, scale=(0.1, 0.2), ratio=(0.5, 2.0), value="random")
    params = o.draw(np.random.default_rng(0), np.full((400, 2), (64, 48)))
    top, left, h, w = params["box"].T
    hit = h > 0
    assert hit.mean() > 0.9
    assert ((top + h)[hit] <= 64).all() and ((left + w)[hit] <= 48).all()
    area = (h * w)[hit] / (64 * 48)
    assert area.min() >= 0.1 - 1e-2 and area.max() <= 0.2 + 1e-2
    xs = torch.zeros(2, 3, 64, 48)
    out = o.apply_batch_tensor(xs, o.draw(np.random.default_rng(0), np.full((2, 2), (64, 48))))
    assert out.std() > 0.1


@pytest.mark.parametrize("dtype", DTYPES)
def test_pixel_ops_match_torchvision(dtype):
    xs = images(dtype)
    cases = [
        (T.RandomPosterize(3, 1.0), lambda x: tvF.posterize(x, 3)),
        (T.RandomEqualize(1.0), tvF.equalize),
        (T.RandomAutocontrast(1.0), tvF.autocontrast),
        (T.RandomAdjustSharpness(2.5, 1.0), lambda x: tvF.adjust_sharpness(x, 2.5)),
        (T.RandomInvert(1.0), tvF.invert),
    ]
    for o, ref in cases:
        close(o.apply_batch_tensor(xs, drawn(o)), torch.stack([ref(x) for x in xs]), dtype=dtype)


def test_posterize_keeps_the_top_bits_on_uint8():
    xs = images(torch.uint8)
    out = T.RandomPosterize(3, 1.0).apply_batch_tensor(xs, drawn(T.RandomPosterize(3, 1.0)))
    assert torch.equal(out, xs & 0b11100000)


def test_invert_is_solarize_with_a_zero_threshold():
    assert issubclass(T.RandomInvert, T.Solarize)
    xs = images(torch.uint8)
    out = T.RandomInvert(1.0).apply_batch_tensor(xs, drawn(T.RandomInvert(1.0)))
    assert torch.equal(out, 255 - xs)


def test_equalize_and_autocontrast_handle_constant_images():
    flat = torch.full((2, 3, H, W), 77, dtype=torch.uint8)
    for o in (T.RandomEqualize(1.0), T.RandomAutocontrast(1.0)):
        assert torch.equal(o.apply_batch_tensor(flat, drawn(o, n=2)), flat)


def test_channel_permutation_permutes_whole_channels_and_is_deterministic():
    xs = images(torch.uint8)
    o = T.RandomChannelPermutation(1.0)
    params = drawn(o)
    out = o.apply_batch_tensor(xs, params)
    for i in range(N):
        assert sorted(tuple(c.flatten().tolist()) for c in out[i]) == sorted(
            tuple(c.flatten().tolist()) for c in xs[i]
        )
    seen = {
        tuple(np.argmax([[torch.equal(out[i][a], xs[i][b]) for b in range(3)] for a in range(3)], axis=1))
        for i in range(N)
    }
    assert len(seen) > 1


def test_channel_permutation_is_the_argsort_of_the_stateless_hash_of_each_seed():
    from stable_datasets.transforms.timeseries import _stateless_uniform

    xs, o = images(torch.float32, c=5), T.RandomChannelPermutation(0.7)
    params = drawn(o)
    out = o.apply_batch_tensor(xs, params)
    order = _stateless_uniform((N, 5), torch.as_tensor(params["seed"]), device="cpu", dtype=torch.float32).argsort(1)
    order[~torch.as_tensor(params["on"])] = torch.arange(5)
    assert torch.equal(out, xs[torch.arange(N)[:, None], order])
    assert not params["on"].all() and params["on"].any()


# ---------------------------------------------------------------------------------------------------------------
# GaussianNoise on images
# ---------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("dtype", DTYPES)
def test_image_gaussian_noise_statistics_and_clip(dtype):
    xs = torch.full((4, 3, 64, 64), 0.5 if dtype == torch.float32 else 128, dtype=dtype)
    o = T.GaussianNoise(0.1, mean=0.05, time_axis=None)
    out = o.apply_batch_tensor(xs, drawn(o, n=4))
    assert out.dtype == torch.float32
    base = 0.5 if dtype == torch.float32 else 128 / 255
    assert out.mean().item() == pytest.approx(base + 0.05, abs=5e-3)
    assert out.std().item() == pytest.approx(0.1, abs=5e-3)
    clipped = T.GaussianNoise(0.5, time_axis=None, clip=True)
    c = clipped.apply_batch_tensor(xs, drawn(clipped, n=4))
    assert c.min() >= 0 and c.max() <= 1


@pytest.mark.parametrize("dtype", DTYPES)
def test_image_gaussian_noise_single_batched_and_jax_agree(dtype):
    o = T.GaussianNoise(0.2, mean=0.1, time_axis=None, clip=True, p=0.7)
    xs, params = images(dtype), drawn(o)
    batched = o.apply_batch_tensor(xs, params)
    torch.testing.assert_close(torch.stack([o.apply(xs[i], params, i) for i in range(N)]), batched, atol=1e-6, rtol=0)
    jnp = pytest.importorskip("jax.numpy")
    close(o.apply_batch_jax(jnp.asarray(xs.numpy()), params), batched, dtype=torch.float32)


def test_image_gaussian_noise_reads_the_image_key_and_works_on_volumes():
    o = T.GaussianNoise(0.1, time_axis=None)
    assert o.default_source == "image" and not o.fusable_1d
    vol = torch.zeros(2, 1, 8, 8, 8)
    assert o.apply_batch_tensor(vol, drawn(o, n=2)).std() > 0.05
    one_d = T.GaussianNoise(0.1)
    assert one_d.default_source == "series" and one_d.fusable_1d


def test_only_the_plain_series_noise_takes_the_1d_fused_kernel():
    assert "ts1d.window_norm_aug" in str(T.Compose(T.GaussianNoise(0.1)).explain())
    for noise in (
        T.GaussianNoise(0.1, mean=0.5),
        T.GaussianNoise(0.1, clip=True),
        T.GaussianNoise(0.1, time_axis=None),
    ):
        report = str(T.Compose(noise).explain())
        assert "ts1d" not in report and "trailing_eager" in report


def test_series_gaussian_noise_mean_and_clip():
    series = torch.zeros(4, 2000)
    shifted = T.GaussianNoise(0.1, mean=1.0)
    out = shifted.apply_batch_tensor(series, shifted.draw(np.random.default_rng(0), np.full((4, 1), 2000)))
    assert out.mean().item() == pytest.approx(1.0, abs=0.01)
    clipped = T.GaussianNoise(1.0, clip=True)
    out = clipped.apply_batch_tensor(series, clipped.draw(np.random.default_rng(0), np.full((4, 1), 2000)))
    assert out.min() >= 0 and out.max() <= 1 and out.max() == 1


# ---------------------------------------------------------------------------------------------------------------
# RandAugment
# ---------------------------------------------------------------------------------------------------------------
class _Forced:
    """A generator stand-in whose ``integers`` draw picks the op index and the sign (its low bit)."""

    def __init__(self, op_index: int, sign: int):
        self.pick = 2 * op_index + int(sign < 0)

    def integers(self, low, high, size):
        return np.full(size, self.pick)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("mode", ["bilinear", "nearest"])
@pytest.mark.parametrize("magnitude", [0, 9, 30])
def test_every_randaugment_op_matches_torchvision(dtype, mode, magnitude):
    o = T.RandAugment(1, magnitude, 31, interpolation=mode)
    ref = v2.RandAugment(1, magnitude, 31, interpolation=MODES[mode], fill=0)
    xs = images(dtype, n=2)
    shapes = np.full((2, 2), (H, W))
    for k, name in enumerate(_OPS):
        space_fn, signed = ref._AUGMENTATION_SPACE[name]
        mags = space_fn(31, H, W)
        for sign in (1, -1) if signed else (1,):
            out = o.apply_batch_tensor(xs, o.draw(_Forced(k, sign), shapes))
            value = 0.0 if mags is None else float(mags[magnitude]) * (sign if signed else 1)
            for i in range(2):
                want = ref._apply_image_or_video_transform(xs[i], name, value, MODES[mode], fill=ref._fill)
                close(out[i], want, dtype=dtype, frac=0.03 if mode == "nearest" else 0.0)


def test_randaugment_space_and_signature():
    assert _OPS == (
        "Identity", "ShearX", "ShearY", "TranslateX", "TranslateY", "Rotate",
        "Brightness", "Color", "Contrast", "Sharpness", "Posterize", "Solarize", "AutoContrast", "Equalize",
    )  # fmt: skip
    o = T.RandAugment()
    assert (o.num_ops, o.magnitude, o.num_magnitude_bins) == (2, 9, 31)
    params = drawn(o, n=400)
    assert set(np.unique(params["op"])) == set(range(14))
    assert 0.4 < (params["sign"] < 0).mean() < 0.6


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("mode", ["bilinear", "nearest"])
def test_randaugment_equals_applying_each_drawn_op_to_each_image_in_turn(dtype, mode):
    """Sorting the batch by op, one warp for all geometric ops and the final un-sort change nothing per image."""
    from stable_datasets.transforms.ops.randaugment import _GEOMETRIC

    o = T.RandAugment(3, 12, interpolation=mode)
    xs, params = images(dtype, n=60), drawn(o, n=60)
    out = o.apply_batch_tensor(xs, params)
    for i in range(len(xs)):
        x = xs[i : i + 1]
        for r in range(o.num_ops):
            name = _OPS[params["op"][i, r]]
            if name in _GEOMETRIC:
                x = _pixel.warp(x, params["matrix"][i : i + 1, r], mode, o.fill, None)
            elif name != "Identity":
                f = np.array([1.0 + params["sign"][i, r] * o._strength("Brightness", None)], np.float32)
                x = o._apply(_pixel, x, name, _pixel.rows(f, x))
        assert torch.equal(out[i : i + 1], x), (i, params["op"][i])


def test_randaugment_applies_each_round_to_only_the_images_that_drew_it():
    xs = images(torch.uint8, n=400)
    o = T.RandAugment(2, 9)
    params = drawn(o, n=400)
    identity = (params["op"] == 0).all(axis=1)
    out = o.apply_batch_tensor(xs, params)
    assert identity.any()
    assert torch.equal(out[torch.as_tensor(identity)], xs[torch.as_tensor(identity)])


@pytest.mark.parametrize(
    "bad",
    [
        lambda: T.RandAugment(0),
        lambda: T.RandAugment(2, 31),
        lambda: T.RandAugment(2, -1),
        lambda: T.RandAugment(interpolation="bicubic"),
    ],
)
def test_randaugment_validates_its_arguments(bad):
    with pytest.raises(ValueError):
        bad()


# ---------------------------------------------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize(
    "bad",
    [
        lambda: T.RandomRotation(30, interpolation="bicubic"),
        lambda: T.RandomRotation(30, p=1.5),
        lambda: T.RandomRotation(30, fill=2.0),
        lambda: T.RandomRotation((10, -10)),
        lambda: T.RandomAffine(10, translate=(1.5, 0.0)),
        lambda: T.RandomAffine(10, scale=(0.0, 1.0)),
        lambda: T.RandomAffine(10, shear=(1, 2, 3)),
        lambda: T.RandomPerspective(1.5),
        lambda: T.RandomPerspective(0.5, p=-0.1),
        lambda: T.RandomErasing(scale=(0.5, 0.1)),
        lambda: T.RandomErasing(ratio=(2.0, 1.0)),
        lambda: T.RandomErasing(value=2.0),
        lambda: T.RandomPosterize(-1),
        lambda: T.RandomPosterize(9),
        lambda: T.RandomAdjustSharpness(-1.0),
        lambda: T.RandomEqualize(p=2.0),
        lambda: T.RandomChannelPermutation(p=-1.0),
    ],
)
def test_invalid_arguments_raise(bad):
    with pytest.raises((ValueError, TypeError)):
        bad()


def test_batch_input_must_be_four_dimensional_with_the_pixel_dtype():
    o = T.RandomPosterize(3, 1.0)
    with pytest.raises(TypeError, match="uint8 or floating-point"):
        o.apply_batch_tensor(torch.zeros(2, 3, H, W, dtype=torch.int32), drawn(o, n=2))
    with pytest.raises(ValueError, match=r"\(B, C, H, W\)"):
        o.apply_batch_tensor(torch.zeros(3, H, W, dtype=torch.uint8), drawn(o, n=3))
