"""The image augmentations inside loaders (CPU, staged CUDA, JAX) and their torchvision translators."""

from __future__ import annotations

import warnings

import numpy as np
import pytest
import torch

import stable_datasets.transforms as T
from stable_datasets.tests.loading.test_cuda_stages import _image_ds, cuda_runtime, fake_cuda  # noqa: F401
from stable_datasets.transforms.ops import _UnmarkedCallable


tv1 = pytest.importorskip("torchvision.transforms")
tv2 = pytest.importorskip("torchvision.transforms.v2")
from torchvision.transforms import InterpolationMode  # noqa: E402


def _crop():
    """A crop that is the identity on 48x48 images, so every backend sees the same pixels before the op under test."""
    return T.RandomResizedCrop(48, scale=(1.0, 1.0), ratio=(1.0, 1.0))


LOADER_OPS = {
    "rotation": lambda: T.RandomRotation(30, p=0.8),
    "affine": lambda: T.RandomAffine(15, (0.1, 0.1), (0.9, 1.2), (-5, 5), p=0.8),
    "perspective": lambda: T.RandomPerspective(0.5, 0.8),
    "erasing": lambda: T.RandomErasing(0.7, value="random"),
    "invert": lambda: T.RandomInvert(0.5),
    "posterize": lambda: T.RandomPosterize(4, 0.6),
    "equalize": lambda: T.RandomEqualize(0.6),
    "autocontrast": lambda: T.RandomAutocontrast(0.6),
    "sharpness": lambda: T.RandomAdjustSharpness(2.0, 0.6),
    "permutation": lambda: T.RandomChannelPermutation(0.6),
    "noise": lambda: T.GaussianNoise(0.05, time_axis=None, clip=True, p=0.7),
    "randaugment": lambda: T.RandAugment(2, 9),
}


def _pipeline(name):
    return T.Compose(_crop(), T.Flip(p=0.5), LOADER_OPS[name](), T.Normalize())


def _load(ds, tf, **kw):
    return list(ds.loader(4, transforms=tf, shuffle=True, seed=7, warn_fusion_breaks=False, **kw))


def _close(a, b, *, frac=0.0, atol=1e-4):
    a, b = np.asarray(a, dtype=np.float32), np.asarray(b, dtype=np.float32)
    assert a.shape == b.shape
    assert (np.abs(a - b) > atol).mean() <= frac


@pytest.mark.parametrize("name", sorted(LOADER_OPS))
def test_staged_cuda_loader_matches_the_cpu_loader(tmp_path, cuda_runtime, name):  # noqa: F811
    ds = _image_ds(tmp_path, n=12)
    tf = _pipeline(name)
    staged = _load(ds, tf, device="cuda", workers=0, pin_memory=False)
    cpu = _load(ds, tf, workers=0)
    reference = _load(ds, tf, reference=True)
    assert len(staged) == len(cpu) == 3
    fidelity = {"atol": 1e-5} if cuda_runtime == "fake" else {"frac": 0.005, "atol": 1e-3}
    for a, b, c in zip(staged, cpu, reference):
        _close(a["image"].cpu(), b["image"], **fidelity)
        _close(b["image"], c["image"], frac=0.002, atol=1e-3)
        assert torch.equal(a["label"].cpu(), b["label"])


@pytest.mark.parametrize("name", sorted(LOADER_OPS))
def test_jax_loader_matches_the_torch_loader(tmp_path, name):
    pytest.importorskip("jax")
    ds = _image_ds(tmp_path, n=12)
    tf = _pipeline(name)
    jax_batches = _load(ds, tf, backend="jax", layout="NCHW")
    cpu = _load(ds, tf, workers=0)
    for a, b in zip(jax_batches, cpu):
        assert a["image"].shape == b["image"].shape
        _close(a["image"], b["image"], frac=0.02, atol=2e-3)


def test_images_with_geometry_ops_keep_the_batch_shape_and_dtype(tmp_path):
    ds = _image_ds(tmp_path, n=8)
    tf = T.Compose(_crop(), T.RandomAffine(20, (0.2, 0.2)), T.RandomErasing(1.0), T.Normalize())
    for batch in _load(ds, tf, workers=0):
        assert batch["image"].shape == (4, 3, 48, 48) and batch["image"].dtype == torch.float32


# ---------------------------------------------------------------------------------------------------------------
# torchvision translators
# ---------------------------------------------------------------------------------------------------------------
BILINEAR, NEAREST = InterpolationMode.BILINEAR, InterpolationMode.NEAREST


def lower(fn):
    (op,) = T.Compose(fn).ops
    return op


def assert_fuses_cleanly(*fns):
    with warnings.catch_warnings():
        warnings.simplefilter("error", T.FusionBreakWarning)
        report = T.Compose(*fns).explain()
    assert not report.has_fusion_breaks and not report.warnings_emitted


@pytest.mark.parametrize("ns", [tv1, tv2], ids=["v1", "v2"])
def test_geometric_translators(ns):
    rot = lower(ns.RandomRotation(30, interpolation=NEAREST, fill=0))
    assert rot == T.RandomRotation((-30.0, 30.0), interpolation="nearest", fill=0.0)
    rot = lower(ns.RandomRotation((-10, 20)))
    assert rot == T.RandomRotation((-10.0, 20.0), interpolation="nearest", fill=0.0)
    rot = lower(ns.RandomRotation(10, interpolation=BILINEAR, fill=128))
    assert rot.interpolation == "bilinear" and rot.fill == (128 / 255,)

    affine = lower(ns.RandomAffine(15, translate=(0.1, 0.2), scale=(0.8, 1.2), shear=10, interpolation=BILINEAR))
    assert affine == T.RandomAffine(15, (0.1, 0.2), (0.8, 1.2), (-10.0, 10.0), interpolation="bilinear", fill=0.0)
    shear4 = lower(ns.RandomAffine(0, shear=(1, 2, 3, 4)))
    assert shear4.shear == (1.0, 2.0, 3.0, 4.0) and shear4.translate is None and shear4.scale is None

    persp = lower(ns.RandomPerspective(0.4, 0.3))
    assert persp == T.RandomPerspective(0.4, 0.3, interpolation="bilinear", fill=0.0)
    assert_fuses_cleanly(
        ns.RandomRotation(30), ns.RandomAffine(10, translate=(0.1, 0.1)), ns.RandomPerspective(0.4, 0.3)
    )


@pytest.mark.parametrize("ns", [tv1, tv2], ids=["v1", "v2"])
@pytest.mark.parametrize(
    "bad",
    [
        lambda ns: ns.RandomRotation(30, expand=True),
        lambda ns: ns.RandomRotation(30, center=(5, 5)),
        lambda ns: ns.RandomRotation(30, interpolation=InterpolationMode.BICUBIC),
        lambda ns: ns.RandomRotation(30, fill=1),
        lambda ns: ns.RandomAffine(10, center=(3, 3)),
        lambda ns: ns.RandomAffine(10, interpolation=InterpolationMode.BICUBIC),
        lambda ns: ns.RandomPerspective(0.5, interpolation=InterpolationMode.BICUBIC),
        lambda ns: ns.RandomErasing(value=(0, 0.5, 200)),
    ],
)
def test_translators_decline_what_the_native_op_cannot_match(ns, bad):
    assert isinstance(lower(bad(ns)), _UnmarkedCallable)


@pytest.mark.parametrize("ns", [tv1, tv2], ids=["v1", "v2"])
def test_erasing_translator(ns):
    op = lower(ns.RandomErasing(p=0.3, scale=(0.05, 0.2), ratio=(0.5, 2.0), value=0))
    assert op == T.RandomErasing(0.3, (0.05, 0.2), (0.5, 2.0), 0.0)
    assert lower(ns.RandomErasing(value="random")).value == "random"
    assert lower(ns.RandomErasing(value=(0.1, 0.5, 0.9))).value == (0.1, 0.5, 0.9)
    assert lower(ns.RandomErasing(value=255)).value == (1.0,)
    assert_fuses_cleanly(ns.RandomErasing())


@pytest.mark.parametrize("ns", [tv1, tv2], ids=["v1", "v2"])
def test_pixel_op_translators(ns):
    assert lower(ns.RandomInvert(0.3)) == T.RandomInvert(0.3)
    assert lower(ns.RandomPosterize(3, 0.7)) == T.RandomPosterize(3, 0.7)
    assert lower(ns.RandomEqualize(0.2)) == T.RandomEqualize(0.2)
    assert lower(ns.RandomAutocontrast(0.9)) == T.RandomAutocontrast(0.9)
    assert lower(ns.RandomAdjustSharpness(2.0, 0.4)) == T.RandomAdjustSharpness(2.0, 0.4)
    assert_fuses_cleanly(
        ns.RandomInvert(),
        ns.RandomPosterize(4),
        ns.RandomEqualize(),
        ns.RandomAutocontrast(),
        ns.RandomAdjustSharpness(2.0),
    )


@pytest.mark.parametrize("ns", [tv1, tv2], ids=["v1", "v2"])
def test_rand_augment_translator(ns):
    op = lower(ns.RandAugment(3, 7, 20, interpolation=BILINEAR, fill=[0, 0, 0]))
    assert op == T.RandAugment(3, 7, 20, interpolation="bilinear", fill=(0.0, 0.0, 0.0))
    default = lower(ns.RandAugment())
    assert default == T.RandAugment(2, 9, 31, interpolation="nearest", fill=0.0)
    assert_fuses_cleanly(ns.RandAugment())


def test_v2_only_translators():
    perm = lower(tv2.RandomChannelPermutation())
    assert perm == T.RandomChannelPermutation(1.0)
    noise = lower(tv2.GaussianNoise(mean=0.1, sigma=0.2, clip=False))
    assert noise == T.GaussianNoise(0.2, mean=0.1, clip=False, time_axis=None)
    assert noise.default_source == "image"
    assert_fuses_cleanly(tv2.RandomChannelPermutation(), tv2.GaussianNoise())


def test_translated_ops_behave_like_the_torchvision_modules():
    x = torch.randint(0, 256, (3, 24, 20), dtype=torch.uint8)
    for module in (
        tv2.RandomInvert(1.0),
        tv2.RandomPosterize(3, 1.0),
        tv2.RandomEqualize(1.0),
        tv2.RandomAutocontrast(1.0),
    ):
        native = lower(module)
        params = native.draw(np.random.default_rng(0), np.array([[24, 20]]))
        got = native.apply(x, params, 0)
        want = module(x)
        assert (got.float() - want.float()).abs().max() <= 1, type(module).__name__


def test_translated_pipeline_keeps_the_view_kernel_fused(tmp_path):
    mean, std = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
    pipeline = tv2.Compose(
        [
            tv2.RandomResizedCrop(24, scale=(0.3, 1.0), interpolation=BILINEAR, antialias=True),
            tv2.RandomHorizontalFlip(),
            tv2.ToImage(),
            tv2.ToDtype(torch.float32, scale=True),
            tv2.Normalize(mean, std),
        ]
    )
    assert_fuses_cleanly(pipeline)
    report = T.Compose(pipeline).explain()
    assert "trailing" not in str(report) and "view=view_frames" in str(report)
    translated = T.Compose(pipeline)
    native = T.Compose(
        T.RandomResizedCrop((24, 24), scale=(0.3, 1.0), interpolation="bilinear"),
        T.Flip(p=0.5),
        T.ToImage(),
        T.ToImage(),
        T.Normalize(mean, std),
    )
    assert translated.ops == native.ops
    ds = _image_ds(tmp_path, n=12)
    fast, ref = _load(ds, translated, workers=0), _load(ds, translated, reference=True)
    for a, b, c in zip(fast, ref, _load(ds, native, workers=0)):
        _close(a["image"], b["image"], atol=2e-4)
        assert torch.equal(a["image"], c["image"])
