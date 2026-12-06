"""``RandomApply`` around one op folds into that op's ``p`` (``p_outer * child.p``) so the op stays native and fuses."""

import warnings

import numpy as np
import pytest


torch = pytest.importorskip("torch")
tv = pytest.importorskip("torchvision.transforms")
tv2 = pytest.importorskip("torchvision.transforms.v2")

import stable_datasets.transforms as T  # noqa: E402
from stable_datasets.transforms.kernels import select_view_fast  # noqa: E402
from stable_datasets.transforms.node import walk  # noqa: E402
from stable_datasets.transforms.random import fold_random_apply  # noqa: E402


@pytest.fixture(autouse=True)
def _no_fusion_breaks():
    with warnings.catch_warnings():
        warnings.simplefilter("error", T.FusionBreakWarning)
        yield


def _kinds(node):
    return [type(n).__name__ for n in walk(node)]


def _leaf(node, cls):
    return next(n for n in walk(node) if isinstance(n, cls))


def _view(*extra_tail):
    return T.Compose(T.RandomResizedCrop(16, scale=(0.4, 1.0)), T.Flip(p=0.5), *extra_tail, T.Normalize())


def _dense_ssl(tf):
    sel, _, plan = select_view_fast(tf, device="cpu", modality="img2d")
    assert sel is not None and sel.matched, getattr(sel, "fallback_reason", None)
    assert plan.branches[0].signature[0] == "img2d.dense_ssl"
    return plan


def test_native_random_apply_folds_probability_and_fuses():
    tf = _view(T.RandomApply(T.ColorJitter(0.4, 0.4, 0.2, 0.1, p=0.5), p=0.8))
    assert "RandomApply" not in _kinds(tf) and _leaf(tf, T.ColorJitter).p == pytest.approx(0.4)
    _dense_ssl(tf)


@pytest.mark.parametrize("ns", ["v2"])
def test_torchvision_random_apply_folds_into_native_ops_and_fuses(ns):
    mod = tv if ns == "v1" else tv2
    tf = T.Compose(
        mod.RandomResizedCrop(16, scale=(0.4, 1.0)),
        mod.RandomHorizontalFlip(0.5),
        mod.RandomApply([mod.ColorJitter(0.4, 0.4, 0.2, 0.1)], p=0.8),
        mod.RandomApply([mod.GaussianBlur(7, sigma=(0.1, 2.0))], p=0.5),
        mod.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    )
    assert "RandomApply" not in _kinds(tf)
    assert _leaf(tf, T.ColorJitter).p == pytest.approx(0.8) and _leaf(tf, T.GaussianBlur).p == pytest.approx(0.5)
    _dense_ssl(tf)


def test_probability_is_the_product_per_sample():
    folded = fold_random_apply(T.RandomApply(T.Solarize(threshold=0.5, p=0.5), p=0.6))
    rng = np.random.default_rng(0)
    draws = [folded.draw(rng, np.array([[8, 8]]))["solarize"][0] for _ in range(4000)]
    assert abs(float(np.mean(draws)) - 0.3) < 0.03


def test_video_random_apply_folds_into_dense_clips():
    tf = T.Compose(
        T.RandomResizedCrop(16, scale=(0.4, 1.0), source="video"),
        T.RandomApply(T.ColorJitter(0.4, 0.4, 0.2, 0.1, source="video"), p=0.7),
        T.Normalize(source="video"),
    )
    assert "RandomApply" not in _kinds(tf)
    sel, _, plan = select_view_fast(tf, device="cpu", modality="video")
    assert sel is not None and sel.matched and plan.branches[0].signature[0] == "video.dense_clips"
