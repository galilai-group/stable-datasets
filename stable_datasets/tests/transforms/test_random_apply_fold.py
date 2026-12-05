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


def test_child_without_own_probability_takes_the_outer_p():
    tf = _view(T.RandomApply(T.GaussianBlur(7, sigma=(0.1, 2.0)), p=0.3))
    assert "RandomApply" not in _kinds(tf) and _leaf(tf, T.GaussianBlur).p == pytest.approx(0.3)
    _dense_ssl(tf)


def test_sequences_of_one_op_fold_too():
    tf = _view(T.RandomApply([T.Solarize(threshold=0.5, p=1.0)], p=0.25))
    assert "RandomApply" not in _kinds(tf) and _leaf(tf, T.Solarize).p == pytest.approx(0.25)


@pytest.mark.parametrize("ns", ["v1", "v2"])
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


def test_folded_op_matches_the_outer_gate_marginally_on_images():
    x = torch.randint(0, 256, (3, 8, 8), dtype=torch.uint8)
    tf = T.Compose(T.RandomApply(T.Flip(p=1.0), p=0.4))
    rng = np.random.default_rng(1)
    flipped = [bool(torch.equal(tf({"image": x}, rng=rng)["image"], x.flip(-1))) for _ in range(1500)]
    assert abs(np.mean(flipped) - 0.4) < 0.05


def test_multi_op_random_apply_keeps_its_shared_gate():
    node = T.RandomApply([T.Flip(p=1.0), T.Grayscale(p=1.0)], p=0.5)
    assert isinstance(fold_random_apply(node), T.RandomApply)
    tf = T.Compose(node)
    assert "RandomApply" in _kinds(tf)


def test_op_without_p_is_not_folded():
    node = T.RandomApply(T.Normalize(), p=0.5)
    assert isinstance(fold_random_apply(node), T.RandomApply)


def test_fold_is_idempotent_and_does_not_mutate_the_input():
    node = T.RandomApply(T.Flip(p=0.5), p=0.5)
    out = fold_random_apply(node)
    assert fold_random_apply(out) is out
    assert node.op.p == 0.5 and isinstance(node, T.RandomApply)


def test_record_params_random_apply_is_left_alone():
    node = T.RandomApply(T.Flip(p=0.5), p=0.5, record_params=True)
    assert isinstance(fold_random_apply(node), T.RandomApply)


def test_video_random_apply_folds_into_dense_clips():
    tf = T.Compose(
        T.RandomResizedCrop(16, scale=(0.4, 1.0), source="video"),
        T.RandomApply(T.ColorJitter(0.4, 0.4, 0.2, 0.1, source="video"), p=0.7),
        T.Normalize(source="video"),
    )
    assert "RandomApply" not in _kinds(tf)
    sel, _, plan = select_view_fast(tf, device="cpu", modality="video")
    assert sel is not None and sel.matched and plan.branches[0].signature[0] == "video.dense_clips"
