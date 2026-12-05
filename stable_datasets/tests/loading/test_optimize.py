"""``optimize="exact" | "approx" | "off"`` and ``disable={...}`` on ``PlanLoader`` / ``ds.loader``: what each maps to.

==========================  =========================================================================================
``optimize="exact"``        default; codec / op settings are used as given (no approximation unless asked for by name)
``optimize="approx"``       codec ``dct_scale="1/1"`` -> ``"auto"``; ``ColorJitter`` before a sparse ``PatchMask`` ->
                            ``contrast_pivot="view"``
``optimize="off"``          ``reference=True``: full-record decode, reference decode and views; ``dct_scale`` -> ``"1/1"``
``disable={"dct_downscale"}``    ``dct_scale="1/1"``
``disable={"sparse_contrast_pivot"}``  every ``ColorJitter`` -> ``contrast_pivot="image"``
``disable={"sparse_decode"}``    the planner plans whole base images (``Planner(full_decode=True)``)
``disable={"fused_views"}``      the chain runs through the reference ``Op.apply`` (decode stays fast)
==========================  =========================================================================================
"""

import numpy as np
import pytest
import torch

import stable_datasets.transforms as T
from stable_datasets.codecs import RestartJpeg
from stable_datasets.loading import PlanLoader, Planner
from stable_datasets.loading.optimize import MODES, RULES, Optimization, resolve_optimization
from stable_datasets.tests.loading.test_cuda_stages import (  # noqa: F401
    _fused_tf,
    _image_ds,
    _jpeg_planner_with,
    _same,
    fake_cuda,
)


# --------------------------------------------------------------------------------------------------------------
# Resolution and validation
# --------------------------------------------------------------------------------------------------------------
def test_defaults_are_exact_with_nothing_disabled():
    opt = resolve_optimization()
    assert opt == Optimization("exact", frozenset()) and not opt.off
    assert opt.fused_views and opt.sparse_decode


def test_reference_is_the_same_as_optimize_off():
    assert resolve_optimization(reference=True) == resolve_optimization("off") == Optimization("off", frozenset())
    assert resolve_optimization("off", reference=True).off
    with pytest.raises(ValueError, match="conflicts"):
        resolve_optimization("approx", reference=True)


@pytest.mark.parametrize("bad", [True, "fast", "Exact", 1])
def test_unknown_modes_are_rejected(bad):
    with pytest.raises(ValueError, match="optimize must be one of"):
        resolve_optimization(bad)


def test_unknown_rules_are_rejected_and_a_single_rule_may_be_a_string():
    with pytest.raises(ValueError, match="unknown disable rule"):
        resolve_optimization(disable={"dct_downscale", "bogus"})
    assert resolve_optimization(disable="fused_views").disable == {"fused_views"}
    assert set(MODES) == {"exact", "approx", "off"}
    assert set(RULES) == {"dct_downscale", "sparse_contrast_pivot", "sparse_decode", "fused_views"}


@pytest.mark.parametrize(
    "mode, disable, codec_scale, want",
    [
        ("exact", (), "1/1", "1/1"),
        ("exact", (), "1/4", "1/4"),
        ("approx", (), "1/1", "auto"),
        ("approx", (), "1/2", "1/2"),
        ("approx", ("dct_downscale",), "1/1", "1/1"),
        ("approx", ("dct_downscale",), "auto", "1/1"),
        ("exact", ("dct_downscale",), "1/8", "1/1"),
        ("off", (), "auto", "1/1"),
        ("off", (), "1/4", "1/4"),
    ],
)
def test_dct_scale_mapping(mode, disable, codec_scale, want):
    assert resolve_optimization(mode, disable).dct_scale(codec_scale) == want


@pytest.mark.parametrize(
    "mode, disable, pivot, sparse, want",
    [
        ("exact", (), "image", True, "image"),
        ("exact", (), "view", True, "view"),
        ("approx", (), "image", True, "view"),
        ("approx", (), "image", False, "image"),
        ("approx", ("sparse_contrast_pivot",), "image", True, "image"),
        ("approx", ("sparse_contrast_pivot",), "view", True, "image"),
        ("exact", ("sparse_contrast_pivot",), "view", True, "image"),
        ("off", (), "view", True, "view"),
    ],
)
def test_contrast_pivot_mapping(mode, disable, pivot, sparse, want):
    assert resolve_optimization(mode, disable).contrast_pivot(pivot, sparse_follows=sparse) == want


# --------------------------------------------------------------------------------------------------------------
# Chain and planner rewrites
# --------------------------------------------------------------------------------------------------------------
def _jepa(pivot="image", tubelet=None):
    return T.Compose(
        T.RandomResizedCrop(32, scale=(0.3, 1.0)),
        T.Flip(p=0.5),
        T.ColorJitter(0.4, 0.4, 0.2, contrast_pivot=pivot),
        T.Normalize(),
        T.PatchMask(8, keep_ratio=0.5, tubelet_size=tubelet),
    )


def _pivots(chain):
    return [op.contrast_pivot for op in chain.ops if isinstance(op, T.ColorJitter)]


def test_approx_switches_a_color_jitter_in_front_of_a_sparse_patch_mask_to_the_view_pivot():
    chain = _jepa()
    out = resolve_optimization("approx").apply_to_chain(chain)
    assert _pivots(out) == ["view"] and _pivots(chain) == ["image"]
    mv = T.MultiView({"a": _jepa(), "b": T.Compose(T.RandomResizedCrop(16), T.ColorJitter(contrast_pivot="image"))})
    rewritten = resolve_optimization("approx").apply_to_chain(mv)
    assert _pivots(rewritten.views["a"] if hasattr(rewritten, "views") else rewritten.children()[0]) == ["view"]
    assert _pivots(rewritten.children()[1]) == ["image"]


def test_approx_keeps_the_exact_pivot_without_a_sparse_patch_mask_or_with_a_tubelet_mask():
    dense = T.Compose(T.RandomResizedCrop(32), T.ColorJitter(contrast_pivot="image"), T.Normalize())
    assert resolve_optimization("approx").apply_to_chain(dense) is dense
    assert (
        resolve_optimization("approx").apply_to_chain(T.Compose(T.ColorJitter(0.4, 0.0, 0.2), T.PatchMask(8)))
        is not None
    )
    out = resolve_optimization("approx").apply_to_chain(_jepa(tubelet=2))
    assert _pivots(out) == ["image"]


def test_exact_and_off_leave_the_chain_untouched_and_disable_rewrites_view_to_image():
    chain = _jepa("view")
    assert resolve_optimization("exact").apply_to_chain(chain) is chain
    assert resolve_optimization("off").apply_to_chain(chain) is chain
    assert resolve_optimization("approx").apply_to_chain(chain) is chain
    assert _pivots(resolve_optimization("approx", {"sparse_contrast_pivot"}).apply_to_chain(chain)) == ["image"]
    assert _pivots(resolve_optimization("exact", {"sparse_contrast_pivot"}).apply_to_chain(chain)) == ["image"]


def _planner(tmp_path, scale="1/1"):
    tf = T.Compose(T.RandomResizedCrop(32, scale=(0.25, 0.75)), T.Flip(p=0.5), T.Normalize())
    planner, source = _jpeg_planner_with(tmp_path, tf)
    return Planner(RestartJpeg(dct_scale=scale), planner.records, tf, sampler=planner.sampler), source


def test_planner_rewrites_copy_and_never_mutate_the_callers_planner(tmp_path):
    planner, _ = _planner(tmp_path)
    assert resolve_optimization("exact").apply_to_planner(planner) is planner
    approx = resolve_optimization("approx").apply_to_planner(planner)
    assert approx is not planner and approx.codec.dct_scale == "auto" and planner.codec.dct_scale == "1/1"
    assert approx.records is planner.records and approx.sampler is planner.sampler
    explicit = _planner(tmp_path, "1/2")[0]
    for mode, want in (("exact", "1/2"), ("approx", "1/2"), ("off", "1/2")):
        assert resolve_optimization(mode).apply_to_planner(explicit).codec.dct_scale == want
    assert resolve_optimization("approx", {"dct_downscale"}).apply_to_planner(planner) is planner


def test_disabling_sparse_decode_plans_whole_base_images_with_identical_draws(tmp_path):
    planner, _ = _planner(tmp_path)
    full = resolve_optimization(disable={"sparse_decode"}).apply_to_planner(planner)
    assert full.full_decode and not planner.full_decode
    a = planner.plan(np.random.default_rng(3), 6)
    b = full.plan(np.random.default_rng(3), 6)
    np.testing.assert_array_equal(a.record, b.record)
    np.testing.assert_array_equal(a.params[0]["box"], b.params[0]["box"])
    assert len(b.units.ids) > len(a.units.ids)


# --------------------------------------------------------------------------------------------------------------
# PlanLoader (codec-plan mode)
# --------------------------------------------------------------------------------------------------------------
def _batches(loader):
    return list(loader)


def test_plan_loader_defaults_to_exact_and_matches_the_reference(tmp_path):
    planner, source = _planner(tmp_path)
    exact = PlanLoader(planner, source, batch_size=4, seed=5)
    assert exact.optimization == Optimization("exact") and not exact.reference and exact.fused_views
    ref = PlanLoader(planner, source, batch_size=4, seed=5, optimize="off")
    assert ref.reference and not ref.fused_views and ref.optimization.off
    assert PlanLoader(planner, source, batch_size=4, seed=5, reference=True).reference
    for a, b in zip(_batches(exact), _batches(ref)):
        assert torch.equal(a["record"], b["record"])
        assert torch.allclose(a["image"], b["image"], atol=0.1)


def test_plan_loader_approx_decodes_at_reduced_dct_scale(tmp_path):
    planner, source = _planner(tmp_path)
    approx = PlanLoader(planner, source, batch_size=4, seed=5, optimize="approx")
    assert approx.planner.codec.dct_scale == "auto" and planner.codec.dct_scale == "1/1"
    assert approx.decode_fast.effective_dct_scale == "auto"
    off = PlanLoader(planner, source, batch_size=4, seed=5, optimize="approx", disable={"dct_downscale"})
    assert off.planner.codec.dct_scale == "1/1"
    batches = _batches(approx)
    assert len(batches) == 5 and batches[0]["image"].shape == (4, 3, 32, 32)


def test_plan_loader_disable_fused_views_keeps_fast_decode_but_runs_the_reference_chain(tmp_path):
    planner, source = _planner(tmp_path)
    loader = PlanLoader(planner, source, batch_size=4, seed=5, disable={"fused_views"})
    assert not loader.fused_views and not loader.reference
    assert loader.decode_fast is not None and loader.decode_fast.matched
    assert loader.view_fast is None or not loader.view_fast.matched
    fused = PlanLoader(planner, source, batch_size=4, seed=5)
    for a, b in zip(_batches(loader), _batches(fused)):
        assert torch.equal(a["record"], b["record"])
        assert torch.allclose(a["image"], b["image"], atol=0.1)


def test_plan_loader_disable_sparse_decode_changes_the_plan_not_the_pixels_beyond_float_rounding(tmp_path):
    planner, source = _planner(tmp_path)
    full = PlanLoader(planner, source, batch_size=4, seed=5, disable={"sparse_decode"})
    assert full.planner.full_decode
    for a, b in zip(_batches(full), _batches(PlanLoader(planner, source, batch_size=4, seed=5))):
        assert torch.allclose(a["image"], b["image"], atol=1e-4)


def test_plan_loader_rejects_bad_optimize_arguments(tmp_path):
    planner, source = _planner(tmp_path)
    with pytest.raises(ValueError, match="optimize must be one of"):
        PlanLoader(planner, source, 2, optimize=True)
    with pytest.raises(ValueError, match="unknown disable rule"):
        PlanLoader(planner, source, 2, disable={"nope"})
    with pytest.raises(ValueError, match="conflicts"):
        PlanLoader(planner, source, 2, optimize="approx", reference=True)


def test_cuda_loader_with_fused_views_disabled_produces_whole_batches_in_workers(tmp_path, fake_cuda):  # noqa: F811
    planner, source = _planner(tmp_path)
    exact = PlanLoader(planner, source, batch_size=4, seed=5, device="cuda", workers=0, pin_memory=False)
    off = PlanLoader(
        planner, source, batch_size=4, seed=5, device="cuda", workers=0, pin_memory=False, disable={"fused_views"}
    )
    assert exact.codec_stage == "bytes" and off.codec_stage == "ready"
    for a, b in zip(_batches(off), _batches(exact)):
        assert torch.allclose(a["image"], b["image"], atol=0.1)


# --------------------------------------------------------------------------------------------------------------
# ds.loader (dataset mode)
# --------------------------------------------------------------------------------------------------------------
def test_dataset_loader_optimize_off_is_reference_and_matches_it(tmp_path):
    ds = _image_ds(tmp_path, n=12)
    kw = {"transforms": _fused_tf(), "shuffle": True, "seed": 4}
    off = ds.loader(4, optimize="off", **kw)
    assert off.reference and off.optimization.off and off._dataset_spec.reference
    for a, b in zip(off, ds.loader(4, reference=True, **kw)):
        _same(a, b, atol=0)
    default = ds.loader(4, **kw)
    assert not default.reference and default.optimization == Optimization("exact")


def test_dataset_loader_disable_fused_views_runs_the_reference_chain(tmp_path):
    ds = _image_ds(tmp_path, n=12)
    kw = {"transforms": _fused_tf(), "shuffle": True, "seed": 4}
    loader = ds.loader(4, disable={"fused_views"}, **kw)
    assert loader._dataset_spec.reference and loader._dataset_spec.compiled is None
    for a, b in zip(loader, ds.loader(4, reference=True, **kw)):
        _same(a, b, atol=0)


def test_dataset_loader_approx_and_disable_set_the_contrast_pivot(tmp_path):
    ds = _image_ds(tmp_path, n=12, size=32)
    tf = T.Compose(
        T.RandomResizedCrop(16), T.ColorJitter(0.2, 0.4, 0.2), T.Normalize(), T.PatchMask(8, keep_ratio=0.5)
    )
    assert _pivots(ds.loader(4, transforms=tf)._dataset_spec.transform) == ["image"]
    assert _pivots(ds.loader(4, transforms=tf, optimize="approx")._dataset_spec.transform) == ["view"]
    both = ds.loader(4, transforms=tf, optimize="approx", disable={"sparse_contrast_pivot"})
    assert _pivots(both._dataset_spec.transform) == ["image"]
    with pytest.raises(ValueError, match="optimize must be one of"):
        ds.loader(4, transforms=tf, optimize="fastest")
