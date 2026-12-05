"""Tests for FusionBreakWarning and static explain()."""

import warnings

import numpy as np
import pytest

import stable_datasets.transforms as T


class _UnmarkedCustomOp(T.Op):
    def apply(self, x, params, i, origin=None, *, key=None, interpolation=None):
        return x


def test_explain_clean_pipelines_emit_no_warnings():
    # 1. Standard SSL Compose
    ssl = T.Compose(
        T.RandomResizedCrop(224, scale=(0.08, 1.0)),
        T.Flip(p=0.5),
        T.ColorJitter(0.4, 0.4, 0.2, 0.1, p=0.8),
        T.Grayscale(p=0.2),
        T.GaussianBlur(23, sigma=(0.1, 2.0), p=0.5),
        T.Normalize(),
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        rep = ssl.explain()
    assert not [w for w in caught if issubclass(w.category, T.FusionBreakWarning)]
    assert rep.partial_decode is True
    assert rep.sparse_patches is False
    assert rep.has_fusion_breaks is False
    assert rep.branches[0].decode_site.startswith("partial_crop")
    assert "view_frames" in rep.branches[0].view_site
    assert "Transform Plan" in str(rep)

    # 2. Flip -> RRC commutation
    commuted = T.Compose(T.Flip(p=0.5), T.RandomResizedCrop(224), T.Normalize())
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        rep_c = commuted.explain()
    assert not caught
    assert rep_c.partial_decode is True
    assert "Flip -> RandomResizedCrop" in rep_c.branches[0].decode_site

    # 3. Sparse PatchMask LeVJEPA MultiView (the view-level contrast pivot enables sparse-only decode)
    levjepa = T.MultiView(
        {
            "global": T.Compose(
                T.RandomResizedCrop(224, scale=(0.4, 1.0), source="video"),
                T.Flip(p=0.5, source="video"),
                T.ColorJitter(0.4, 0.4, 0.2, 0.1, p=0.8, contrast_pivot="view", source="video"),
                T.Normalize(source="video"),
                T.PatchMask(patch_size=16, keep_ratio=0.25, source="video", target="patches", mask_target="patch_idx"),
            ),
            "local": T.Compose(
                T.RandomResizedCrop(96, scale=(0.08, 0.4), source="video"),
                T.Flip(source="video"),
                T.Normalize(source="video"),
            ),
        }
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        rep_lj = levjepa.explain()
    assert not caught
    assert rep_lj.union_decode is True
    assert rep_lj.sparse_patches is True
    assert rep_lj.branches[0].sparse_patches is True
    assert rep_lj.branches[0].view_site == "view_patches"
    assert rep_lj.branches[0].contrast_pivot == "view"
    assert rep_lj.branches[0].fast_view_signature == ("video.sparse_patches", "view")
    assert rep_lj.branches[1].sparse_patches is False
    assert rep_lj.branches[1].view_site == "view_frames"
    assert rep_lj.branches[1].fast_view_signature == ("video.dense_clips",)
    assert rep_lj.slot_count >= 4

    # Default ColorJitter (contrast_pivot="image") keeps exact full-crop decode before sparse gather
    exact_sparse = T.Compose(
        T.RandomResizedCrop(224, scale=(0.4, 1.0), source="video"),
        T.Flip(p=0.5, source="video"),
        T.ColorJitter(0.4, 0.4, 0.2, 0.1, p=0.8, source="video"),
        T.Normalize(source="video"),
        T.PatchMask(patch_size=16, keep_ratio=0.25, source="video", target="patches", mask_target="patch_idx"),
    )
    rep_exact = exact_sparse.explain()
    assert rep_exact.sparse_patches is False
    assert rep_exact.partial_decode is True
    assert rep_exact.branches[0].view_site == "view_patches"
    assert rep_exact.branches[0].contrast_pivot == "image"
    assert rep_exact.branches[0].fast_view_signature == ("video.sparse_patches", "image")


def test_unrecognized_callables_emit_fusion_break_warning_and_flag_silences_it():
    # Plain callable emits FusionBreakWarning on explain() and compile().
    tf_raw = T.Compose(T.RandomResizedCrop(64), lambda x: x * 2.0, T.Normalize())
    with pytest.warns(T.FusionBreakWarning, match="warn_fusion_breaks=False"):
        rep_raw = tf_raw.explain()
    assert rep_raw.has_fusion_breaks is True
    assert len(rep_raw.warnings_emitted) == 1
    assert rep_raw.branches[0].fusion_breaks[0].silenced is False

    # compile() reports each break once per pipeline: not again after explain() already did.
    with warnings.catch_warnings():
        warnings.simplefilter("error", T.FusionBreakWarning)
        tf_raw.compile()
    with pytest.warns(T.FusionBreakWarning, match="warn_fusion_breaks=False"):
        T.Compose(T.RandomResizedCrop(64), lambda x: x * 2.0, T.Normalize()).compile()

    # Custom Op subclass is also an unrecognized fusion break.
    tf_custom = T.Compose(_UnmarkedCustomOp(), T.RandomCrop(32))
    with pytest.warns(T.FusionBreakWarning, match="_UnmarkedCustomOp"):
        rep_custom = tf_custom.explain()
    assert rep_custom.partial_decode is False
    assert rep_custom.has_fusion_breaks is True

    # warn_fusion_breaks=False silences the warning while still recording the break in explain().
    tf_quiet = T.Compose(lambda x: x * 2.0, T.RandomCrop(32), warn_fusion_breaks=False)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        rep_q = tf_quiet.explain()
        tf_quiet.compile()
        out = tf_quiet({"image": np.ones((3, 64, 64), dtype=np.float32)}, rng=np.random.default_rng(0))
    assert not [w for w in caught if issubclass(w.category, T.FusionBreakWarning)]
    assert rep_q.partial_decode is False
    assert rep_q.has_fusion_breaks is True
    assert rep_q.branches[0].fusion_breaks[0].silenced is True
    assert len(rep_q.warnings_emitted) == 0
    assert "silenced (warn_fusion_breaks=False)" in str(rep_q)

    # Plain callables execute cleanly as ops and force whole-input regions.
    assert out["image"].shape == (3, 32, 32)
    assert np.all(out["image"] == 2.0)
