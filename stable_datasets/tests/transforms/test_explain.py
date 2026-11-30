"""Tests for FusionBreakWarning and static explain()."""

import warnings

import numpy as np
import pytest

import stable_datasets.transforms as T


class _UnmarkedCustomOp(T.Op):
    def apply(self, x, params, i, origin=None, *, key=None, interpolation=None):
        return x


class _SilencedCustomOp(T.Op):
    opaque = True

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

    # 3. Sparse PatchMask LeVJEPA MultiView (C2 view-level contrast pivot enables sparse-only decode)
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


def test_unrecognized_ops_emit_fusion_break_warning_and_opaque_silences_it():
    # Raw Python callable emits FusionBreakWarning on explain() and compile().
    tf_raw = T.Compose(T.RandomResizedCrop(64), lambda x: x * 2.0, T.Normalize())
    with pytest.warns(T.FusionBreakWarning, match="Opaque"):
        rep_raw = tf_raw.explain()
    assert rep_raw.has_fusion_breaks is True
    assert len(rep_raw.warnings_emitted) == 1
    assert rep_raw.branches[0].fusion_breaks[0].silenced is False

    with pytest.warns(T.FusionBreakWarning, match="Opaque"):
        tf_raw.compile()

    # Custom Op subclass without opaque=True also emits FusionBreakWarning.
    tf_custom = T.Compose(_UnmarkedCustomOp(), T.RandomCrop(32))
    with pytest.warns(T.FusionBreakWarning, match="opaque=True"):
        rep_custom = tf_custom.explain()
    assert rep_custom.partial_decode is False
    assert rep_custom.has_fusion_breaks is True

    # Wrapping in Opaque(fn) silences the warning while still recording the break in explain().
    tf_opaque = T.Compose(T.Opaque(lambda x: x * 2.0, name="scale2x"), T.RandomCrop(32))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        rep_op = tf_opaque.explain()
        tf_opaque.compile()
    assert not [w for w in caught if issubclass(w.category, T.FusionBreakWarning)]
    assert rep_op.partial_decode is False
    assert rep_op.has_fusion_breaks is True
    assert rep_op.branches[0].fusion_breaks[0].silenced is True
    assert len(rep_op.warnings_emitted) == 0
    assert "silenced (Opaque)" in str(rep_op)

    # Custom Op with opaque=True also silences the warning.
    tf_silenced = T.Compose(_SilencedCustomOp(), T.RandomCrop(32))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        rep_sil = tf_silenced.explain()
    assert not [w for w in caught if issubclass(w.category, T.FusionBreakWarning)]
    assert rep_sil.branches[0].fusion_breaks[0].silenced is True

    # Opaque executes cleanly as an op and forces whole-input regions.
    out = tf_opaque({"image": np.ones((3, 64, 64), dtype=np.float32)}, rng=np.random.default_rng(0))
    assert out["image"].shape == (3, 32, 32)
    assert np.all(out["image"] == 2.0)
