"""Unit tests for the two-site ``FAST`` registry (``stable_datasets.transforms.kernels.registry``)."""

from __future__ import annotations

import pytest

from stable_datasets.transforms import (
    ColorJitter,
    Compose,
    Flip,
    GaussianBlur,
    Grayscale,
    MultiView,
    Normalize,
    PatchMask,
    RandomResizedCrop,
    Solarize,
)
from stable_datasets.transforms.kernels.registry import FAST, register_fast, select_fast
from stable_datasets.transforms.kernels.views import match_view_plan, select_view_fast


def view_signature(transform, *, modality):
    plan = match_view_plan(transform, modality=modality)
    return ("unmatched",) if plan is None or plan.signature is None else tuple(plan.signature)


def test_reference_mode_cleanly_bypasses_fast():
    sel_fast = select_fast("decode", "jpeg-restart", ("regions", "1/1"), "cpu", reference=False)
    assert sel_fast.matched
    assert sel_fast.entry is not None
    assert sel_fast.name == "jpeg_restart.cpu_canvas"
    assert sel_fast.fallback_reason is None
    assert "FAST[jpeg_restart.cpu_canvas]" in sel_fast.summary()

    sel_ref = select_fast("decode", "jpeg-restart", ("regions", "1/1"), "cpu", reference=True)
    assert not sel_ref.matched
    assert sel_ref.entry is None
    assert sel_ref.name is None
    assert sel_ref.fallback_reason == "reference=True"
    assert "reference" in sel_ref.summary()
    assert "reference=True" in sel_ref.summary()


def test_missing_and_unavailable_entries_report_fallback_reason():
    missing = select_fast("decode", "chunks", ("regions",), "cpu", reference=False)
    assert not missing.matched
    assert missing.fallback_reason is not None
    assert "no FAST entry" in missing.fallback_reason

    key = ("decode", "test-unavail", ("sig",), "cpu")
    try:
        register_fast(
            "decode",
            "test-unavail",
            ("sig",),
            "cpu",
            name="test.unavailable",
            fn=lambda *a: None,
            available=lambda: False,
        )
        sel = select_fast("decode", "test-unavail", ("sig",), "cpu", reference=False)
        assert not sel.matched
        assert sel.fallback_reason is not None
        assert "unavailable" in sel.fallback_reason
    finally:
        FAST.pop(key, None)


def test_extensibility_for_site2_view_and_audio_1d_entries():
    view_key = ("view", "jpeg-restart", ("img2d.dense_ssl",), "cpu")
    audio_key = ("view", "raw-1d", ("audio.waveform_to_mel",), "cpu")
    try:

        @register_fast("view", "jpeg-restart", ("img2d.dense_ssl",), "cpu", name="test.img2d_dense_ssl")
        def _fake_view(x):
            return x

        register_fast(
            "view",
            "raw-1d",
            ("audio.waveform_to_mel",),
            "cpu",
            name="test.audio_mel",
            fn=lambda x: x,
        )

        # Duplicate registration without overwrite fails cleanly.
        with pytest.raises(ValueError, match="already registered"):
            register_fast("view", "raw-1d", ("audio.waveform_to_mel",), "cpu", name="dup", fn=lambda x: x)

        sel_v = select_fast("view", "jpeg-restart", ("img2d.dense_ssl",), "cpu")
        sel_a = select_fast("view", "raw-1d", ("audio.waveform_to_mel",), "cpu")
        assert sel_v.matched and sel_v.name == "test.img2d_dense_ssl"
        assert sel_a.matched and sel_a.name == "test.audio_mel"

        # reference=True still bypasses view-stage entries cleanly.
        assert not select_fast("view", "raw-1d", ("audio.waveform_to_mel",), "cpu", reference=True).matched
    finally:
        FAST.pop(view_key, None)
        FAST.pop(audio_key, None)


def test_view_signature_and_select_view_fast_matching():
    dense_ssl = Compose(
        Flip(p=0.5),
        RandomResizedCrop(64),
        ColorJitter(0.4, 0.4, 0.2, 0.1, p=0.8),
        Grayscale(p=0.2),
        Solarize(0.5, p=0.2),
        GaussianBlur(23, p=0.5),
        Normalize(),
    )
    assert view_signature(dense_ssl, modality="img2d") == ("img2d.dense_ssl",)
    assert view_signature(dense_ssl, modality="video") == ("video.dense_clips",)

    sparse_exact = Compose(
        RandomResizedCrop(64),
        ColorJitter(0.4, 0.4, 0.2, 0.0, p=0.8),
        Normalize(),
        PatchMask(patch_size=16, keep_ratio=0.25),
    )
    assert view_signature(sparse_exact, modality="img2d") == ("img2d.sparse_patches", "image")
    assert view_signature(sparse_exact, modality="video") == ("video.sparse_patches", "image")

    sparse_c2 = Compose(
        RandomResizedCrop(64),
        ColorJitter(0.4, 0.4, 0.2, 0.0, p=0.8, contrast_pivot="view"),
        Normalize(),
        PatchMask(patch_size=16, keep_ratio=0.25),
    )
    assert view_signature(sparse_c2, modality="img2d") == ("img2d.sparse_patches", "view")
    assert view_signature(sparse_c2, modality="video") == ("video.sparse_patches", "view")

    paired = Compose(
        RandomResizedCrop(64, source=["image", "mask"], interpolation={"mask": "nearest"}),
        Flip(p=0.5, source=["image", "mask"]),
        ColorJitter(0.4, 0.4, 0.2, 0.0, source="image"),
        Normalize(source="image"),
    )
    assert view_signature(paired, modality="img2d") == ("img2d.paired_spatial",)

    mv = MultiView(
        {
            "global": Compose(
                RandomResizedCrop(64, source="video"),
                ColorJitter(0.4, 0.4, 0.2, 0.0, contrast_pivot="view", source="video"),
                Normalize(source="video"),
                PatchMask(patch_size=16, keep_ratio=0.25, source="video"),
            ),
            "local": Compose(RandomResizedCrop(32, source="video"), Flip(source="video"), Normalize(source="video")),
        }
    )
    top_sel, branch_sels, plan = select_view_fast(mv, device="cpu", modality="video", reference=False)
    assert top_sel is not None
    assert plan is not None and plan.matched_all
    assert len(branch_sels) == 2
    assert all(bsel.matched for _, bsel in branch_sels)
    assert branch_sels[0][1].signature == ("video.sparse_patches", "view")
    assert branch_sels[1][1].signature == ("video.dense_clips",)

    # reference=True cleanly bypasses view-stage FAST
    top_ref, branch_refs, _ = select_view_fast(mv, device="cpu", modality="video", reference=True)
    assert top_ref is not None and not top_ref.matched and top_ref.fallback_reason == "reference=True"
    assert all(not bsel.matched and bsel.fallback_reason == "reference=True" for _, bsel in branch_refs)
