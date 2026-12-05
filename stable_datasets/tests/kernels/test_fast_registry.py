"""Unit tests for the two-site ``FAST`` registry (``stable_datasets.transforms.kernels.registry``)."""

from __future__ import annotations

import pytest

from stable_datasets.codecs import Chunks, RestartJpeg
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
from stable_datasets.transforms.kernels.registry import (
    FAST,
    SITES,
    FastEntry,
    decode_signature,
    list_fast,
    lookup_fast,
    normalize_device,
    register_fast,
    select_fast,
    unregister_fast,
    view_signature,
)
from stable_datasets.transforms.kernels.views import select_view_fast


def test_two_fixed_sites_enforced():
    assert SITES == ("decode", "view")
    for bad_stage in ("collate", "io", "transform", "fuse", ""):
        with pytest.raises(ValueError, match="FAST stage"):
            register_fast(bad_stage, "jpeg-restart", ("test",), "cpu", name="bad", fn=lambda *a: None)
        with pytest.raises(ValueError, match="FAST stage"):
            lookup_fast(bad_stage, "jpeg-restart", ("test",), "cpu")
        with pytest.raises(ValueError, match="FAST stage"):
            select_fast(bad_stage, "jpeg-restart", ("test",), "cpu")
        with pytest.raises(ValueError, match="FAST stage"):
            list_fast(stage=bad_stage)


def test_builtin_jpeg_decode_entries_registered_with_exact_keys():
    entries = list_fast(stage="decode", codec="jpeg-restart")
    names = {e.name for e in entries}
    expected_scales = ("1/1", "1/2", "1/4", "1/8", "auto")
    for scale in expected_scales:
        cpu_entry = lookup_fast("decode", "jpeg-restart", ("regions", scale), "cpu")
        gpu_entry = lookup_fast("decode", "jpeg-restart", ("regions", scale), "cuda")
        assert isinstance(cpu_entry, FastEntry)
        assert isinstance(gpu_entry, FastEntry)
        assert cpu_entry.key == ("decode", "jpeg-restart", ("regions", scale), "cpu")
        assert gpu_entry.key == ("decode", "jpeg-restart", ("regions", scale), "cuda")
        assert FAST[cpu_entry.key] is cpu_entry
        assert FAST[gpu_entry.key] is gpu_entry
        assert cpu_entry.approximate == (scale != "1/1")
        assert gpu_entry.approximate == (scale != "1/1")
        assert cpu_entry.name in names and gpu_entry.name in names


def test_device_normalization():
    assert normalize_device("cpu") == "cpu"
    assert normalize_device("CPU") == "cpu"
    assert normalize_device(None) == "cpu"
    assert normalize_device("cuda") == "cuda"
    assert normalize_device("cuda:0") == "cuda"
    assert normalize_device("cuda:3") == "cuda"
    assert normalize_device("jax") == "jax"

    torch = pytest.importorskip("torch")
    assert normalize_device(torch.device("cpu")) == "cpu"
    assert normalize_device(torch.device("cuda", 1)) == "cuda"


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
        unregister_fast(*key)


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
            description="Audio waveform to log-mel (M2.3 hook)",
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
        unregister_fast(*view_key)
        unregister_fast(*audio_key)


def test_decode_signature_for_codecs():
    assert decode_signature(RestartJpeg()) == ("regions", "1/1")
    assert decode_signature(RestartJpeg(dct_scale="1/2")) == ("regions", "1/2")
    assert decode_signature(RestartJpeg(dct_scale="1/4")) == ("regions", "1/4")
    assert decode_signature(RestartJpeg(dct_scale="1/8")) == ("regions", "1/8")
    assert decode_signature(RestartJpeg(dct_scale="auto")) == ("regions", "auto")
    assert decode_signature(Chunks()) == ("regions",)


def test_builtin_site2_view_entries_registered_with_exact_keys():
    expected = [
        ("img2d", ("img2d.dense_ssl",), False),
        ("img2d", ("img2d.sparse_patches", "image"), False),
        ("img2d", ("img2d.sparse_patches", "view"), True),
        ("img2d", ("img2d.paired_spatial",), False),
        ("video", ("video.dense_clips",), False),
        ("video", ("video.sparse_patches", "image"), False),
        ("video", ("video.sparse_patches", "view"), True),
    ]
    for codec, sig, is_approx in expected:
        cpu_entry = lookup_fast("view", codec, sig, "cpu")
        gpu_entry = lookup_fast("view", codec, sig, "cuda")
        assert isinstance(cpu_entry, FastEntry)
        assert isinstance(gpu_entry, FastEntry)
        assert cpu_entry.key == ("view", codec, sig, "cpu")
        assert gpu_entry.key == ("view", codec, sig, "cuda")
        assert FAST[cpu_entry.key] is cpu_entry
        assert FAST[gpu_entry.key] is gpu_entry
        assert cpu_entry.approximate is is_approx
        assert gpu_entry.approximate is is_approx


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


def test_register_fast_carries_an_optional_prepare_hook():
    def prepare(plan, planner, buf, piece_start):
        return ("prepared", plan)

    try:
        entry = register_fast(
            "decode", "x-codec", ("sig",), "cpu", name="x.cpu", fn=lambda *a, **k: None, prepare=prepare
        )
        assert entry.prepare is prepare
        plain = register_fast("decode", "x-codec", ("plain",), "cpu", name="y.cpu", fn=lambda *a, **k: None)
        assert plain.prepare is None
    finally:
        unregister_fast("decode", "x-codec", ("sig",), "cpu")
        unregister_fast("decode", "x-codec", ("plain",), "cpu")


def test_builtin_jpeg_decode_entries_have_a_cpu_prepare_hook_on_both_devices():
    for scale in ("1/1", "1/2", "1/4", "1/8", "auto"):
        for device in ("cpu", "cuda"):
            entry = lookup_fast("decode", "jpeg-restart", ("regions", scale), device)
            assert entry is not None and callable(entry.prepare), (scale, device)
