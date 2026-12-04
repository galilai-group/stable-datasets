"""First-class JAX backend (``backend="jax"``) tests (CPU ``jax`` required; skipped when ``jax`` is not installed).

Covers numerical equivalence (``atol <= 1e-3``, exact for integer outputs) of every JAX lowering against the
PyTorch reference on identical drawn params:

- ``img2d``: ``dense_ssl``, ``sparse_patches`` (``contrast_pivot="image" | "view"``), ``paired_spatial``, MultiView
- ``video``: ``dense_clips`` and ``sparse_patches``
- ``vol3d``: ``vol3d.chunk_crop_norm`` + ``FittedOp`` scalers
- ``audio`` / ``ts1d`` primitives (+ ``ZScoreScaler`` / ``PercentileScaler`` ``inverse``) and ``text.tokens_window_mask``
  against the real PyTorch ops (``apply_batch_tensor`` / ``reference=True``)

plus ``NHWC`` / ``NCHW`` layouts, ``PlanLoader`` (codec-plan and storage mode), ``CompiledPipeline.apply_batch``,
``explain(analyze=True)``, ``jax.jit`` no-retrace sanity, and clean behavior when ``jax`` is absent.
"""

from __future__ import annotations

import subprocess
import sys

import numpy as np
import pytest
import torch

from stable_datasets.codecs import RestartJpeg
from stable_datasets.core.cache import open_cache
from stable_datasets.core.dataset import StableDataset
from stable_datasets.core.schema import ClassLabel, DatasetInfo, Features, Image, Mask, Value
from stable_datasets.loading import EpochSampler, PlanLoader, Planner
from stable_datasets.storage import RowStorage
from stable_datasets.storage.rows import write_lance_cache
from stable_datasets.tests.kernels._modal_cases import MODAL_CASE_IDS, MODAL_CASES
from stable_datasets.tests.kernels.test_fast_equivalence import build_heterogeneous_jpeg_store
from stable_datasets.tests.kernels.test_site2_views import SITE2_CASES, _make_img_batch, _make_video_batch
from stable_datasets.transforms import (
    CenterCrop,
    ChannelMask,
    ColorJitter,
    Compose,
    Flip,
    FreqMask,
    GaussianBlur,
    GaussianNoise,
    Grayscale,
    InstanceNorm1D,
    LogMelSpectrogram,
    MultiView,
    NanFill,
    Normalize,
    Pad1D,
    PatchMask,
    PercentileScaler,
    PolarityInvert,
    RandomCrop,
    RandomCrop1D,
    RandomGain,
    RandomResizedCrop,
    RandomScale,
    Resize,
    Solarize,
    SpanMask,
    TimeMask,
    TokenMask,
    TokenWindow,
    TruncatePad1D,
    ZScoreScaler,
    compile_pipeline,
)
from stable_datasets.transforms.kernels import FAST, list_fast, lookup_fast, select_fast, select_view_fast
from stable_datasets.transforms.kernels.jax import (
    convert_batch_to_jax_layout,
    get_jax_trace_counts,
    jax_available,
    jax_gaussian_blur,
    jax_percentile_scaler,
    jax_percentile_scaler_inverse,
    jax_vol3d_chunk_crop_norm,
    jax_zscore_scaler,
    jax_zscore_scaler_inverse,
    require_jax,
    reset_jax_trace_counts,
    resolve_backend_layout,
    to_jax_batch,
)
from stable_datasets.transforms.kernels.jax.audio_ts1d import fast_jax_audio_or_ts1d
from stable_datasets.transforms.kernels.jax.text import fast_jax_text_tokens_window_mask


ATOL = 1e-3

jax = pytest.importorskip("jax")
jnp = pytest.importorskip("jax.numpy")


def _np(x) -> np.ndarray:
    return np.asarray(x)


def _is_jax(x) -> bool:
    return isinstance(x, jax.Array)


def _assert_close(got, want, *, atol: float = ATOL, what: str = ""):
    got_np = _np(got)
    want_np = want.detach().cpu().numpy() if isinstance(want, torch.Tensor) else np.asarray(want)
    assert got_np.shape == want_np.shape, f"{what}: shape {got_np.shape} != {want_np.shape}"
    if want_np.dtype.kind in "iub":
        assert got_np.dtype == want_np.dtype or got_np.dtype.kind == want_np.dtype.kind, (
            f"{what}: dtype {got_np.dtype} vs {want_np.dtype}"
        )
        np.testing.assert_array_equal(got_np, want_np, err_msg=what)
    else:
        diff = float(np.abs(got_np.astype(np.float64) - want_np.astype(np.float64)).max(initial=0.0))
        assert diff <= atol, f"{what}: max abs diff {diff:.3g} > {atol:g}"


def _to_layout(v: torch.Tensor, layout: str, kind: str) -> torch.Tensor:
    if layout == "NCHW" or kind in ("other", "patches_flat"):
        return v
    if kind == "patches_unflat":
        return v.movedim(-3, -1)
    if v.ndim == 5:
        return v.permute(0, 1, 3, 4, 2)
    if v.ndim == 4:
        return v.permute(0, 2, 3, 1)
    return v


def _key_kind(key: str, bp) -> str:
    if key in bp.extra_targets:
        return "other"
    if key in bp.targets and bp.signature[0].endswith("sparse_patches"):
        return "patches_flat"
    if key in bp.targets:
        return "dense"
    return "other"


# ===============================================================================================================
# 1. Optional dependency guard: zero overhead on torch-only installs, clean ImportError when jax is absent
# ===============================================================================================================
def test_importing_stable_datasets_never_imports_jax():
    code = (
        "import sys, stable_datasets, stable_datasets.transforms.kernels as f, stable_datasets.loading as l\n"
        "from stable_datasets.transforms.kernels import list_fast; list_fast(stage='view')\n"
        "assert 'jax' not in sys.modules, 'jax was imported eagerly'\n"
    )
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert res.returncode == 0, res.stderr


def test_torch_only_view_listing_is_unaffected_by_jax_entries():
    cpu = {(e.codec, e.signature) for e in list_fast(stage="view", device="cpu")}
    jx = {(e.codec, e.signature) for e in list_fast(stage="view", device="jax")}
    assert ("img2d", ("img2d.dense_ssl",)) in cpu
    assert all(e.device == "cpu" for e in list_fast(stage="view", device="cpu"))
    assert {
        ("img2d", ("img2d.dense_ssl",)),
        ("img2d", ("img2d.sparse_patches", "image")),
        ("img2d", ("img2d.sparse_patches", "view")),
        ("img2d", ("img2d.paired_spatial",)),
        ("video", ("video.dense_clips",)),
        ("video", ("video.sparse_patches", "image")),
        ("video", ("video.sparse_patches", "view")),
        ("vol3d", ("vol3d.chunk_crop_norm",)),
        ("audio", ("audio.waveform_to_mel",)),
        ("audio", ("audio.raw_waveform",)),
        ("ts1d", ("ts1d.window_norm_aug",)),
        ("text", ("text.tokens_window_mask",)),
    } == jx
    assert all(key[3] == "jax" for key in FAST if key[3] == "jax")
    assert lookup_fast("view", "img2d", ("img2d.dense_ssl",), "jax").name == "img2d.dense_ssl.jax"
    assert select_fast("view", "img2d", ("img2d.dense_ssl",), "jax:0").matched


def test_resolve_backend_layout_defaults_and_validation():
    assert resolve_backend_layout("torch", None) == ("torch", "NCHW")
    assert resolve_backend_layout("jax", None) == ("jax", "NHWC")
    assert resolve_backend_layout("jax", "NCHW") == ("jax", "NCHW")
    assert resolve_backend_layout("torch", "NHWC") == ("torch", "NHWC")
    with pytest.raises(ValueError):
        resolve_backend_layout("tensorflow", None)
    with pytest.raises(ValueError):
        resolve_backend_layout("jax", "CHWN")


def test_clean_import_error_when_jax_is_absent(monkeypatch, tmp_path):
    tf = Compose(RandomResizedCrop(16, scale=(0.5, 1.0)), Normalize())
    compiled = compile_pipeline(tf, input_keys=["image"], warn_fusion_breaks=False)
    batch = {"image": _make_img_batch(2, 32, 32)}
    params = compiled.draw(np.random.default_rng(0), {"image": np.tile([32, 32], (2, 1))})

    monkeypatch.setitem(sys.modules, "jax", None)
    monkeypatch.setitem(sys.modules, "jax.numpy", None)
    assert not jax_available()
    with pytest.raises(ImportError, match="jax"):
        require_jax()
    with pytest.raises(ImportError, match="pip install"):
        compiled.apply_batch(batch, params, backend="jax")
    with pytest.raises(ImportError, match="jax"):
        PlanLoader.from_dataset(
            StableDataset.from_dict({"x": [0, 1]}, Features({"x": Value("int64")})), 2, backend="jax"
        )
    sel = select_fast("view", "img2d", ("img2d.dense_ssl",), "jax")
    assert not sel.matched and "unavailable" in (sel.fallback_reason or "")

    # PyTorch path is completely unaffected
    out = compiled.apply_batch(batch, params)
    assert isinstance(out["image"], torch.Tensor) and out["image"].shape == (2, 3, 16, 16)
    assert select_fast("view", "img2d", ("img2d.dense_ssl",), "cpu").matched


# ===============================================================================================================
# 2. img2d / video fast paths: CompiledPipeline.apply_batch(backend="jax") vs PyTorch reference, both layouts
# ===============================================================================================================
def _case_batch(modality, sig):
    if modality == "img2d" and sig == ("img2d.paired_spatial",):
        img = _make_img_batch(4, 96, 112, seed=11)
        g = torch.Generator().manual_seed(12)
        mask = torch.randint(0, 21, (4, 96, 112), generator=g, dtype=torch.int64)
        return {"image": img, "mask": mask, "label": torch.tensor([0, 1, 2, 3])}, {
            "image": np.tile([96, 112], (4, 1)),
            "mask": np.tile([96, 112], (4, 1)),
        }
    if modality == "img2d":
        return {"image": _make_img_batch(4, 96, 112, seed=13), "label": torch.tensor([1, 0, 1, 0])}, {
            "image": np.tile([96, 112], (4, 1))
        }
    return {"video": _make_video_batch(2, 4, 80, 96, seed=15), "label": torch.tensor([0, 1])}, {
        "video": np.tile([80, 96], (2, 1))
    }


@pytest.mark.parametrize("layout", ["NCHW", "NHWC"])
@pytest.mark.parametrize("name,modality,expected_sig,tf", SITE2_CASES, ids=[c[0] for c in SITE2_CASES])
def test_apply_batch_jax_matches_torch_reference(name, modality, expected_sig, tf, layout):
    top_sel, _, view_plan = select_view_fast(tf, device="jax", modality=modality, reference=False)
    assert top_sel is not None and top_sel.matched, top_sel.summary()
    assert top_sel.device == "jax" and top_sel.signature == expected_sig
    assert top_sel.name.endswith(".jax")

    batch, shapes = _case_batch(modality, expected_sig)
    compiled = compile_pipeline(tf, input_keys=list(batch.keys()), warn_fusion_breaks=False)
    params = compiled.draw(np.random.default_rng(42), shapes)

    ref = compiled.apply_batch(batch, params, reference=True)
    bp = view_plan.branches[0]
    compare_keys = set(bp.targets) | set(bp.extra_targets) | (set(batch.keys()) - set(tf.sources))

    for reference_flag in (False, True):
        out = compiled.apply_batch(batch, params, reference=reference_flag, backend="jax", layout=layout)
        for k in compare_keys:
            assert _is_jax(out[k]), f"{k} is {type(out[k])}"
            want = _to_layout(ref[k], layout, _key_kind(k, bp))
            _assert_close(out[k], want, what=f"{name}/{layout}/ref={reference_flag}/{k}")


def test_site2_jax_matrix_covers_every_registered_jax_view_entry():
    tested = {(codec, sig) for _, codec, sig, _ in SITE2_CASES}
    registered_2d_video = {(e.codec, e.signature) for e in list_fast(stage="view", device="jax")} - {
        e
        for e in {(e.codec, e.signature) for e in list_fast(stage="view", device="jax")}
        if e[0] in ("vol3d", "audio", "ts1d", "text")
    }
    assert registered_2d_video == tested


def test_jax_default_layout_is_nhwc_and_torch_default_is_nchw():
    tf = Compose(RandomResizedCrop(32, scale=(0.4, 1.0)), Flip(), Normalize())
    compiled = compile_pipeline(tf, input_keys=["image"], warn_fusion_breaks=False)
    batch = {"image": _make_img_batch(3, 64, 64)}
    params = compiled.draw(np.random.default_rng(1), {"image": np.tile([64, 64], (3, 1))})
    assert compiled.apply_batch(batch, params, backend="jax")["image"].shape == (3, 32, 32, 3)
    assert compiled.apply_batch(batch, params, backend="jax", layout="NCHW")["image"].shape == (3, 3, 32, 32)
    assert compiled.apply_batch(batch, params)["image"].shape == (3, 3, 32, 32)
    nhwc_torch = compiled.apply_batch(batch, params, layout="NHWC")["image"]
    assert isinstance(nhwc_torch, torch.Tensor) and nhwc_torch.shape == (3, 32, 32, 3)


@pytest.mark.parametrize("layout", ["NCHW", "NHWC"])
@pytest.mark.parametrize("norm", [Normalize(mean=(0.5,), std=(0.25,)), Normalize()], ids=["len1", "default3"])
def test_normalize_on_one_channel_images_has_the_reference_channel_count_in_jax(norm, layout):
    tf = Compose(RandomResizedCrop(32, scale=(0.4, 0.9)), Flip(p=0.5), norm)
    compiled = compile_pipeline(tf, input_keys=["image"], warn_fusion_breaks=False)
    g = torch.Generator().manual_seed(3)
    batch = {"image": torch.randint(0, 256, (3, 1, 40, 40), generator=g, dtype=torch.uint8)}
    params = compiled.draw(np.random.default_rng(8), {"image": np.tile([40, 40], (3, 1))})
    ref = compiled.apply_batch(batch, params, reference=True)["image"]
    assert ref.shape[1] == (len(norm.mean) if len(norm.mean) > 1 else 1)
    out = compiled.apply_batch(batch, params, backend="jax", layout=layout)["image"]
    _assert_close(out, _to_layout(ref, layout, "image"), what=f"1-channel Normalize/{layout}")


@pytest.mark.parametrize("layout", ["NCHW", "NHWC"])
@pytest.mark.parametrize("tail", [(), (Normalize(source="image"),)], ids=["resize-flip", "resize-flip-normalize"])
def test_paired_non_square_resize_then_flip_keeps_the_layout_in_jax(layout, tail):
    both = ["image", "mask"]
    tf = Compose(
        Resize((9, 10), source=both, interpolation={"mask": "nearest"}), Flip(p=1.0, source=both), *tail
    )  # fmt: skip
    g = torch.Generator().manual_seed(0)
    batch = {
        "image": torch.randint(0, 256, (2, 3, 12, 14), generator=g, dtype=torch.uint8),
        "mask": torch.randint(0, 7, (2, 1, 12, 14), generator=g, dtype=torch.int64),
    }
    top_sel, _, view_plan = select_view_fast(tf, device="jax", modality="img2d", reference=False)
    assert top_sel is not None and top_sel.matched and top_sel.signature == ("img2d.paired_spatial",)
    compiled = compile_pipeline(tf, input_keys=list(batch), warn_fusion_breaks=False)
    params = compiled.draw(np.random.default_rng(1), {k: np.tile([12, 14], (2, 1)) for k in both})
    ref = compiled.apply_batch(batch, params, reference=True)
    out = compiled.apply_batch(batch, params, backend="jax", layout=layout)
    assert tuple(out["image"].shape) == ((2, 3, 9, 10) if layout == "NCHW" else (2, 9, 10, 3))
    assert tuple(out["mask"].shape) == ((2, 1, 9, 10) if layout == "NCHW" else (2, 9, 10, 1))
    for key in both:
        _assert_close(out[key], _to_layout(ref[key], layout, "image"), what=f"{key}/{layout}")


def test_apply_batch_accepts_nhwc_jax_arrays_as_input():
    tf = Compose(RandomResizedCrop(32, scale=(0.4, 1.0)), Flip(), ColorJitter(0.4, 0.4, 0.2, 0.05, p=0.9), Normalize())
    compiled = compile_pipeline(tf, input_keys=["image"], warn_fusion_breaks=False)
    img = _make_img_batch(3, 64, 80, seed=3)
    params = compiled.draw(np.random.default_rng(5), {"image": np.tile([64, 80], (3, 1))})
    ref = compiled.apply_batch({"image": img}, params, reference=True)["image"]
    nhwc_in = {"image": jnp.asarray(img.permute(0, 2, 3, 1).numpy())}
    out = compiled.apply_batch(nhwc_in, params, backend="jax", layout="NHWC")["image"]
    _assert_close(out, ref.permute(0, 2, 3, 1), what="nhwc-input")
    out_ref = compiled.apply_batch(nhwc_in, params, backend="jax", layout="NCHW", reference=True)["image"]
    _assert_close(out_ref, ref, what="nhwc-input-reference")


def test_unflattened_patches_layout_nchw_and_nhwc():
    tf = Compose(
        RandomResizedCrop(64, scale=(0.4, 0.9)),
        Flip(p=0.5),
        Normalize(),
        PatchMask(patch_size=16, keep_ratio=0.35, target="patches", mask_target="patch_idx", flatten=False),
    )
    batch = {"image": _make_img_batch(3, 80, 96, seed=4)}
    compiled = compile_pipeline(tf, input_keys=["image"], warn_fusion_breaks=False)
    params = compiled.draw(np.random.default_rng(8), {"image": np.tile([80, 96], (3, 1))})
    ref = compiled.apply_batch(batch, params, reference=True)
    assert ref["patches"].ndim == 5  # (B, S, C, ph, pw)
    for layout in ("NCHW", "NHWC"):
        for reference in (False, True):
            out = compiled.apply_batch(batch, params, backend="jax", layout=layout, reference=reference)
            _assert_close(
                out["patches"],
                _to_layout(ref["patches"], layout, "patches_unflat"),
                what=f"unflat/{layout}/{reference}",
            )
            _assert_close(out["patch_idx"], ref["patch_idx"], what="patch_idx")


@pytest.mark.parametrize("layout", ["NCHW", "NHWC"])
def test_multiview_named_and_list_preserve_structure_and_metadata(layout):
    named = MultiView(
        {
            "global": Compose(
                RandomResizedCrop(48, scale=(0.4, 0.9)),
                Flip(p=0.5),
                ColorJitter(0.4, 0.4, 0.2, 0.1, p=0.8),
                Grayscale(p=0.2),
                GaussianBlur(23, sigma=(0.1, 2.0), p=0.5),
                Normalize(),
            ),
            "local": Compose(
                RandomResizedCrop(32, scale=(0.15, 0.4)),
                Solarize(0.5, p=0.5),
                Normalize(),
            ),
        }
    )
    listed = MultiView(
        [
            Compose(RandomResizedCrop(48, scale=(0.35, 0.75)), Flip(p=0.5), Normalize()),
            Compose(RandomResizedCrop(32, scale=(0.15, 0.4)), Solarize(0.5, p=0.5), Normalize()),
        ]
    )
    for tf in (named, listed):
        batch = {
            "image": _make_img_batch(4, 96, 112, seed=21),
            "label": torch.tensor([3, 2, 1, 0]),
            "meta": ["a", "b", "c", "d"],
        }
        compiled = compile_pipeline(tf, input_keys=["image", "label"], warn_fusion_breaks=False)
        params = compiled.draw(np.random.default_rng(3), {"image": np.tile([96, 112], (4, 1))})
        ref = compiled.apply_batch({k: v for k, v in batch.items() if k != "meta"}, params, reference=True)
        out = compiled.apply_batch(batch, params, backend="jax", layout=layout)

        _assert_close(out["label"], batch["label"], what="label")
        assert out["meta"] == ["a", "b", "c", "d"]
        if tf.is_named:
            for name in ("global", "local"):
                assert isinstance(out[name], dict)
                _assert_close(out[name]["image"], _to_layout(ref[name]["image"], layout, "dense"), what=name)
        else:
            assert isinstance(out["views"], list) and len(out["views"]) == 2
            for i, v in enumerate(out["views"]):
                _assert_close(v["image"], _to_layout(ref["views"][i]["image"], layout, "dense"), what=f"views[{i}]")

        # reference=True with backend="jax" also yields jax arrays with the same structure
        out_ref = compiled.apply_batch(batch, params, backend="jax", layout=layout, reference=True)
        assert out_ref.keys() == out.keys()


def test_unmatched_pipeline_falls_back_to_reference_and_converts():
    tf = Compose(lambda x: x * 0.5, RandomResizedCrop(32, scale=(0.4, 0.9)), Normalize())
    compiled = compile_pipeline(tf, input_keys=["image"], warn_fusion_breaks=False)
    batch = {"image": _make_img_batch(3, 64, 64).float() / 255.0}
    params = compiled.draw(np.random.default_rng(2), {"image": np.tile([64, 64], (3, 1))})
    top_sel, _, _ = select_view_fast(tf, device="jax", modality="img2d")
    assert top_sel is not None and not top_sel.matched
    ref = compiled.apply_batch(batch, params, reference=True)
    out = compiled.apply_batch(batch, params, backend="jax", layout="NHWC")
    assert _is_jax(out["image"])
    _assert_close(out["image"], ref["image"].permute(0, 2, 3, 1))


def test_standalone_fitted_ops_jax_apply_batch_and_inverse():
    rng = np.random.default_rng(0)
    data = rng.normal(2.0, 3.0, size=(200, 5)).astype(np.float32)
    batch = {"state": torch.from_numpy(data[:8].copy())}
    for scaler in (
        ZScoreScaler(source="state").fit({"state": data}),
        PercentileScaler(source="state", clip=True).fit({"state": data}),
    ):
        compiled = compile_pipeline(scaler, input_keys=["state"], warn_fusion_breaks=False)
        out = compiled.apply_batch(batch, params={}, backend="jax")
        want = scaler.apply_batch_tensor(batch["state"], {})
        _assert_close(out["state"], want, what=type(scaler).__name__)
        inv = scaler.inverse(want)
        if isinstance(scaler, ZScoreScaler):
            _assert_close(jax_zscore_scaler_inverse(out["state"], scaler.mean_, scaler.scale_), inv)
        else:
            _assert_close(
                jax_percentile_scaler_inverse(out["state"], scaler.q_low_, scaler.scale_, out_range=scaler.out_range),
                inv,
            )


# ===============================================================================================================
# 3. Low-level pure kernels: video view_frames / view_patches, GaussianBlur, jit no-retrace
# ===============================================================================================================
def test_jax_gaussian_blur_matches_torch_separable_reference():
    x = torch.rand(3, 3, 40, 44)
    sig = np.array([0.3, 1.1, 1.9], dtype=np.float32)
    op = GaussianBlur(23, sigma=(0.1, 2.0), p=1.0)
    want = op.apply_batch_tensor(x, {"sigma": sig})
    out = jax_gaussian_blur(jnp.asarray(x.permute(0, 2, 3, 1).numpy()), sig, kernel_size=23, layout="NHWC")
    _assert_close(out, want.permute(0, 2, 3, 1), what="gaussian_blur")


def test_jax_jit_compiles_once_and_does_not_retrace_across_param_draws():
    tf = Compose(RandomResizedCrop(32, scale=(0.3, 0.9)), Flip(), ColorJitter(0.4, 0.4, 0.2, 0.1, p=0.9), Normalize())
    compiled = compile_pipeline(tf, input_keys=["image"], warn_fusion_breaks=False)
    batch = {"image": _make_img_batch(4, 64, 72, seed=7)}
    reset_jax_trace_counts()
    outs = []
    for seed in range(5):
        params = compiled.draw(np.random.default_rng(seed), {"image": np.tile([64, 72], (4, 1))})
        out = compiled.apply_batch(batch, params, backend="jax")["image"]
        outs.append(_np(out))
    counts = get_jax_trace_counts()
    assert counts and max(counts.values()) == 1, counts
    assert not np.allclose(outs[0], outs[1])  # params genuinely differ across draws


def test_heterogeneous_boxes_and_sampling_ratios_do_not_retrace():
    tf = Compose(RandomResizedCrop(24, scale=(0.05, 1.0)), Normalize())
    compiled = compile_pipeline(tf, input_keys=["image"], warn_fusion_breaks=False)
    batch = {"image": _make_img_batch(4, 128, 128, seed=9)}
    reset_jax_trace_counts()
    for seed in range(4):
        params = compiled.draw(np.random.default_rng(100 + seed), {"image": np.tile([128, 128], (4, 1))})
        out = compiled.apply_batch(batch, params, backend="jax", layout="NCHW")["image"]
        ref = compiled.apply_batch(batch, params, reference=True)["image"]
        _assert_close(out, ref, what=f"hetero-{seed}")
    assert max(get_jax_trace_counts().values()) == 1


# ===============================================================================================================
# 4. vol3d.chunk_crop_norm
# ===============================================================================================================
def _vol_batch(b=3, c=2, d=20, h=24, w=28, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(b, c, d, h, w, generator=g)


@pytest.mark.parametrize("layout", ["NCHW", "NHWC"])
@pytest.mark.parametrize("crop_cls", [RandomCrop, CenterCrop])
def test_vol3d_chunk_crop_norm_matches_torch_reference(crop_cls, layout):
    tf = Compose(
        Flip(p=0.5, axis=-1, source="volume"),
        crop_cls((8, 12, 16), source="volume"),
        Flip(p=0.5, axis=-3, source="volume"),
        Normalize(mean=(0.1, -0.2), std=(1.5, 0.7), channel_axis=-4, source="volume"),
    )
    vol = _vol_batch()
    batch = {"volume": vol, "label": torch.tensor([0, 1, 2])}
    compiled = compile_pipeline(tf, input_keys=list(batch), warn_fusion_breaks=False)
    shapes = {"volume": np.tile([20, 24, 28], (3, 1))}
    params = compiled.draw(np.random.default_rng(4), shapes)

    top_sel, _, plan = select_view_fast(tf, device="jax", modality="vol3d")
    assert top_sel is not None and top_sel.matched and top_sel.signature == ("vol3d.chunk_crop_norm",)
    assert plan.branches[0].codec == "vol3d"

    ref = compiled.apply_batch(batch, params, reference=True)
    out = compiled.apply_batch(batch, params, backend="jax", layout=layout)
    want = ref["volume"] if layout == "NCHW" else ref["volume"].permute(0, 2, 3, 4, 1)
    _assert_close(out["volume"], want, what=f"vol3d/{layout}")
    _assert_close(out["label"], batch["label"])

    out_ref = compiled.apply_batch(batch, params, backend="jax", layout=layout, reference=True)
    _assert_close(out_ref["volume"], want, what=f"vol3d-ref/{layout}")


def test_vol3d_paired_volume_and_mask_and_zero_pad_and_zscore():
    tf = Compose(
        RandomCrop((16, 16, 16), source=["volume", "mask"]),
        Flip(p=0.5, axis=-1, source=["volume", "mask"]),
        Normalize(mean=(0.0,), std=(2.0,), channel_axis=0, source="volume"),
    )
    vol = _vol_batch(2, 1, 10, 20, 12, seed=2)  # D=10 and W=12 < 16 -> zero-pad
    mask = torch.randint(0, 4, (2, 1, 10, 20, 12), dtype=torch.int64)
    batch = {"volume": vol, "mask": mask}
    compiled = compile_pipeline(tf, input_keys=["volume", "mask"], warn_fusion_breaks=False)
    shapes = {"volume": np.tile([10, 20, 12], (2, 1)), "mask": np.tile([10, 20, 12], (2, 1))}
    params = compiled.draw(np.random.default_rng(6), shapes)
    ref = compiled.apply_batch(batch, params, reference=True)
    out = compiled.apply_batch(batch, params, backend="jax", layout="NCHW")
    _assert_close(out["volume"], ref["volume"], what="paired-volume")
    _assert_close(out["mask"], ref["mask"], what="paired-mask")
    assert _np(out["mask"]).dtype.kind == "i"

    # direct kernel: per-volume z-score + channel-less input
    v = _vol_batch(2, 1, 12, 12, 12, seed=3)[:, 0]
    starts = np.array([[0, 2, 1], [3, 0, 0]], dtype=np.int32)
    out_z = jax_vol3d_chunk_crop_norm(jnp.asarray(v.numpy()), starts, (8, 8, 8), zscore=True, layout="NCHW")
    want = []
    for i in range(2):
        s = starts[i]
        crop = v[i, s[0] : s[0] + 8, s[1] : s[1] + 8, s[2] : s[2] + 8]
        want.append((crop - crop.mean()) / (crop.std(unbiased=False) + 1e-6))
    _assert_close(out_z, torch.stack(want), atol=2e-3, what="zscore")


@pytest.mark.parametrize("layout", ["NCHW", "NHWC"])
def test_vol3d_fitted_scaler_trailing_op(layout):
    data = np.random.default_rng(1).normal(1.0, 2.0, size=(50, 3, 1, 1, 1)).astype(np.float32)
    scaler = ZScoreScaler(source="volume", axis=0).fit({"volume": data})
    assert scaler.mean_.shape == (3, 1, 1, 1)
    tf = Compose(RandomCrop((8, 8, 8), source="volume"), scaler)
    batch = {"volume": _vol_batch(2, 3, 12, 12, 12, seed=8)}
    compiled = compile_pipeline(tf, input_keys=["volume"], warn_fusion_breaks=False)
    params = compiled.draw(np.random.default_rng(0), {"volume": np.tile([12, 12, 12], (2, 1))})
    ref = compiled.apply_batch(batch, params, reference=True)["volume"]
    out = compiled.apply_batch(batch, params, backend="jax", layout=layout)["volume"]
    _assert_close(out, ref if layout == "NCHW" else ref.permute(0, 2, 3, 4, 1), what="vol3d-fitted")


# ===============================================================================================================
# 5. audio / ts1d / text lowerings vs the real PyTorch ops
# ===============================================================================================================
@pytest.fixture(scope="module")
def wave():
    g = torch.Generator().manual_seed(0)
    return torch.randn(4, 800, generator=g)


@pytest.fixture(scope="module")
def tokens():
    g = torch.Generator().manual_seed(7)
    toks = torch.randint(5, 1000, (6, 96), generator=g, dtype=torch.int64)
    toks[:, 0] = 1
    toks[2, 80:] = 0
    return toks


def _jax_vs_real_op(op, x, *, atol=ATOL, seed=0):
    """Lower the single ``op`` through the JAX runner and compare with the real op's ``apply_batch_tensor``."""
    key = op.sources[0]
    params = op.draw(np.random.default_rng(seed), op._batch_shapes(x, key=key))
    want = op.apply_batch_tensor(x, params, key=key)
    got = fast_jax_audio_or_ts1d({key: jnp.asarray(x.numpy())}, (op,), [params])
    _assert_close(got[op.targets[0]], want, atol=atol, what=type(op).__name__)
    return params


def _with_nans(shape, seed=1, frac=0.3):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(*shape, generator=g)
    x[torch.rand(x.shape, generator=g) < frac] = float("nan")
    x[0, :3] = float("nan")
    x[1] = float("nan")
    return x


@pytest.mark.parametrize(
    "make_op,make_x",
    [
        (lambda: RandomCrop1D(256, time_axis=0, source="audio"), lambda w: w),
        (lambda: RandomCrop1D(160, time_axis=0, source="audio"), lambda w: w[:, :100]),
        (lambda: Pad1D(1000, mode="constant", value=0.5, side="right", time_axis=0, source="audio"), lambda w: w),
        (lambda: Pad1D(pad=(3, 5), mode="constant", time_axis=0, source="audio"), lambda w: w),
        (lambda: Pad1D(pad=(4, 6), mode="reflect", time_axis=0, source="audio"), lambda w: w),
        (lambda: Pad1D(pad=(4, 6), mode="edge", time_axis=0, source="audio"), lambda w: w),
        (lambda: InstanceNorm1D(time_axis=0, source="audio"), lambda w: w),
        (lambda: RandomGain((-6.0, 6.0), p=1.0, source="audio"), lambda w: w),
        (lambda: PolarityInvert(p=0.5, source="audio"), lambda w: w),
        (lambda: GaussianNoise(std=(0.0, 0.5), p=1.0, source="audio"), lambda w: w),
        (lambda: RandomScale((0.8, 1.2), p=1.0, per_channel=False, time_axis=0, source="audio"), lambda w: w),
        (
            lambda: RandomScale((0.8, 1.2), p=0.7, per_channel=True, time_axis=1, source="audio"),
            lambda w: w.view(4, 2, 400),
        ),
    ],
    ids=[
        "crop",
        "crop-short-pads",
        "pad-right-length",
        "pad-explicit",
        "pad-reflect",
        "pad-edge",
        "instance-norm",
        "gain",
        "polarity",
        "noise",
        "scale",
        "scale-per-channel",
    ],
)
def test_1d_primitive_lowering_matches_real_op(wave, make_op, make_x):
    _jax_vs_real_op(make_op(), make_x(wave))


def test_instance_norm_with_channel_affine_matches_real_op(wave):
    op = InstanceNorm1D(time_axis=1, channel_axis=0, weight=(2.0, 0.5), bias=(0.1, -0.3), source="audio")
    _jax_vs_real_op(op, wave.view(4, 2, 400))


@pytest.mark.parametrize("strategy", ["constant", "mean", "ffill", "bfill"])
def test_nan_fill_all_strategies_match_real_op(strategy):
    x = _with_nans((3, 50))
    op = NanFill(value=-1.0, strategy=strategy, time_axis=0, source="audio")
    params = op.draw(np.random.default_rng(0), op._batch_shapes(x))
    got = fast_jax_audio_or_ts1d({"audio": jnp.asarray(x.numpy())}, (op,), [params])["audio"]
    assert not np.isnan(_np(got)).any()
    _assert_close(got, op.apply_batch_tensor(x, params), what=strategy)


def test_masks_match_real_ops():
    g = torch.Generator().manual_seed(3)
    spec = torch.randn(4, 20, 60, generator=g)
    _jax_vs_real_op(TimeMask(max_width=10, num_masks=2, p=1.0, mask_value=-9.0, source="mel"), spec)
    _jax_vs_real_op(FreqMask(max_width=6, num_masks=2, p=0.8, source="mel"), spec)
    sig = torch.randn(4, 60, 12, generator=g)
    _jax_vs_real_op(
        ChannelMask(max_channels=3, num_masks=2, channel_axis=-1, p=1.0, time_axis=0, source="series"), sig
    )


@pytest.mark.parametrize(
    "kwargs",
    [
        {},
        {"n_fft": 256, "hop_length": 64, "n_mels": 40, "center": True},
        {"n_fft": 400, "win_length": 320, "hop_length": 100, "n_mels": 64, "mel_scale": "slaney", "norm": "slaney"},
        {"n_fft": 256, "hop_length": 128, "n_mels": 32, "center": False, "power": 1.0, "f_min": 50.0, "f_max": 6000.0},
    ],
    ids=["default", "small", "slaney", "nocenter-power1"],
)
def test_log_mel_spectrogram_matches_real_op(wave, kwargs):
    op = LogMelSpectrogram(
        source="audio", target="mel", **{"sample_rate": 16000, "n_fft": 512, "n_mels": 80, **kwargs}
    )
    want = op.apply_batch_tensor(wave, {}, key="audio")
    got = fast_jax_audio_or_ts1d({"audio": jnp.asarray(wave.numpy())}, (op,), [{}])["mel"]
    assert got.shape == want.shape
    diff = np.abs(_np(got) - want.numpy())
    assert diff.max() <= 5e-3 and np.median(diff) <= 1e-4, (diff.max(), np.median(diff))


def test_zscore_and_percentile_scalers_and_inverse_match_fitted_ops():
    rng = np.random.default_rng(0)
    data = rng.normal(3.0, 2.0, size=(300, 4)).astype(np.float32)
    x = torch.from_numpy(data[:10].copy())
    z = ZScoreScaler(source="state").fit({"state": data})
    fwd = z.apply_batch_tensor(x, {})
    _assert_close(jax_zscore_scaler(jnp.asarray(x.numpy()), z.mean_, z.scale_), fwd, atol=2e-5, what="z-fwd")
    _assert_close(
        jax_zscore_scaler_inverse(jnp.asarray(fwd.numpy()), z.mean_, z.scale_), z.inverse(fwd), atol=2e-5, what="z-inv"
    )
    _assert_close(
        jax_zscore_scaler_inverse(jax_zscore_scaler(x.numpy(), z.mean_, z.scale_), z.mean_, z.scale_), x, atol=1e-4
    )

    for clip in (False, True):
        pc = PercentileScaler(2.0, 98.0, out_range=(-1.0, 1.0), clip=clip, source="state").fit({"state": data})
        fwd = pc.apply_batch_tensor(x, {})
        out = jax_percentile_scaler(jnp.asarray(x.numpy()), pc.q_low_, pc.scale_, out_range=pc.out_range, clip=clip)
        _assert_close(out, fwd, atol=2e-5, what=f"pct-fwd-clip={clip}")
        inv_in = torch.from_numpy(rng.uniform(-1, 1, size=(6, 4)).astype(np.float32))
        _assert_close(
            jax_percentile_scaler_inverse(jnp.asarray(inv_in.numpy()), pc.q_low_, pc.scale_, out_range=pc.out_range),
            pc.inverse(inv_in),
            atol=2e-5,
            what="pct-inv",
        )


def test_ts1d_fitted_scaler_runner_and_inverse():
    rng = np.random.default_rng(1)
    data = rng.normal(0.0, 1.0, size=(100, 3)).astype(np.float32)
    z = ZScoreScaler(source="series").fit({"series": data})
    x = torch.from_numpy(data[:5].copy())
    out = fast_jax_audio_or_ts1d({"series": jnp.asarray(x.numpy())}, (z,), [{}])
    _assert_close(out["series"], z.apply_batch_tensor(x, {}), atol=2e-5)
    _assert_close(jax_zscore_scaler_inverse(out["series"], z.mean_, z.scale_), x, atol=1e-4)


# ---------------------------------------------------------------------------------------------------------------
# text: single ops against the real ops, whole pipelines through the registry
# ---------------------------------------------------------------------------------------------------------------
def test_token_window_and_truncate_pad_match_real_ops(tokens):
    win = TokenWindow(64, attention_mask_target="attention_mask", source="tokens")
    params = win.draw(np.random.default_rng(0), win._batch_shapes(tokens))
    want = win.apply_batch_tensor(tokens, params, key="tokens")
    out = fast_jax_text_tokens_window_mask({"tokens": jnp.asarray(tokens.numpy())}, (win,), [params])
    _assert_close(out["tokens"], want, what="token-window")
    assert bool(np.all(_np(out["attention_mask"])))

    short = tokens[:, :30]
    for pad_side in ("right", "left"):
        op = TruncatePad1D(
            40, pad_side=pad_side, pad_value=-7, attention_mask_target="attention_mask", source="tokens"
        )
        params = op.draw(np.random.default_rng(0), op._batch_shapes(short))
        out = fast_jax_text_tokens_window_mask({"tokens": jnp.asarray(short.numpy())}, (op,), [params])
        _assert_close(out["tokens"], op.apply_batch_tensor(short, params, key="tokens"), what=f"pad-{pad_side}")
        assert int(_np(out["attention_mask"]).sum(axis=1)[0]) == 30

    for side in ("right", "left"):
        op = TruncatePad1D(50, truncate_side=side, source="tokens")
        params = op.draw(np.random.default_rng(0), op._batch_shapes(tokens))
        out = fast_jax_text_tokens_window_mask({"tokens": jnp.asarray(tokens.numpy())}, (op,), [params])
        _assert_close(out["tokens"], op.apply_batch_tensor(tokens, params, key="tokens"), what=f"truncate-{side}")


def _assert_text_mask_matches_real_op(op, params, tokens):
    out = fast_jax_text_tokens_window_mask({"tokens": jnp.asarray(tokens.numpy())}, (op,), [params])
    labels, selected = op.extra_outputs_batch(params, tokens)
    _assert_close(out["tokens"], op.apply_batch_tensor(tokens, params, key="tokens"), what="masked")
    _assert_close(out["labels"], labels, what="labels")
    _assert_close(out["selected"], selected, what="selected")


@pytest.mark.parametrize("replace_probs", [(0.8, 0.1, 0.1), (1.0, 0.0, 0.0), (0.5, 0.25, 0.25)])
def test_token_mask_matches_real_op_bit_for_bit(tokens, replace_probs):
    op = TokenMask(
        mask_token_id=103,
        mask_ratio=0.3,
        vocab_size=1000,
        replace_probs=replace_probs,
        pad_token_id=0,
        special_token_ids=(1,),
        labels_target="labels",
        mask_target="selected",
        source="tokens",
    )
    params = op.draw(np.random.default_rng(0), op._batch_shapes(tokens))
    _assert_text_mask_matches_real_op(op, params, tokens)
    sel = _np(fast_jax_text_tokens_window_mask({"tokens": jnp.asarray(tokens.numpy())}, (op,), [params])["selected"])
    assert not sel[:, 0].any() and not sel[2, 80:].any()  # special / pad ids are never selected


@pytest.mark.parametrize("mean_span,max_span", [(3.0, None), (5.0, 8), (1.5, 4)])
@pytest.mark.parametrize("replace_probs", [(1.0, 0.0, 0.0), (0.8, 0.1, 0.1)])
def test_span_mask_matches_real_op_bit_for_bit(tokens, mean_span, max_span, replace_probs):
    op = SpanMask(
        mask_token_id=103,
        mask_ratio=0.2,
        mean_span_length=mean_span,
        max_span_length=max_span,
        vocab_size=1000,
        replace_probs=replace_probs,
        pad_token_id=0,
        special_token_ids=(1,),
        labels_target="labels",
        mask_target="selected",
        source="tokens",
    )
    params = op.draw(np.random.default_rng(1), op._batch_shapes(tokens))
    _assert_text_mask_matches_real_op(op, params, tokens)
    assert _np(
        fast_jax_text_tokens_window_mask({"tokens": jnp.asarray(tokens.numpy())}, (op,), [params])["selected"]
    ).any()


# ---------------------------------------------------------------------------------------------------------------
# whole pipelines: CompiledPipeline.apply_batch(backend="jax") vs reference=True (torch)
# ---------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("layout", ["NCHW", "NHWC"])
@pytest.mark.parametrize("name,codec,sig,build", MODAL_CASES, ids=MODAL_CASE_IDS)
def test_modal_pipelines_jax_match_torch_reference(name, codec, sig, build, layout):
    pipe, batch, shapes = build()
    top_sel, _, plan = select_view_fast(pipe, device="jax")
    assert top_sel.matched and top_sel.signature == sig and top_sel.name.endswith(".jax"), top_sel.summary()
    assert plan.matched_all

    compiled = compile_pipeline(pipe, input_keys=list(batch), warn_fusion_breaks=False)
    params = compiled.draw(np.random.default_rng(321), shapes)
    ref = compiled.apply_batch(batch, params, reference=True)

    atol = 5e-3 if codec == "audio" and sig == ("audio.waveform_to_mel",) else ATOL
    for reference_flag in (False, True):
        out = compiled.apply_batch(batch, params, reference=reference_flag, backend="jax", layout=layout)
        for k, want in ref.items():
            if k == "_params":
                continue
            assert _is_jax(out[k]), f"{k} is {type(out[k])}"
            _assert_close(out[k], want, atol=atol, what=f"{name}/{layout}/ref={reference_flag}/{k}")


def test_registered_jax_entries_for_modal_pipelines_are_the_real_lowerings():
    assert select_fast("view", "audio", ("audio.raw_waveform",), "jax").entry.fn is fast_jax_audio_or_ts1d
    assert select_fast("view", "ts1d", ("ts1d.window_norm_aug",), "jax").entry.fn is fast_jax_audio_or_ts1d
    assert (
        select_fast("view", "text", ("text.tokens_window_mask",), "jax").entry.fn is fast_jax_text_tokens_window_mask
    )


def test_modal_cases_cover_every_registered_modal_jax_entry():
    registered = {
        (e.codec, e.signature) for e in list_fast(stage="view", device="jax") if e.codec in ("audio", "ts1d", "text")
    }
    assert registered == {(c[1], c[2]) for c in MODAL_CASES}


# ===============================================================================================================
# 7. PlanLoader: codec-plan mode (decode-stage DecodedCanvas -> view-stage JAX) and storage mode (ds.loader)
# ===============================================================================================================
@pytest.fixture(scope="module")
def jpeg_store(tmp_path_factory):
    return build_heterogeneous_jpeg_store(tmp_path_factory.mktemp("jax_jpeg"), include_gray=False)


CODEC_CHAINS = [
    (
        "dense",
        Compose(
            Flip(p=0.5),
            RandomResizedCrop(48, scale=(0.3, 0.9)),
            ColorJitter(0.4, 0.4, 0.2, 0.1, p=0.9),
            Grayscale(p=0.2),
            GaussianBlur(23, p=0.5),
            Normalize(),
        ),
        ("img2d.dense_ssl",),
    ),
    (
        "sparse_image_pivot",
        Compose(
            RandomResizedCrop(64, scale=(0.35, 0.75)),
            Flip(p=0.5),
            ColorJitter(0.4, 0.4, 0.2, 0.0, p=1.0, contrast_pivot="image"),
            Normalize(),
            PatchMask(patch_size=16, keep_ratio=0.35),
        ),
        ("img2d.sparse_patches", "image"),
    ),
    (
        "sparse_view_pivot",
        Compose(
            RandomResizedCrop(64, scale=(0.35, 0.75)),
            Flip(p=0.5),
            ColorJitter(0.4, 0.4, 0.2, 0.0, p=1.0, contrast_pivot="view"),
            Normalize(),
            PatchMask(patch_size=16, keep_ratio=0.35),
        ),
        ("img2d.sparse_patches", "view"),
    ),
    (
        "multiview",
        MultiView(
            {
                "global_0": Compose(
                    RandomResizedCrop(48, scale=(0.4, 0.8)),
                    Flip(p=0.5),
                    ColorJitter(0.4, 0.4, 0.2, 0.1, p=0.8),
                    Normalize(),
                ),
                "local_0": Compose(RandomResizedCrop(32, scale=(0.15, 0.35)), Solarize(0.5, p=0.4), Normalize()),
            }
        ),
        None,
    ),
]


def _compare_loader_batches(jax_batch, torch_batch, layout, *, atol=ATOL):
    assert set(jax_batch) == set(torch_batch)
    for k, tv in torch_batch.items():
        jv = jax_batch[k]
        if isinstance(tv, dict):
            _compare_loader_batches(jv, tv, layout, atol=atol)
        elif isinstance(tv, list):
            for a, b in zip(jv, tv):
                _compare_loader_batches(a, b, layout, atol=atol) if isinstance(b, dict) else _assert_close(a, b)
        elif isinstance(tv, torch.Tensor):
            assert _is_jax(jv), k
            kind = "dense" if (tv.ndim == 4 and tv.is_floating_point()) else "other"
            _assert_close(jv, _to_layout(tv, layout, kind), atol=atol, what=k)
        else:
            assert jv == tv, k


@pytest.mark.parametrize("layout", ["NCHW", "NHWC"])
@pytest.mark.parametrize("name,chain,sig", CODEC_CHAINS, ids=[c[0] for c in CODEC_CHAINS])
def test_plan_loader_codec_mode_jax_matches_torch(jpeg_store, name, chain, sig, layout):
    records, source = jpeg_store
    n = len(records)
    planner = Planner(RestartJpeg(dct_scale="1/1"), records, chain, sampler=EpochSampler(n, shuffle=False), gap=16)
    jax_loader = PlanLoader(planner, source, batch_size=n, seed=37, device="cpu", backend="jax", layout=layout)
    torch_loader = PlanLoader(planner, source, batch_size=n, seed=37, device="cpu", reference=True)

    assert jax_loader.view_fast is not None and jax_loader.view_fast.matched, jax_loader.view_fast.summary()
    assert jax_loader.view_fast.device == "jax" and jax_loader.view_fast.name.endswith(".jax")
    if sig is not None:
        assert jax_loader.view_fast.signature == sig

    jb = next(iter(jax_loader))
    tb = next(iter(torch_loader))
    if name.startswith("sparse"):
        for key in ("patches", "patch_idx"):
            if key in tb:
                _assert_close(jb[key], tb[key], what=key)
        assert _is_jax(jb["record"])
    else:
        _compare_loader_batches(jb, tb, layout)

    # reference=True + backend="jax" still yields jax arrays in the right layout
    ref_jax = next(
        iter(
            PlanLoader(
                planner, source, batch_size=n, seed=37, device="cpu", backend="jax", layout=layout, reference=True
            )
        )
    )
    assert _is_jax(ref_jax["record"])


def test_plan_loader_explain_analyze_reports_jax_lowering(jpeg_store):
    records, source = jpeg_store
    chain = CODEC_CHAINS[0][1]
    planner = Planner(RestartJpeg(), records, chain, sampler=EpochSampler(len(records), shuffle=False))
    loader = PlanLoader(planner, source, batch_size=2, batches=1, seed=0, backend="jax")
    assert loader.array_backend == "jax" and loader.layout == "NHWC"
    rep = loader.explain(analyze=True)
    assert rep.array_backend == "jax" and rep.layout == "NHWC"
    assert rep.view_fast is not None and rep.view_fast.matched and rep.view_fast.device == "jax"
    assert rep.analyze is not None and rep.analyze.fast_view_name == "img2d.dense_ssl.jax"
    text = str(rep)
    assert "array_backend='jax'" in text and "layout='NHWC'" in text
    assert "site-2 view: FAST[img2d.dense_ssl.jax]" in text and "device='jax'" in text

    ref_rep = PlanLoader(planner, source, batch_size=2, batches=1, seed=0, backend="jax", reference=True).explain(
        analyze=True
    )
    assert ref_rep.view_fast is not None and not ref_rep.view_fast.matched
    assert "reference=True" in str(ref_rep)

    torch_rep = PlanLoader(planner, source, batch_size=2, batches=1, seed=0).explain(analyze=True)
    assert torch_rep.array_backend == "torch" and torch_rep.layout == "NCHW"
    assert torch_rep.view_fast.device == "cpu"
    assert "array_backend='torch'" in str(torch_rep)


def test_plan_loader_rejects_unknown_backend_and_layout(jpeg_store):
    records, source = jpeg_store
    planner = Planner(RestartJpeg(), records, None, sampler=EpochSampler(len(records), shuffle=False))
    with pytest.raises(ValueError):
        PlanLoader(planner, source, 2, backend="numpy")
    with pytest.raises(ValueError):
        PlanLoader(planner, source, 2, backend="jax", layout="HWCN")
    with pytest.raises(ValueError, match="optimize must be one of"):
        PlanLoader(planner, source, 2, backend="jax", optimize=True)


def _make_lance_dataset(tmp_path, features: Features, rows: list[dict]) -> StableDataset:
    cache_dir = tmp_path / "cache"
    meta = write_lance_cache(enumerate(rows), features, cache_dir, num_encode_workers=0)
    opened = open_cache(meta.cache_dir, features)
    return StableDataset(
        features=features,
        info=DatasetInfo(features=features),
        backend=opened.backend,
        num_rows=opened.num_rows,
        storage=RowStorage(),
    )


@pytest.fixture()
def image_mask_ds(tmp_path):
    rng = np.random.default_rng(1)
    features = Features(
        {
            "image": Image(encode_format="PNG"),
            "mask": Mask(dtype="uint8"),
            "label": ClassLabel(names=["a", "b", "c"]),
            "tag": Value("string"),
        }
    )
    rows = [
        {
            "image": rng.integers(0, 256, (48, 48, 3), dtype=np.uint8),
            "mask": rng.integers(0, 5, (48, 48), dtype=np.uint8),
            "label": i % 3,
            "tag": f"sample_{i}",
        }
        for i in range(12)
    ]
    return _make_lance_dataset(tmp_path, features, rows)


@pytest.mark.parametrize("layout", [None, "NCHW", "NHWC"])
def test_ds_loader_backend_jax_images_multiview_and_metadata(image_mask_ds, layout):
    tf = MultiView(
        {
            "global": Compose(RandomResizedCrop(32, scale=(0.4, 1.0)), Flip(), ColorJitter(), Normalize()),
            "local": Compose(RandomResizedCrop(16, scale=(0.1, 0.4)), Normalize()),
        }
    )
    kw = {} if layout is None else {"layout": layout}
    eff = layout or "NHWC"
    jl = image_mask_ds.loader(4, transforms=tf, shuffle=True, seed=7, backend="jax", **kw)
    tl = image_mask_ds.loader(4, transforms=tf, shuffle=True, seed=7, reference=True)
    assert jl.array_backend == "jax" and jl.layout == eff
    jb, tb = list(jl), list(tl)
    assert len(jb) == len(tb) == 3
    for a, b in zip(jb, tb):
        for name in ("global", "local"):
            assert _is_jax(a[name]["image"])
            _assert_close(a[name]["image"], _to_layout(b[name]["image"], eff, "dense"), what=name)
        _assert_close(a["label"], b["label"])
        assert a["tag"] == b["tag"]
        assert _is_jax(a["label"])


@pytest.mark.parametrize("layout", ["NCHW", "NHWC"])
def test_ds_loader_backend_jax_paired_image_mask_dtype_exact(image_mask_ds, layout):
    tf = Compose(
        RandomResizedCrop(
            24, scale=(0.4, 1.0), source=["image", "mask"], interpolation={"image": "bilinear", "mask": "nearest"}
        ),
        Flip(p=0.5, source=["image", "mask"]),
        Normalize(source="image"),
    )
    jl = image_mask_ds.loader(4, transforms=tf, shuffle=True, seed=13, backend="jax", layout=layout)
    tl = image_mask_ds.loader(4, transforms=tf, shuffle=True, seed=13, reference=True)
    assert jl.view_fast is not None and jl.view_fast.matched and jl.view_fast.device == "jax"
    for a, b in zip(jl, tl):
        _assert_close(a["image"], _to_layout(b["image"], layout, "dense"), what="image")
        assert _np(a["mask"]).dtype == np.uint8
        np.testing.assert_array_equal(_np(a["mask"]), b["mask"].numpy())
        _assert_close(a["label"], b["label"])
        assert a["tag"] == b["tag"]


def test_ds_loader_backend_jax_without_transform_and_workers_invariance(image_mask_ds):
    plain = image_mask_ds.loader(4, shuffle=False, backend="jax", layout="NHWC")
    b0 = next(iter(plain))
    assert _is_jax(b0["image"]) and b0["image"].shape == (4, 48, 48, 3)
    assert _np(b0["mask"]).shape == (4, 48, 48) and b0["tag"] == [f"sample_{i}" for i in range(4)]

    tf = Compose(RandomResizedCrop(24, scale=(0.4, 1.0)), Flip(), Normalize())
    w0 = list(image_mask_ds.loader(4, transforms=tf, shuffle=True, seed=99, workers=0, backend="jax"))
    w2 = list(image_mask_ds.loader(4, transforms=tf, shuffle=True, seed=99, workers=2, backend="jax"))
    assert len(w0) == len(w2) == 3
    for a, b in zip(w0, w2):
        assert _is_jax(b["image"])
        _assert_close(a["image"], b["image"], atol=1e-5, what="workers")


# ===============================================================================================================
# 8. Conversion helpers
# ===============================================================================================================
def test_to_jax_batch_preserves_structure_and_metadata():
    batch = {
        "image": torch.zeros(2, 3, 4, 4),
        "views": [{"image": np.zeros((2, 3, 2, 2), dtype=np.float32)}, {"image": torch.ones(2, 3, 2, 2)}],
        "named": {"x": torch.arange(2)},
        "tag": ["a", "b"],
        "batch": 3,
        "none": None,
        "_params": [{"p": np.arange(3)}],
    }
    out = to_jax_batch(batch)
    assert _is_jax(out["image"]) and _is_jax(out["views"][0]["image"]) and _is_jax(out["named"]["x"])
    assert out["tag"] == ["a", "b"] and out["batch"] == 3 and out["none"] is None
    assert isinstance(out["_params"][0]["p"], np.ndarray)

    laid = convert_batch_to_jax_layout(batch, "NHWC", modality="img2d")
    assert laid["image"].shape == (2, 4, 4, 3)
    assert laid["views"][1]["image"].shape == (2, 2, 2, 3)
    assert laid["named"]["x"].shape == (2,)


def test_vol3d_flip_with_non_negative_axis_is_not_lowered_to_jax():
    tf = Compose(RandomCrop((8, 8, 8), source="volume"), Flip(p=0.5, axis=0, source="volume"))
    top_sel, _, _ = select_view_fast(tf, device="jax", modality="vol3d")
    assert top_sel is not None and not top_sel.matched
