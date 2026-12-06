"""External-callable translator registry: zero-import matching, native lowering, safe fallback, extensibility."""

from __future__ import annotations

import re
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest
import torch

import stable_datasets
import stable_datasets.transforms as T
from stable_datasets.transforms import audio
from stable_datasets.transforms import ops as ops_module
from stable_datasets.transforms.ops import _UnmarkedCallable


class _Mode:
    def __init__(self, value):
        self.value = value


def _mock(module: str, name: str, **attrs):
    """An instance of a fresh class that claims ``module.name`` (stands in for an external library's transform)."""
    cls = type(name, (), {"__call__": lambda self, x: x})
    cls.__module__ = module
    obj = cls()
    obj.__dict__.update(attrs)
    return obj


V1 = "torchvision.transforms.transforms"
V2 = "torchvision.transforms.v2._geometry"


def _lowered(fn):
    (op,) = T.Compose(fn).ops
    return op


def _fused_clean(*ops) -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error", T.FusionBreakWarning)
        report = T.Compose(*ops).explain()
    assert not report.has_fusion_breaks and not report.warnings_emitted


# ---------------------------------------------------------------------------------------------------------------
# Opaque is gone; importing the transforms pulls in no external framework
# ---------------------------------------------------------------------------------------------------------------
def test_opaque_wrapper_is_completely_removed():
    assert not hasattr(T, "Opaque") and "Opaque" not in T.__all__
    assert not hasattr(ops_module, "Opaque") and not hasattr(T.Op, "opaque")
    pkg = Path(stable_datasets.__file__).parent
    offenders = [
        str(p.relative_to(pkg))
        for p in pkg.rglob("*.py")
        if "tests" not in p.parts and re.search(r"\bOpaque\b|\bopaque\s*=", p.read_text(encoding="utf-8"))
    ]
    assert offenders == []


def test_importing_transforms_imports_no_external_framework():
    code = (
        "import sys\n"
        "import stable_datasets.transforms as T\n"
        "from stable_datasets.transforms import register_translator\n"
        "T.Compose(lambda x: x)\n"
        "bad = sorted(m for m in sys.modules if m.split('.')[0] in {'torchvision', 'torchaudio', 'jax'})\n"
        "assert not bad, bad\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True, capture_output=True, text=True)


# ---------------------------------------------------------------------------------------------------------------
# Mock external classes: matched by (module_prefix, class_name), lowered to native ops, zero fusion break
# ---------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("module", [V1, V2])
def test_mock_torchvision_ops_lower_to_native_ops_with_zero_fusion_break(module):
    cases = [
        (
            _mock(
                module,
                "RandomResizedCrop",
                size=[32, 32],
                scale=(0.4, 0.9),
                ratio=(0.75, 4 / 3),
                interpolation=_Mode("bilinear"),
                antialias=True,
            ),
            T.RandomResizedCrop((32, 32), scale=(0.4, 0.9), ratio=(0.75, 4 / 3)),
        ),
        (
            _mock(module, "Resize", size=[24, 40], interpolation=_Mode("bicubic"), max_size=None, antialias=True),
            T.Resize((24, 40), interpolation="bicubic"),
        ),
        (_mock(module, "CenterCrop", size=[16, 16]), T.CenterCrop((16, 16))),
        (_mock(module, "RandomCrop", size=[8, 8], padding=None, pad_if_needed=False), T.RandomCrop((8, 8))),
        (_mock(module, "RandomHorizontalFlip", p=0.3), T.Flip(p=0.3, axis=-1)),
        (_mock(module, "RandomVerticalFlip", p=0.7), T.Flip(p=0.7, axis=-2)),
        (
            _mock(module, "ColorJitter", brightness=(0.6, 1.4), contrast=(0.6, 1.4), saturation=None, hue=(-0.1, 0.1)),
            T.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.0, hue=0.1, p=1.0),
        ),
        (_mock(module, "RandomGrayscale", p=0.2), T.Grayscale(p=0.2)),
        (_mock(module, "Grayscale", num_output_channels=3), T.Grayscale(p=1.0)),
        (
            _mock(module, "GaussianBlur", kernel_size=[5, 7], sigma=[0.1, 2.0]),
            T.GaussianBlur((7, 5), (0.1, 2.0), p=1.0),
        ),
        (_mock(module, "GaussianBlur", kernel_size=(5, 5), sigma=1.5), T.GaussianBlur(5, 1.5, p=1.0)),
        (_mock(module, "RandomSolarize", threshold=0.5, p=0.25), T.Solarize(threshold=0.5, p=0.25)),
        (
            _mock(module, "Normalize", mean=[0.5, 0.4, 0.3], std=[0.2, 0.2, 0.2], inplace=False),
            T.Normalize(mean=(0.5, 0.4, 0.3), std=(0.2, 0.2, 0.2)),
        ),
    ]
    for ext, native in cases:
        op = _lowered(ext)
        assert isinstance(op, type(native)), (type(ext).__name__, op)
        assert op == native, (type(ext).__name__, op, native)
        assert op.translated_from.endswith(type(ext).__name__)
        _fused_clean(op)


def test_mock_containers_unroll_recursively():
    flip = _mock(V2, "RandomHorizontalFlip", p=0.5)
    norm = _mock(V2, "Normalize", mean=[0.5] * 3, std=[0.5] * 3)
    crop = _mock(V2, "CenterCrop", size=[8, 8])
    inner = _mock("torchvision.transforms.v2._container", "Compose", transforms=[flip, norm])
    outer = _mock("torchvision.transforms.transforms", "Compose", transforms=[inner, crop])
    tf = T.Compose(outer)
    assert [type(o) for o in tf.ops] == [T.Flip, T.Normalize, T.CenterCrop]
    assert [o.translated_from.rsplit(".", 1)[-1] for o in tf.ops] == [
        "RandomHorizontalFlip",
        "Normalize",
        "CenterCrop",
    ]

    apply = T.Compose(_mock(V2, "RandomApply", transforms=[flip, crop], p=0.4)).ops[0]
    assert isinstance(apply, T.RandomApply) and apply.p == 0.4
    assert [type(o) for o in apply.op.ops] == [T.Flip, T.CenterCrop]
    choice = T.Compose(_mock(V2, "RandomChoice", transforms=[flip, crop], p=[0.25, 0.75])).ops[0]
    assert isinstance(choice, T.RandomChoice) and choice.probs == (0.25, 0.75)
    assert [type(o) for o in choice.ops] == [T.Flip, T.CenterCrop]

    # Translation also happens inside MultiView / RandomApply / RandomChoice arguments directly.
    mv = T.MultiView([flip, [crop, norm]])
    assert isinstance(mv.branches[0].ops[0], T.Flip)
    assert [type(o) for o in mv.branches[1].ops] == [T.CenterCrop, T.Normalize]
    assert isinstance(T.RandomApply(flip, 0.5).op, T.Flip)
    assert isinstance(T.RandomChoice([flip, crop]).ops[1], T.CenterCrop)
    _fused_clean(*tf.ops)


def test_translated_pipeline_matches_native_pipeline_numerically():
    ext = T.Compose(
        _mock(V2, "Resize", size=[24, 24], interpolation=_Mode("bilinear"), max_size=None, antialias=True),
        _mock(V2, "CenterCrop", size=[16, 16]),
        _mock(V2, "Normalize", mean=[0.5] * 3, std=[0.25] * 3),
    )
    native = T.Compose(T.Resize((24, 24)), T.CenterCrop((16, 16)), T.Normalize((0.5,) * 3, (0.25,) * 3))
    x = {"image": torch.rand(3, 40, 56)}
    assert torch.equal(ext(x)["image"], native(x)["image"])
    report = ext.explain()
    assert not report.has_fusion_breaks
    assert report.branches[0].decode_site == "full_frame (Resize)"


def test_mock_torchaudio_lowers_to_native_audio_ops_and_declines_unsafe_parameters():
    tm = _mock("torchaudio.transforms._transforms", "TimeMasking", mask_param=30, iid_masks=False, p=1.0, axis=2)
    fm = _mock("torchaudio.transforms._transforms", "FrequencyMasking", mask_param=8, iid_masks=False, axis=1)
    vol = _mock("torchaudio.transforms._transforms", "Vol", gain=0.5, gain_type="amplitude")

    t_op, f_op, v_op = _lowered(tm), _lowered(fm), _lowered(vol)
    assert isinstance(t_op, audio.TimeMask) and t_op.max_width == 30
    assert t_op.translated_from == "torchaudio.transforms.TimeMasking"
    assert isinstance(f_op, audio.FreqMask) and f_op.max_width == 8
    assert isinstance(v_op, audio.RandomGain) and v_op.gain_db == pytest.approx((-6.0206, -6.0206), abs=1e-3)
    _fused_clean(tm, fm, vol)

    declined = {
        "iid_masks": _mock("torchaudio.transforms._transforms", "TimeMasking", mask_param=3, iid_masks=True, axis=2),
        "axis": _mock("torchaudio.transforms._transforms", "TimeMasking", mask_param=3, iid_masks=False, axis=1),
        "clamps": _mock("torchaudio.transforms._transforms", "Vol", gain=2.0, gain_type="amplitude"),
    }
    for reason, ext in declined.items():
        out = _lowered(ext)
        assert isinstance(out, _UnmarkedCallable) and reason in out.untranslated_reason, reason


def _torchaudio():
    try:
        import torchaudio
    except (ImportError, OSError) as error:
        pytest.skip(f"torchaudio is not usable here: {error}")
    return torchaudio


def test_real_torchaudio_masks_lower_to_native_ops_with_the_same_mask_envelope():
    ta = _torchaudio()
    time_ext, freq_ext = ta.transforms.TimeMasking(30), ta.transforms.FrequencyMasking(8)
    _fused_clean(time_ext, freq_ext)
    t_op, f_op = _lowered(time_ext), _lowered(freq_ext)
    assert isinstance(t_op, audio.TimeMask) and isinstance(f_op, audio.FreqMask)

    spec = torch.ones(64, 40, 120)  # (B, freq, time)
    rng = np.random.default_rng(0)

    def zero_band(x, axis):
        other = tuple(d for d in range(x.ndim) if d != axis)
        idx = torch.nonzero(x.amax(dim=other) == 0).flatten()
        if idx.numel() == 0:
            return 0
        assert idx.numel() == int(idx[-1] - idx[0]) + 1, "mask must be one contiguous band"
        return idx.numel()

    native_t = t_op.apply_batch_tensor(spec, t_op.draw(rng, np.full((64, 1), 120)))
    native_f = f_op.apply_batch_tensor(spec, f_op.draw(rng, np.full((64, 1), 40)))
    widths_t = [zero_band(native_t[i : i + 1], 2) for i in range(64)]
    widths_f = [zero_band(native_f[i : i + 1], 1) for i in range(64)]
    ref_t = [zero_band(time_ext(spec[i : i + 1].clone()), 2) for i in range(64)]
    ref_f = [zero_band(freq_ext(spec[i : i + 1].clone()), 1) for i in range(64)]
    for native, ref, cap in ((widths_t, ref_t, 30), (widths_f, ref_f, 8)):
        assert max(native) <= cap and max(ref) <= cap
        assert max(native) >= cap // 2 and max(ref) >= cap // 2  # both reach wide masks, none exceed the cap


@pytest.mark.parametrize(
    "kwargs", [{"gain": 0.5}, {"gain": -6.0, "gain_type": "db"}, {"gain": 0.25, "gain_type": "power"}, {"gain": 1.0}]
)
def test_real_torchaudio_vol_lowers_to_random_gain_and_matches_exactly(kwargs):
    ta = _torchaudio()
    ext = ta.transforms.Vol(**kwargs)
    op = _lowered(ext)
    assert isinstance(op, audio.RandomGain) and op.translated_from == "torchaudio.transforms.Vol"
    _fused_clean(ext)

    wave = torch.rand(3, 1000) * 2 - 1
    params = op.draw(np.random.default_rng(0), np.full((3, 1), 1000))
    torch.testing.assert_close(op.apply_batch_tensor(wave, params), ext(wave), atol=1e-6, rtol=1e-6)
    for i in range(3):  # per-sample path agrees with the batched one
        torch.testing.assert_close(op.apply(wave[i], params, i), ext(wave[i]), atol=1e-6, rtol=1e-6)


def test_real_torchaudio_amplifying_vol_and_mel_spectrogram_are_not_lowered():
    ta = _torchaudio()
    loud = _lowered(ta.transforms.Vol(gain=2.0))
    assert isinstance(loud, _UnmarkedCallable) and "clamps" in loud.untranslated_reason
    mel = _lowered(ta.transforms.MelSpectrogram(sample_rate=16000, n_fft=400, n_mels=64))
    assert isinstance(mel, _UnmarkedCallable)
    with pytest.warns(T.FusionBreakWarning):
        T.Compose(ta.transforms.MelSpectrogram(sample_rate=16000, n_fft=400, n_mels=64)).explain()


# ---------------------------------------------------------------------------------------------------------------
# Never silently mis-translate: unsupported parameters fall back to a plain callable + FusionBreakWarning
# ---------------------------------------------------------------------------------------------------------------
UNSUPPORTED = [
    (
        ("Resize", {"size": 256, "interpolation": _Mode("bilinear"), "max_size": None, "antialias": True}),
        "shorter edge",
    ),
    (
        ("Resize", {"size": [8, 8], "interpolation": _Mode("nearest-exact"), "max_size": None, "antialias": True}),
        "interpolation",
    ),
    (("Resize", {"size": [8, 8], "interpolation": _Mode("bilinear"), "max_size": 64, "antialias": True}), "max_size"),
    (
        ("Resize", {"size": [8, 8], "interpolation": _Mode("bilinear"), "max_size": None, "antialias": False}),
        "antialias",
    ),
    (
        (
            "RandomResizedCrop",
            {
                "size": [8, 8],
                "scale": (0.1, 1),
                "ratio": (0.75, 1.33),
                "interpolation": _Mode("bicubic"),
                "antialias": True,
            },
        ),
        "interpolation",
    ),
    (("RandomCrop", {"size": [8, 8], "padding": 4, "pad_if_needed": False}), "padding"),
    (("RandomCrop", {"size": [8, 8], "padding": None, "pad_if_needed": True}), "pad_if_needed"),
    (("Grayscale", {"num_output_channels": 1}), "channel"),
    (("ColorJitter", {"brightness": (0.5, 2.0), "contrast": None, "saturation": None, "hue": None}), "symmetric"),
    (("GaussianBlur", {"kernel_size": [4, 4], "sigma": [0.1, 2.0]}), "ValueError"),
]


@pytest.mark.parametrize(("spec", "why"), UNSUPPORTED, ids=[f"{s[0][0]}-{s[1]}" for s in UNSUPPORTED])
def test_unsupported_external_params_fall_back_with_fusion_break_warning(spec, why):
    name, attrs = spec
    ext = _mock(V2, name, **attrs)
    op = _lowered(ext)
    assert isinstance(op, _UnmarkedCallable) and op.fn is ext
    assert why in op.untranslated_reason
    with pytest.warns(T.FusionBreakWarning, match=f"torchvision.transforms.v2.{name}"):
        report = T.Compose(ext).explain()
    assert report.has_fusion_breaks
    assert why in str(report)
    x = {"image": torch.rand(3, 8, 8)}
    assert torch.equal(T.Compose(ext, warn_fusion_breaks=False)(x)["image"], x["image"])


def test_unrecognized_callable_always_warns_by_default_and_once_per_pipeline():
    tf = T.Compose(T.RandomCrop(8), lambda x: x * 2.0)
    x = {"image": torch.ones(3, 16, 16)}
    with pytest.warns(T.FusionBreakWarning, match="<lambda>"):
        out = tf(x, rng=np.random.default_rng(0))
    assert torch.all(out["image"] == 2.0)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for _ in range(5):
            tf(x, rng=np.random.default_rng(0))
            tf.apply_batch({"image": torch.ones(2, 3, 16, 16)}, rng=np.random.default_rng(0))
    assert not [w for w in caught if issubclass(w.category, T.FusionBreakWarning)]


def test_warn_fusion_breaks_false_silences_every_entry_point():
    with warnings.catch_warnings():
        warnings.simplefilter("error", T.FusionBreakWarning)
        tf = T.Compose(T.RandomCrop(8), lambda x: x * 2.0, warn_fusion_breaks=False)
        tf({"image": torch.ones(3, 16, 16)}, rng=np.random.default_rng(0))
        tf.apply_batch({"image": torch.ones(2, 3, 16, 16)}, rng=np.random.default_rng(0))
        tf.compile()
        assert tf.explain().has_fusion_breaks
        mv = T.MultiView(
            [T.Compose(lambda x: x, warn_fusion_breaks=False), T.Compose(lambda x: x, warn_fusion_breaks=False)]
        )
        mv({"image": torch.ones(3, 16, 16)}, rng=np.random.default_rng(0))
    with pytest.warns(T.FusionBreakWarning):
        T.compile_pipeline(T.Compose(lambda x: x))
    with warnings.catch_warnings():
        warnings.simplefilter("error", T.FusionBreakWarning)
        T.compile_pipeline(T.Compose(lambda x: x), warn_fusion_breaks=False)


# ---------------------------------------------------------------------------------------------------------------
# register_translator: custom (module_prefix, class_name) matchers, predicates, precedence
# ---------------------------------------------------------------------------------------------------------------
def test_register_translator_by_module_prefix_class_name_and_decorator():
    ext = _mock("mylib.augment._impl", "HFlip", prob=0.35)

    with pytest.warns(T.FusionBreakWarning):
        T.Compose(ext).explain()

    @T.register_translator(("mylib.augment", "HFlip"))
    def _hflip(fn):
        return T.Flip(p=fn.prob)

    try:
        op = _lowered(ext)
        assert op == T.Flip(p=0.35) and op.translated_from == "mylib.augment.HFlip"
        _fused_clean(ext)
        report = T.Compose(ext, T.RandomCrop(8)).explain()
        assert "mylib.augment.HFlip" in str(report) and "translated" in str(report)
        # a different module prefix with the same class name does not match
        other = _mock("otherlib", "HFlip", prob=0.5)
        assert isinstance(_lowered(other), _UnmarkedCallable)
        # prefixes match whole dotted components only
        assert isinstance(_lowered(_mock("mylib.augmentation", "HFlip", prob=0.5)), _UnmarkedCallable)
    finally:
        assert T.unregister_translator(_hflip) == 1
    assert isinstance(_lowered(ext), _UnmarkedCallable)


def test_register_translator_predicate_precedence_and_decline_reason():
    class Thing:
        marker = True

        def __call__(self, x):
            return x

    thing = Thing()

    def _to_flip(fn):
        return T.Flip(p=0.1)

    def _to_vflip(fn):
        return T.Flip(p=0.2, axis=-2)

    T.register_translator(lambda fn: getattr(fn, "marker", False), _to_flip)
    try:
        assert _lowered(thing) == T.Flip(p=0.1)
        T.register_translator(lambda fn: getattr(fn, "marker", False), _to_vflip)
        assert _lowered(thing) == T.Flip(p=0.2, axis=-2)  # latest registration wins
    finally:
        T.unregister_translator(_to_flip)
        T.unregister_translator(_to_vflip)

    def _declines(fn):
        return T.decline("only RGB is supported")

    T.register_translator(lambda fn: getattr(fn, "marker", False), _declines)
    try:
        op = _lowered(thing)
        assert isinstance(op, _UnmarkedCallable) and op.untranslated_reason == "only RGB is supported"
        with pytest.warns(T.FusionBreakWarning, match="only RGB is supported"):
            T.Compose(thing).explain()
    finally:
        T.unregister_translator(_declines)

    def _boom(fn):
        raise RuntimeError("bad translator")

    T.register_translator(lambda fn: getattr(fn, "marker", False), _boom)
    try:
        op = _lowered(thing)
        assert isinstance(op, _UnmarkedCallable) and "bad translator" in op.untranslated_reason
    finally:
        T.unregister_translator(_boom)

    def _plain(fn):
        return lambda x: x + 1

    T.register_translator(lambda fn: getattr(fn, "marker", False), _plain)
    try:
        assert isinstance(_lowered(thing), _UnmarkedCallable)
    finally:
        T.unregister_translator(_plain)

    with pytest.raises(TypeError):
        T.register_translator(123, _plain)
    with pytest.raises(ValueError):
        T.register_translator(("only-one",), _plain)


def test_explain_reports_translated_ops_original_to_native():
    ext = T.Compose(
        _mock(V2, "RandomHorizontalFlip", p=0.5),
        _mock(V2, "RandomResizedCrop", size=[32, 32], scale=(0.4, 1.0), ratio=(0.75, 4 / 3), antialias=True),
        _mock(V2, "Normalize", mean=[0.5] * 3, std=[0.5] * 3),
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error", T.FusionBreakWarning)
        report = ext.explain()
    assert not report.has_fusion_breaks
    translated = [o.translated_from for o in report.branches[0].ops]
    assert translated == [
        "torchvision.transforms.v2.RandomHorizontalFlip",
        "torchvision.transforms.v2.RandomResizedCrop",
        "torchvision.transforms.v2.Normalize",
    ]
    text = str(report)
    assert "Flip (image)" in text and "<- torchvision.transforms.v2.RandomHorizontalFlip" in text
    assert "translated to native fused op, zero fusion break" in text
    assert report.branches[0].decode_site == "partial_crop_commuted (Flip -> RandomResizedCrop)"
    assert report.branches[0].view_site.startswith("view_frames")


# ---------------------------------------------------------------------------------------------------------------
# Real torchvision (v1 and v2): same lowering, equivalent results, zero warnings
# ---------------------------------------------------------------------------------------------------------------
@pytest.fixture(params=["v1", "v2"])
def tv(request):
    pytest.importorskip("torchvision")
    if request.param == "v1":
        import torchvision.transforms as tvt
    else:
        import torchvision.transforms.v2 as tvt
    return tvt


def test_real_torchvision_pipeline_lowers_with_zero_fusion_break(tv):
    ext = tv.Compose(
        [
            tv.RandomResizedCrop(32, scale=(0.4, 0.9)),
            tv.RandomHorizontalFlip(0.3),
            tv.RandomVerticalFlip(0.1),
            tv.ColorJitter(0.4, 0.4, 0.2, 0.1),
            tv.RandomGrayscale(0.2),
            tv.GaussianBlur(5, (0.1, 2.0)),
            tv.RandomSolarize(0.5, p=0.2),
            tv.Normalize([0.5] * 3, [0.2] * 3),
            tv.RandomApply([tv.CenterCrop(16)], p=0.5),
            tv.RandomChoice([tv.Resize((8, 8)), tv.Resize((12, 12))]),
        ]
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error", T.FusionBreakWarning)
        tf = T.Compose(ext)
        report = tf.explain()
        tf.compile()
    assert not report.has_fusion_breaks
    types = [type(o) for o in tf.ops]
    assert types == [
        T.RandomResizedCrop,
        T.Flip,
        T.Flip,
        T.ColorJitter,
        T.Grayscale,
        T.GaussianBlur,
        T.Solarize,
        T.Normalize,
        T.RandomApply,
        T.RandomChoice,
    ]
    assert tf.ops[0] == T.RandomResizedCrop((32, 32), scale=(0.4, 0.9))
    assert tf.ops[3] == T.ColorJitter(0.4, 0.4, 0.2, 0.1, p=1.0)
    out = tf({"image": torch.rand(3, 64, 64)}, rng=np.random.default_rng(0))
    assert out["image"].shape[-3] == 3 and out["image"].shape[-2:] in {torch.Size([8, 8]), torch.Size([12, 12])}


@pytest.mark.parametrize("threshold", [1, 1.0, 2, 128, 128.5, 200, 255])
def test_random_solarize_on_uint8_images_matches_torchvision(tv, threshold):
    x = torch.arange(256, dtype=torch.uint8).repeat(3, 1).reshape(3, 16, 16)
    ext = tv.RandomSolarize(threshold, p=1.0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", T.FusionBreakWarning)  # the ambiguous threshold runs the torchvision op as-is
        got = T.Compose(ext)({"image": x}, rng=np.random.default_rng(0))["image"]
    want = ext(x)
    assert got.dtype == torch.uint8 and torch.equal(got, want), f"threshold={threshold}"


def test_random_solarize_declines_the_threshold_whose_unit_is_ambiguous(tv):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", T.FusionBreakWarning)
        assert isinstance(_lowered(tv.RandomSolarize(1.0, p=1.0)), _UnmarkedCallable)
    assert isinstance(_lowered(tv.RandomSolarize(0.5, p=1.0)), T.Solarize)
    assert _lowered(tv.RandomSolarize(128.5, p=1.0)).threshold == 129.0


def test_real_torchvision_deterministic_ops_match_torchvision_numerically(tv):
    x = torch.rand(3, 40, 56)
    cases = [
        (tv.Resize((24, 32)), None),
        (tv.CenterCrop(16), None),
        (tv.Normalize([0.5, 0.4, 0.3], [0.2, 0.25, 0.3]), None),
        (tv.RandomHorizontalFlip(1.0), None),
        (tv.RandomVerticalFlip(1.0), None),
        (tv.RandomSolarize(0.5, p=1.0), None),
        (tv.GaussianBlur(5, (1.0, 1.0)), 1e-5),
        (tv.RandomGrayscale(1.0), 2e-3),
        (tv.Grayscale(num_output_channels=3), 2e-3),
    ]
    for ext, atol in cases:
        op = _lowered(ext)
        assert not isinstance(op, _UnmarkedCallable), type(ext).__name__
        got = T.Compose(ext)({"image": x}, rng=np.random.default_rng(0))["image"]
        want = ext(x)
        assert got.shape == want.shape, type(ext).__name__
        torch.testing.assert_close(got, want, rtol=0, atol=atol if atol is not None else 1e-5)


def test_real_torchvision_unsupported_ops_fall_back_and_still_run(tv):
    for ext in (tv.Resize(24), tv.RandomCrop(8, padding=2), tv.Grayscale(1)):
        with pytest.warns(T.FusionBreakWarning, match="not lowered to a native op"):
            tf = T.Compose(ext)
            tf.explain()
        out = tf({"image": torch.rand(3, 16, 16)}, rng=np.random.default_rng(0))["image"]
        assert out.shape == ext(torch.rand(3, 16, 16)).shape
