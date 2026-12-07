"""Zero-import registry that lowers recognizable external callables into native, fusable ops.

Plain callables work directly inside ``Compose``, ``MultiView``, ``RandomApply`` and ``RandomChoice``. Before an
external callable is wrapped as an opaque Python call (which breaks partial decode and GPU fusion and emits a
``FusionBreakWarning``), it is looked up here. A hit lowers it into the equivalent native op (for example
``torchvision.transforms.v2.RandomResizedCrop`` -> :class:`~stable_datasets.transforms.RandomResizedCrop`), so
pipelines written against ``torchvision`` or ``torchaudio`` fuse with zero warnings.

Importing this module never imports ``torchvision``, ``torchaudio`` or ``jax``: callables match on
``(module_prefix, class_name)`` of ``type(fn)`` (or on a custom predicate), and translators read parameters by
duck typing. A translator never mis-translates silently: when an op has parameters or modes the native op cannot
reproduce, it returns ``None`` (optionally via :func:`decline` to record why) and the callable runs as-is.

Extend the registry with :func:`register_translator`::

    from stable_datasets.transforms import Flip, register_translator

    @register_translator(("mylib.augment", "HFlip"))
    def _hflip(fn):
        return Flip(p=fn.p)

    @register_translator(lambda fn: getattr(fn, "is_my_flip", False))
    def _flip_by_predicate(fn):
        return Flip(p=fn.prob)
"""

from __future__ import annotations

import threading
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any


__all__ = [
    "TranslationResult",
    "decline",
    "public_name",
    "register_translator",
    "translate_callable",
    "unregister_translator",
]


Translator = Callable[[Any], Any]
Matcher = Callable[[Any], bool]

_TLS = threading.local()


def decline(reason: str) -> None:
    """Record why a translator cannot lower the current callable, and return ``None``.

    Use as ``return decline("size=int resizes the shorter edge")`` inside a translator. The reason is shown by
    ``explain()`` and in the ``FusionBreakWarning`` for the callable that runs as-is.
    """
    _TLS.reason = str(reason)
    return None


def _take_reason() -> str | None:
    reason = getattr(_TLS, "reason", None)
    _TLS.reason = None
    return reason


@dataclass(frozen=True)
class TranslationResult:
    """Outcome of :func:`translate_callable`.

    ``node`` is the lowered native op/combinator (``None`` if not lowered), ``matched`` says whether any translator
    recognized the callable, and ``reason`` explains a declined translation. ``origin`` is the public dotted name of
    the external callable's class.
    """

    node: Any
    matched: bool
    reason: str | None
    origin: str


@dataclass(frozen=True)
class _Entry:
    module_prefix: str | None
    class_names: frozenset[str] | None
    predicate: Matcher | None
    translator: Translator

    def matches(self, fn: Any) -> bool:
        if self.predicate is not None:
            try:
                return bool(self.predicate(fn))
            except Exception:
                return False
        cls = type(fn)
        mod = getattr(cls, "__module__", "") or ""
        assert self.module_prefix is not None
        if not (mod == self.module_prefix or mod.startswith(self.module_prefix + ".")):
            return False
        if self.class_names is None:
            return True
        return cls.__name__ in self.class_names or getattr(cls, "__qualname__", "") in self.class_names


_REGISTRY: list[_Entry] = []
_BUILTINS_LOADED = False


def public_name(fn: Any) -> str:
    """Public dotted name of ``fn``'s class, dropping private submodules (``torchvision.transforms.v2.Resize``)."""
    cls = type(fn)
    parts = (getattr(cls, "__module__", "") or "").split(".")
    cut = next((i for i, p in enumerate(parts) if p.startswith("_")), len(parts))
    parts = parts[:cut]
    if len(parts) >= 2 and parts[-1] == parts[-2]:
        parts = parts[:-1]
    return ".".join([*parts, getattr(cls, "__qualname__", cls.__name__)])


def register_translator(match: Any, translator: Translator | None = None) -> Any:
    """Register a translator lowering an external callable into a native op (usable as a decorator).

    ``match`` is either a ``(module_prefix, class_name)`` pair (``class_name`` may also be a collection of names or
    ``None`` for every class of the module prefix), matched against ``type(fn).__module__`` and the class
    ``__name__`` / ``__qualname__`` without importing the external package, or a predicate ``fn -> bool``.

    ``translator(fn)`` returns a native ``Op`` / combinator (or any callable), or ``None`` to decline (call
    :func:`decline` first to record why). Later registrations take precedence over earlier ones and over the
    built-in ``torchvision`` / ``torchaudio`` translators. Returns ``translator`` so it works as ``@decorator``.
    """
    if translator is None:

        def _decorator(t: Translator) -> Translator:
            register_translator(match, t)
            return t

        return _decorator
    if not callable(translator):
        raise TypeError(f"translator must be callable, got {type(translator).__name__}")
    _ensure_builtins()
    _REGISTRY.insert(0, _make_entry(match, translator))
    return translator


def unregister_translator(translator: Translator) -> int:
    """Remove every registration of ``translator``; returns how many entries were removed."""
    before = len(_REGISTRY)
    _REGISTRY[:] = [e for e in _REGISTRY if e.translator is not translator]
    return before - len(_REGISTRY)


def _make_entry(match: Any, translator: Translator) -> _Entry:
    if isinstance(match, tuple):
        if len(match) != 2:
            raise ValueError(f"match tuple must be (module_prefix, class_name), got {match!r}")
        prefix, names = match
        if not isinstance(prefix, str) or not prefix:
            raise TypeError("module_prefix must be a non-empty string")
        if names is None or names == "*":
            class_names = None
        elif isinstance(names, str):
            class_names = frozenset({names})
        else:
            class_names = frozenset(str(n) for n in names)
        return _Entry(prefix, class_names, None, translator)
    if callable(match):
        return _Entry(None, None, match, translator)
    raise TypeError(f"match must be a (module_prefix, class_name) tuple or a predicate, got {type(match).__name__}")


def translate_callable(fn: Any) -> TranslationResult:
    """Look ``fn`` up in the registry and lower it into a native op if a translator recognizes it cleanly."""
    _ensure_builtins()
    origin = public_name(fn)
    matched = False
    reason: str | None = None
    for entry in tuple(_REGISTRY):
        if not entry.matches(fn):
            continue
        matched = True
        _take_reason()
        try:
            node = entry.translator(fn)
        except Exception as exc:
            node = None
            _take_reason()
            reason = f"translator raised {type(exc).__name__}: {exc}"
        else:
            if node is not None:
                _take_reason()
                return TranslationResult(node, True, None, origin)
            reason = _take_reason() or reason
    return TranslationResult(None, matched, reason, origin)


def _ensure_builtins() -> None:
    global _BUILTINS_LOADED
    if _BUILTINS_LOADED:
        return
    _BUILTINS_LOADED = True
    _register_builtins()


# ---------------------------------------------------------------------------------------------------------------
# Duck-typed parameter helpers (never import the external package)
# ---------------------------------------------------------------------------------------------------------------


def _seq(value: Any) -> list[Any] | None:
    if isinstance(value, (str, bytes)) or value is None:
        return None
    try:
        return list(value)
    except TypeError:
        return None


def _hw(size: Any) -> tuple[int, int] | None:
    """``(h, w)`` for an int (square), or a 1/2-element sequence (``torchvision._setup_size`` semantics)."""
    if isinstance(size, bool):
        return None
    if isinstance(size, int):
        return (size, size)
    s = _seq(size)
    if s is None or len(s) not in (1, 2) or not all(isinstance(v, int) and not isinstance(v, bool) for v in s):
        return None
    return (s[0], s[0]) if len(s) == 1 else (s[0], s[1])


def _interp(mode: Any) -> str | None:
    val = getattr(mode, "value", mode)
    return val if isinstance(val, str) and val in ("bilinear", "nearest", "bicubic") else None


def _floats(value: Any) -> tuple[float, ...] | None:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return (float(value),)
    s = _seq(value)
    if s is None:
        return None
    try:
        return tuple(float(v) for v in s)
    except (TypeError, ValueError):
        return None


def _symmetric(rng: Any, *, center: float, name: str) -> float | None:
    """Half-width of a ``(center - h, center + h)`` jitter range (``None`` rng means no jitter)."""
    if rng is None:
        return 0.0
    vals = _floats(rng)
    if vals is None or len(vals) != 2:
        return decline(f"{name}={rng!r} is not a (min, max) range")  # type: ignore[return-value]
    lo, hi = vals
    if abs((lo + hi) / 2.0 - center) > 1e-6:
        return decline(f"{name}={tuple(vals)} is not symmetric around {center:g}")  # type: ignore[return-value]
    return round(float(hi - center), 12)


def _children(fn: Any) -> list[Any] | None:
    kids = _seq(getattr(fn, "transforms", None))
    return kids if kids else None


# ---------------------------------------------------------------------------------------------------------------
# torchvision.transforms / torchvision.transforms.v2
# ---------------------------------------------------------------------------------------------------------------


def _tv_random_resized_crop(fn: Any) -> Any:
    from .ops import RandomResizedCrop

    size = _hw(getattr(fn, "size", None))
    if size is None:
        return decline(f"unsupported size={getattr(fn, 'size', None)!r}")
    mode = _interp(getattr(fn, "interpolation", "bilinear"))
    if mode not in ("bilinear", "nearest"):
        return decline(f"interpolation={getattr(fn, 'interpolation', None)!r} is not bilinear/nearest")
    if getattr(fn, "antialias", True) is False:
        return decline("antialias=False has no native equivalent")
    scale, ratio = _floats(getattr(fn, "scale", None)), _floats(getattr(fn, "ratio", None))
    if scale is None or ratio is None or len(scale) != 2 or len(ratio) != 2:
        return decline("scale/ratio must be (min, max) pairs")
    return RandomResizedCrop(size, scale=(scale[0], scale[1]), ratio=(ratio[0], ratio[1]), interpolation=mode)


def _tv_resize(fn: Any) -> Any:
    from .ops import Resize

    raw = getattr(fn, "size", None)
    seq = _seq(raw)
    if isinstance(raw, int) and not isinstance(raw, bool):
        size: Any = raw
    elif seq is not None and len(seq) == 1 and isinstance(seq[0], int) and not isinstance(seq[0], bool):
        size = seq[0]
    else:
        size = _hw(raw)
    if size is None or (isinstance(size, int) and size < 1):
        return decline(f"unsupported size={raw!r}")
    if getattr(fn, "max_size", None) is not None:
        return decline("max_size is not supported")
    mode = _interp(getattr(fn, "interpolation", "bilinear"))
    if mode is None:
        return decline(f"interpolation={getattr(fn, 'interpolation', None)!r} is not bilinear/nearest/bicubic")
    if mode != "nearest" and getattr(fn, "antialias", True) is False:
        return decline("antialias=False has no native equivalent")
    return Resize(size, interpolation=mode)


def _tv_center_crop(fn: Any) -> Any:
    from .ops import CenterCrop

    size = _hw(getattr(fn, "size", None))
    return CenterCrop(size) if size is not None else decline(f"unsupported size={getattr(fn, 'size', None)!r}")


def _tv_random_crop(fn: Any) -> Any:
    from .ops import RandomCrop

    size = _hw(getattr(fn, "size", None))
    if size is None:
        return decline(f"unsupported size={getattr(fn, 'size', None)!r}")
    padding = getattr(fn, "padding", None)
    if padding is not None and any(v != 0 for v in (_seq(padding) if _seq(padding) is not None else [padding])):
        return decline("padding is not supported")
    if getattr(fn, "pad_if_needed", False):
        return decline("pad_if_needed=True is not supported")
    return RandomCrop(size)


def _tv_flip(axis: int) -> Translator:
    def _translate(fn: Any) -> Any:
        from .ops import Flip

        p = getattr(fn, "p", None)
        return Flip(p=float(p), axis=axis) if isinstance(p, (int, float)) else decline(f"unsupported p={p!r}")

    return _translate


def _tv_color_jitter(fn: Any) -> Any:
    from .ops import ColorJitter

    b = _symmetric(getattr(fn, "brightness", None), center=1.0, name="brightness")
    c = _symmetric(getattr(fn, "contrast", None), center=1.0, name="contrast")
    s = _symmetric(getattr(fn, "saturation", None), center=1.0, name="saturation")
    h = _symmetric(getattr(fn, "hue", None), center=0.0, name="hue")
    if b is None or c is None or s is None or h is None:
        return None
    return ColorJitter(brightness=b, contrast=c, saturation=s, hue=h, p=1.0)


def _tv_random_grayscale(fn: Any) -> Any:
    from .ops import Grayscale

    p = getattr(fn, "p", None)
    return Grayscale(p=float(p)) if isinstance(p, (int, float)) else decline(f"unsupported p={p!r}")


def _tv_grayscale(fn: Any) -> Any:
    from .ops import Grayscale

    if getattr(fn, "num_output_channels", 1) != 3:
        return decline("num_output_channels=1 changes the channel count; native Grayscale keeps 3 channels")
    return Grayscale(p=1.0)


def _tv_gaussian_blur(fn: Any) -> Any:
    from .ops import GaussianBlur

    ks = _hw(getattr(fn, "kernel_size", None))
    if ks is None:
        return decline(f"unsupported kernel_size={getattr(fn, 'kernel_size', None)!r}")
    sig = _floats(getattr(fn, "sigma", None))
    if sig is None or len(sig) not in (1, 2):
        return decline(f"unsupported sigma={getattr(fn, 'sigma', None)!r}")
    lo, hi = (sig[0], sig[0]) if len(sig) == 1 else (sig[0], sig[1])
    # torchvision orders the kernel as (kx, ky) = (width, height); the native op takes (height, width).
    sigma: float | tuple[float, float] = lo if lo == hi else (lo, hi)
    return GaussianBlur(kernel_size=ks[0] if ks[0] == ks[1] else (ks[1], ks[0]), sigma=sigma, p=1.0)


def _tv_random_solarize(fn: Any) -> Any:
    from .ops import Solarize

    t, p = getattr(fn, "threshold", None), getattr(fn, "p", None)
    if isinstance(t, bool) or not isinstance(t, (int, float)) or not isinstance(p, (int, float)):
        return decline(f"unsupported threshold={t!r} / p={p!r}")
    if t == 1:
        return decline(
            "threshold=1 is the whole float range but a single grey level on uint8 images, and the native op cannot "
            "tell which one the pipeline feeds it"
        )
    if not 0 <= t <= 255:
        return decline(f"threshold={t!r} is outside both the float range [0, 1] and the uint8 range [0, 255]")
    # A threshold <= 1 is a fraction of full scale (float images); a larger one is a uint8 level. Native Solarize
    # takes the fraction for either, so the level becomes ``t / 255`` and holds after any op has produced floats.
    return Solarize(threshold=float(t) if t < 1 else t / 255.0, p=float(p))


def _tv_level(value: Any, name: str) -> tuple[float, ...] | None:
    """A ``torchvision`` pixel value (one number or one per channel, in the image's own scale) as fractions of the full
    range, or a declined translation when the scale cannot be told: ``[0, 1)`` reads as a float image and ``(1, 255]``
    as uint8 levels (zero is both); ``1`` is a whole float range but a single uint8 level."""
    vals = _floats(value)
    if vals is None or not vals:
        return decline(f"unsupported {name}={value!r}")  # type: ignore[return-value]
    if all(0 <= v < 1 for v in vals):
        return vals
    if all(v == 0 or 1 < v <= 255 for v in vals):
        return tuple(v / 255.0 for v in vals)
    return decline(  # type: ignore[return-value]
        f"{name}={value!r} is ambiguous between the float range [0, 1] and uint8 levels, and the native op takes a "
        "fraction of the full range"
    )


def _tv_warp_kwargs(fn: Any) -> dict[str, Any] | None:
    """The ``interpolation`` / ``fill`` of a warp, or ``None`` (declined) when the native warp cannot match it."""
    if getattr(fn, "center", None) is not None:
        return decline("a custom center is not supported")  # type: ignore[return-value]
    mode = _interp(getattr(fn, "interpolation", "nearest"))
    if mode not in ("bilinear", "nearest"):
        return decline(f"interpolation={getattr(fn, 'interpolation', None)!r} is not bilinear/nearest")  # type: ignore[return-value]
    fill = getattr(fn, "fill", 0)
    fill = _tv_level(0 if fill is None else fill, "fill")
    return None if fill is None else {"interpolation": mode, "fill": fill}


def _tv_random_rotation(fn: Any) -> Any:
    from .ops import RandomRotation

    if getattr(fn, "expand", False):
        return decline("expand=True changes the output size")
    kw, degrees = _tv_warp_kwargs(fn), _floats(getattr(fn, "degrees", None))
    if kw is None:
        return None
    return (
        RandomRotation((degrees[0], degrees[1]), **kw)
        if degrees and len(degrees) == 2
        else decline("unsupported degrees")
    )


def _tv_random_affine(fn: Any) -> Any:
    from .ops import RandomAffine

    kw, degrees = _tv_warp_kwargs(fn), _floats(getattr(fn, "degrees", None))
    if kw is None:
        return None
    if not degrees or len(degrees) != 2:
        return decline("unsupported degrees")
    translate, scale, shear = (getattr(fn, a, None) for a in ("translate", "scale", "shear"))
    pairs = [None if v is None else _floats(v) for v in (translate, scale)]
    shear_v = None if shear is None else _floats(shear)
    if any(v is not None and len(v) != 2 for v in pairs) or (shear is not None and shear_v is None):
        return decline("unsupported translate / scale / shear")
    if shear_v is not None and len(shear_v) not in (1, 2, 4):
        return decline(f"unsupported shear={shear!r}")
    return RandomAffine(
        (degrees[0], degrees[1]),
        translate=pairs[0],
        scale=pairs[1],
        shear=None if shear_v is None else (shear_v[0] if len(shear_v) == 1 else shear_v),
        **kw,
    )


def _tv_random_perspective(fn: Any) -> Any:
    from .ops import RandomPerspective

    kw, p, scale = _tv_warp_kwargs(fn), getattr(fn, "p", None), getattr(fn, "distortion_scale", None)
    if kw is None:
        return None
    if not isinstance(p, (int, float)) or not isinstance(scale, (int, float)):
        return decline(f"unsupported p={p!r} / distortion_scale={scale!r}")
    return RandomPerspective(float(scale), float(p), **kw)


def _tv_random_erasing(fn: Any) -> Any:
    from .ops import RandomErasing

    p, scale, ratio = getattr(fn, "p", None), _floats(getattr(fn, "scale", None)), _floats(getattr(fn, "ratio", None))
    if not isinstance(p, (int, float)) or scale is None or ratio is None or len(scale) != 2 or len(ratio) != 2:
        return decline("p must be a number and scale / ratio (min, max) pairs")
    value = getattr(fn, "value", 0)
    if value is None or (isinstance(value, str) and value == "random"):
        level: Any = "random"
    else:
        level = _tv_level(value, "value")
        if level is None:
            return None
        level = level[0] if len(level) == 1 else level
    return RandomErasing(float(p), (scale[0], scale[1]), (ratio[0], ratio[1]), level)


def _tv_p_op(native: str, *attrs: str) -> Translator:
    """A translator for ``RandomX(*attrs, p)`` ops whose native class takes the same arguments."""

    def _translate(fn: Any) -> Any:
        from . import ops

        args = [getattr(fn, a, None) for a in (*attrs, "p")]
        if not all(isinstance(a, (int, float)) and not isinstance(a, bool) for a in args):
            return decline(f"unsupported {dict(zip((*attrs, 'p'), args))}")
        return getattr(ops, native)(*args)

    return _translate


def _tv_random_channel_permutation(fn: Any) -> Any:
    from .ops import RandomChannelPermutation

    return RandomChannelPermutation(1.0)


def _tv_gaussian_noise(fn: Any) -> Any:
    from .timeseries import GaussianNoise

    mean, sigma, clip = (getattr(fn, a, None) for a in ("mean", "sigma", "clip"))
    if not isinstance(mean, (int, float)) or not isinstance(sigma, (int, float)) or not isinstance(clip, bool):
        return decline(f"unsupported mean={mean!r} / sigma={sigma!r} / clip={clip!r}")
    return GaussianNoise(float(sigma), mean=float(mean), clip=clip, time_axis=None)


def _tv_rand_augment(fn: Any) -> Any:
    from .ops import RandAugment

    kw = _tv_warp_kwargs(fn)
    if kw is None:
        return None
    n, m, bins = (getattr(fn, a, None) for a in ("num_ops", "magnitude", "num_magnitude_bins"))
    if not all(isinstance(v, int) for v in (n, m, bins)):
        return decline("num_ops, magnitude and num_magnitude_bins must be integers")
    return RandAugment(n, m, bins, **kw)


def _tv_normalize(fn: Any) -> Any:
    from .ops import Normalize

    mean, std = _floats(getattr(fn, "mean", None)), _floats(getattr(fn, "std", None))
    if mean is None or std is None or len(mean) != len(std):
        return decline("mean/std must be equal-length numbers or sequences")
    return Normalize(mean=mean, std=std)


def _tv_to_image(fn: Any) -> Any:
    from .ops import ToImage

    return ToImage()


def _tv_to_dtype(fn: Any) -> Any:
    from .ops import ToImage

    dtype = getattr(fn, "dtype", None)
    if isinstance(dtype, Mapping):
        image = {k: v for k, v in dtype.items() if getattr(k, "__name__", None) == "Image"}
        rest = [v for k, v in dtype.items() if k not in image]
        dtype = next(iter(image.values())) if len(image) == 1 and all(v is None for v in rest) else None
    if str(dtype) != "torch.float32":
        return decline(f"dtype={getattr(fn, 'dtype', None)!r} is not torch.float32")
    if not getattr(fn, "scale", False):
        return decline("scale=False casts without scaling; native ToImage scales uint8 to [0, 1]")
    return ToImage()


def _tv_rgb(fn: Any) -> Any:
    from .ops import RGB

    return RGB()


def _tv_compose(fn: Any) -> Any:
    from .compose import Compose

    kids = _children(fn)
    return Compose(*kids) if kids else decline("empty Compose")


def _tv_random_apply(fn: Any) -> Any:
    from .random import RandomApply, fold_random_apply

    kids, p = _children(fn), getattr(fn, "p", None)
    if not kids or not isinstance(p, (int, float)):
        return decline("RandomApply needs transforms and a numeric p")
    return fold_random_apply(RandomApply(kids, p=float(p)))


def _tv_random_choice(fn: Any) -> Any:
    from .random import RandomChoice

    kids = _children(fn)
    if not kids:
        return decline("empty RandomChoice")
    p = getattr(fn, "p", None)
    probs = None if p is None else _floats(p)
    if p is not None and probs is None:
        return decline(f"unsupported p={p!r}")
    return RandomChoice(kids, p=probs)


# ---------------------------------------------------------------------------------------------------------------
# torchaudio.transforms (lowered only when parameters map cleanly onto the native audio ops)
# ---------------------------------------------------------------------------------------------------------------


def _ta_mask(native_name: str, axis: int) -> Translator:
    def _translate(fn: Any) -> Any:
        from . import audio

        if getattr(fn, "iid_masks", False):
            return decline("iid_masks=True draws one mask per batch element; the native op masks per sample")
        if getattr(fn, "axis", None) != axis:
            return decline(f"unsupported axis={getattr(fn, 'axis', None)!r}")
        width = getattr(fn, "mask_param", None)
        if not isinstance(width, int) or getattr(fn, "p", 1.0) != 1.0:
            return decline(f"unsupported mask_param={width!r} / p={getattr(fn, 'p', None)!r}")
        return getattr(audio, native_name)(max_width=width)

    return _translate


def _ta_vol(fn: Any) -> Any:
    import math

    from .audio import RandomGain

    gain, kind = getattr(fn, "gain", None), getattr(fn, "gain_type", "amplitude")
    if not isinstance(gain, (int, float)):
        return decline(f"unsupported gain={gain!r}")
    if kind == "db":
        gain_db = float(gain)
    elif gain > 0 and kind in ("amplitude", "power"):
        gain_db = (20.0 if kind == "amplitude" else 10.0) * math.log10(gain)
    else:
        return decline(f"unsupported gain_type={kind!r} / gain={gain!r}")
    if gain_db > 0.0:
        return decline("Vol clamps to [-1, 1] after amplification and the native gain does not")
    return RandomGain(gain_db=(gain_db, gain_db), p=1.0)


# ---------------------------------------------------------------------------------------------------------------
# Video: any class named UniformTemporalSubsample (pytorchvideo, torchvision when it ships one, stable_pretraining)
# ---------------------------------------------------------------------------------------------------------------

_UTS_COUNT_ATTRS = ("num_samples", "_num_samples", "num_frames", "_num_frames", "n_frames", "n_samples")
# The frame axis, as pytorchvideo names it for a (C, T, H, W) clip and as the loaders hold it, (T, C, H, W).
_UTS_FRAME_DIMS = (0, 1, -3, -4)


def _is_uniform_temporal_subsample(fn: Any) -> bool:
    return any(c.__name__ == "UniformTemporalSubsample" for c in type(fn).__mro__)


def _uniform_temporal_subsample(fn: Any) -> Any:
    from .ops import UniformTemporalSubsample

    counts = [getattr(fn, a) for a in _UTS_COUNT_ATTRS if hasattr(fn, a)]
    num = next((c for c in counts if isinstance(c, int) and not isinstance(c, bool)), None)
    if num is None:
        return decline(f"no integer sample count in {', '.join(_UTS_COUNT_ATTRS)}")
    if num <= 0:
        return decline(f"num_samples={num} is not positive")
    dim = getattr(fn, "temporal_dim", getattr(fn, "_temporal_dim", -3))
    if isinstance(dim, bool) or dim not in _UTS_FRAME_DIMS:
        return decline(f"temporal_dim={dim!r} is not the frame axis of a video clip")
    kw = {k: getattr(fn, k) for k in ("source", "target") if isinstance(getattr(fn, k, None), str)}
    return UniformTemporalSubsample(num, temporal_dim=0, **kw)


def _register_builtins() -> None:
    _REGISTRY.append(_make_entry(_is_uniform_temporal_subsample, _uniform_temporal_subsample))
    tv = "torchvision.transforms"
    for name, translator in (
        ("RandomResizedCrop", _tv_random_resized_crop),
        ("Resize", _tv_resize),
        ("CenterCrop", _tv_center_crop),
        ("RandomCrop", _tv_random_crop),
        ("RandomHorizontalFlip", _tv_flip(-1)),
        ("RandomVerticalFlip", _tv_flip(-2)),
        ("ColorJitter", _tv_color_jitter),
        ("RandomGrayscale", _tv_random_grayscale),
        ("Grayscale", _tv_grayscale),
        ("GaussianBlur", _tv_gaussian_blur),
        ("RandomSolarize", _tv_random_solarize),
        ("Normalize", _tv_normalize),
        ("ToImage", _tv_to_image),
        ("ToTensor", _tv_to_image),
        ("ToDtype", _tv_to_dtype),
        ("RGB", _tv_rgb),
        ("RandomRotation", _tv_random_rotation),
        ("RandomAffine", _tv_random_affine),
        ("RandomPerspective", _tv_random_perspective),
        ("RandomErasing", _tv_random_erasing),
        ("RandomInvert", _tv_p_op("RandomInvert")),
        ("RandomPosterize", _tv_p_op("RandomPosterize", "bits")),
        ("RandomEqualize", _tv_p_op("RandomEqualize")),
        ("RandomAutocontrast", _tv_p_op("RandomAutocontrast")),
        ("RandomAdjustSharpness", _tv_p_op("RandomAdjustSharpness", "sharpness_factor")),
        ("RandomChannelPermutation", _tv_random_channel_permutation),
        ("GaussianNoise", _tv_gaussian_noise),
        ("RandAugment", _tv_rand_augment),
        ("RandomApply", _tv_random_apply),
        ("RandomChoice", _tv_random_choice),
        ("Compose", _tv_compose),
    ):
        _REGISTRY.append(_make_entry((tv, name), translator))
    ta = "torchaudio.transforms"
    for name, translator in (
        ("TimeMasking", _ta_mask("TimeMask", 2)),
        ("FrequencyMasking", _ta_mask("FreqMask", 1)),
        ("Vol", _ta_vol),
    ):
        _REGISTRY.append(_make_entry((ta, name), translator))
