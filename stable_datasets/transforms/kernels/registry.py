"""Two-stage ``FAST`` registry for static fast-path selection at loader/pipeline construction.

Fast paths are registered at two fixed stages, ``"decode"`` (planned bytes to a canvas) and ``"view"`` (fused view ops
on the canvas), and looked up by exact static key ``(stage, codec, signature, device)``. There is no general fusion
compiler.

Lossless fast paths are active when matched (``optimize="exact"``, the default). ``optimize="approx"`` adds the
approximate ones, ``optimize="off"`` (alias ``reference=True``) bypasses ``FAST`` cleanly for debugging and equivalence
testing, and ``disable={...}`` removes single rules; see :mod:`stable_datasets.loading.optimize`.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal

from ...core.fallbacks import warn_once


FastStage = Literal["decode", "view"]
SITES: tuple[FastStage, ...] = ("decode", "view")
FastKey = tuple[str, str, tuple[Any, ...], str]


@dataclass(frozen=True)
class FastEntry:
    """One registered fast-path kernel/implementation at a fixed site."""

    name: str
    stage: FastStage
    codec: str
    signature: tuple[Any, ...]
    device: str
    fn: Callable[..., Any]
    approximate: bool = False
    tolerance: dict[str, Any] | None = None
    description: str = ""
    available: Callable[[], bool] | None = None
    prepare: Callable[..., Any] | None = None
    """Decode stage only: the CPU half of ``fn``. ``prepare(plan, planner, buf, piece_start)`` returns an object that
    ``fn(..., prepared=...)`` consumes in place of recomputing it, so a CUDA loader can run it in a CPU worker."""

    @property
    def key(self) -> FastKey:
        return (self.stage, self.codec, self.signature, self.device)

    def is_available(self) -> bool:
        return True if self.available is None else bool(self.available())


@dataclass(frozen=True)
class FastSelection:
    """Result of static ``FAST`` lookup performed at ``PlanLoader`` / pipeline construction."""

    stage: FastStage
    codec: str
    signature: tuple[Any, ...]
    device: str
    entry: FastEntry | None
    fallback_reason: str | None = None
    effective_dct_scale: str | None = None

    @property
    def matched(self) -> bool:
        return self.entry is not None

    @property
    def name(self) -> str | None:
        return None if self.entry is None else self.entry.name

    def summary(self) -> str:
        scale_part = f", dct_scale={self.effective_dct_scale}" if self.effective_dct_scale is not None else ""
        if self.entry is not None:
            kind = "approx" if self.entry.approximate else "exact"
            return (
                f"FAST[{self.entry.name}] ({kind}, codec={self.codec!r}, "
                f"sig={self.signature!r}, device={self.device!r}{scale_part})"
            )
        reason = self.fallback_reason or "no matching entry"
        return (
            f"reference (fallback: {reason}; codec={self.codec!r}, "
            f"sig={self.signature!r}, device={self.device!r}{scale_part})"
        )


# Exact static lookup table: (stage, codec, signature, device) -> FastEntry.
FAST: dict[FastKey, FastEntry] = {}
_BUILTINS_LOADED = False


def ensure_builtin_fast_paths() -> None:
    """Register built-in decode-stage / view-stage fast paths once on first registry access."""
    global _BUILTINS_LOADED
    if _BUILTINS_LOADED:
        return
    _BUILTINS_LOADED = True
    from ...codecs import gpu_jpeg, video_decode
    from . import audio, text, timeseries, views, volume
    from . import jax as jax_fast

    gpu_jpeg.register_jpeg_fast_paths()
    video_decode.register_video_fast_paths()
    views.register_view_fast_paths()
    audio.register_audio_fast_paths()
    timeseries.register_timeseries_fast_paths()
    text.register_text_fast_paths()
    volume.register_volume_fast_paths()
    jax_fast.register_jax_fast_paths()


def normalize_device(device: Any) -> str:
    """Normalize a device specifier (``"cuda:0"``, ``torch.device("cuda")``, ``"cpu"``, ``"jax"``) to canonical string."""
    if device is None:
        return "cpu"
    text = str(device).strip().lower()
    if text.startswith("cuda"):
        return "cuda"
    if text.startswith("cpu"):
        return "cpu"
    if text.startswith("jax"):
        return "jax"
    return text


def cuda_available() -> bool:
    """Return True when a CUDA device is usable by PyTorch."""
    try:
        import torch

        return bool(torch.cuda.is_available())
    except ImportError:
        return False


def cuda_triton_available() -> bool:
    """Return True when both a CUDA device and Triton are importable and usable."""
    try:
        import torch
        import triton  # noqa: F401

        return bool(torch.cuda.is_available())
    except ImportError:
        return False


def _unavailable(entry: FastEntry) -> tuple[str, str]:
    """``(what is missing, how to fix it)`` for a registered entry whose runtime check fails."""
    if entry.device == "cuda":
        try:
            import torch

            if not torch.cuda.is_available():
                return "no CUDA device is visible to PyTorch", "run on a GPU node (or use device='cpu')"
        except ImportError:
            return "PyTorch is not installed", "pip install torch"
        return "Triton is not installed", "pip install triton (it ships with CUDA builds of PyTorch)"
    if entry.device == "jax":
        return "JAX is not installed", "pip install jax"
    return "its runtime check failed", "see the entry's description"


def _validate_stage(stage: str) -> FastStage:
    if stage not in SITES:
        raise ValueError(f"FAST stage must be one of {SITES}, got {stage!r}")
    return stage  # type: ignore[return-value]


def _normalize_signature(signature: Any) -> tuple[Any, ...]:
    if isinstance(signature, tuple):
        return signature
    if isinstance(signature, str):
        return (signature,)
    return tuple(signature)


def register_fast(
    stage: FastStage,
    codec: str,
    signature: tuple[Any, ...] | str,
    device: str,
    *,
    name: str,
    fn: Callable[..., Any] | None = None,
    approximate: bool = False,
    tolerance: dict[str, Any] | None = None,
    description: str = "",
    available: Callable[[], bool] | None = None,
    prepare: Callable[..., Any] | None = None,
    overwrite: bool = False,
):
    """Register a fast path under exact key ``(stage, codec, signature, device)``.

    Can be called directly with ``fn=...`` or used as a decorator ``@register_fast(...)``.
    """
    valid_stage = _validate_stage(stage)
    norm_sig = _normalize_signature(signature)
    norm_dev = normalize_device(device)
    key: FastKey = (valid_stage, str(codec), norm_sig, norm_dev)

    def _register(func: Callable[..., Any]) -> FastEntry:
        if not overwrite and key in FAST:
            existing = FAST[key]
            raise ValueError(
                f"FAST key {key!r} is already registered to {existing.name!r}; pass overwrite=True to replace"
            )
        entry = FastEntry(
            name=name,
            stage=valid_stage,
            codec=str(codec),
            signature=norm_sig,
            device=norm_dev,
            fn=func,
            approximate=bool(approximate),
            tolerance=None if tolerance is None else dict(tolerance),
            description=description,
            available=available,
            prepare=prepare,
        )
        FAST[key] = entry
        return entry

    if fn is not None:
        return _register(fn)
    return _register


def register_view_torch(
    codec: str,
    signature: tuple[Any, ...] | str,
    name: str,
    fn: Callable[..., Any],
    *,
    approximate: bool = False,
    tolerance: dict[str, Any] | None = None,
    description: str = "",
    cuda_ok: Callable[[], bool] = cuda_available,
) -> None:
    """Register one view-stage ``"view"`` kernel for both PyTorch devices (``cpu`` and ``cuda``)."""
    for device, suffix, label, available in (
        ("cpu", "cpu", "CPU", None),
        ("cuda", "gpu", "GPU", cuda_ok),
    ):
        register_fast(
            "view",
            codec,
            signature,
            device,
            name=f"{name}.{suffix}",
            fn=fn,
            approximate=approximate,
            tolerance=tolerance,
            description=f"{label} {description}",
            available=available,
            overwrite=True,
        )


def unregister_fast(stage: FastStage, codec: str, signature: tuple[Any, ...] | str, device: str) -> FastEntry | None:
    """Remove and return a registered ``FAST`` entry if present (useful for test cleanup)."""
    valid_stage = _validate_stage(stage)
    key: FastKey = (valid_stage, str(codec), _normalize_signature(signature), normalize_device(device))
    return FAST.pop(key, None)


def lookup_fast(stage: FastStage, codec: str, signature: tuple[Any, ...] | str, device: str) -> FastEntry | None:
    """Exact static lookup in ``FAST[(stage, codec, signature, device)]`` without side effects."""
    ensure_builtin_fast_paths()
    valid_stage = _validate_stage(stage)
    key: FastKey = (valid_stage, str(codec), _normalize_signature(signature), normalize_device(device))
    return FAST.get(key)


def select_fast(
    stage: FastStage,
    codec: str,
    signature: tuple[Any, ...] | str,
    device: Any = "cpu",
    *,
    reference: bool = False,
    effective_dct_scale: str | None = None,
) -> FastSelection:
    """Statically select a ``FAST`` entry at loader/pipeline construction time.

    When ``reference=True``, always bypasses ``FAST`` and records ``fallback_reason="reference=True"``.
    When an entry exists for the exact key but its runtime ``available()`` check fails (e.g. CUDA/Triton
    unavailable on a CPU host), returns a fallback selection naming the reason.
    """
    ensure_builtin_fast_paths()
    valid_stage = _validate_stage(stage)
    norm_sig = _normalize_signature(signature)
    norm_dev = normalize_device(device)

    if reference:
        return FastSelection(
            stage=valid_stage,
            codec=str(codec),
            signature=norm_sig,
            device=norm_dev,
            entry=None,
            fallback_reason="reference=True",
            effective_dct_scale=effective_dct_scale,
        )

    entry = lookup_fast(valid_stage, str(codec), norm_sig, norm_dev)
    if entry is None:
        return FastSelection(
            stage=valid_stage,
            codec=str(codec),
            signature=norm_sig,
            device=norm_dev,
            entry=None,
            fallback_reason=f"no FAST entry for {(valid_stage, str(codec), norm_sig, norm_dev)!r}",
            effective_dct_scale=effective_dct_scale,
        )

    if not entry.is_available():
        missing, fix = _unavailable(entry)
        warn_once(
            f"fast:{entry.name}",
            f"FAST path {entry.name!r} is unavailable ({missing}): running the reference path, which is much slower",
            fix=fix,
            stacklevel=3,
        )
        return FastSelection(
            stage=valid_stage,
            codec=str(codec),
            signature=norm_sig,
            device=norm_dev,
            entry=None,
            fallback_reason=f"FAST entry {entry.name!r} unavailable on current runtime ({norm_dev})",
            effective_dct_scale=effective_dct_scale,
        )

    return FastSelection(
        stage=valid_stage,
        codec=str(codec),
        signature=norm_sig,
        device=norm_dev,
        entry=entry,
        fallback_reason=None,
        effective_dct_scale=effective_dct_scale,
    )


def list_fast(
    *,
    stage: FastStage | None = None,
    codec: str | None = None,
    device: str | None = None,
) -> list[FastEntry]:
    """List registered ``FAST`` entries, optionally filtered by ``stage``, ``codec``, or ``device``."""
    ensure_builtin_fast_paths()
    if stage is not None:
        _validate_stage(stage)
    norm_dev = None if device is None else normalize_device(device)
    out = []
    for entry in FAST.values():
        if stage is not None and entry.stage != stage:
            continue
        if codec is not None and entry.codec != codec:
            continue
        if norm_dev is not None and entry.device != norm_dev:
            continue
        out.append(entry)
    return out


def decode_signature(codec: Any) -> tuple[Any, ...]:
    """Compute the exact decode-stage ``"decode"`` signature tuple for a codec instance."""
    if hasattr(codec, "decode_signature") and callable(codec.decode_signature):
        return _normalize_signature(codec.decode_signature())
    return ("regions",)


def view_signature(transform: Any, *, modality: str | None = None) -> tuple[Any, ...]:
    """Compute the exact view-stage ``"view"`` signature tuple for a transform pipeline."""
    from .views import match_view_plan

    plan = match_view_plan(transform, modality=modality)
    if plan is None or plan.signature is None:
        return ("unmatched",)
    return _normalize_signature(plan.signature)
