"""Decode registry: planned bytes to pixels, looked up by ``(codec, signature, device)``.

Entries are the CPU and CUDA decoders (``gpu_h264``, NVDEC, restart-JPEG, clip JPEG). A caller asks
:func:`select_decode` for one key and runs the entry, or decodes with the codec's reference path when none matches.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from ..core.fallbacks import warn_once


DecodeKey = tuple[str, tuple[Any, ...], str]


@dataclass(frozen=True)
class DecodeEntry:
    """One registered decoder."""

    name: str
    codec: str
    signature: tuple[Any, ...]
    device: str
    fn: Callable[..., Any]
    approximate: bool = False
    available: Callable[[], bool] | None = None
    prepare: Callable[..., Any] | None = None
    unavailable: Callable[[], tuple[str, str] | None] | None = None

    @property
    def key(self) -> DecodeKey:
        return (self.codec, self.signature, self.device)

    def is_available(self) -> bool:
        return True if self.available is None else bool(self.available())


@dataclass(frozen=True)
class DecodeSelection:
    """The decoder :func:`select_decode` chose, or a fallback with ``entry is None``."""

    codec: str
    signature: tuple[Any, ...]
    device: str
    entry: DecodeEntry | None
    fallback_reason: str | None = None

    @property
    def matched(self) -> bool:
        return self.entry is not None

    @property
    def name(self) -> str | None:
        return None if self.entry is None else self.entry.name


DECODE: dict[DecodeKey, DecodeEntry] = {}
_BUILTINS_LOADED = False


def ensure_decode_paths() -> None:
    """Register the built-in image and video decoders once."""
    global _BUILTINS_LOADED
    if _BUILTINS_LOADED:
        return
    _BUILTINS_LOADED = True
    from . import gpu_jpeg, video_decode

    gpu_jpeg.register_jpeg_fast_paths()
    video_decode.register_video_fast_paths()


def normalize_device(device: Any) -> str:
    """``"cuda:0"`` / ``torch.device("cuda")`` / ``"cpu"`` to ``"cuda"`` or ``"cpu"``."""
    if device is None:
        return "cpu"
    text = str(device).strip().lower()
    if text.startswith("cuda"):
        return "cuda"
    if text.startswith("cpu"):
        return "cpu"
    return text


def cuda_available() -> bool:
    """True when PyTorch can see a CUDA device."""
    try:
        import torch

        return bool(torch.cuda.is_available())
    except ImportError:
        return False


def cuda_triton_available() -> bool:
    """True when a CUDA device and Triton are both importable."""
    try:
        import torch
        import triton  # noqa: F401

        return bool(torch.cuda.is_available())
    except ImportError:
        return False


def _normalize_signature(signature: Any) -> tuple[Any, ...]:
    if isinstance(signature, tuple):
        return signature
    if isinstance(signature, str):
        return (signature,)
    return tuple(signature)


def codec_signature(codec: Any) -> tuple[Any, ...]:
    """The decode signature a codec instance registers under."""
    method = getattr(codec, "decode_signature", None)
    if callable(method):
        return _normalize_signature(method())
    return ("regions",)


def register_decode(
    codec: str,
    signature: tuple[Any, ...] | str,
    device: str,
    *,
    name: str,
    fn: Callable[..., Any] | None = None,
    approximate: bool = False,
    available: Callable[[], bool] | None = None,
    prepare: Callable[..., Any] | None = None,
    unavailable: Callable[[], tuple[str, str] | None] | None = None,
    overwrite: bool = False,
):
    """Register ``fn(plan, binding, buf, piece_start, *, device=)`` under ``(codec, signature, device)``."""
    norm_sig = _normalize_signature(signature)
    norm_dev = normalize_device(device)
    key: DecodeKey = (str(codec), norm_sig, norm_dev)

    def _register(func: Callable[..., Any]) -> DecodeEntry:
        if not overwrite and key in DECODE:
            existing = DECODE[key]
            raise ValueError(
                f"decode key {key!r} is already registered to {existing.name!r}; pass overwrite=True to replace"
            )
        entry = DecodeEntry(
            name=name,
            codec=str(codec),
            signature=norm_sig,
            device=norm_dev,
            fn=func,
            approximate=bool(approximate),
            available=available,
            prepare=prepare,
            unavailable=unavailable,
        )
        DECODE[key] = entry
        return entry

    if fn is not None:
        return _register(fn)
    return _register


def lookup_decode(codec: str, signature: tuple[Any, ...] | str, device: str) -> DecodeEntry | None:
    """The entry for an exact key, or None. Does not import the built-in decoders."""
    key: DecodeKey = (str(codec), _normalize_signature(signature), normalize_device(device))
    return DECODE.get(key)


def select_decode(
    codec: str,
    signature: tuple[Any, ...] | str,
    device: Any = "cpu",
    *,
    reference: bool = False,
) -> DecodeSelection:
    """The decoder for ``(codec, signature, device)``.

    ``reference=True`` skips the registry. An entry whose ``available()`` check fails is not returned; the caller
    decodes with another device or the codec's reference path.
    """
    ensure_decode_paths()
    norm_sig = _normalize_signature(signature)
    norm_dev = normalize_device(device)
    if reference:
        return DecodeSelection(str(codec), norm_sig, norm_dev, None, "reference=True")
    entry = lookup_decode(codec, norm_sig, norm_dev)
    if entry is None:
        return DecodeSelection(
            str(codec), norm_sig, norm_dev, None, f"no decode entry for {(str(codec), norm_sig, norm_dev)!r}"
        )
    if not entry.is_available():
        missing, fix = _unavailable(entry)
        warn_once(
            f"decode:{entry.name}",
            f"decoder {entry.name!r} is unavailable ({missing})",
            fix=fix,
            stacklevel=3,
        )
        return DecodeSelection(
            str(codec),
            norm_sig,
            norm_dev,
            None,
            f"decode entry {entry.name!r} unavailable ({missing})",
        )
    return DecodeSelection(str(codec), norm_sig, norm_dev, entry, None)


def list_decode(*, codec: str | None = None, device: str | None = None) -> list[DecodeEntry]:
    """Registered decoders, optionally filtered."""
    ensure_decode_paths()
    norm_dev = None if device is None else normalize_device(device)
    out = []
    for entry in DECODE.values():
        if codec is not None and entry.codec != codec:
            continue
        if norm_dev is not None and entry.device != norm_dev:
            continue
        out.append(entry)
    return out


def _unavailable(entry: DecodeEntry) -> tuple[str, str]:
    if entry.unavailable is not None:
        reason = entry.unavailable()
        if reason is not None:
            return reason
    if entry.device == "cuda":
        try:
            import torch

            if not torch.cuda.is_available():
                return "no CUDA device is visible to PyTorch", "run on a GPU node (or use device='cpu')"
        except ImportError:
            return "PyTorch is not installed", "pip install torch"
        return "Triton is not installed", "pip install triton (it ships with CUDA builds of PyTorch)"
    return "its runtime check failed", "check the entry's available callable"
