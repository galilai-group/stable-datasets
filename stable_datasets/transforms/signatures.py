"""Static op-type signatures for the non-image view-stage fast paths (``vol3d``, ``audio``, ``ts1d``, ``text``).

One matcher shared by every backend: it inspects a linear branch of real op instances (``isinstance``, never names)
and returns the ``(codec, signature)`` pair the ``FAST`` registry is keyed on, or ``None`` when the branch has no
fused kernel and runs through the reference path.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from .audio import FreqMask, LogMelSpectrogram, PolarityInvert, RandomGain, TimeMask
from .ops import CenterCrop, Flip, Normalize, Op, PatchMask, PercentileScaler, RandomCrop, ZScoreScaler
from .ops.callables import _UnmarkedCallable
from .text import SpanMask, TokenMask, TokenWindow
from .timeseries import (
    ChannelMask,
    GaussianNoise,
    InstanceNorm1D,
    NanFill,
    Pad1D,
    RandomCrop1D,
    RandomScale,
)


_WINDOW = (RandomCrop1D, Pad1D)
_WAVE = (RandomGain, PolarityInvert, GaussianNoise, RandomScale, NanFill, InstanceNorm1D, ChannelMask)
_SCALE = (Normalize, ZScoreScaler, PercentileScaler)
_SPEC = (TimeMask, FreqMask, *_SCALE)
_RAW_WAVE = (*_WINDOW, *_WAVE, *_SCALE)
_TS1D = (*_WINDOW, NanFill, InstanceNorm1D, GaussianNoise, RandomScale, ChannelMask, TimeMask, PatchMask, *_SCALE)
_TS1D_CORE = (*_WINDOW, NanFill, InstanceNorm1D, GaussianNoise, RandomScale, ChannelMask, PatchMask)
_TEXT = (TokenWindow, TokenMask, SpanMask)
_VOL3D = (RandomCrop, CenterCrop, Flip, Normalize, ZScoreScaler, PercentileScaler)


def _all(ops: Sequence[Op], types: tuple[type, ...]) -> bool:
    return all(isinstance(op, types) for op in ops)


def _is_patch_mask(op: Any, dims: int) -> bool:
    return isinstance(op, PatchMask) and op.ndim == dims and not op.is_tubelet and op.overwrites


def _vol3d(ops: Sequence[Op]) -> str | None:
    """``"dense"`` / ``"sparse"`` when ``ops`` are flips, one 3D crop, more flips, then scalers (``Normalize`` and the
    fitted scalers), optionally ending in a 3D ``PatchMask`` (``"sparse"``): the order the kernels run."""
    tokenizer = bool(ops) and _is_patch_mask(ops[-1], 3)
    body = ops[:-1] if tokenizer else ops
    mode = "sparse" if tokenizer else "dense"
    if tokenizer and not _vol3d_tokenizer(body, ops[-1]):
        return None
    return mode if _vol3d_body(body) else None


def _vol3d_tokenizer(body: Sequence[Op], pm: PatchMask) -> bool:
    """The mask patchifies a stream the crop wrote, and nothing else reads that stream after it."""
    tracked = {s for op in body if isinstance(op, (RandomCrop, CenterCrop)) for s in op.targets}
    for op in body:
        if isinstance(op, (RandomCrop, CenterCrop)):
            continue
        tracked |= {t for s, t in zip(op.sources, op.targets) if s in tracked}
    return all(s in tracked for s in pm.sources)


def _vol3d_body(ops: Sequence[Op]) -> bool:
    crops = [i for i, op in enumerate(ops) if isinstance(op, (RandomCrop, CenterCrop)) and op.ndim == 3]
    if len(crops) != 1 or not _all(ops, _VOL3D):
        return False
    c = crops[0]
    scaled = False
    for i, op in enumerate(ops):
        if isinstance(op, Flip):
            if op.axis not in (-1, -2, -3) or scaled or op.targets != op.sources:
                return False
        elif i < c:
            return False
        elif i > c:
            scaled = True
        elif op.targets != op.sources:
            return False
    return True


def _waveform_to_mel(ops: Sequence[Op]) -> bool:
    mel = [i for i, op in enumerate(ops) if isinstance(op, LogMelSpectrogram)]
    if len(mel) != 1:
        return False
    i = mel[0]
    return (
        len(ops[i].sources) == 1
        and len(ops[i].targets) == 1
        and _all(ops[:i], (*_WINDOW, *_WAVE))
        and _all(ops[i + 1 :], _SPEC)
    )


def _raw_waveform(ops: Sequence[Op]) -> bool:
    if not _all(ops, _RAW_WAVE):
        return False
    if any(isinstance(op, (RandomGain, PolarityInvert)) for op in ops):
        return True
    src = ops[0].sources[0]
    is_audio_key = src == "audio" or src.endswith(".audio")
    return is_audio_key and any(isinstance(op, (RandomCrop1D, Pad1D, GaussianNoise)) for op in ops)


def _ts1d(ops: Sequence[Op]) -> bool:
    if not (_all(ops, _TS1D) and any(isinstance(op, _TS1D_CORE) for op in ops)):
        return False
    tokenizers = [i for i, op in enumerate(ops) if isinstance(op, PatchMask)]
    if any(op.ndim != 1 or op.is_tubelet or not op.overwrites for op in ops if isinstance(op, PatchMask)):
        return False
    return not tokenizers or tokenizers == [len(ops) - 1]


def is_compiled_callable(op: Any) -> bool:
    """A plain callable opted into ``compile_custom_ops``: it runs on the accelerator, after the fused native ops."""
    return isinstance(op, _UnmarkedCallable) and not op.cpu_only


def split_trailing_callables(ops: Sequence[Any]) -> tuple[tuple[Any, ...], tuple[Any, ...]]:
    """``(native, trailing)``: ``ops`` without its final run of ``compile_custom_ops`` callables, and that run."""
    n = len(ops)
    while n > 0 and is_compiled_callable(ops[n - 1]):
        n -= 1
    return tuple(ops[:n]), tuple(ops[n:])


def match_ops_signature(ops: Sequence[Any]) -> tuple[str, tuple[str, ...]] | None:
    """``(codec, signature)`` of the non-image fast path ``ops`` lowers to, or ``None``.

    A trailing run of ``compile_custom_ops`` callables does not change the signature: the fused native ops run first
    and those callables follow on the same device (see :func:`split_trailing_callables`).
    """
    ops, _ = split_trailing_callables(ops)
    if not ops or not all(isinstance(op, Op) for op in ops):
        return None
    if any(isinstance(op, GaussianNoise) and not op.fusable_1d for op in ops):
        return None
    vol = _vol3d(ops)
    if vol == "sparse":
        return "vol3d", ("vol3d.sparse_patches",)
    if vol == "dense":
        return "vol3d", ("vol3d.chunk_crop_norm",)
    if _waveform_to_mel(ops):
        return "audio", ("audio.waveform_to_mel",)
    if _raw_waveform(ops):
        return "audio", ("audio.raw_waveform",)
    if _ts1d(ops):
        return "ts1d", ("ts1d.window_norm_aug",)
    if _all(ops, _TEXT):
        return "text", ("text.tokens_window_mask",)
    return None
