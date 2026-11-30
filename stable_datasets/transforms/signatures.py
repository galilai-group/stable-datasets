"""Static op-type signatures for the non-image Site-2 fast paths (``vol3d``, ``audio``, ``ts1d``, ``text``).

One matcher shared by every backend: it inspects a linear branch of real op instances (``isinstance``, never names)
and returns the ``(codec, signature)`` pair the ``FAST`` registry is keyed on, or ``None`` when the branch has no
fused kernel and runs through the reference path.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from .audio import FreqMask, LogMelSpectrogram, PolarityInvert, RandomGain, TimeMask
from .ops import CenterCrop, Flip, Normalize, Op, PercentileScaler, RandomCrop, ZScoreScaler
from .text import SpanMask, TokenMask, TokenWindow, TruncatePad1D
from .timeseries import ChannelMask, GaussianNoise, InstanceNorm1D, NanFill, Pad1D, RandomCrop1D, RandomScale


_WINDOW = (RandomCrop1D, Pad1D)
_WAVE = (RandomGain, PolarityInvert, GaussianNoise, RandomScale, NanFill, InstanceNorm1D, ChannelMask)
_SCALE = (Normalize, ZScoreScaler, PercentileScaler)
_SPEC = (TimeMask, FreqMask, *_SCALE)
_RAW_WAVE = (*_WINDOW, *_WAVE, *_SCALE)
_TS1D = (*_WINDOW, NanFill, InstanceNorm1D, GaussianNoise, RandomScale, ChannelMask, TimeMask, *_SCALE)
_TS1D_CORE = (*_WINDOW, NanFill, InstanceNorm1D, GaussianNoise, RandomScale, ChannelMask)
_TEXT = (TokenWindow, TruncatePad1D, TokenMask, SpanMask)
_VOL3D = (RandomCrop, CenterCrop, Flip, Normalize, ZScoreScaler, PercentileScaler)


def _all(ops: Sequence[Op], types: tuple[type, ...]) -> bool:
    return all(isinstance(op, types) for op in ops)


def _vol3d(ops: Sequence[Op]) -> bool:
    crops = [op for op in ops if isinstance(op, (RandomCrop, CenterCrop)) and op.ndim == 3]
    return (
        len(crops) == 1
        and _all(ops, _VOL3D)
        and not any(isinstance(op, Flip) and op.axis not in (-1, -2, -3) for op in ops)
    )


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


def match_ops_signature(ops: Sequence[Any]) -> tuple[str, tuple[str, ...]] | None:
    """``(codec, signature)`` of the non-image fast path ``ops`` lowers to, or ``None``."""
    if not ops or not all(isinstance(op, Op) for op in ops):
        return None
    if _vol3d(ops):
        return "vol3d", ("vol3d.chunk_crop_norm",)
    if _waveform_to_mel(ops):
        return "audio", ("audio.waveform_to_mel",)
    if _raw_waveform(ops):
        return "audio", ("audio.raw_waveform",)
    if _all(ops, _TS1D) and any(isinstance(op, _TS1D_CORE) for op in ops):
        return "ts1d", ("ts1d.window_norm_aug",)
    if _all(ops, _TEXT):
        return "text", ("text.tokens_window_mask",)
    return None
