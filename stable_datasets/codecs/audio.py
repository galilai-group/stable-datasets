"""Audio prep: resample, downmix to mono, and store as float32 or int16 PCM.

    AudioPrep.prepare({"array": wav, "sample_rate": 44100}, sample_rate=16000, mono=True, dtype="int16")

``raw`` is ``{"array", "sample_rate"}`` (what ``Audio`` decodes to) or a bare array when ``source_rate`` says its rate.
A 1D array is ``(T,)``; a 2D array has its longer axis as time and the other as channels.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import gcd

import numpy as np

from .prepare import Prep


_PCM = ("float32", "float64", "int16")


@dataclass(frozen=True)
class AudioPrep(Prep):
    """sample_rate: resample to this rate (polyphase). mono: average the channels. dtype: ``"float32"``, ``"float64"``
    or ``"int16"`` (PCM: floats in [-1, 1] scale to 16 bits, and back). source_rate: the rate of a bare array."""

    feature = "Audio"

    sample_rate: int | None = None
    mono: bool = False
    dtype: str | None = None
    source_rate: int | None = None

    def __post_init__(self):
        for name in ("sample_rate", "source_rate"):
            v = getattr(self, name)
            if v is not None and (not isinstance(v, int) or isinstance(v, bool) or v < 1):
                raise ValueError(f"{name} must be a positive int, got {v!r}")
        if self.dtype is not None and self.dtype not in _PCM:
            raise ValueError(f"dtype must be one of {_PCM}, got {self.dtype!r}")

    def __call__(self, raw) -> dict:
        if isinstance(raw, dict):
            wave, rate = np.asarray(raw["array"]), int(raw["sample_rate"])
        else:
            wave, rate = np.asarray(raw), self.source_rate
            if rate is None and self.sample_rate is not None:
                raise ValueError(
                    "a bare array has no sample rate: pass source_rate= or an {'array', 'sample_rate'} dict"
                )
        if wave.ndim not in (1, 2):
            raise ValueError(f"audio must be (T,) or 2D with a time axis, got shape {wave.shape}")
        time = 0 if wave.ndim == 1 else int(np.argmax(wave.shape))
        out_dtype = np.dtype(self.dtype or ("float32" if wave.dtype.kind != "f" else wave.dtype.name))
        x = _to_float(wave)
        if self.mono and x.ndim == 2:
            x = x.mean(axis=1 - time)
            time = 0
        target = self.sample_rate or rate
        if rate is not None and target != rate:
            from scipy.signal import resample_poly

            g = gcd(target, rate)
            x = resample_poly(x, target // g, rate // g, axis=time)
        return {"array": _from_float(x, out_dtype), "sample_rate": int(target if target is not None else 0)}

    def output_feature(self, feature):
        from ..core.features.audio import Audio

        return Audio(sample_rate=self.sample_rate or feature.sample_rate, dtype=self.dtype or feature.dtype)


def _to_float(x: np.ndarray) -> np.ndarray:
    if x.dtype.kind == "f":
        return x.astype(np.float64, copy=False)
    scale = float(np.iinfo(x.dtype).max) + 1.0
    return x.astype(np.float64) / scale


def _from_float(x: np.ndarray, dtype: np.dtype) -> np.ndarray:
    if dtype.kind == "f":
        return np.ascontiguousarray(x, dtype=dtype)
    return np.ascontiguousarray(np.round(np.clip(x, -1.0, 1.0) * 32767.0), dtype=dtype)
