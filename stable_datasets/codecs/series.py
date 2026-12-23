"""1D series prep: zero-phase Butterworth filtering, fixed windows and a smaller dtype.

    SeriesPrep.prepare(x, highpass=0.5, lowpass=40, fs=250)       # band-pass a (T,) or (T, C) series
    SeriesPrep.prepare(x, window=256, stride=128)                 # (T, C) -> (n_windows, 256, C)
    SeriesPrep.prepare(x, dtype="float16")

Time is axis 0. Filtering comes first, then windowing; a window is a row of the result, so the windows of one series
stay together (and with its label). A series shorter than ``window`` is an error, not a silent drop.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .prepare import Prep


@dataclass(frozen=True)
class SeriesPrep(Prep):
    """lowpass, highpass: cut-off frequencies in Hz (both: a band-pass), which need ``fs`` (the sampling rate in Hz).
    order: the filter order. window, stride: window length and step in samples (stride defaults to the window).
    dtype: the stored dtype."""

    feature = "Series"

    lowpass: float | None = None
    highpass: float | None = None
    fs: float | None = None
    order: int = 4
    window: int | None = None
    stride: int | None = None
    dtype: str | None = None

    def __post_init__(self):
        if (self.lowpass is not None or self.highpass is not None) and self.fs is None:
            raise ValueError("lowpass and highpass are in Hz: pass fs=, the sampling rate in Hz")
        if self.fs is not None and self.fs <= 0:
            raise ValueError(f"fs must be positive, got {self.fs!r}")
        for name in ("lowpass", "highpass"):
            v = getattr(self, name)
            if v is not None and not 0 < v < self.fs / 2:
                raise ValueError(f"{name}={v} must be in (0, fs / 2 = {self.fs / 2}) Hz")
        if self.lowpass is not None and self.highpass is not None and self.highpass >= self.lowpass:
            raise ValueError(f"highpass={self.highpass} must be below lowpass={self.lowpass}")
        if not isinstance(self.order, int) or self.order < 1:
            raise ValueError(f"order must be a positive int, got {self.order!r}")
        for name in ("window", "stride"):
            v = getattr(self, name)
            if v is not None and (not isinstance(v, int) or isinstance(v, bool) or v < 1):
                raise ValueError(f"{name} must be a positive int, got {v!r}")
        if self.stride is not None and self.window is None:
            raise ValueError("stride needs window")
        if self.dtype is not None:
            np.dtype(self.dtype)

    def __call__(self, raw) -> np.ndarray:
        x = np.asarray(raw)
        if x.ndim < 1:
            raise ValueError("a series needs a time axis")
        if self.lowpass is not None or self.highpass is not None:
            x = self._filter(x)
        if self.window is not None:
            x = self._windows(x)
        return np.ascontiguousarray(x, dtype=self.dtype or x.dtype)

    def _filter(self, x: np.ndarray) -> np.ndarray:
        from scipy.signal import butter, sosfiltfilt

        if self.lowpass is not None and self.highpass is not None:
            sos = butter(self.order, [self.highpass, self.lowpass], btype="bandpass", fs=self.fs, output="sos")
        elif self.lowpass is not None:
            sos = butter(self.order, self.lowpass, btype="lowpass", fs=self.fs, output="sos")
        else:
            sos = butter(self.order, self.highpass, btype="highpass", fs=self.fs, output="sos")
        return sosfiltfilt(sos, x.astype(np.float64, copy=False), axis=0).astype(
            x.dtype if x.dtype.kind == "f" else np.float32
        )

    def _windows(self, x: np.ndarray) -> np.ndarray:
        step = self.stride or self.window
        if len(x) < self.window:
            raise ValueError(f"a series of {len(x)} samples is shorter than window={self.window}")
        starts = np.arange(0, len(x) - self.window + 1, step)
        return np.stack([x[s : s + self.window] for s in starts])

    def output_feature(self, feature):
        from ..core.features.series import Series

        return Series(dtype=self.dtype or feature.dtype)
