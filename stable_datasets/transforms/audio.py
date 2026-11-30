"""Audio waveform and spectral / SpecAugment transform ops (pure PyTorch, GPU-ready, zero torchaudio dependency).

Provides:

- Waveform augmentations: ``RandomGain``, ``PolarityInvert`` (compose with ``RandomCrop1D``, ``Pad1D``,
  ``GaussianNoise`` from ``timeseries.py``).
- Spectral & SpecAugment: ``LogMelSpectrogram`` (pure PyTorch STFT + cached mel filterbank),
  ``TimeMask``, ``FreqMask``.

Supports raw waveform tensors (``(T,)``, ``(T, C)``, ``(C, T)``) and ``Audio()`` feature dicts
(``{"array": tensor, "sample_rate": int}``).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .ops import Op, _broadcast_batch_param, _is_torch_tensor
from .regions import Regions
from .timeseries import (
    _apply_band_mask,
    _as_torch,
    _extract_1d_batch_shapes,
    _extract_1d_sample_shape,
    _resolve_time_axis,
    _restore_type,
    _rewrap_audio,
    _unwrap_audio,
)


_MEL_FB_CACHE: dict[tuple, Any] = {}
_HANN_WIN_CACHE: dict[tuple, Any] = {}


def _hz_to_mel(freq_hz: np.ndarray, scale: str) -> np.ndarray:
    if scale == "htk":
        return 2595.0 * np.log10(1.0 + freq_hz / 700.0)
    if scale == "slaney":
        f_min = 0.0
        f_sp = 200.0 / 3.0
        min_log_hz = 1000.0
        min_log_mel = (min_log_hz - f_min) / f_sp
        logstep = math.log(6.4) / 27.0
        mels = (freq_hz - f_min) / f_sp
        above = freq_hz >= min_log_hz
        mels = np.where(above, min_log_mel + np.log(np.maximum(freq_hz, min_log_hz) / min_log_hz) / logstep, mels)
        return mels
    raise ValueError(f"mel_scale must be 'htk' or 'slaney', got {scale!r}")


def _mel_to_hz(mels: np.ndarray, scale: str) -> np.ndarray:
    if scale == "htk":
        return 700.0 * (10.0 ** (mels / 2595.0) - 1.0)
    if scale == "slaney":
        f_min = 0.0
        f_sp = 200.0 / 3.0
        min_log_hz = 1000.0
        min_log_mel = (min_log_hz - f_min) / f_sp
        logstep = math.log(6.4) / 27.0
        freqs = f_min + f_sp * mels
        above = mels >= min_log_mel
        freqs = np.where(above, min_log_hz * np.exp(logstep * (mels - min_log_mel)), freqs)
        return freqs
    raise ValueError(f"mel_scale must be 'htk' or 'slaney', got {scale!r}")


def build_mel_filterbank(
    n_freqs: int,
    sample_rate: int,
    n_mels: int,
    f_min: float = 0.0,
    f_max: float | None = None,
    *,
    mel_scale: str = "htk",
    norm: str | None = None,
) -> np.ndarray:
    """Construct a triangular mel filterbank matrix of shape ``(n_freqs, n_mels)`` in float32."""
    f_hi = sample_rate / 2.0 if f_max is None else float(f_max)
    if not (0.0 <= f_min < f_hi):
        raise ValueError(f"Expected 0 <= f_min < f_max, got ({f_min}, {f_hi})")
    all_freqs = np.linspace(0.0, sample_rate / 2.0, n_freqs, dtype=np.float64)
    m_min = float(_hz_to_mel(np.array([f_min], dtype=np.float64), mel_scale)[0])
    m_max = float(_hz_to_mel(np.array([f_hi], dtype=np.float64), mel_scale)[0])
    m_pts = np.linspace(m_min, m_max, n_mels + 2, dtype=np.float64)
    f_pts = _mel_to_hz(m_pts, mel_scale)
    f_diff = f_pts[1:] - f_pts[:-1]
    slopes = f_pts[None, :] - all_freqs[:, None]  # (n_freqs, n_mels + 2)
    down = -slopes[:, :-2] / np.maximum(f_diff[:-1], 1e-12)
    up = slopes[:, 2:] / np.maximum(f_diff[1:], 1e-12)
    fb = np.maximum(0.0, np.minimum(down, up))
    if norm == "slaney":
        enorm = 2.0 / np.maximum(f_pts[2 : n_mels + 2] - f_pts[:n_mels], 1e-12)
        fb = fb * enorm[None, :]
    elif norm is not None:
        raise ValueError(f"norm must be None or 'slaney', got {norm!r}")
    return fb.astype(np.float32)


def get_mel_filterbank_tensor(
    n_freqs: int,
    sample_rate: int,
    n_mels: int,
    f_min: float,
    f_max: float,
    mel_scale: str,
    norm: str | None,
    *,
    device,
    dtype,
):
    """Return a cached ``(n_mels, n_freqs)`` mel filterbank tensor on ``device`` with ``dtype``."""
    import torch

    key = (n_freqs, sample_rate, n_mels, f_min, f_max, mel_scale, norm, str(device), dtype)
    fb = _MEL_FB_CACHE.get(key)
    if fb is None:
        fb_np = build_mel_filterbank(
            n_freqs, sample_rate, n_mels, f_min, f_max, mel_scale=mel_scale, norm=norm
        ).T.copy()
        fb = torch.from_numpy(fb_np).to(device=device, dtype=dtype)
        _MEL_FB_CACHE[key] = fb
    return fb


def get_hann_window_tensor(win_length: int, *, device, dtype):
    """Return a cached periodic Hann window tensor on ``device`` with ``dtype``."""
    import torch

    key = (win_length, str(device), dtype)
    win = _HANN_WIN_CACHE.get(key)
    if win is None:
        win = torch.hann_window(win_length, periodic=True, device=device, dtype=dtype)
        _HANN_WIN_CACHE[key] = win
    return win


def compute_log_mel_spectrogram(
    waveforms,
    *,
    sample_rate: int,
    n_fft: int,
    hop_length: int,
    win_length: int,
    n_mels: int,
    f_min: float,
    f_max: float,
    power: float,
    log_eps: float,
    center: bool,
    mel_scale: str,
    norm: str | None,
    time_axis: int,
    batched: bool,
):
    """Pure-PyTorch batched/unbatched STFT -> power mel spectrogram -> log (GPU cuFFT / CPU)."""
    import torch
    import torch.nn.functional as F

    y = waveforms if waveforms.is_floating_point() else waveforms.float()
    t_ax = _resolve_time_axis(y.ndim, time_axis, batched=batched)
    if t_ax != y.ndim - 1:
        y = y.movedim(t_ax, -1)

    lead = y.shape[:-1]
    t_len = y.shape[-1]
    flat = y.reshape(-1, t_len)

    if not center and t_len < n_fft:
        flat = F.pad(flat, (0, n_fft - t_len))
    pad_mode = "reflect" if (center and t_len > n_fft // 2) else "constant"

    fft_dtype = torch.float32 if flat.dtype in (torch.float16, torch.bfloat16) else flat.dtype
    flat_f = flat.to(dtype=fft_dtype)
    window = get_hann_window_tensor(win_length, device=flat.device, dtype=fft_dtype)
    stft = torch.stft(
        flat_f,
        n_fft=n_fft,
        hop_length=hop_length,
        win_length=win_length,
        window=window,
        center=center,
        pad_mode=pad_mode,
        normalized=False,
        onesided=True,
        return_complex=True,
    )  # (N, n_freqs, n_frames)

    if power == 2.0:
        spec = stft.real * stft.real + stft.imag * stft.imag
    elif power == 1.0:
        spec = torch.abs(stft)
    else:
        spec = torch.abs(stft).pow(power)

    fb = get_mel_filterbank_tensor(
        n_fft // 2 + 1,
        sample_rate,
        n_mels,
        f_min,
        f_max,
        mel_scale,
        norm,
        device=flat.device,
        dtype=fft_dtype,
    )  # (n_mels, n_freqs)
    mel = torch.matmul(fb.unsqueeze(0), spec)  # (N, n_mels, n_frames)
    log_mel = torch.log(mel.clamp_min(log_eps))
    return log_mel.reshape(*lead, n_mels, log_mel.shape[-1]).to(dtype=y.dtype)


@dataclass(frozen=True)
class RandomGain(Op):
    """Apply a random decibel gain drawn uniformly from ``gain_db`` with probability ``p``."""

    gain_db: tuple[float, float] | float = (-6.0, 6.0)
    p: float = 0.5
    time_axis: int = field(default=0, kw_only=True)
    source: str | tuple[str, ...] | None = field(default=None, kw_only=True)
    default_source = "audio"
    modalities = ("audio", "series")
    target: str | tuple[str, ...] | None = field(default=None, kw_only=True)
    ndim = 1
    pointwise = True
    preserves_origin = True

    def __post_init__(self) -> None:
        self._validate_keys()
        if isinstance(self.gain_db, (int, float)):
            g = abs(float(self.gain_db))
            object.__setattr__(self, "gain_db", (-g, g))
        else:
            lo, hi = float(self.gain_db[0]), float(self.gain_db[1])
            if hi < lo:
                raise ValueError(f"Invalid gain_db range ({lo}, {hi})")
            object.__setattr__(self, "gain_db", (lo, hi))
        if not (0.0 <= float(self.p) <= 1.0):
            raise ValueError(f"p must be in [0, 1], got {self.p}")
        object.__setattr__(self, "p", float(self.p))

    def _sample_shape(self, x: Any, *, key: str | None = None) -> np.ndarray:
        del key
        return _extract_1d_sample_shape(x, self.time_axis)

    def _batch_shapes(self, xs: Any, *, key: str | None = None) -> np.ndarray:
        del key
        return _extract_1d_batch_shapes(xs, self.time_axis)

    def draw(self, rng: np.random.Generator, shapes: np.ndarray) -> dict[str, np.ndarray]:
        n = len(shapes)
        on = rng.random(n) < self.p
        assert isinstance(self.gain_db, tuple)
        db = np.where(on, rng.uniform(self.gain_db[0], self.gain_db[1], n), 0.0).astype(np.float32)
        gain = (10.0 ** (db / 20.0)).astype(np.float32)
        return {"gain_db": db, "gain": gain}

    def apply(self, x, params, i, origin=None, *, key=None, interpolation=None):
        arr, _ = _unwrap_audio(x)
        t, was_np = _as_torch(arr)
        y = t if t.is_floating_point() else t.float()
        g = float(params["gain"][i])
        out = y if g == 1.0 else y * g
        return _rewrap_audio(_restore_type(out, was_np), x)

    def apply_batch_tensor(self, xs, params, origins=None, *, key=None, interpolation=None):
        if not _is_torch_tensor(xs) or xs.shape[0] == 0:
            return super().apply_batch_tensor(xs, params, origins=origins, key=key, interpolation=interpolation)
        y = xs if xs.is_floating_point() else xs.float()
        gains = params["gain"]
        if not np.any(gains != 1.0):
            return y
        gt = _broadcast_batch_param(gains, y.ndim, device=y.device, dtype=y.dtype, name="gain")
        return y * gt

    def signature(self) -> tuple:
        return ("RandomGain", self.gain_db, self.p)


@dataclass(frozen=True)
class PolarityInvert(Op):
    """Randomly negate waveform polarity (``-x``) with probability ``p``."""

    p: float = 0.5
    time_axis: int = field(default=0, kw_only=True)
    source: str | tuple[str, ...] | None = field(default=None, kw_only=True)
    default_source = "audio"
    modalities = ("audio", "series")
    target: str | tuple[str, ...] | None = field(default=None, kw_only=True)
    ndim = 1
    pointwise = True
    preserves_origin = True

    def __post_init__(self) -> None:
        self._validate_keys()
        if not (0.0 <= float(self.p) <= 1.0):
            raise ValueError(f"p must be in [0, 1], got {self.p}")
        object.__setattr__(self, "p", float(self.p))

    def _sample_shape(self, x: Any, *, key: str | None = None) -> np.ndarray:
        del key
        return _extract_1d_sample_shape(x, self.time_axis)

    def _batch_shapes(self, xs: Any, *, key: str | None = None) -> np.ndarray:
        del key
        return _extract_1d_batch_shapes(xs, self.time_axis)

    def draw(self, rng: np.random.Generator, shapes: np.ndarray) -> dict[str, np.ndarray]:
        return {"invert": rng.random(len(shapes)) < self.p}

    def apply(self, x, params, i, origin=None, *, key=None, interpolation=None):
        arr, _ = _unwrap_audio(x)
        t, was_np = _as_torch(arr)
        out = -t if bool(params["invert"][i]) else t
        return _rewrap_audio(_restore_type(out, was_np), x)

    def apply_batch_tensor(self, xs, params, origins=None, *, key=None, interpolation=None):
        if not _is_torch_tensor(xs) or xs.shape[0] == 0:
            return super().apply_batch_tensor(xs, params, origins=origins, key=key, interpolation=interpolation)
        import torch

        inv = params["invert"]
        if not np.any(inv):
            return xs
        if np.all(inv):
            return -xs
        mask = _broadcast_batch_param(inv, xs.ndim, device=xs.device, dtype=torch.bool, name="invert")
        return torch.where(mask, -xs, xs)

    def signature(self) -> tuple:
        return ("PolarityInvert", self.p)


@dataclass(frozen=True)
class LogMelSpectrogram(Op):
    """Pure-PyTorch log-mel spectrogram (``torch.stft`` + cached mel filterbank, GPU-ready without ``torchaudio``).

    Maps ``(T,)`` -> ``(n_mels, n_frames)``, ``(T, C)`` (with ``time_axis=0``) or ``(C, T)`` (with
    ``time_axis=-1``) -> ``(C, n_mels, n_frames)``, and batched ``(B, ...)`` -> ``(B, ..., n_mels, n_frames)``.
    """

    sample_rate: int = 16000
    n_fft: int = 512
    hop_length: int | None = None
    win_length: int | None = None
    n_mels: int = 80
    f_min: float = 0.0
    f_max: float | None = None
    power: float = 2.0
    log_eps: float = 1e-6
    center: bool = field(default=True, kw_only=True)
    mel_scale: str = field(default="htk", kw_only=True)
    norm: str | None = field(default=None, kw_only=True)
    time_axis: int = field(default=0, kw_only=True)
    source: str | tuple[str, ...] | None = field(default=None, kw_only=True)
    default_source = "audio"
    modalities = ("audio", "series")
    target: str | tuple[str, ...] | None = field(default=None, kw_only=True)
    ndim = 1

    def __post_init__(self) -> None:
        self._validate_keys()
        if int(self.sample_rate) <= 0:
            raise ValueError(f"sample_rate must be positive, got {self.sample_rate}")
        if int(self.n_fft) <= 0:
            raise ValueError(f"n_fft must be positive, got {self.n_fft}")
        hop = self.n_fft // 4 if self.hop_length is None else int(self.hop_length)
        win = self.n_fft if self.win_length is None else int(self.win_length)
        if hop <= 0 or win <= 0 or win > self.n_fft:
            raise ValueError(f"Invalid hop_length={hop}, win_length={win} for n_fft={self.n_fft}")
        if int(self.n_mels) <= 0:
            raise ValueError(f"n_mels must be positive, got {self.n_mels}")
        f_hi = self.sample_rate / 2.0 if self.f_max is None else float(self.f_max)
        if not (0.0 <= float(self.f_min) < f_hi):
            raise ValueError(f"Expected 0 <= f_min < f_max, got ({self.f_min}, {f_hi})")
        if self.mel_scale not in ("htk", "slaney"):
            raise ValueError(f"mel_scale must be 'htk' or 'slaney', got {self.mel_scale!r}")
        if self.norm not in (None, "slaney"):
            raise ValueError(f"norm must be None or 'slaney', got {self.norm!r}")
        object.__setattr__(self, "sample_rate", int(self.sample_rate))
        object.__setattr__(self, "n_fft", int(self.n_fft))
        object.__setattr__(self, "hop_length", hop)
        object.__setattr__(self, "win_length", win)
        object.__setattr__(self, "n_mels", int(self.n_mels))
        object.__setattr__(self, "f_min", float(self.f_min))
        object.__setattr__(self, "f_max", f_hi)
        object.__setattr__(self, "power", float(self.power))
        object.__setattr__(self, "log_eps", float(self.log_eps))

    def _sample_shape(self, x: Any, *, key: str | None = None) -> np.ndarray:
        del key
        return _extract_1d_sample_shape(x, self.time_axis)

    def _batch_shapes(self, xs: Any, *, key: str | None = None) -> np.ndarray:
        del key
        return _extract_1d_batch_shapes(xs, self.time_axis)

    def out_shape(self, params: dict[str, Any], shapes: np.ndarray) -> np.ndarray:
        shapes = np.atleast_2d(np.asarray(shapes, dtype=np.int64))
        t_col = self.time_axis % shapes.shape[1]
        t_len = shapes[:, t_col]
        assert self.hop_length is not None
        if self.center:
            n_frames = (t_len // self.hop_length) + 1
        else:
            eff_len = np.maximum(t_len, self.n_fft)
            n_frames = ((eff_len - self.n_fft) // self.hop_length) + 1
        n_mels = np.full(len(shapes), self.n_mels, dtype=np.int64)
        return np.stack([n_mels, n_frames], axis=1)

    def regions(self, params: dict[str, Any], downstream: Regions, shapes: np.ndarray) -> Regions:
        return Regions.full(shapes)

    def apply(self, x, params, i, origin=None, *, key=None, interpolation=None):
        arr, _ = _unwrap_audio(x)
        t, was_np = _as_torch(arr)
        assert self.hop_length is not None and self.win_length is not None and self.f_max is not None
        out = compute_log_mel_spectrogram(
            t,
            sample_rate=self.sample_rate,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.win_length,
            n_mels=self.n_mels,
            f_min=self.f_min,
            f_max=self.f_max,
            power=self.power,
            log_eps=self.log_eps,
            center=self.center,
            mel_scale=self.mel_scale,
            norm=self.norm,
            time_axis=self.time_axis,
            batched=False,
        )
        return _restore_type(out, was_np)

    def apply_batch_tensor(self, xs, params, origins=None, *, key=None, interpolation=None):
        if not _is_torch_tensor(xs) or xs.shape[0] == 0:
            return super().apply_batch_tensor(xs, params, origins=origins, key=key, interpolation=interpolation)
        assert self.hop_length is not None and self.win_length is not None and self.f_max is not None
        return compute_log_mel_spectrogram(
            xs,
            sample_rate=self.sample_rate,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.win_length,
            n_mels=self.n_mels,
            f_min=self.f_min,
            f_max=self.f_max,
            power=self.power,
            log_eps=self.log_eps,
            center=self.center,
            mel_scale=self.mel_scale,
            norm=self.norm,
            time_axis=self.time_axis,
            batched=True,
        )

    def signature(self) -> tuple:
        return (
            "LogMelSpectrogram",
            self.sample_rate,
            self.n_fft,
            self.hop_length,
            self.win_length,
            self.n_mels,
            self.f_min,
            self.f_max,
            self.power,
            self.log_eps,
            self.center,
            self.mel_scale,
            self.norm,
        )


@dataclass(frozen=True)
class TimeMask(Op):
    """SpecAugment time masking along ``time_axis`` (default ``-1`` for ``(..., n_mels, n_frames)``)."""

    max_width: int
    num_masks: int = 1
    p: float = 1.0
    mask_value: float = field(default=0.0, kw_only=True)
    time_axis: int = field(default=-1, kw_only=True)
    source: str | tuple[str, ...] | None = field(default=None, kw_only=True)
    default_source = "mel"
    modalities = ("audio", "series")
    target: str | tuple[str, ...] | None = field(default=None, kw_only=True)
    ndim = 2
    pointwise = True
    preserves_origin = True

    def __post_init__(self) -> None:
        self._validate_keys()
        if int(self.max_width) < 0:
            raise ValueError(f"max_width must be non-negative, got {self.max_width}")
        if int(self.num_masks) <= 0:
            raise ValueError(f"num_masks must be positive, got {self.num_masks}")
        if not (0.0 <= float(self.p) <= 1.0):
            raise ValueError(f"p must be in [0, 1], got {self.p}")
        object.__setattr__(self, "max_width", int(self.max_width))
        object.__setattr__(self, "num_masks", int(self.num_masks))
        object.__setattr__(self, "p", float(self.p))
        object.__setattr__(self, "mask_value", float(self.mask_value))

    def _sample_shape(self, x: Any, *, key: str | None = None) -> np.ndarray:
        del key
        arr, _ = _unwrap_audio(x)
        if not hasattr(arr, "shape"):
            arr = np.asarray(arr)
        if arr.ndim == 0:
            return np.ones((1, 1), dtype=np.int64)
        nd = min(2, arr.ndim)
        return np.array([arr.shape[-nd:]], dtype=np.int64)

    def draw(self, rng: np.random.Generator, shapes: np.ndarray) -> dict[str, np.ndarray]:
        n = len(shapes)
        return {
            "apply": rng.random(n) < self.p,
            "u_width": rng.random((n, self.num_masks)),
            "u_start": rng.random((n, self.num_masks)),
        }

    def _resolve_spans(self, u_width: np.ndarray, u_start: np.ndarray, length: int) -> tuple[np.ndarray, np.ndarray]:
        max_w = min(self.max_width, length)
        widths = np.floor(u_width * (max_w + 1)).astype(np.int64)
        starts = np.floor(u_start * np.maximum(length - widths + 1, 1)).astype(np.int64)
        return starts, widths

    def apply(self, x, params, i, origin=None, *, key=None, interpolation=None):
        arr, _ = _unwrap_audio(x)
        t, was_np = _as_torch(arr)
        t_ax = _resolve_time_axis(t.ndim, self.time_axis, batched=False)
        starts, widths = self._resolve_spans(params["u_width"][i], params["u_start"][i], t.shape[t_ax])
        out = _apply_band_mask(t, starts, widths, params["apply"][i], t_ax, self.mask_value)
        return _rewrap_audio(_restore_type(out, was_np), x)

    def apply_batch_tensor(self, xs, params, origins=None, *, key=None, interpolation=None):
        if not _is_torch_tensor(xs) or xs.shape[0] == 0:
            return super().apply_batch_tensor(xs, params, origins=origins, key=key, interpolation=interpolation)
        batch_t_ax = _resolve_time_axis(xs.ndim, self.time_axis, batched=True)
        starts, widths = self._resolve_spans(params["u_width"], params["u_start"], xs.shape[batch_t_ax])
        return _apply_band_mask(xs, starts, widths, params["apply"], batch_t_ax, self.mask_value)

    def signature(self) -> tuple:
        return ("TimeMask", self.max_width, self.num_masks, self.p, self.mask_value)


@dataclass(frozen=True)
class FreqMask(Op):
    """SpecAugment frequency masking along ``freq_axis`` (default ``-2`` for ``(..., n_mels, n_frames)``)."""

    max_width: int
    num_masks: int = 1
    p: float = 1.0
    mask_value: float = field(default=0.0, kw_only=True)
    freq_axis: int = field(default=-2, kw_only=True)
    source: str | tuple[str, ...] | None = field(default=None, kw_only=True)
    default_source = "mel"
    modalities = ("audio", "series")
    target: str | tuple[str, ...] | None = field(default=None, kw_only=True)
    ndim = 2
    pointwise = True
    preserves_origin = True

    def __post_init__(self) -> None:
        self._validate_keys()
        if int(self.max_width) < 0:
            raise ValueError(f"max_width must be non-negative, got {self.max_width}")
        if int(self.num_masks) <= 0:
            raise ValueError(f"num_masks must be positive, got {self.num_masks}")
        if not (0.0 <= float(self.p) <= 1.0):
            raise ValueError(f"p must be in [0, 1], got {self.p}")
        object.__setattr__(self, "max_width", int(self.max_width))
        object.__setattr__(self, "num_masks", int(self.num_masks))
        object.__setattr__(self, "p", float(self.p))
        object.__setattr__(self, "mask_value", float(self.mask_value))

    def draw(self, rng: np.random.Generator, shapes: np.ndarray) -> dict[str, np.ndarray]:
        n = len(shapes)
        return {
            "apply": rng.random(n) < self.p,
            "u_width": rng.random((n, self.num_masks)),
            "u_start": rng.random((n, self.num_masks)),
        }

    def _resolve_spans(self, u_width: np.ndarray, u_start: np.ndarray, length: int) -> tuple[np.ndarray, np.ndarray]:
        max_w = min(self.max_width, length)
        widths = np.floor(u_width * (max_w + 1)).astype(np.int64)
        starts = np.floor(u_start * np.maximum(length - widths + 1, 1)).astype(np.int64)
        return starts, widths

    def apply(self, x, params, i, origin=None, *, key=None, interpolation=None):
        t, was_np = _as_torch(x)
        f_ax = _resolve_time_axis(t.ndim, self.freq_axis, batched=False)
        starts, widths = self._resolve_spans(params["u_width"][i], params["u_start"][i], t.shape[f_ax])
        out = _apply_band_mask(t, starts, widths, params["apply"][i], f_ax, self.mask_value)
        return _restore_type(out, was_np)

    def apply_batch_tensor(self, xs, params, origins=None, *, key=None, interpolation=None):
        if not _is_torch_tensor(xs) or xs.shape[0] == 0:
            return super().apply_batch_tensor(xs, params, origins=origins, key=key, interpolation=interpolation)
        batch_f_ax = _resolve_time_axis(xs.ndim, self.freq_axis, batched=True)
        starts, widths = self._resolve_spans(params["u_width"], params["u_start"], xs.shape[batch_f_ax])
        return _apply_band_mask(xs, starts, widths, params["apply"], batch_f_ax, self.mask_value)

    def signature(self) -> tuple:
        return ("FreqMask", self.max_width, self.num_masks, self.p, self.mask_value)


__all__ = [
    "FreqMask",
    "LogMelSpectrogram",
    "PolarityInvert",
    "RandomGain",
    "TimeMask",
    "build_mel_filterbank",
    "compute_log_mel_spectrogram",
]
