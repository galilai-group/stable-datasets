"""Pure ``jax.jit`` + ``jax.vmap`` primitives and Site-2 fast-path lowerings for ``audio`` & ``ts1d`` (+ ``FittedOp``).

Implements exact JAX equivalents matching M2.3 PyTorch ops:
- ``RandomCrop1D``, ``Pad1D``, ``NanFill`` (``constant``/``mean``/``ffill``/``bfill`` via ``lax.associative_scan``)
- ``InstanceNorm1D``, ``RandomGain``, ``GaussianNoise``, ``PolarityInvert``, ``RandomScale``
- ``ChannelMask``, ``LogMelSpectrogram`` (periodic Hann + ``jnp.fft.rfft`` STFT + HTK/Slaney mel filterbank)
- ``TimeMask``, ``FreqMask``
- ``ZScoreScaler`` & ``PercentileScaler`` (both forward and ``inverse``)

Uses op-name / duck-typed hooks so M2.3 ops connect automatically into ``FAST[(stage="view", ..., device="jax")]``
once branches merge, while remaining directly callable and testable standalone.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import numpy as np

from ._core import require_jax, stateless_randn_jax, stateless_uniform_jax, to_jax_array


_MEL_FB_CACHE: dict[tuple[Any, ...], np.ndarray] = {}
_JIT_CACHE: dict[tuple[Any, ...], Any] = {}


def _resolve_time_axis(ndim: int, time_axis: int, *, batched: bool = True) -> int:
    if batched:
        sample_ndim = ndim - 1
        if sample_ndim <= 1:
            return 1
        return 1 + (time_axis % sample_ndim)
    if ndim <= 1:
        return 0
    return time_axis % ndim


def _resolve_channel_axis(
    ndim: int,
    channel_axis: int | None,
    time_axis: int,
    *,
    batched: bool = True,
) -> int | None:
    if batched:
        sample_ndim = ndim - 1
        if sample_ndim <= 1:
            return None
        if channel_axis is not None:
            return 1 + (channel_axis % sample_ndim)
        if sample_ndim == 2:
            t_ax = time_axis % 2
            return 1 + (1 - t_ax)
        return 1 + (sample_ndim - 1)
    if ndim <= 1:
        return None
    if channel_axis is not None:
        return channel_axis % ndim
    if ndim == 2:
        t_ax = time_axis % 2
        return 1 - t_ax
    return ndim - 1


# ===============================================================================================================
# 1. Pure jax.jit + jax.vmap 1D Time-Series & Audio Primitives
# ===============================================================================================================
def _pad_1d_jax(x, pad_left: int, pad_right: int, axis: int, mode: str, value: float | int):
    """Pad a JAX array along ``axis`` with ``mode`` in ``('constant', 'edge', 'reflect')``."""
    _, jnp = require_jax()
    if pad_left == 0 and pad_right == 0:
        return x
    ax = axis % x.ndim
    t_len = x.shape[ax]
    pad_width = [(0, 0)] * x.ndim
    pad_width[ax] = (pad_left, pad_right)

    if mode == "constant":
        return jnp.pad(x, pad_width, mode="constant", constant_values=jnp.asarray(value, dtype=x.dtype))
    if mode == "edge":
        if t_len == 0:
            return jnp.pad(x, pad_width, mode="constant", constant_values=jnp.asarray(value, dtype=x.dtype))
        return jnp.pad(x, pad_width, mode="edge")
    if mode == "reflect":
        if t_len == 0:
            return jnp.pad(x, pad_width, mode="constant", constant_values=jnp.asarray(value, dtype=x.dtype))
        if t_len == 1:
            idx = jnp.zeros(pad_left + 1 + pad_right, dtype=jnp.int32)
        else:
            period = 2 * (t_len - 1)
            pos = jnp.arange(-pad_left, t_len + pad_right, dtype=jnp.int32) % period
            idx = jnp.where(pos >= t_len, period - pos, pos)
        return jnp.take(x, idx, axis=ax)
    raise ValueError(f"Unsupported pad mode {mode!r}; expected 'constant', 'edge', or 'reflect'")


def jax_pad_1d(
    xs,
    *,
    length: int | None = None,
    pad: tuple[int, int] | int | None = None,
    mode: str = "constant",
    value: float | int = 0.0,
    side: str = "right",
    time_axis: int = 0,
):
    """Pure ``jax.jit`` 1D padding along ``time_axis`` for batched arrays ``(B, ...)``."""
    jax, _ = require_jax()
    arr = to_jax_array(xs)
    ax = _resolve_time_axis(arr.ndim, time_axis, batched=True)
    t_len = arr.shape[ax]
    if pad is not None:
        pl, pr = (int(pad), int(pad)) if isinstance(pad, int) else (int(pad[0]), int(pad[1]))
    elif length is not None:
        deficit = max(0, int(length) - t_len)
        if side == "right":
            pl, pr = 0, deficit
        elif side == "left":
            pl, pr = deficit, 0
        elif side == "both":
            pl = deficit // 2
            pr = deficit - pl
        else:
            raise ValueError(f"Unsupported pad side {side!r}")
    else:
        return arr

    key = ("pad1d", pl, pr, ax, mode, value)
    fn = _JIT_CACHE.get(key)
    if fn is None:
        fn = jax.jit(lambda x: _pad_1d_jax(x, pl, pr, ax, mode, value))
        _JIT_CACHE[key] = fn
    return fn(arr)


def jax_random_crop_1d(
    xs,
    starts,
    length: int,
    *,
    time_axis: int = 0,
    pad_mode: str = "constant",
    pad_value: float | int = 0.0,
):
    """Pure ``jax.jit`` + ``jax.vmap`` 1D temporal crop with dynamic per-sample starts (and short-input pad)."""
    jax, jnp = require_jax()
    arr = to_jax_array(xs)
    st = jnp.asarray(starts, dtype=jnp.int32)
    ax = _resolve_time_axis(arr.ndim, time_axis, batched=True)
    length = int(length)
    t_len = arr.shape[ax]

    key = ("crop1d", length, ax, pad_mode, pad_value, t_len < length)
    fn = _JIT_CACHE.get(key)
    if fn is None:

        @jax.jit
        def _crop_jit(x, s):
            if x.shape[ax] < length:
                return _pad_1d_jax(x, 0, length - x.shape[ax], ax, pad_mode, pad_value)
            sample_ax = ax - 1
            max_st = x.shape[ax] - length

            def _one(x_i, st_i):
                st_c = jnp.clip(st_i, 0, max_st)
                start_indices = [0] * x_i.ndim
                slice_sizes = list(x_i.shape)
                start_indices[sample_ax] = st_c
                slice_sizes[sample_ax] = length
                return jax.lax.dynamic_slice(x_i, tuple(start_indices), tuple(slice_sizes))

            return jax.vmap(_one)(x, s)

        _JIT_CACHE[key] = fn = _crop_jit
    return fn(arr, st)


def jax_nan_fill(
    xs,
    *,
    strategy: str = "constant",
    value: float = 0.0,
    time_axis: int = 0,
):
    """Pure ``jax.jit`` + ``jax.vmap`` NaN imputation supporting ``constant``, ``mean``, ``ffill``, ``bfill``."""
    jax, jnp = require_jax()
    arr = to_jax_array(xs)
    ax = _resolve_time_axis(arr.ndim, time_axis, batched=True)

    key = ("nanfill", strategy, float(value), ax)
    fn = _JIT_CACHE.get(key)
    if fn is None:

        def _ffill_1d(seq, fill_val):
            # seq: (T,)
            valid = ~jnp.isnan(seq)
            clean = jnp.where(valid, seq, jnp.asarray(fill_val, dtype=seq.dtype))

            def _combine(a, b):
                v1, m1 = a
                v2, m2 = b
                return jnp.where(m2, v2, v1), m1 | m2

            filled, seen = jax.lax.associative_scan(_combine, (clean, valid), axis=0)
            return jnp.where(seen, filled, jnp.asarray(fill_val, dtype=seq.dtype))

        @jax.jit
        def _nanfill_jit(x):
            y = x if jnp.issubdtype(x.dtype, jnp.floating) else x.astype(jnp.float32)
            fill_v = jnp.asarray(value, dtype=y.dtype)
            if strategy == "constant":
                return jnp.where(jnp.isnan(y), fill_v, y)
            if strategy == "mean":
                valid = ~jnp.isnan(y)
                count = jnp.sum(valid, axis=ax, keepdims=True)
                total = jnp.sum(jnp.where(valid, y, jnp.zeros_like(y)), axis=ax, keepdims=True)
                mean = jnp.where(count > 0, total / jnp.maximum(count, 1), fill_v)
                return jnp.where(valid, y, mean)
            if strategy in ("ffill", "bfill"):
                moved = jnp.moveaxis(y, ax, -1)
                orig_shape = moved.shape
                flat = moved.reshape(-1, orig_shape[-1])
                if strategy == "bfill":
                    flat = flat[:, ::-1]
                out_flat = jax.vmap(lambda row: _ffill_1d(row, fill_v))(flat)
                if strategy == "bfill":
                    out_flat = out_flat[:, ::-1]
                return jnp.moveaxis(out_flat.reshape(orig_shape), -1, ax)
            raise ValueError(f"Unsupported NanFill strategy {strategy!r}")

        _JIT_CACHE[key] = fn = _nanfill_jit
    return fn(arr)


def jax_instance_norm_1d(
    xs,
    *,
    eps: float = 1e-5,
    time_axis: int = 0,
    channel_axis: int | None = None,
    weight=None,
    bias=None,
):
    """Pure ``jax.jit`` + ``jax.vmap`` per-sample, per-channel zero-mean unit-variance normalization."""
    jax, jnp = require_jax()
    arr = to_jax_array(xs)
    ax = _resolve_time_axis(arr.ndim, time_axis, batched=True)
    c_ax = _resolve_channel_axis(arr.ndim, channel_axis, time_axis, batched=True)
    has_affine = weight is not None or bias is not None

    key = ("instancenorm1d", float(eps), ax, c_ax, has_affine)
    fn = _JIT_CACHE.get(key)
    if fn is None:

        @jax.jit
        def _inorm_jit(x, w_arr, b_arr):
            y = x if jnp.issubdtype(x.dtype, jnp.floating) else x.astype(jnp.float32)
            mean = jnp.mean(y, axis=ax, keepdims=True)
            var = jnp.mean((y - mean) ** 2, axis=ax, keepdims=True)
            out = (y - mean) / jnp.sqrt(var + jnp.asarray(eps, dtype=y.dtype))
            if has_affine:
                if w_arr is not None:
                    out = out * w_arr
                if b_arr is not None:
                    out = out + b_arr
            return out

        _JIT_CACHE[key] = fn = _inorm_jit

    def _reshape_stat(stat):
        if stat is None:
            return None
        s = jnp.asarray(stat, dtype=jnp.float32)
        if s.ndim == 0 or c_ax is None:
            return s
        sh = [1] * arr.ndim
        sh[c_ax] = s.shape[0]
        return s.reshape(sh)

    return fn(arr, _reshape_stat(weight), _reshape_stat(bias))


def jax_random_gain(xs, gain):
    """Pure ``jax.jit`` + ``jax.vmap`` per-sample linear gain multiplication (``gain = 10**(db/20)``)."""
    jax, jnp = require_jax()
    arr = to_jax_array(xs)
    g = jnp.asarray(gain, dtype=jnp.float32)

    key = ("random_gain", arr.ndim)
    fn = _JIT_CACHE.get(key)
    if fn is None:

        @jax.jit
        def _gain_jit(x, gv):
            y = x if jnp.issubdtype(x.dtype, jnp.floating) else x.astype(jnp.float32)
            return jax.vmap(lambda xi, gi: xi * gi.astype(y.dtype))(y, gv)

        _JIT_CACHE[key] = fn = _gain_jit
    return fn(arr, g)


def jax_polarity_invert(xs, invert):
    """Pure ``jax.jit`` + ``jax.vmap`` per-sample waveform polarity inversion (``-x`` when ``invert`` is True)."""
    jax, jnp = require_jax()
    arr = to_jax_array(xs)
    inv = jnp.asarray(invert, dtype=jnp.bool_)

    key = ("polarity_invert", arr.ndim)
    fn = _JIT_CACHE.get(key)
    if fn is None:

        @jax.jit
        def _pol_jit(x, m):
            return jax.vmap(lambda xi, mi: jnp.where(mi, -xi, xi))(x, m)

        _JIT_CACHE[key] = fn = _pol_jit
    return fn(arr, inv)


def jax_gaussian_noise(xs, std, seeds=None, *, rng_key=None):
    """Pure ``jax.jit`` + ``jax.vmap`` additive Gaussian noise.

    When ``seeds`` (pre-drawn int64 per-sample seeds) is provided, uses the exact stateless Murmur3 Box-Muller
    generator matching M2.3 PyTorch ``GaussianNoise``. Alternatively accepts a JAX ``rng_key`` (``PRNGKey``).
    """
    jax, jnp = require_jax()
    arr = to_jax_array(xs)
    sig = jnp.asarray(std, dtype=jnp.float32)

    if seeds is not None:
        sd = jnp.asarray(seeds, dtype=jnp.uint32)
        key = ("gauss_noise_seed", arr.shape)
        fn = _JIT_CACHE.get(key)
        if fn is None:

            @jax.jit
            def _noise_jit(x, s_arr, seed_arr):
                y = x if jnp.issubdtype(x.dtype, jnp.floating) else x.astype(jnp.float32)
                noise = stateless_randn_jax(y.shape, seed_arr, dtype=y.dtype)
                sb = s_arr.astype(y.dtype).reshape(y.shape[0], *([1] * (y.ndim - 1)))
                return jnp.where(sb > 0, y + noise * sb, y)

            _JIT_CACHE[key] = fn = _noise_jit
        return fn(arr, sig, sd)

    if rng_key is None:
        raise ValueError("jax_gaussian_noise requires either `seeds` or `rng_key`")

    key = ("gauss_noise_prng", arr.shape)
    fn = _JIT_CACHE.get(key)
    if fn is None:

        @jax.jit
        def _noise_prng_jit(x, s_arr, k):
            y = x if jnp.issubdtype(x.dtype, jnp.floating) else x.astype(jnp.float32)
            noise = jax.random.normal(k, shape=y.shape, dtype=y.dtype)
            sb = s_arr.astype(y.dtype).reshape(y.shape[0], *([1] * (y.ndim - 1)))
            return jnp.where(sb > 0, y + noise * sb, y)

        _JIT_CACHE[key] = fn = _noise_prng_jit
    return fn(arr, sig, rng_key)


def jax_random_scale(
    xs,
    *,
    factor=None,
    apply_mask=None,
    seeds=None,
    scale_range: tuple[float, float] = (0.8, 1.2),
    per_channel: bool = False,
    time_axis: int = 0,
    channel_axis: int | None = None,
):
    """Pure ``jax.jit`` + ``jax.vmap`` amplitude scaling (scalar or per-channel matching M2.3 ``RandomScale``)."""
    jax, jnp = require_jax()
    arr = to_jax_array(xs)

    if not per_channel:
        fac = jnp.asarray(factor, dtype=jnp.float32)
        key = ("rand_scale_scalar", arr.ndim)
        fn = _JIT_CACHE.get(key)
        if fn is None:

            @jax.jit
            def _scale_jit(x, f):
                y = x if jnp.issubdtype(x.dtype, jnp.floating) else x.astype(jnp.float32)
                return jax.vmap(lambda xi, fi: xi * fi.astype(y.dtype))(y, f)

            _JIT_CACHE[key] = fn = _scale_jit
        return fn(arr, fac)

    c_ax = _resolve_channel_axis(arr.ndim, channel_axis, time_axis, batched=True)
    lo, hi = float(scale_range[0]), float(scale_range[1])
    am = jnp.asarray(apply_mask, dtype=jnp.bool_)
    sd = jnp.asarray(seeds, dtype=jnp.uint32)
    c_dim = 1 if c_ax is None else arr.shape[c_ax]

    key = ("rand_scale_pc", arr.ndim, c_ax, c_dim, lo, hi)
    fn = _JIT_CACHE.get(key)
    if fn is None:

        @jax.jit
        def _scale_pc_jit(x, mask_arr, seed_arr):
            y = x if jnp.issubdtype(x.dtype, jnp.floating) else x.astype(jnp.float32)
            b = y.shape[0]
            u = stateless_uniform_jax((b, c_dim), seed_arr, dtype=y.dtype)
            facs = jnp.asarray(lo, dtype=y.dtype) + u * jnp.asarray(hi - lo, dtype=y.dtype)
            facs = jnp.where(mask_arr[:, None], facs, jnp.ones_like(facs))
            sh = [1] * y.ndim
            sh[0] = b
            if c_ax is not None:
                sh[c_ax] = c_dim
            return y * facs.reshape(sh)

        _JIT_CACHE[key] = fn = _scale_pc_jit
    return fn(arr, am, sd)


def _apply_band_mask_jax(xs, starts, widths, active, *, axis: int, mask_value: float = 0.0):
    """Pure ``jax.jit`` + ``jax.vmap`` 1D band masking along ``axis`` (for TimeMask, FreqMask, ChannelMask)."""
    jax, jnp = require_jax()
    arr = to_jax_array(xs)
    ax = axis % arr.ndim
    st = jnp.asarray(starts, dtype=jnp.int32)
    wd = jnp.asarray(widths, dtype=jnp.int32)
    act = jnp.asarray(active, dtype=jnp.bool_)

    key = ("band_mask", ax, arr.ndim, float(mask_value))
    fn = _JIT_CACHE.get(key)
    if fn is None:

        @jax.jit
        def _mask_jit(x, s_arr, w_arr, a_arr):
            length = x.shape[ax]
            pos = jnp.arange(length, dtype=jnp.int32)[None, :]  # (1, L)
            sample_ax = ax - 1

            def _one(x_i, st_i, wd_i, act_i):
                # st_i, wd_i: (M,)
                covered = jnp.any((pos >= st_i[:, None]) & (pos < (st_i + wd_i)[:, None]), axis=0) & act_i
                sh = [1] * x_i.ndim
                sh[sample_ax] = length
                return jnp.where(covered.reshape(sh), jnp.asarray(mask_value, dtype=x_i.dtype), x_i)

            return jax.vmap(_one)(x, s_arr, w_arr, a_arr)

        _JIT_CACHE[key] = fn = _mask_jit
    return fn(arr, st, wd, act)


def jax_channel_mask(
    xs,
    starts,
    widths,
    active,
    *,
    mask_value: float = 0.0,
    time_axis: int = 0,
    channel_axis: int | None = None,
):
    """Pure ``jax.jit`` + ``jax.vmap`` ``ChannelMask`` along the channel axis."""
    arr = to_jax_array(xs)
    c_ax = _resolve_channel_axis(arr.ndim, channel_axis, time_axis, batched=True)
    if c_ax is None:
        return arr
    return _apply_band_mask_jax(arr, starts, widths, active, axis=c_ax, mask_value=mask_value)


def jax_time_mask(xs, starts, widths, active, *, mask_value: float = 0.0, time_axis: int = -1):
    """Pure ``jax.jit`` + ``jax.vmap`` SpecAugment ``TimeMask`` along ``time_axis``."""
    arr = to_jax_array(xs)
    t_ax = _resolve_time_axis(arr.ndim, time_axis, batched=True)
    return _apply_band_mask_jax(arr, starts, widths, active, axis=t_ax, mask_value=mask_value)


def jax_freq_mask(xs, starts, widths, active, *, mask_value: float = 0.0, freq_axis: int = -2):
    """Pure ``jax.jit`` + ``jax.vmap`` SpecAugment ``FreqMask`` along ``freq_axis``."""
    arr = to_jax_array(xs)
    sample_ndim = arr.ndim - 1
    f_ax = 1 + (freq_axis % sample_ndim)
    return _apply_band_mask_jax(arr, starts, widths, active, axis=f_ax, mask_value=mask_value)


# ===============================================================================================================
# 2. Pure jax.jit + jax.vmap LogMelSpectrogram (matches M2.3 compute_log_mel_spectrogram)
# ===============================================================================================================
def _hz_to_mel_np(freq_hz: np.ndarray, scale: str) -> np.ndarray:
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
        return np.where(above, min_log_mel + np.log(np.maximum(freq_hz, min_log_hz) / min_log_hz) / logstep, mels)
    raise ValueError(f"mel_scale must be 'htk' or 'slaney', got {scale!r}")


def _mel_to_hz_np(mels: np.ndarray, scale: str) -> np.ndarray:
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
        return np.where(above, min_log_hz * np.exp(logstep * (mels - min_log_mel)), freqs)
    raise ValueError(f"mel_scale must be 'htk' or 'slaney', got {scale!r}")


def build_mel_filterbank_np(
    n_freqs: int,
    sample_rate: int,
    n_mels: int,
    f_min: float = 0.0,
    f_max: float | None = None,
    *,
    mel_scale: str = "htk",
    norm: str | None = None,
) -> np.ndarray:
    """Triangular mel filterbank ``(n_mels, n_freqs)`` in float32 matching M2.3 ``build_mel_filterbank().T``."""
    f_hi = sample_rate / 2.0 if f_max is None else float(f_max)
    cache_key = (n_freqs, sample_rate, n_mels, float(f_min), f_hi, mel_scale, norm)
    cached = _MEL_FB_CACHE.get(cache_key)
    if cached is not None:
        return cached
    all_freqs = np.linspace(0.0, sample_rate / 2.0, n_freqs, dtype=np.float64)
    m_min = float(_hz_to_mel_np(np.array([f_min], dtype=np.float64), mel_scale)[0])
    m_max = float(_hz_to_mel_np(np.array([f_hi], dtype=np.float64), mel_scale)[0])
    m_pts = np.linspace(m_min, m_max, n_mels + 2, dtype=np.float64)
    f_pts = _mel_to_hz_np(m_pts, mel_scale)
    f_diff = f_pts[1:] - f_pts[:-1]
    slopes = f_pts[None, :] - all_freqs[:, None]
    down = -slopes[:, :-2] / np.maximum(f_diff[:-1], 1e-12)
    up = slopes[:, 2:] / np.maximum(f_diff[1:], 1e-12)
    fb = np.maximum(0.0, np.minimum(down, up))
    if norm == "slaney":
        enorm = 2.0 / np.maximum(f_pts[2 : n_mels + 2] - f_pts[:n_mels], 1e-12)
        fb = fb * enorm[None, :]
    elif norm is not None:
        raise ValueError(f"norm must be None or 'slaney', got {norm!r}")
    out = np.ascontiguousarray(fb.T.astype(np.float32))
    _MEL_FB_CACHE[cache_key] = out
    return out


def jax_log_mel_spectrogram(
    waveforms,
    *,
    sample_rate: int = 16000,
    n_fft: int = 512,
    hop_length: int | None = None,
    win_length: int | None = None,
    n_mels: int = 80,
    f_min: float = 0.0,
    f_max: float | None = None,
    power: float = 2.0,
    log_eps: float = 1e-6,
    center: bool = True,
    mel_scale: str = "htk",
    norm: str | None = None,
    time_axis: int = 0,
):
    """Pure ``jax.jit`` + ``jax.vmap`` STFT -> power mel spectrogram -> log matching M2.3 ``LogMelSpectrogram``."""
    jax, jnp = require_jax()
    arr = to_jax_array(waveforms)
    hop = n_fft // 4 if hop_length is None else int(hop_length)
    win = n_fft if win_length is None else int(win_length)
    f_hi = sample_rate / 2.0 if f_max is None else float(f_max)
    t_ax = _resolve_time_axis(arr.ndim, time_axis, batched=True)

    fb_np = build_mel_filterbank_np(n_fft // 2 + 1, sample_rate, n_mels, f_min, f_hi, mel_scale=mel_scale, norm=norm)

    key = ("log_mel", n_fft, hop, win, n_mels, float(power), float(log_eps), bool(center), t_ax)
    fn = _JIT_CACHE.get(key)
    if fn is None:

        @jax.jit
        def _mel_jit(wav, fb):
            y = wav if jnp.issubdtype(wav.dtype, jnp.floating) else wav.astype(jnp.float32)
            if t_ax != y.ndim - 1:
                y = jnp.moveaxis(y, t_ax, -1)
            lead = y.shape[:-1]
            t_len = y.shape[-1]
            flat = y.reshape(-1, t_len).astype(jnp.float32)

            if center:
                pad_amt = n_fft // 2
                pad_mode = "reflect" if t_len > pad_amt else "constant"
                flat = jnp.pad(flat, ((0, 0), (pad_amt, pad_amt)), mode=pad_mode)
            elif t_len < n_fft:
                flat = jnp.pad(flat, ((0, 0), (0, n_fft - t_len)), mode="constant")

            padded_len = flat.shape[-1]
            n_frames = 1 + (padded_len - n_fft) // hop

            # Periodic Hann window matching torch.hann_window(win, periodic=True), center-padded to n_fft
            w_core = jnp.float32(0.5) - jnp.float32(0.5) * jnp.cos(
                jnp.float32(2.0 * math.pi) * jnp.arange(win, dtype=jnp.float32) / jnp.float32(win)
            )
            if win < n_fft:
                p_left = (n_fft - win) // 2
                p_right = n_fft - win - p_left
                window = jnp.pad(w_core, (p_left, p_right), mode="constant")
            else:
                window = w_core

            starts = jnp.arange(n_frames, dtype=jnp.int32) * hop
            offsets = jnp.arange(n_fft, dtype=jnp.int32)
            frame_idx = starts[:, None] + offsets[None, :]  # (n_frames, n_fft)

            def _one_stft(sig):
                frames = sig[frame_idx] * window[None, :]  # (n_frames, n_fft)
                stft = jnp.fft.rfft(frames, n=n_fft, axis=-1).T  # (n_freqs, n_frames)
                if power == 2.0:
                    spec = stft.real * stft.real + stft.imag * stft.imag
                elif power == 1.0:
                    spec = jnp.abs(stft)
                else:
                    spec = jnp.abs(stft) ** jnp.float32(power)
                mel = jnp.matmul(fb, spec)  # (n_mels, n_frames)
                return jnp.log(jnp.maximum(mel, jnp.float32(log_eps)))

            out = jax.vmap(_one_stft)(flat)
            return out.reshape(*lead, n_mels, n_frames).astype(y.dtype)

        _JIT_CACHE[key] = fn = _mel_jit
    return fn(arr, jnp.asarray(fb_np, dtype=jnp.float32))


# ===============================================================================================================
# 3. Pure jax.jit FittedOp Scalers (ZScoreScaler / PercentileScaler forward + inverse)
# ===============================================================================================================
def jax_zscore_scaler(xs, mean, scale):
    """Pure ``jax.jit`` forward ``ZScoreScaler``: ``(x - mean) / scale``."""
    jax, jnp = require_jax()
    key = ("zscore_fwd",)
    fn = _JIT_CACHE.get(key)
    if fn is None:

        @jax.jit
        def _fwd(x, m, s):
            t = x if jnp.issubdtype(x.dtype, jnp.floating) else x.astype(jnp.float32)
            return (t - m.astype(t.dtype)) / s.astype(t.dtype)

        _JIT_CACHE[key] = fn = _fwd
    return fn(to_jax_array(xs), to_jax_array(mean), to_jax_array(scale))


def jax_zscore_scaler_inverse(xs, mean, scale):
    """Pure ``jax.jit`` inverse ``ZScoreScaler``: ``x * scale + mean``."""
    jax, jnp = require_jax()
    key = ("zscore_inv",)
    fn = _JIT_CACHE.get(key)
    if fn is None:

        @jax.jit
        def _inv(x, m, s):
            t = x if jnp.issubdtype(x.dtype, jnp.floating) else x.astype(jnp.float32)
            return t * s.astype(t.dtype) + m.astype(t.dtype)

        _JIT_CACHE[key] = fn = _inv
    return fn(to_jax_array(xs), to_jax_array(mean), to_jax_array(scale))


def jax_percentile_scaler(xs, q_low, scale, *, out_range: tuple[float, float] = (-1.0, 1.0), clip: bool = False):
    """Pure ``jax.jit`` forward ``PercentileScaler`` mapping ``[q_low, q_low + scale] -> out_range``."""
    jax, jnp = require_jax()
    lo_out, hi_out = float(out_range[0]), float(out_range[1])
    span = hi_out - lo_out
    key = ("pct_fwd", lo_out, hi_out, bool(clip))
    fn = _JIT_CACHE.get(key)
    if fn is None:

        @jax.jit
        def _fwd(x, ql, sc):
            t = x if jnp.issubdtype(x.dtype, jnp.floating) else x.astype(jnp.float32)
            y = (t - ql.astype(t.dtype)) / sc.astype(t.dtype) * jnp.asarray(span, dtype=t.dtype) + jnp.asarray(
                lo_out, dtype=t.dtype
            )
            if clip:
                y = jnp.clip(y, jnp.asarray(lo_out, dtype=t.dtype), jnp.asarray(hi_out, dtype=t.dtype))
            return y

        _JIT_CACHE[key] = fn = _fwd
    return fn(to_jax_array(xs), to_jax_array(q_low), to_jax_array(scale))


def jax_percentile_scaler_inverse(xs, q_low, scale, *, out_range: tuple[float, float] = (-1.0, 1.0)):
    """Pure ``jax.jit`` inverse ``PercentileScaler`` mapping ``out_range -> [q_low, q_low + scale]``."""
    jax, jnp = require_jax()
    lo_out, hi_out = float(out_range[0]), float(out_range[1])
    span = hi_out - lo_out
    key = ("pct_inv", lo_out, hi_out)
    fn = _JIT_CACHE.get(key)
    if fn is None:

        @jax.jit
        def _inv(x, ql, sc):
            t = x if jnp.issubdtype(x.dtype, jnp.floating) else x.astype(jnp.float32)
            return (t - jnp.asarray(lo_out, dtype=t.dtype)) / jnp.asarray(span, dtype=t.dtype) * sc.astype(
                t.dtype
            ) + ql.astype(t.dtype)

        _JIT_CACHE[key] = fn = _inv
    return fn(to_jax_array(xs), to_jax_array(q_low), to_jax_array(scale))


# ===============================================================================================================
# 4. Op-Name / Duck-Typed Matchers & Site-2 FAST Runners (auto-connects when M2.3 merges!)
# ===============================================================================================================
_AUDIO_WINDOW_NAMES = frozenset({"RandomCrop1D", "Pad1D"})
_AUDIO_WAVE_NAMES = frozenset(
    {"RandomGain", "PolarityInvert", "GaussianNoise", "RandomScale", "NanFill", "InstanceNorm1D", "ChannelMask"}
)
_AUDIO_SPEC_NAMES = frozenset({"TimeMask", "FreqMask", "Normalize", "ZScoreScaler", "PercentileScaler"})
_TS1D_ALLOWED_NAMES = (
    _AUDIO_WINDOW_NAMES | _AUDIO_WAVE_NAMES | frozenset({"TimeMask", "Normalize", "ZScoreScaler", "PercentileScaler"})
)
_TS1D_CORE_NAMES = frozenset(
    {"RandomCrop1D", "Pad1D", "NanFill", "InstanceNorm1D", "GaussianNoise", "RandomScale", "ChannelMask"}
)


def match_audio_or_ts1d_ops(ops: tuple[Any, ...]) -> tuple[str, tuple[str, ...]] | None:
    """Duck-typed matcher returning ``(codec, signature)`` for M2.3 audio/ts1d pipelines."""
    if not ops:
        return None
    names = [type(op).__name__ for op in ops]

    # 1. audio.waveform_to_mel
    mel_indices = [i for i, n in enumerate(names) if n == "LogMelSpectrogram"]
    if len(mel_indices) == 1:
        mi = mel_indices[0]
        if all(n in (_AUDIO_WINDOW_NAMES | _AUDIO_WAVE_NAMES) for n in names[:mi]) and all(
            n in _AUDIO_SPEC_NAMES for n in names[mi + 1 :]
        ):
            return "audio", ("audio.waveform_to_mel",)

    # 2. audio.raw_waveform
    allowed_raw = (
        _AUDIO_WINDOW_NAMES | _AUDIO_WAVE_NAMES | frozenset({"Normalize", "ZScoreScaler", "PercentileScaler"})
    )
    if all(n in allowed_raw for n in names):
        has_audio_op = any(n in ("RandomGain", "PolarityInvert") for n in names)
        src0 = getattr(ops[0], "sources", ("",))[0]
        is_audio_key = src0 == "audio" or src0.endswith(".audio")
        has_wave_work = any(n in ("RandomCrop1D", "Pad1D", "GaussianNoise") for n in names)
        if has_audio_op or (is_audio_key and has_wave_work):
            return "audio", ("audio.raw_waveform",)

    # 3. ts1d.window_norm_aug
    if all(n in _TS1D_ALLOWED_NAMES for n in names) and any(n in _TS1D_CORE_NAMES for n in names):
        return "ts1d", ("ts1d.window_norm_aug",)

    return None


def _run_1d_op_jax(op: Any, val: Any, p: Mapping[str, Any], *, key: str | None = None):
    """Execute one M2.3 audio/ts1d/FittedOp op purely in JAX using duck-typed attributes."""
    _, jnp = require_jax()
    name = type(op).__name__
    t_ax = op.time_axis_for(key) if hasattr(op, "time_axis_for") else getattr(op, "time_axis", 0)

    if name == "RandomCrop1D":
        pv = op.pad_value_for(key) if hasattr(op, "pad_value_for") else getattr(op, "pad_value", 0.0)
        return jax_random_crop_1d(
            val, p["start"], op.length, time_axis=t_ax, pad_mode=getattr(op, "pad_mode", "constant"), pad_value=pv
        )
    if name == "Pad1D":
        pv = op.value_for(key) if hasattr(op, "value_for") else getattr(op, "value", 0.0)
        return jax_pad_1d(
            val,
            length=getattr(op, "length", None),
            pad=getattr(op, "pad", None),
            mode=getattr(op, "mode", "constant"),
            value=pv,
            side=getattr(op, "side", "right"),
            time_axis=t_ax,
        )
    if name == "NanFill":
        return jax_nan_fill(
            val, strategy=getattr(op, "strategy", "constant"), value=getattr(op, "value", 0.0), time_axis=t_ax
        )
    if name == "InstanceNorm1D":
        return jax_instance_norm_1d(
            val,
            eps=getattr(op, "eps", 1e-5),
            time_axis=t_ax,
            channel_axis=getattr(op, "channel_axis", None),
            weight=getattr(op, "weight", None),
            bias=getattr(op, "bias", None),
        )
    if name == "RandomGain":
        return jax_random_gain(val, p["gain"])
    if name == "PolarityInvert":
        return jax_polarity_invert(val, p["invert"])
    if name == "GaussianNoise":
        return jax_gaussian_noise(val, p["std"], seeds=p["seed"])
    if name == "RandomScale":
        if getattr(op, "per_channel", False):
            return jax_random_scale(
                val,
                apply_mask=p["apply"],
                seeds=p["seed"],
                scale_range=op.scale,
                per_channel=True,
                time_axis=t_ax,
                channel_axis=getattr(op, "channel_axis", None),
            )
        return jax_random_scale(val, factor=p["factor"], per_channel=False)
    if name == "ChannelMask":
        return jax_channel_mask(
            val,
            p["start"],
            p["width"],
            p["apply"],
            mask_value=getattr(op, "mask_value", 0.0),
            time_axis=t_ax,
            channel_axis=getattr(op, "channel_axis", None),
        )
    if name == "LogMelSpectrogram":
        return jax_log_mel_spectrogram(
            val,
            sample_rate=op.sample_rate,
            n_fft=op.n_fft,
            hop_length=op.hop_length,
            win_length=op.win_length,
            n_mels=op.n_mels,
            f_min=op.f_min,
            f_max=op.f_max,
            power=op.power,
            log_eps=op.log_eps,
            center=op.center,
            mel_scale=op.mel_scale,
            norm=op.norm,
            time_axis=t_ax,
        )
    if name == "TimeMask":
        return jax_time_mask(
            val, p["start"], p["width"], p["apply"], mask_value=getattr(op, "mask_value", 0.0), time_axis=t_ax
        )
    if name == "FreqMask":
        return jax_freq_mask(
            val,
            p["start"],
            p["width"],
            p["apply"],
            mask_value=getattr(op, "mask_value", 0.0),
            freq_axis=getattr(op, "freq_axis", -2),
        )
    if name == "ZScoreScaler":
        op._require_fitted()
        return jax_zscore_scaler(val, op.mean_, op.scale_)
    if name == "PercentileScaler":
        op._require_fitted()
        return jax_percentile_scaler(val, op.q_low_, op.scale_, out_range=op.out_range, clip=op.clip)
    if name == "Normalize":
        x = to_jax_array(val)
        y = x if jnp.issubdtype(x.dtype, jnp.floating) else x.astype(jnp.float32)
        if len(op.mean) == 1:
            return (y - jnp.float32(op.mean[0])) / jnp.float32(op.std[0])
        sh = [1] * y.ndim
        sh[op.channel_axis % y.ndim] = len(op.mean)
        return (y - jnp.asarray(op.mean, dtype=y.dtype).reshape(sh)) / jnp.asarray(op.std, dtype=y.dtype).reshape(sh)

    raise TypeError(f"Unsupported 1D/audio op in JAX fast path: {name}")


def fast_jax_audio_or_ts1d(
    batch: Mapping[str, Any],
    ops: tuple[Any, ...],
    params: Any,
    *,
    is_single_op: bool = False,
    **_kwargs,
) -> dict[str, Any]:
    """Site-2 JAX ``FAST`` runner for ``audio.waveform_to_mel``, ``audio.raw_waveform``, and ``ts1d.window_norm_aug``."""
    from ...transforms._paths import get_path, set_path

    p_list = [params] if is_single_op else params
    out = dict(batch)
    for op, p in zip(ops, p_list):
        for src, tgt in zip(op.sources, op.targets):
            val = get_path(out, src)
            out = set_path(out, tgt, _run_1d_op_jax(op, val, p, key=src))
    return out
