"""Compiled GPU/CPU fast paths for audio pipelines (``audio.waveform_to_mel``, ``audio.raw_waveform``).

Two Site-2 vectorized PyTorch fast paths (eager + optional ``torch.compile``, GPU-native cuFFT with CPU fallback and
exact reference equivalence), registered into ``FAST`` for ``cpu`` and ``cuda``:

- ``audio.waveform_to_mel``: batched waveform windowing -> ``RandomGain``/``PolarityInvert``/``GaussianNoise``
  -> pure-PyTorch ``LogMelSpectrogram`` (cuFFT STFT + cached mel filterbank) -> ``TimeMask``/``FreqMask``.
- ``audio.raw_waveform``: batched waveform windowing -> fused ``RandomGain``/``PolarityInvert``/``GaussianNoise``
  (plus optional 1D cleaning/normalization ops).
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from ..transforms._paths import get_path, set_path
from ..transforms.audio import (
    FreqMask,
    LogMelSpectrogram,
    PolarityInvert,
    RandomGain,
    TimeMask,
    compute_log_mel_spectrogram,
)
from ..transforms.ops import Op
from ..transforms.timeseries import (
    RandomScale,
    _apply_band_mask,
    _resolve_time_axis,
)
from ._compile import maybe_compile
from .timeseries import _run_op_tensor_fast


def _batch_gain_polarity_kernel(xs, scale_t):
    y = xs if xs.is_floating_point() else xs.float()
    return y * scale_t


def _batch_spec_mask_kernel(xs, mask_t, mask_value: float):
    import torch

    return torch.where(mask_t, torch.tensor(mask_value, dtype=xs.dtype, device=xs.device), xs)


def _run_audio_op_tensor_fast(
    op: Op,
    xs,
    p: dict[str, Any],
    *,
    key: str | None = None,
    use_compile: bool = False,
):
    import torch

    device = xs.device
    dev_tag = device.type

    if isinstance(op, RandomGain):
        y = xs if xs.is_floating_point() else xs.float()
        gains = p["gain"]
        if not np.any(gains != 1.0):
            return y
        gt = torch.as_tensor(gains, dtype=y.dtype, device=device).view(y.shape[0], *([1] * (y.ndim - 1)))
        fn = maybe_compile(_batch_gain_polarity_kernel, ("gain", dev_tag, y.ndim), use_compile=use_compile)
        return fn(y, gt)

    if isinstance(op, PolarityInvert):
        inv = p["invert"]
        if not np.any(inv):
            return xs
        if np.all(inv):
            return -xs
        sign = np.where(inv, -1.0, 1.0).astype(np.float32)
        if xs.is_floating_point():
            st = torch.as_tensor(sign, dtype=xs.dtype, device=device).view(xs.shape[0], *([1] * (xs.ndim - 1)))
            fn = maybe_compile(_batch_gain_polarity_kernel, ("pol", dev_tag, xs.ndim), use_compile=use_compile)
            return fn(xs, st)
        mask = torch.as_tensor(inv, dtype=torch.bool, device=device).view(xs.shape[0], *([1] * (xs.ndim - 1)))
        return torch.where(mask, -xs, xs)

    if isinstance(op, LogMelSpectrogram):
        assert op.hop_length is not None and op.win_length is not None and op.f_max is not None
        return compute_log_mel_spectrogram(
            xs,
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
            time_axis=op.time_axis,
            batched=True,
        )

    if isinstance(op, TimeMask):
        batch_t_ax = _resolve_time_axis(xs.ndim, op.time_axis, batched=True)
        starts, widths = op._resolve_spans(p["u_width"], p["u_start"], xs.shape[batch_t_ax])
        if not use_compile:
            return _apply_band_mask(xs, starts, widths, p["apply"], batch_t_ax, op.mask_value)
        if not np.any(p["apply"]):
            return xs
        L = xs.shape[batch_t_ax]
        b = xs.shape[0]
        pos = torch.arange(L, device=device, dtype=torch.int64).view(1, 1, L)
        st = torch.as_tensor(starts, device=device, dtype=torch.int64).unsqueeze(2)
        wd = torch.as_tensor(widths, device=device, dtype=torch.int64).unsqueeze(2)
        act = torch.as_tensor(p["apply"], device=device, dtype=torch.bool).view(b, 1)
        mask = ((pos >= st) & (pos < st + wd)).any(dim=1) & act
        sh = [1] * xs.ndim
        sh[0] = b
        sh[batch_t_ax] = L
        fn = maybe_compile(_batch_spec_mask_kernel, ("tmask", dev_tag, xs.ndim, batch_t_ax), use_compile=True)
        return fn(xs, mask.view(*sh), op.mask_value)

    if isinstance(op, FreqMask):
        batch_f_ax = _resolve_time_axis(xs.ndim, op.freq_axis, batched=True)
        starts, widths = op._resolve_spans(p["u_width"], p["u_start"], xs.shape[batch_f_ax])
        if not use_compile:
            return _apply_band_mask(xs, starts, widths, p["apply"], batch_f_ax, op.mask_value)
        if not np.any(p["apply"]):
            return xs
        L = xs.shape[batch_f_ax]
        b = xs.shape[0]
        pos = torch.arange(L, device=device, dtype=torch.int64).view(1, 1, L)
        st = torch.as_tensor(starts, device=device, dtype=torch.int64).unsqueeze(2)
        wd = torch.as_tensor(widths, device=device, dtype=torch.int64).unsqueeze(2)
        act = torch.as_tensor(p["apply"], device=device, dtype=torch.bool).view(b, 1)
        mask = ((pos >= st) & (pos < st + wd)).any(dim=1) & act
        sh = [1] * xs.ndim
        sh[0] = b
        sh[batch_f_ax] = L
        fn = maybe_compile(_batch_spec_mask_kernel, ("fmask", dev_tag, xs.ndim, batch_f_ax), use_compile=True)
        return fn(xs, mask.view(*sh), op.mask_value)

    return _run_op_tensor_fast(op, xs, p, key=key, use_compile=use_compile)


def _execute_audio_ops_fused(
    ops: tuple[Op, ...],
    op_params: list[dict[str, Any]],
    xs,
    *,
    key: str | None = None,
    use_compile: bool = False,
):
    """Execute a linear sequence of audio ops on a single batched tensor, fusing adjacent scalar gain/polarity/scale."""
    import torch

    cur = xs
    i = 0
    n_ops = len(ops)
    while i < n_ops:
        op = ops[i]
        # Fuse contiguous scalar multiplicative waveform ops (RandomGain, PolarityInvert, scalar RandomScale)
        if isinstance(op, (RandomGain, PolarityInvert)) or (isinstance(op, RandomScale) and not op.per_channel):
            combined = np.ones(cur.shape[0], dtype=np.float64)
            needs_float = False
            j = i
            while j < n_ops:
                cand = ops[j]
                pj = op_params[j]
                if isinstance(cand, RandomGain):
                    combined *= pj["gain"].astype(np.float64)
                    needs_float = True
                elif isinstance(cand, PolarityInvert):
                    combined *= np.where(pj["invert"], -1.0, 1.0)
                elif isinstance(cand, RandomScale) and not cand.per_channel:
                    combined *= pj["factor"].astype(np.float64)
                    needs_float = True
                else:
                    break
                j += 1
            if needs_float and not cur.is_floating_point():
                cur = cur.float()
            if np.any(combined != 1.0):
                if cur.is_floating_point():
                    st = torch.as_tensor(combined.astype(np.float32), dtype=cur.dtype, device=cur.device).view(
                        cur.shape[0], *([1] * (cur.ndim - 1))
                    )
                    fn = maybe_compile(
                        _batch_gain_polarity_kernel,
                        ("fused_scale", cur.device.type, cur.ndim),
                        use_compile=use_compile,
                    )
                    cur = fn(cur, st)
                else:
                    # Only PolarityInvert on integer tensor
                    mask = torch.as_tensor(combined < 0.0, dtype=torch.bool, device=cur.device).view(
                        cur.shape[0], *([1] * (cur.ndim - 1))
                    )
                    cur = torch.where(mask, -cur, cur)
            i = j
            continue

        cur = _run_audio_op_tensor_fast(op, cur, op_params[i], key=key, use_compile=use_compile)
        i += 1
    return cur


def _run_single_stream(ops: tuple[Op, ...], op_params: list[Any], out: dict[str, Any], stream: str, compile: bool):
    """Run ``ops`` on one stream with scalar gain/polarity fusion, or per source/target when they fan out."""
    if all(len(op.sources) == 1 and op.sources[0] == op.targets[0] == stream for op in ops):
        wav = _execute_audio_ops_fused(ops, op_params, get_path(out, stream), key=stream, use_compile=compile)
        return set_path(out, stream, wav)
    for op, p in zip(ops, op_params):
        for src, tgt in zip(op.sources, op.targets):
            res = _run_audio_op_tensor_fast(op, get_path(out, src), p, key=src, use_compile=compile)
            out = set_path(out, tgt, res)
    return out


def waveform_to_mel(
    batch: Mapping[str, Any],
    ops: tuple[Op, ...],
    params: Any,
    *,
    is_single_op: bool = False,
    compile: bool = False,
    **_kwargs,
) -> dict[str, Any]:
    """``audio.waveform_to_mel`` on a batched dict (CPU or CUDA); matches reference ``Compose.apply`` within
    ``atol=1e-5`` when given identical drawn ``params``."""
    op_params = [params] if is_single_op else list(params)
    mel_idx = next(i for i, op in enumerate(ops) if isinstance(op, LogMelSpectrogram))
    mel_op = ops[mel_idx]
    pre_ops, post_ops = ops[:mel_idx], ops[mel_idx + 1 :]
    mel_target = mel_op.targets[0]
    out = dict(batch)

    if pre_ops:
        out = _run_single_stream(pre_ops, op_params[:mel_idx], out, pre_ops[0].sources[0], compile)
    mel = _run_audio_op_tensor_fast(
        mel_op, get_path(out, mel_op.sources[0]), op_params[mel_idx], key=mel_op.sources[0], use_compile=compile
    )
    out = set_path(out, mel_target, mel)
    for op, p in zip(post_ops, op_params[mel_idx + 1 :]):
        for src, tgt in zip(op.sources, op.targets):
            res = _run_audio_op_tensor_fast(op, get_path(out, src), p, key=src, use_compile=compile)
            out = set_path(out, tgt, res)
    return out


def raw_waveform(
    batch: Mapping[str, Any],
    ops: tuple[Op, ...],
    params: Any,
    *,
    is_single_op: bool = False,
    compile: bool = False,
    **_kwargs,
) -> dict[str, Any]:
    """``audio.raw_waveform`` on a batched dict (CPU or CUDA): fuses contiguous scalar gain/polarity/scale factors
    and matches reference ``Compose.apply`` within ``atol=1e-5`` for identical drawn ``params``."""
    op_params = [params] if is_single_op else list(params)
    return _run_single_stream(ops, op_params, dict(batch), ops[0].sources[0], compile)


def register_audio_fast_paths() -> None:
    from .registry import register_view_torch

    register_view_torch(
        "audio",
        ("audio.waveform_to_mel",),
        "audio.waveform_to_mel",
        waveform_to_mel,
        tolerance={"max_abs_diff": 1e-5},
        description="batched waveform windowing/augmentation -> cuFFT log-mel -> SpecAugment",
    )
    register_view_torch(
        "audio",
        ("audio.raw_waveform",),
        "audio.raw_waveform",
        raw_waveform,
        tolerance={"max_abs_diff": 1e-5},
        description="batched waveform windowing + fused gain/polarity/noise augmentations",
    )
