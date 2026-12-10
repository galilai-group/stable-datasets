"""Compiled GPU/CPU fast path for 1D time-series pipelines (``ts1d.window_norm_aug``).

Executes batched 1D windowing (with aligned per-step label/mask slicing), ``NanFill``,
``InstanceNorm1D`` / ``FittedOp`` (``ZScoreScaler``, ``PercentileScaler``) / ``Normalize``,
and 1D augmentations (``GaussianNoise``, ``RandomScale``, ``ChannelMask``, ``TimeMask``)
vectorized on CPU or CUDA, with optional ``torch.compile`` fusion and exact reference equivalence.

Registered into the two-site ``FAST`` registry (``stage="view"``, ``codec="ts1d"``) and dispatched statically by
``CompiledPipeline.apply_batch`` / ``PlanLoader``.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from ..transforms._paths import get_path, set_path
from ..transforms.audio import TimeMask
from ..transforms.ops import Normalize, Op, PercentileScaler, ZScoreScaler, _reshape_channel_stat
from ..transforms.timeseries import (
    ChannelMask,
    GaussianNoise,
    InstanceNorm1D,
    NanFill,
    Pad1D,
    RandomCrop1D,
    RandomScale,
    _apply_band_mask,
    _ffill_along_last,
    _pad_1d_tensor,
    _resolve_channel_axis,
    _resolve_time_axis,
    _stateless_randn,
    _stateless_uniform,
)
from ._compile import maybe_compile
from .trailing import apply_staged


def _batch_crop1d_kernel(xs, starts_t, length: int, batch_t_ax: int, pad_mode: str, pad_value: float | int):
    import torch

    t_len = xs.shape[batch_t_ax]
    if t_len < length:
        return _pad_1d_tensor(xs, 0, length - t_len, batch_t_ax, pad_mode, pad_value)
    b = xs.shape[0]
    offs = torch.arange(length, dtype=torch.long, device=xs.device)
    idx = starts_t.unsqueeze(1) + offs.unsqueeze(0)
    view_shape = [1] * xs.ndim
    view_shape[0] = b
    view_shape[batch_t_ax] = length
    expand_shape = list(xs.shape)
    expand_shape[batch_t_ax] = length
    return torch.gather(xs, dim=batch_t_ax, index=idx.view(*view_shape).expand(*expand_shape))


def _batch_nanfill_kernel(xs, strategy: str, value: float, batch_t_ax: int):
    import torch

    if not xs.is_floating_point():
        return xs
    if strategy == "constant":
        return torch.where(torch.isnan(xs), torch.tensor(value, dtype=xs.dtype, device=xs.device), xs)
    if strategy == "mean":
        valid = ~torch.isnan(xs)
        count = valid.sum(dim=batch_t_ax, keepdim=True)
        safe = torch.where(valid, xs, torch.zeros_like(xs))
        mean = safe.sum(dim=batch_t_ax, keepdim=True) / count.clamp_min(1).to(dtype=xs.dtype)
        fill = torch.where(count > 0, mean, torch.tensor(value, dtype=xs.dtype, device=xs.device))
        return torch.where(valid, xs, fill.expand_as(xs))
    if strategy == "ffill":
        return _ffill_along_last(xs.movedim(batch_t_ax, -1), value).movedim(-1, batch_t_ax)
    return _ffill_along_last(xs.movedim(batch_t_ax, -1).flip(-1), value).flip(-1).movedim(-1, batch_t_ax)


def _batch_instance_norm_kernel(xs, eps: float, batch_t_ax: int, weight_t, bias_t):
    import torch

    y = xs if xs.is_floating_point() else xs.float()
    mean = y.mean(dim=batch_t_ax, keepdim=True)
    var = ((y - mean) ** 2).mean(dim=batch_t_ax, keepdim=True)
    out = (y - mean) * torch.rsqrt(var + eps)
    if weight_t is not None:
        out = out * weight_t
    if bias_t is not None:
        out = out + bias_t
    return out


def _batch_zscore_kernel(xs, mean_t, scale_t):
    y = xs if xs.is_floating_point() else xs.float()
    return (y - mean_t) / scale_t


def _batch_percentile_kernel(xs, q_low_t, scale_t, lo_out: float, span: float, clip: bool):
    y = xs if xs.is_floating_point() else xs.float()
    out = (y - q_low_t) / scale_t * span + lo_out
    return out.clamp(lo_out, lo_out + span) if clip else out


def _batch_noise_kernel(xs, sig_t, seed_t):
    y = xs if xs.is_floating_point() else xs.float()
    noise = _stateless_randn(tuple(y.shape), seed_t, device=y.device, dtype=y.dtype)
    return y + noise * sig_t


def _run_op_tensor_fast(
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

    if isinstance(op, RandomCrop1D):
        batch_t_ax = _resolve_time_axis(xs.ndim, op._time_axis_for(key), batched=True)
        t_len = xs.shape[batch_t_ax]
        starts = p["start"]
        if t_len < op.length and not np.all(starts == 0):
            return op.apply_batch_tensor(xs, p, key=key)
        if t_len >= op.length and (np.any(starts < 0) or np.any(starts + op.length > t_len)):
            return op.apply_batch_tensor(xs, p, key=key)
        starts_t = torch.as_tensor(starts, dtype=torch.long, device=device)
        pad_val = op._pad_value_for(key)
        fn = maybe_compile(
            _batch_crop1d_kernel,
            ("crop1d", dev_tag, xs.ndim, batch_t_ax, op.length, op.pad_mode),
            use_compile=use_compile,
        )
        return fn(xs, starts_t, op.length, batch_t_ax, op.pad_mode, pad_val)

    if isinstance(op, Pad1D):
        batch_t_ax = _resolve_time_axis(xs.ndim, op._time_axis_for(key), batched=True)
        pl, pr = op._compute_pads(xs.shape[batch_t_ax])
        if pl == 0 and pr == 0:
            return xs
        return _pad_1d_tensor(xs, pl, pr, batch_t_ax, op.mode, op._value_for(key))

    if isinstance(op, NanFill):
        batch_t_ax = _resolve_time_axis(xs.ndim, op.time_axis, batched=True)
        fn = maybe_compile(
            _batch_nanfill_kernel,
            ("nanfill", dev_tag, xs.ndim, batch_t_ax, op.strategy),
            use_compile=use_compile,
        )
        return fn(xs, op.strategy, op.value, batch_t_ax)

    if isinstance(op, InstanceNorm1D):
        batch_t_ax = _resolve_time_axis(xs.ndim, op.time_axis, batched=True)
        y_dtype = xs.dtype if xs.is_floating_point() else torch.float32
        c_ax = _resolve_channel_axis(xs.ndim, op.channel_axis, op.time_axis, batched=True)
        weight_t = None
        bias_t = None
        if op.weight is not None:
            if isinstance(op.weight, (int, float)):
                weight_t = torch.tensor(float(op.weight), dtype=y_dtype, device=device)
            else:
                sh = [1] * xs.ndim
                if c_ax is not None:
                    sh[c_ax] = len(op.weight)
                weight_t = torch.tensor(op.weight, dtype=y_dtype, device=device).view(*sh)
        if op.bias is not None:
            if isinstance(op.bias, (int, float)):
                bias_t = torch.tensor(float(op.bias), dtype=y_dtype, device=device)
            else:
                sh = [1] * xs.ndim
                if c_ax is not None:
                    sh[c_ax] = len(op.bias)
                bias_t = torch.tensor(op.bias, dtype=y_dtype, device=device).view(*sh)
        fn = maybe_compile(
            _batch_instance_norm_kernel,
            ("instnorm1d", dev_tag, xs.ndim, batch_t_ax, weight_t is not None, bias_t is not None),
            use_compile=use_compile,
        )
        return fn(xs, op.eps, batch_t_ax, weight_t, bias_t)

    if isinstance(op, ZScoreScaler):
        op._require_fitted()
        assert op.mean_ is not None and op.scale_ is not None
        y_dtype = xs.dtype if xs.is_floating_point() else torch.float32
        m_np = _reshape_channel_stat(op.mean_, tuple(xs.shape), op.channel_axis, batched=True)
        s_np = _reshape_channel_stat(op.scale_, tuple(xs.shape), op.channel_axis, batched=True)
        m_t = torch.as_tensor(m_np, dtype=y_dtype, device=device)
        s_t = torch.as_tensor(s_np, dtype=y_dtype, device=device)
        fn = maybe_compile(_batch_zscore_kernel, ("zscore", dev_tag, xs.ndim), use_compile=use_compile)
        return fn(xs, m_t, s_t)

    if isinstance(op, PercentileScaler):
        op._require_fitted()
        assert op.q_low_ is not None and op.scale_ is not None
        y_dtype = xs.dtype if xs.is_floating_point() else torch.float32
        ql_np = _reshape_channel_stat(op.q_low_, tuple(xs.shape), op.channel_axis, batched=True)
        sc_np = _reshape_channel_stat(op.scale_, tuple(xs.shape), op.channel_axis, batched=True)
        ql_t = torch.as_tensor(ql_np, dtype=y_dtype, device=device)
        sc_t = torch.as_tensor(sc_np, dtype=y_dtype, device=device)
        lo_out, hi_out = op.out_range
        fn = maybe_compile(
            _batch_percentile_kernel, ("percentile", dev_tag, xs.ndim, op.clip), use_compile=use_compile
        )
        return fn(xs, ql_t, sc_t, lo_out, hi_out - lo_out, op.clip)

    if isinstance(op, Normalize):
        return op.apply_batch_tensor(xs, p, key=key)

    if isinstance(op, GaussianNoise):
        stds = p["std"]
        if not np.any(stds != 0.0):
            return xs if xs.is_floating_point() else xs.float()
        y_dtype = xs.dtype if xs.is_floating_point() else torch.float32
        sig_t = torch.as_tensor(stds, dtype=y_dtype, device=device).view(xs.shape[0], *([1] * (xs.ndim - 1)))
        seed_t = torch.as_tensor(p["seed"], dtype=torch.int64, device=device)
        fn = maybe_compile(_batch_noise_kernel, ("gnoise", dev_tag, xs.ndim), use_compile=use_compile)
        return fn(xs, sig_t, seed_t)

    if isinstance(op, RandomScale):
        y = xs if xs.is_floating_point() else xs.float()
        if not op.per_channel:
            facs = p["factor"]
            if not np.any(facs != 1.0):
                return y
            ft = torch.as_tensor(facs, dtype=y.dtype, device=device).view(y.shape[0], *([1] * (y.ndim - 1)))
            return y * ft
        active = p["apply"]
        if not np.any(active):
            return y
        b = y.shape[0]
        c_ax = _resolve_channel_axis(y.ndim, op.channel_axis, op.time_axis, batched=True)
        c_len = 1 if c_ax is None else y.shape[c_ax]
        seed_t = torch.as_tensor(p["seed"], dtype=torch.int64, device=device)
        u = _stateless_uniform((b, c_len), seed_t, device=device, dtype=y.dtype)
        fac_t = op.scale[0] + u * (op.scale[1] - op.scale[0])
        act_t = torch.as_tensor(active, device=device, dtype=torch.bool).unsqueeze(1)
        fac_t = torch.where(act_t, fac_t, torch.ones_like(fac_t))
        sh = [1] * y.ndim
        sh[0] = b
        if c_ax is not None:
            sh[c_ax] = c_len
        return y * fac_t.view(*sh)

    if isinstance(op, ChannelMask):
        c_ax = _resolve_channel_axis(xs.ndim, op.channel_axis, op.time_axis, batched=True)
        if c_ax is None or op.max_channels == 0:
            return xs
        starts, widths = op._resolve_spans(p["u_width"], p["u_start"], xs.shape[c_ax])
        return _apply_band_mask(xs, starts, widths, p["apply"], c_ax, op.mask_value)

    if isinstance(op, TimeMask):
        batch_t_ax = _resolve_time_axis(xs.ndim, op.time_axis, batched=True)
        starts, widths = op._resolve_spans(p["u_width"], p["u_start"], xs.shape[batch_t_ax])
        return _apply_band_mask(xs, starts, widths, p["apply"], batch_t_ax, op.mask_value)

    return apply_staged(op, xs, p, key=key)


def window_norm_aug(
    batch: Mapping[str, Any],
    ops: tuple[Op, ...],
    params: Any,
    *,
    is_single_op: bool = False,
    compile: bool = False,
    **_kwargs,
) -> dict[str, Any]:
    """``ts1d.window_norm_aug`` on a batched tensor dict (CPU or CUDA).

    Handles aligned per-step label/mask slicing when ``RandomCrop1D`` or ``Pad1D`` shares keys such as
    ``source=["series", "label"]``, preserves integer label dtypes, and matches reference ``Compose.apply``
    within ``atol=1e-5`` for identical drawn ``params``.
    """
    p_list = [params] if is_single_op else params
    out = dict(batch)
    for op, p in zip(ops, p_list):
        first = None
        for src, tgt in zip(op.sources, op.targets):
            val = get_path(out, src)
            first = val if first is None else first
            out = set_path(out, tgt, _run_op_tensor_fast(op, val, p, key=src, use_compile=compile))
        if op.extra_targets:
            for ek, ev in zip(op.extra_targets, op.extra_outputs_batch(p, first)):
                out = set_path(out, ek, ev)
    return out


def register_timeseries_fast_paths() -> None:
    from .registry import register_view_torch

    register_view_torch(
        "ts1d",
        ("ts1d.window_norm_aug",),
        "ts1d.window_norm_aug",
        window_norm_aug,
        tolerance={"max_abs_diff": 1e-5},
        description="batched 1D windowing + NanFill + norm/scaler + augmentations",
    )
