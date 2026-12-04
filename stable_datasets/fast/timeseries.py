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
from types import SimpleNamespace
from typing import Any

import numpy as np

from ..transforms._paths import get_path, set_path
from ..transforms.audio import TimeMask
from ..transforms.ops import (
    Normalize,
    Op,
    PatchMask,
    PercentileScaler,
    ZScoreScaler,
    _reshape_channel_stat,
    device_param,
    staged_params,
)
from ..transforms.ops.base import upload_param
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
    _stateless_randn_at,
    _stateless_uniform,
)
from ._compile import maybe_compile
from .trailing import apply_staged, stage_trailing, trailing_arrays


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
        return torch.where(torch.isnan(xs), torch.full((), value, dtype=xs.dtype, device=xs.device), xs)
    if strategy == "mean":
        valid = ~torch.isnan(xs)
        count = valid.sum(dim=batch_t_ax, keepdim=True)
        safe = torch.where(valid, xs, torch.zeros_like(xs))
        mean = safe.sum(dim=batch_t_ax, keepdim=True) / count.clamp_min(1).to(dtype=xs.dtype)
        fill = torch.where(count > 0, mean, torch.full((), value, dtype=xs.dtype, device=xs.device))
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
        starts_t = device_param("start", starts, device=device, dtype=torch.long)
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

        def affine(name, value):
            if value is None:
                return None
            t = device_param(name, np.atleast_1d(np.asarray(value, np.float32)), device=device, dtype=y_dtype)
            sh = [1] * xs.ndim
            if c_ax is not None:
                sh[c_ax] = t.shape[0]
            return t.view(*sh)

        weight_t, bias_t = affine("weight", op.weight), affine("bias", op.bias)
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
        m_t = upload_param(m_np, device, y_dtype)
        s_t = upload_param(s_np, device, y_dtype)
        fn = maybe_compile(_batch_zscore_kernel, ("zscore", dev_tag, xs.ndim), use_compile=use_compile)
        return fn(xs, m_t, s_t)

    if isinstance(op, PercentileScaler):
        op._require_fitted()
        assert op.q_low_ is not None and op.scale_ is not None
        y_dtype = xs.dtype if xs.is_floating_point() else torch.float32
        ql_np = _reshape_channel_stat(op.q_low_, tuple(xs.shape), op.channel_axis, batched=True)
        sc_np = _reshape_channel_stat(op.scale_, tuple(xs.shape), op.channel_axis, batched=True)
        ql_t = upload_param(ql_np, device, y_dtype)
        sc_t = upload_param(sc_np, device, y_dtype)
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
        sig_t = device_param("std", stds, device=device, dtype=y_dtype).view(xs.shape[0], *([1] * (xs.ndim - 1)))
        seed_t = device_param("seed", p["seed"], device=device, dtype=torch.int64)
        fn = maybe_compile(_batch_noise_kernel, ("gnoise", dev_tag, xs.ndim), use_compile=use_compile)
        return fn(xs, sig_t, seed_t)

    if isinstance(op, RandomScale):
        y = xs if xs.is_floating_point() else xs.float()
        if not op.per_channel:
            facs = p["factor"]
            if not np.any(facs != 1.0):
                return y
            ft = device_param("factor", facs, device=device, dtype=y.dtype).view(y.shape[0], *([1] * (y.ndim - 1)))
            return y * ft
        active = p["apply"]
        if not np.any(active):
            return y
        b = y.shape[0]
        c_ax = _resolve_channel_axis(y.ndim, op.channel_axis, op.time_axis, batched=True)
        c_len = 1 if c_ax is None else y.shape[c_ax]
        seed_t = device_param("seed", p["seed"], device=device, dtype=torch.int64)
        u = _stateless_uniform((b, c_len), seed_t, device=device, dtype=y.dtype)
        fac_t = op.scale[0] + u * (op.scale[1] - op.scale[0])
        act_t = device_param("apply", active, device=device, dtype=torch.bool).unsqueeze(1)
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


_BLOCK_BYTES = 1 << 20


def _fold_stage(op: Op) -> int | None:
    """Where ``op`` may sit in a fused run: ``NanFill`` (constant), ``InstanceNorm1D``, any number of ``GaussianNoise`` /
    ``RandomScale``, a 1D ``PatchMask``; ``None`` for an op that ends the run."""
    if isinstance(op, NanFill):
        return 0 if op.strategy == "constant" and op.time_axis == 0 else None
    if isinstance(op, InstanceNorm1D):
        return 1 if op.time_axis == 0 and op.channel_axis in (None, -1, 1) else None
    if isinstance(op, GaussianNoise):
        return 2 if op.time_axis == 0 else None
    if isinstance(op, RandomScale):
        ok = op.time_axis == 0 and (not op.per_channel or op.channel_axis in (None, -1, 1))
        return 2 if ok else None
    if _is_series_patch_mask(op):
        return 3 if op.time_axis == 0 else None
    return None


def _is_series_patch_mask(op: Op) -> bool:
    """A 1D :class:`PatchMask` (``PatchMask1D`` or ``PatchMask(..., dims=1)``) over a ``(T, C)`` window."""
    return isinstance(op, PatchMask) and op.ndim == 1 and not op.is_tubelet


def _fusable_run(items: list[tuple[Op, Any]], start: int, key: str, x) -> int:
    """End of the run of ``items[start:]`` that :func:`_fold_run` computes in one pass over ``x`` (``start`` if none)."""
    if not (hasattr(x, "ndim") and x.ndim == 3 and x.shape[0] > 0):
        return start
    stage, end = 0, start
    for op, _ in items[start:]:
        st = _fold_stage(op)
        if st is None or st < stage or op.sources != (key,) or op.targets != (key,):
            break
        stage, end = st, end + 1
        if st == 3:
            break
    return end


def _dev(staged, name: str, arr, x, dtype=None):
    """``arr`` on the device of ``x``: the slice ``staged`` (one op's pre-staged arrays) holds under ``name``, else an upload."""
    with staged_params(staged):
        return device_param(name, arr, device=x.device, dtype=dtype)


def _fold_run(x, run: list[tuple[Op, Any]], staged: list[Any] | None = None):
    """The ops of ``run`` (see :func:`_fold_stage`) on ``(B, T, C)`` windows as one affine pass plus noise.

    ``NanFill`` and ``InstanceNorm1D`` see the data; the ``RandomScale`` factors and ``InstanceNorm1D`` gain / bias fold
    into one per-sample, per-channel multiplier and offset, ``GaussianNoise`` terms are added scaled by the factors
    that follow them, and a 1D ``PatchMask`` gathers its kept patches first so only those elements are normalised, scaled
    and given noise (the noise is stateless, so each kept element gets the value it would have in the whole window).
    On CPU the batch is processed in blocks of about a megabyte so every pass stays in cache; on CUDA it is one block.

    ``staged`` holds each op's device parameters (:func:`window_norm_aug` copies them all in one transfer). ``x`` may
    already be the kept patches ``(B, S * patch, C)`` with the ``NanFill`` applied and the ``InstanceNorm1D`` statistics
    in the mask's parameters (:func:`gather_kept`, the host half of a CUDA split).
    """
    import torch

    staged = staged or [None] * len(run)
    x = x if x.is_floating_point() else x.float()
    b, t, c = x.shape
    dev = x.device
    nan_fill = next((op for op, _ in run if isinstance(op, NanFill)), None)
    inorm = next((op for op, _ in run if isinstance(op, InstanceNorm1D)), None)
    pm, pm_p, pm_st = next(((op, p, st) for (op, p), st in zip(run, staged) if _is_series_patch_mask(op)), (None,) * 3)
    gathered = pm is not None and "window_len" in pm_p
    stats = None
    if gathered:
        t, nan_fill = pm_p["window_len"], None
        if inorm is not None:
            stats = (_dev(pm_st, "mean", pm_p["mean"], x, x.dtype), _dev(pm_st, "rstd", pm_p["rstd"], x, x.dtype))
    steps: list[tuple[str, Any]] = []
    for (op, p), st in zip(run, staged):
        if isinstance(op, GaussianNoise) and np.any(p["std"] != 0.0):
            sig = _dev(st, "std", p["std"], x, x.dtype).view(b, 1, 1)
            steps.append(("noise", (sig, _dev(st, "seed", p["seed"], x, torch.int64), p["std"] != 0.0)))
        elif isinstance(op, RandomScale):
            if not op.per_channel:
                if np.any(p["factor"] != 1.0):
                    steps.append(("scale", _dev(st, "factor", p["factor"], x, x.dtype).view(b, 1, 1)))
            elif np.any(p["apply"]):
                u = _stateless_uniform((b, c), _dev(st, "seed", p["seed"], x, torch.int64), device=dev, dtype=x.dtype)
                fac = op.scale[0] + u * (op.scale[1] - op.scale[0])
                act = _dev(st, "apply", p["apply"], x, torch.bool).unsqueeze(1)
                steps.append(("scale", torch.where(act, fac, torch.ones_like(fac)).view(b, 1, c)))
    if nan_fill is None and inorm is None and pm is None and not steps:
        return x

    gain = bias = None
    if inorm is not None:
        inorm_st = next(st for (op, _), st in zip(run, staged) if op is inorm)
        gain, bias = (_channel_param(inorm_st, n, getattr(inorm, n), x) for n in ("weight", "bias"))
    if pm is not None:
        ps = pm._patch_shape()[0]
        if not gathered and t % ps:
            raise ValueError(f"Window length {t} not divisible by patch_size {ps}")
        patch_idx = _dev(pm_st, "patch_idx", pm_p["patch_idx"], x, torch.long)
        s_kept = patch_idx.shape[1]
        out_shape = (b, s_kept, c * ps) if pm.flatten else (b, s_kept, c, ps)
    else:
        out_shape = (b, t, c)
    out = torch.empty(out_shape, dtype=x.dtype, device=dev)

    row_bytes = max(x.shape[1] * c * x.element_size(), 1)
    k = b if dev.type != "cpu" else max(1, _BLOCK_BYTES // row_bytes)
    for r0 in range(0, b, k):
        r1 = min(r0 + k, b)
        blk_steps = [
            (kind, arg[r0:r1] if kind == "scale" else (arg[0][r0:r1], arg[1][r0:r1], arg[2][r0:r1]))
            for kind, arg in steps
        ]
        _fold_block(
            x[r0:r1],
            nan_fill,
            inorm,
            gain,
            bias,
            blk_steps,
            None if pm is None else (pm, patch_idx[r0:r1], gathered),
            out[r0:r1],
            t,
            None if stats is None else (stats[0][r0:r1], stats[1][r0:r1]),
        )
    return out


def _channel_param(staged, name: str, value, x):
    """``InstanceNorm1D``'s ``weight`` / ``bias`` as a ``(1, 1, C)`` (or ``(1, 1, 1)``) tensor on the device of ``x``, or ``None``."""
    if value is None:
        return None
    return _dev(staged, name, np.atleast_1d(np.asarray(value, np.float32)), x, x.dtype).view(1, 1, -1)


def _norm_stats(cur, eps: float):
    """``(mean, rstd)`` over the time axis of ``(k, T, C)`` windows, each ``(k, 1, C)``."""
    import torch

    mean = cur.mean(dim=1, keepdim=True)
    centered = cur - mean
    return mean, torch.rsqrt((centered * centered).mean(dim=1, keepdim=True) + eps), centered


def _fold_block(xb, nan_fill, inorm, gain, bias, steps, patches, ov, window_len, stats=None) -> None:
    import torch

    k, _, c = xb.shape
    t = window_len
    cur = xb
    if nan_fill is not None:
        nan = torch.isnan(cur)
        if cur.device.type != "cpu" or bool(nan.any()):  # on a GPU, testing for NaNs would stall the stream
            cur = torch.where(nan, torch.full((), nan_fill.value, dtype=cur.dtype, device=cur.device), cur)
    mul = add = None
    if inorm is not None:
        if stats is None:
            _, rstd, cur = _norm_stats(cur, inorm.eps)
        else:
            cur, rstd = cur - stats[0], stats[1]
        mul = rstd if gain is None else rstd * gain
        add = bias
    noise: list[list[Any]] = []
    for kind, arg in steps:
        if kind == "noise":
            noise.append([arg[0], arg[1], arg[2]])
        else:
            mul = arg if mul is None else mul * arg
            add = None if add is None else add * arg
            for term in noise:
                term[0] = term[0] * arg

    if patches is None:
        value, flat = ov, None
        if mul is not None:
            torch.mul(cur, mul, out=value)
        else:
            value.copy_(cur)
    else:
        pm, idx, gathered = patches
        ps = pm._patch_shape()[0]
        time_idx = (idx.unsqueeze(2) * ps + torch.arange(ps, device=idx.device)).reshape(k, -1)
        if gathered:
            value = cur if cur is not xb else cur.clone()
        else:
            value = cur.gather(1, time_idx.unsqueeze(2).expand(-1, -1, c))
        if mul is not None:
            value.mul_(mul)
        flat = time_idx.unsqueeze(2) * c + torch.arange(c, device=idx.device)
    if add is not None:
        value.add_(add)
    cpu = value.device.type == "cpu"
    for coef, seeds, active in noise:
        rows = None
        if cpu and not active.all():  # skip the rows without noise; on CUDA an index tensor would cost an upload
            if not active.any():
                continue
            rows = torch.from_numpy(np.flatnonzero(active))
        n_act = k if rows is None else len(rows)
        seeds_a = seeds if rows is None else seeds[rows]
        if flat is None:
            z = _stateless_randn((n_act, t, c), seeds_a, device=value.device, dtype=value.dtype)
        else:
            f = flat if rows is None else flat[rows]
            z = _stateless_randn_at(f.reshape(n_act, -1), t * c, seeds_a, dtype=value.dtype).view(f.shape)
        coef_a = coef if rows is None else coef[rows]
        if rows is None:
            value.addcmul_(z, coef_a)
        else:
            value.index_add_(0, rows, z * coef_a)
    if patches is not None:
        tok = value.reshape(k, -1, ps, c).permute(0, 1, 3, 2)
        if pm.flatten:
            ov.view(k, tok.shape[1], c, ps).copy_(tok)
        else:
            ov.copy_(tok)


def gathers_kept(ops, x=None) -> bool:
    """Whether :func:`gather_kept` applies to ``ops``: one fused run ending in a 1D ``PatchMask``. ``x`` is the window;
    omitted, any non-empty ``(B, T, C)`` window (the caller has not read it yet)."""
    if not ops or not _is_series_patch_mask(ops[-1]):
        return False
    probe = x if x is not None else SimpleNamespace(ndim=3, shape=(1, 1, 1))
    return _fusable_run([(op, None) for op in ops], 0, ops[0].sources[0], probe) == len(ops)


def gather_kept(x, ops, params, *, pin=False):
    """The host half of a CUDA split of a chain that is one fused run ending in a 1D ``PatchMask``.

    ``x`` is the ``(B, T, C)`` CPU window. Returns ``(kept, params)``: the kept patches ``(B, S * patch, C)`` with the
    ``NanFill`` applied, and ``params`` with the mask's entry carrying the window length and the ``InstanceNorm1D``
    statistics computed over the whole window, which is everything :func:`_fold_run` needs to finish on the device
    from those patches alone: a quarter of the bytes cross the process boundary and the host-to-device copy.
    ``pin`` allocates the patches page-locked, for a host-to-device copy in this process. Returns ``None`` when the
    chain is not of that shape.
    """
    import torch

    from ..storage.series_pack import handoff_empty

    if not gathers_kept(ops, x):
        return None
    x = x if x.is_floating_point() else x.float()
    b, t, c = x.shape
    nan_fill = next((op for op in ops if isinstance(op, NanFill)), None)
    inorm = next((op for op in ops if isinstance(op, InstanceNorm1D)), None)
    pm, pm_p = ops[-1], params[-1]
    ps = pm._patch_shape()[0]
    if t % ps:
        raise ValueError(f"Window length {t} not divisible by patch_size {ps}")
    patch_idx = torch.as_tensor(pm_p["patch_idx"], dtype=torch.long)
    kept = handoff_empty((b, patch_idx.shape[1] * ps, c), x.dtype, pin=pin)
    mean = rstd = None
    if inorm is not None:
        mean, rstd = (torch.empty((b, 1, c), dtype=x.dtype) for _ in range(2))
    k = max(1, _BLOCK_BYTES // max(t * c * x.element_size(), 1))
    for r0 in range(0, b, k):
        r1 = min(r0 + k, b)
        cur = x[r0:r1]
        if nan_fill is not None:
            nan = torch.isnan(cur)
            if bool(nan.any()):
                cur = torch.where(nan, torch.full((), nan_fill.value, dtype=cur.dtype), cur)
        if inorm is not None:
            mean[r0:r1], rstd[r0:r1], _ = _norm_stats(cur, inorm.eps)
        time_idx = (patch_idx[r0:r1].unsqueeze(2) * ps + torch.arange(ps)).reshape(r1 - r0, -1)
        kept[r0:r1] = cur.gather(1, time_idx.unsqueeze(2).expand(-1, -1, c))
    extra = {"window_len": t} if inorm is None else {"window_len": t, "mean": mean.numpy(), "rstd": rstd.numpy()}
    return kept, [*params[:-1], {**pm_p, **extra}]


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
    within ``atol=1e-5`` for identical drawn ``params``. A run of ``NanFill`` (constant), ``InstanceNorm1D``,
    ``GaussianNoise`` / ``RandomScale`` and a final 1D ``PatchMask`` over ``(B, T, C)`` windows is fused
    (:func:`_fold_run`); other ops run one by one. On CUDA every op's parameters reach the device in one pinned,
    non-blocking copy, so the stream is never synchronised.
    """
    items = list(zip(ops, [params] if is_single_op else params))
    out = dict(batch)
    first = get_path(out, items[0][0].sources[0]) if items else None
    device = getattr(first, "device", None)
    staged = {}
    if device is not None and device.type != "cpu":
        staged = stage_trailing(trailing_arrays([op for op, _ in items], [p for _, p in items]), device)
    i = 0
    while i < len(items):
        op, p = items[i]
        key = op.sources[0]
        j = _fusable_run(items, i, key, get_path(out, key)) if len(op.sources) == 1 else i
        if j > i:
            run = items[i:j]
            out = set_path(out, key, _fold_run(get_path(out, key), run, [staged.get(n) for n in range(i, j)]))
            last_op, last_p = run[-1]
            if last_op.extra_targets:
                with staged_params(staged.get(j - 1)):
                    extras = last_op.extra_outputs_batch(last_p, get_path(out, key))
                for ek, ev in zip(last_op.extra_targets, extras):
                    out = set_path(out, ek, ev)
            i = j
            continue
        first = None
        with staged_params(staged.get(i)):
            for src, tgt in zip(op.sources, op.targets):
                val = get_path(out, src)
                first = val if first is None else first
                out = set_path(out, tgt, _run_op_tensor_fast(op, val, p, key=src, use_compile=compile))
            if op.extra_targets:
                for ek, ev in zip(op.extra_targets, op.extra_outputs_batch(p, first)):
                    out = set_path(out, ek, ev)
        i += 1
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
