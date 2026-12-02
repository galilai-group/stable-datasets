"""Pure ``jax.jit`` + ``jax.vmap`` Site-2 lowering for 3D volumes (``vol3d.chunk_crop_norm``).

Supports:

- 3D ``RandomCrop((D, H, W))`` / ``CenterCrop((D, H, W))`` with zero-padding when input is smaller than target
- Optional 3D ``Flip`` along any spatial axis
- Optional ``Normalize(mean, std)``, per-volume z-score, ``ZScoreScaler``, or ``PercentileScaler``
- Both single-volume (``(B, C, D, H, W)`` / ``(B, D, H, W)`` / ``(B, D, H, W, C)``) and paired
  ``source=["volume", "mask"]`` (preserving exact integer/bool mask dtype while normalizing volume only)
- Both ``layout="NHWC"`` (``(B, D, H, W, C)`` / ``(B, D, H, W)``) and ``layout="NCHW"`` (``(B, C, D, H, W)`` / ``(B, D, H, W)``).
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from ._core import LayoutType, require_jax, to_jax_array


_VOL3D_CROP_JIT_CACHE: dict[tuple[Any, ...], Any] = {}
_VOL3D_TRACE_COUNT = 0


def get_vol3d_trace_count() -> int:
    return _VOL3D_TRACE_COUNT


def reset_vol3d_trace_cache() -> None:
    global _VOL3D_TRACE_COUNT
    _VOL3D_CROP_JIT_CACHE.clear()
    _VOL3D_TRACE_COUNT = 0


def _get_vol3d_crop_norm_jit(
    *,
    crop_d: int,
    crop_h: int,
    crop_w: int,
    has_channel: bool,
    in_ch_last: bool,
    apply_norm: bool,
    per_sample_zscore: bool,
    eps: float,
    layout: LayoutType,
):
    """Return a cached ``jax.jit`` + ``jax.vmap`` 3D crop + optional flip + normalize/z-score function."""
    jax, jnp = require_jax()
    key = (crop_d, crop_h, crop_w, has_channel, in_ch_last, apply_norm, per_sample_zscore, float(eps), layout)
    fn = _VOL3D_CROP_JIT_CACHE.get(key)
    if fn is not None:
        return fn

    @jax.jit
    def _vol3d_jit(vol, starts, flip_d, flip_h, flip_w, mean, std):
        global _VOL3D_TRACE_COUNT
        _VOL3D_TRACE_COUNT += 1

        # Normalize internal working layout to channels-first: (B, C, D, H, W) or (B, D, H, W)
        x = jnp.transpose(vol, (0, 4, 1, 2, 3)) if (has_channel and in_ch_last) else vol

        in_d, in_h, in_w = x.shape[-3], x.shape[-2], x.shape[-1]
        pad_d = max(0, crop_d - in_d)
        pad_h = max(0, crop_h - in_h)
        pad_w = max(0, crop_w - in_w)
        if pad_d > 0 or pad_h > 0 or pad_w > 0:
            if has_channel:
                x = jnp.pad(x, ((0, 0), (0, 0), (0, pad_d), (0, pad_h), (0, pad_w)))
            else:
                x = jnp.pad(x, ((0, 0), (0, pad_d), (0, pad_h), (0, pad_w)))

        max_sd = max(0, x.shape[-3] - crop_d)
        max_sh = max(0, x.shape[-2] - crop_h)
        max_sw = max(0, x.shape[-1] - crop_w)

        def _one_vol(v_i, st_i, fd_i, fh_i, fw_i):
            sd = jnp.clip(st_i[0], 0, max_sd)
            sh = jnp.clip(st_i[1], 0, max_sh)
            sw = jnp.clip(st_i[2], 0, max_sw)
            if has_channel:
                c = v_i.shape[0]
                cropped = jax.lax.dynamic_slice(v_i, (0, sd, sh, sw), (c, crop_d, crop_h, crop_w))
                cropped = jnp.where(fd_i, jnp.flip(cropped, axis=1), cropped)
                cropped = jnp.where(fh_i, jnp.flip(cropped, axis=2), cropped)
                cropped = jnp.where(fw_i, jnp.flip(cropped, axis=3), cropped)
            else:
                cropped = jax.lax.dynamic_slice(v_i, (sd, sh, sw), (crop_d, crop_h, crop_w))
                cropped = jnp.where(fd_i, jnp.flip(cropped, axis=0), cropped)
                cropped = jnp.where(fh_i, jnp.flip(cropped, axis=1), cropped)
                cropped = jnp.where(fw_i, jnp.flip(cropped, axis=2), cropped)

            if apply_norm or per_sample_zscore:
                y = cropped if jnp.issubdtype(cropped.dtype, jnp.floating) else cropped.astype(jnp.float32)
                if apply_norm:
                    if has_channel and mean.shape[0] > 1:
                        y = (y - mean[:, None, None, None]) / std[:, None, None, None]
                    else:
                        y = (y - mean[0]) / std[0]
                if per_sample_zscore:
                    reduce_axes = (-3, -2, -1)
                    mu = jnp.mean(y, axis=reduce_axes, keepdims=True)
                    sigma = jnp.maximum(jnp.std(y, axis=reduce_axes, keepdims=True), jnp.float32(eps))
                    y = (y - mu) / sigma
                return y
            return cropped

        out = jax.vmap(_one_vol)(x, starts, flip_d, flip_h, flip_w)
        if has_channel and layout == "NHWC":
            out = jnp.transpose(out, (0, 2, 3, 4, 1))
        return out

    _VOL3D_CROP_JIT_CACHE[key] = _vol3d_jit
    return _vol3d_jit


def jax_vol3d_chunk_crop_norm(
    volumes,
    starts,
    crop_size: tuple[int, int, int],
    *,
    flip_d=None,
    flip_h=None,
    flip_w=None,
    mean: tuple[float, ...] | float | None = None,
    std: tuple[float, ...] | float | None = None,
    zscore: bool = False,
    eps: float = 1e-6,
    in_ch_last: bool = False,
    layout: LayoutType = "NHWC",
):
    """Pure ``jax.jit`` + ``jax.vmap`` 3D volume crop + optional flip + normalize / z-score."""
    _, jnp = require_jax()
    vol_j = to_jax_array(volumes)
    has_channel = vol_j.ndim == 5
    b = vol_j.shape[0]
    cd, ch, cw = int(crop_size[0]), int(crop_size[1]), int(crop_size[2])
    st_j = jnp.asarray(starts, dtype=jnp.int32)
    fd_j = jnp.zeros(b, dtype=jnp.bool_) if flip_d is None else jnp.asarray(flip_d, dtype=jnp.bool_)
    fh_j = jnp.zeros(b, dtype=jnp.bool_) if flip_h is None else jnp.asarray(flip_h, dtype=jnp.bool_)
    fw_j = jnp.zeros(b, dtype=jnp.bool_) if flip_w is None else jnp.asarray(flip_w, dtype=jnp.bool_)

    apply_norm = mean is not None and std is not None
    if apply_norm:
        m_tup = (float(mean),) if isinstance(mean, (int, float)) else tuple(float(v) for v in mean)
        s_tup = (float(std),) if isinstance(std, (int, float)) else tuple(float(v) for v in std)
        m_j = jnp.asarray(m_tup, dtype=jnp.float32)
        s_j = jnp.asarray(s_tup, dtype=jnp.float32)
    else:
        m_j = jnp.zeros(1, dtype=jnp.float32)
        s_j = jnp.ones(1, dtype=jnp.float32)

    fn = _get_vol3d_crop_norm_jit(
        crop_d=cd,
        crop_h=ch,
        crop_w=cw,
        has_channel=has_channel,
        in_ch_last=in_ch_last,
        apply_norm=apply_norm,
        per_sample_zscore=bool(zscore),
        eps=float(eps),
        layout=layout,
    )
    return fn(vol_j, st_j, fd_j, fh_j, fw_j, m_j, s_j)


def match_vol3d_branch(ops: tuple[Any, ...]):
    """Match a 3D volume pipeline (3D ``RandomCrop``/``CenterCrop`` + optional ``Flip`` / ``Normalize`` / ``FittedOp``)."""
    from ...transforms.ops import CenterCrop, Flip, Normalize, Op, PercentileScaler, RandomCrop, ZScoreScaler

    if not ops or not all(isinstance(op, Op) for op in ops):
        return None
    crop_indices = [i for i, op in enumerate(ops) if isinstance(op, (RandomCrop, CenterCrop)) and op.ndim == 3]
    if len(crop_indices) != 1:
        return None
    crop_idx = crop_indices[0]
    allowed = (RandomCrop, CenterCrop, Flip, Normalize, ZScoreScaler, PercentileScaler)
    if not all(isinstance(op, allowed) for op in ops):
        return None
    if any(isinstance(op, Flip) and op.axis not in (-1, -2, -3) for op in ops):
        return None
    return {"crop_idx": crop_idx, "ops": ops}


def fast_jax_vol3d_chunk_crop_norm(
    batch: Mapping[str, Any],
    ops: tuple[Any, ...],
    params: Any,
    *,
    is_single_op: bool = False,
    layout: LayoutType = "NHWC",
    **_kwargs,
) -> dict[str, Any]:
    """Site-2 JAX ``FAST`` runner for ``vol3d.chunk_crop_norm`` on dict batches."""
    from ...transforms._paths import get_path, set_path
    from ...transforms.ops import CenterCrop, Flip, Normalize, PercentileScaler, RandomCrop, ZScoreScaler
    from .audio_ts1d import jax_percentile_scaler, jax_zscore_scaler

    p_list = [params] if is_single_op else params
    out = dict(batch)

    # Identify the 3D crop op and collect per-source pre/post ops
    crop_idx = next(i for i, op in enumerate(ops) if isinstance(op, (RandomCrop, CenterCrop)) and op.ndim == 3)
    crop_op = ops[crop_idx]
    crop_p = p_list[crop_idx]
    crop_size = tuple(int(v) for v in crop_op._size(3))
    starts = np.asarray(crop_p["start"], dtype=np.int32)
    b = len(starts)

    # Collect post-crop flips and norms per key
    # Handle any pre-crop flips by transforming start coordinates + flipping output!
    pre_flips_by_key: dict[str, list[tuple[int, np.ndarray]]] = {}
    post_flips_by_key: dict[str, list[tuple[int, np.ndarray]]] = {}
    norm_by_key: dict[str, tuple[tuple[float, ...], tuple[float, ...]]] = {}
    trailing_ops: list[tuple[Any, Any]] = []

    for idx, (op, p) in enumerate(zip(ops, p_list)):
        if idx == crop_idx:
            continue
        if isinstance(op, Flip):
            fl = np.asarray(p["flip"], dtype=bool)
            ax = op.axis % 3
            target_map = pre_flips_by_key if idx < crop_idx else post_flips_by_key
            for s in op.sources:
                target_map.setdefault(s, []).append((ax, fl))
        elif (
            isinstance(op, Normalize) and idx > crop_idx and len(op.sources) == 1 and op.sources[0] not in norm_by_key
        ):
            norm_by_key[op.sources[0]] = (op.mean, op.std)
            if op.targets[0] != op.sources[0]:
                trailing_ops.append((op, p))
        else:
            trailing_ops.append((op, p))

    in_shapes = np.asarray(crop_p["_in"], dtype=np.int64)
    crop_targets: list[str] = []
    for src, tgt in zip(crop_op.sources, crop_op.targets):
        val = to_jax_array(get_path(out, src))
        st = starts.copy()
        fd = np.zeros(b, dtype=bool)
        fh = np.zeros(b, dtype=bool)
        fw = np.zeros(b, dtype=bool)

        for ax, fl in pre_flips_by_key.get(src, ()):
            dim_sz = in_shapes[:, ax]
            eff_len = np.minimum(crop_size[ax], dim_sz)
            st[:, ax] = np.where(fl, np.maximum(dim_sz - st[:, ax] - eff_len, 0), st[:, ax])
            if ax == 0:
                fd ^= fl
            elif ax == 1:
                fh ^= fl
            else:
                fw ^= fl
        for ax, fl in post_flips_by_key.get(src, ()):
            if ax == 0:
                fd ^= fl
            elif ax == 1:
                fh ^= fl
            else:
                fw ^= fl

        norm_pair = norm_by_key.get(src)
        mean_v, std_v = norm_pair if norm_pair is not None else (None, None)
        res = jax_vol3d_chunk_crop_norm(
            val,
            st,
            crop_size,
            flip_d=fd,
            flip_h=fh,
            flip_w=fw,
            mean=mean_v,
            std=std_v,
            in_ch_last=False,
            layout="NCHW",
        )
        out = set_path(out, tgt, res)
        crop_targets.append(tgt)

    for op, _p in trailing_ops:
        if isinstance(op, ZScoreScaler):
            op._require_fitted()
            for src, tgt in zip(op.sources, op.targets):
                out = set_path(out, tgt, jax_zscore_scaler(get_path(out, src), op.mean_, op.scale_))
        elif isinstance(op, PercentileScaler):
            op._require_fitted()
            for src, tgt in zip(op.sources, op.targets):
                out = set_path(
                    out,
                    tgt,
                    jax_percentile_scaler(
                        get_path(out, src), op.q_low_, op.scale_, out_range=op.out_range, clip=op.clip
                    ),
                )
        elif isinstance(op, Normalize):
            _, jnp = require_jax()
            for src, tgt in zip(op.sources, op.targets):
                x = to_jax_array(get_path(out, src))
                y = x if jnp.issubdtype(x.dtype, jnp.floating) else x.astype(jnp.float32)
                if len(op.mean) == 1:
                    res = (y - jnp.float32(op.mean[0])) / jnp.float32(op.std[0])
                else:
                    m = jnp.asarray(op.mean, dtype=y.dtype)
                    s = jnp.asarray(op.std, dtype=y.dtype)
                    sh = [1] * y.ndim
                    sh[op.channel_axis % y.ndim] = len(op.mean)
                    res = (y - m.reshape(sh)) / s.reshape(sh)
                out = set_path(out, tgt, res)

    if layout == "NHWC":
        _, jnp = require_jax()
        for tgt in dict.fromkeys(crop_targets):
            arr = get_path(out, tgt)
            if getattr(arr, "ndim", 0) == 5:
                out = set_path(out, tgt, jnp.transpose(arr, (0, 2, 3, 4, 1)))
    return out
