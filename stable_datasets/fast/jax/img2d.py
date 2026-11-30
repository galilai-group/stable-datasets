"""Pure ``jax.jit`` + ``jax.vmap`` Site-2 view lowerings for 2D images and video clips.

Covers:

- ``img2d.dense_ssl``: padded ``DecodedCanvas`` or batched 4D tensor -> fused ``roi_align`` + ``Flip`` +
  ``ColorJitter`` (Rec.601 luma contrast + optional HSV hue) + ``Grayscale`` + ``Solarize`` + ``Normalize``
  + separable 1D ``GaussianBlur``.
- ``img2d.sparse_patches``: ``token_footprints`` -> ``view_patches`` with exact ``"image"`` and C2 ``"view"``
  contrast pivots (never computes unkept pixels under C2 / no-contrast).
- ``img2d.paired_spatial``: bilinear image + exact nearest-neighbor integer/bool mask under shared spatial ops,
  plus image-only photometry/blur/normalize.
- ``video.dense_clips`` & ``video.sparse_patches``: ``vmap``ped across batch and frame axes (``view_frames`` /
  ``view_patches``).

All functions support both ``layout="NHWC"`` (default for JAX) and ``layout="NCHW"`` outputs and cache
compiled ``jax.jit`` executables cleanly to avoid retracing across batches.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from ._core import LayoutType, convert_nchw_to_layout, require_jax, to_jax_array, to_numpy


_MEAN = (0.485, 0.456, 0.406)
_STD = (0.229, 0.224, 0.225)
_PATCH = 16

# Compiled jax.jit caches keyed by static compile-time hyperparameters (zero retrace on repeated batches).
_DENSE_JIT_CACHE: dict[tuple[Any, ...], Any] = {}
_SPARSE_JIT_CACHE: dict[tuple[Any, ...], Any] = {}
_BLUR_JIT_CACHE: dict[tuple[Any, ...], Any] = {}
_NEAREST_JIT_CACHE: dict[tuple[Any, ...], Any] = {}
_PHOTOMETRY_JIT_CACHE: dict[tuple[Any, ...], Any] = {}
_TRACE_COUNTS: dict[str, int] = {}


def get_jax_trace_counts() -> dict[str, int]:
    """Return a snapshot of internal JIT trace counts (useful for no-retrace verification tests)."""
    return dict(_TRACE_COUNTS)


def reset_jax_trace_counts() -> None:
    """Clear internal JIT caches and trace counters (for deterministic testing)."""
    _DENSE_JIT_CACHE.clear()
    _SPARSE_JIT_CACHE.clear()
    _BLUR_JIT_CACHE.clear()
    _NEAREST_JIT_CACHE.clear()
    _PHOTOMETRY_JIT_CACHE.clear()
    _TRACE_COUNTS.clear()


def _bump_trace(name: str) -> None:
    _TRACE_COUNTS[name] = _TRACE_COUNTS.get(name, 0) + 1


# ===============================================================================================================
# 1. Pure JAX primitives (roi_align, hue shift, photometry, separable GaussianBlur, nearest mask crop)
# ===============================================================================================================
def _roi_align_single_frame_nhwc(
    frame,
    ly0,
    lx0,
    vh,
    vw,
    box,
    flip,
    sr,
    *,
    out_h: int,
    out_w: int,
    is_uint8: bool,
):
    """Separable ``torchvision.ops.roi_align(aligned=True)`` + horizontal flip on one ``(H_c, W_c, C)`` frame.

    Uses ``jax.lax.fori_loop`` over dynamic per-sample ``sr`` so heterogeneous ``sampling_ratio`` values
    inside a batch never cause retracing.
    """
    jax, jnp = require_jax()
    h_c, w_c, c = frame.shape
    f32 = frame.astype(jnp.float32) * (jnp.float32(1.0 / 255.0) if is_uint8 else jnp.float32(1.0))

    y0, x0, y1, x1 = box[0], box[1], box[2], box[3]
    vh_f = vh.astype(jnp.float32)
    vw_f = vw.astype(jnp.float32)
    sr_f = jnp.maximum(sr.astype(jnp.float32), jnp.float32(1.0))

    bin_h = (y1 - y0) / jnp.float32(out_h)
    bin_w = (x1 - x0) / jnp.float32(out_w)
    step_y = bin_h / sr_f
    step_x = bin_w / sr_f

    oy = jnp.arange(out_h, dtype=jnp.float32)
    ox = jnp.arange(out_w, dtype=jnp.float32)
    ox_src = jnp.where(flip, jnp.float32(out_w - 1) - ox, ox)

    y_start = y0 + oy * bin_h
    x_start = x0 + ox_src * bin_w

    # Pass 1: separable vertical interpolation -> (out_h, W_c, C)
    def body_y(isy, acc):
        y = y_start + (isy.astype(jnp.float32) + jnp.float32(0.5)) * step_y - jnp.float32(0.5)
        y_valid = (y >= jnp.float32(-1.0)) & (y <= vh_f)
        yc = jnp.maximum(y, jnp.float32(0.0))
        ylo = jnp.floor(yc).astype(jnp.int32)
        ytop = ylo >= (vh - 1)
        ylo = jnp.where(ytop, vh - 1, ylo)
        yhi = jnp.where(ytop, vh - 1, ylo + 1)
        ly = jnp.where(ytop, jnp.float32(0.0), yc - ylo.astype(jnp.float32))
        hy = jnp.float32(1.0) - ly

        iy_lo = jnp.clip(ly0 + ylo, 0, h_c - 1)
        iy_hi = jnp.clip(ly0 + yhi, 0, h_c - 1)
        interp = hy[:, None, None] * f32[iy_lo] + ly[:, None, None] * f32[iy_hi]
        return acc + jnp.where(y_valid[:, None, None], interp, jnp.float32(0.0))

    acc_y = jax.lax.fori_loop(0, sr, body_y, jnp.zeros((out_h, w_c, c), dtype=jnp.float32)) / sr_f

    # Pass 2: separable horizontal interpolation -> (out_h, out_w, C)
    def body_x(isx, acc):
        x = x_start + (isx.astype(jnp.float32) + jnp.float32(0.5)) * step_x - jnp.float32(0.5)
        x_valid = (x >= jnp.float32(-1.0)) & (x <= vw_f)
        xc = jnp.maximum(x, jnp.float32(0.0))
        xlo = jnp.floor(xc).astype(jnp.int32)
        xtop = xlo >= (vw - 1)
        xlo = jnp.where(xtop, vw - 1, xlo)
        xhi = jnp.where(xtop, vw - 1, xlo + 1)
        lx = jnp.where(xtop, jnp.float32(0.0), xc - xlo.astype(jnp.float32))
        hx = jnp.float32(1.0) - lx

        ix_lo = jnp.clip(lx0 + xlo, 0, w_c - 1)
        ix_hi = jnp.clip(lx0 + xhi, 0, w_c - 1)
        interp = hx[None, :, None] * acc_y[:, ix_lo, :] + lx[None, :, None] * acc_y[:, ix_hi, :]
        return acc + jnp.where(x_valid[None, :, None], interp, jnp.float32(0.0))

    return jax.lax.fori_loop(0, sr, body_x, jnp.zeros((out_h, out_w, c), dtype=jnp.float32)) / sr_f


def _roi_align_sparse_patches_single_frame_nhwc(
    frame,
    ly0,
    lx0,
    vh,
    vw,
    box,
    flip,
    sr,
    patch_idx,
    *,
    out_h: int,
    out_w: int,
    ph: int,
    pw: int,
    is_uint8: bool,
):
    """Sample ONLY the ``S`` kept patch footprints from one ``(H_c, W_c, C)`` frame -> ``(S, ph, pw, C)``.

    Never computes or reads unkept pixels outside the kept patch boxes.
    """
    jax, jnp = require_jax()
    h_c, w_c, c = frame.shape
    f32 = frame.astype(jnp.float32) * (jnp.float32(1.0 / 255.0) if is_uint8 else jnp.float32(1.0))
    gw = out_w // pw

    y0, x0, y1, x1 = box[0], box[1], box[2], box[3]
    vh_f = vh.astype(jnp.float32)
    vw_f = vw.astype(jnp.float32)
    sr_f = jnp.maximum(sr.astype(jnp.float32), jnp.float32(1.0))
    bin_h = (y1 - y0) / jnp.float32(out_h)
    bin_w = (x1 - x0) / jnp.float32(out_w)
    step_y = bin_h / sr_f
    step_x = bin_w / sr_f

    dy = jnp.arange(ph, dtype=jnp.float32)
    dx = jnp.arange(pw, dtype=jnp.float32)

    def _one_patch(p_id):
        prow = p_id // gw
        pcol = p_id % gw
        oy = prow.astype(jnp.float32) * jnp.float32(ph) + dy
        ox = pcol.astype(jnp.float32) * jnp.float32(pw) + dx
        ox_src = jnp.where(flip, jnp.float32(out_w - 1) - ox, ox)
        y_start = y0 + oy * bin_h
        x_start = x0 + ox_src * bin_w

        def body_y(isy, acc_outer):
            y = y_start + (isy.astype(jnp.float32) + jnp.float32(0.5)) * step_y - jnp.float32(0.5)
            y_valid = (y >= jnp.float32(-1.0)) & (y <= vh_f)
            yc = jnp.maximum(y, jnp.float32(0.0))
            ylo = jnp.floor(yc).astype(jnp.int32)
            ytop = ylo >= (vh - 1)
            ylo = jnp.where(ytop, vh - 1, ylo)
            yhi = jnp.where(ytop, vh - 1, ylo + 1)
            ly = jnp.where(ytop, jnp.float32(0.0), yc - ylo.astype(jnp.float32))
            hy = jnp.float32(1.0) - ly
            iy_lo = jnp.clip(ly0 + ylo, 0, h_c - 1)
            iy_hi = jnp.clip(ly0 + yhi, 0, h_c - 1)

            def body_x(isx, acc_inner):
                x = x_start + (isx.astype(jnp.float32) + jnp.float32(0.5)) * step_x - jnp.float32(0.5)
                valid = y_valid[:, None] & (x >= jnp.float32(-1.0))[None, :] & (x <= vw_f)[None, :]
                xc = jnp.maximum(x, jnp.float32(0.0))
                xlo = jnp.floor(xc).astype(jnp.int32)
                xtop = xlo >= (vw - 1)
                xlo = jnp.where(xtop, vw - 1, xlo)
                xhi = jnp.where(xtop, vw - 1, xlo + 1)
                lx = jnp.where(xtop, jnp.float32(0.0), xc - xlo.astype(jnp.float32))
                hx = jnp.float32(1.0) - lx
                ix_lo = jnp.clip(lx0 + xlo, 0, w_c - 1)
                ix_hi = jnp.clip(lx0 + xhi, 0, w_c - 1)

                v00 = f32[iy_lo[:, None], ix_lo[None, :]]
                v01 = f32[iy_lo[:, None], ix_hi[None, :]]
                v10 = f32[iy_hi[:, None], ix_lo[None, :]]
                v11 = f32[iy_hi[:, None], ix_hi[None, :]]
                val = (
                    (hy[:, None] * hx[None, :])[:, :, None] * v00
                    + (hy[:, None] * lx[None, :])[:, :, None] * v01
                    + (ly[:, None] * hx[None, :])[:, :, None] * v10
                    + (ly[:, None] * lx[None, :])[:, :, None] * v11
                )
                return acc_inner + jnp.where(valid[:, :, None], val, jnp.float32(0.0))

            return jax.lax.fori_loop(0, sr, body_x, acc_outer)

        acc = jax.lax.fori_loop(0, sr, body_y, jnp.zeros((ph, pw, c), dtype=jnp.float32))
        return acc / (sr_f * sr_f)

    return jax.vmap(_one_patch)(patch_idx)


def _rgb_hue_shift_nhwc(x, hue_val):
    """Exact JAX port of ``transforms.ops._adjust_hue_torch`` on channel-last ``(..., 3)`` array."""
    _, jnp = require_jax()
    r, g, b = x[..., 0], x[..., 1], x[..., 2]
    maxc = jnp.maximum(jnp.maximum(r, g), b)
    minc = jnp.minimum(jnp.minimum(r, g), b)
    eqc = maxc == minc
    cr = maxc - minc
    ones = jnp.ones_like(maxc)
    s = cr / jnp.where(eqc, ones, maxc)
    cr_div = jnp.where(eqc, ones, cr)
    rc = (maxc - r) / cr_div
    gc = (maxc - g) / cr_div
    bc = (maxc - b) / cr_div
    hr = jnp.where(maxc == r, bc - gc, jnp.float32(0.0))
    hg = jnp.where((maxc == g) & (maxc != r), jnp.float32(2.0) + rc - bc, jnp.float32(0.0))
    hb = jnp.where((maxc != g) & (maxc != r), jnp.float32(4.0) + gc - rc, jnp.float32(0.0))
    h = jnp.mod((hr + hg + hb) / jnp.float32(6.0) + jnp.float32(1.0), jnp.float32(1.0))
    h = jnp.mod(h + hue_val, jnp.float32(1.0))

    hf = h * jnp.float32(6.0)
    i_f = jnp.floor(hf)
    f = hf - i_f
    i = i_f.astype(jnp.int32) % 6
    p = jnp.clip(maxc * (jnp.float32(1.0) - s), jnp.float32(0.0), jnp.float32(1.0))
    q = jnp.clip(maxc * (jnp.float32(1.0) - s * f), jnp.float32(0.0), jnp.float32(1.0))
    t = jnp.clip(maxc * (jnp.float32(1.0) - s * (jnp.float32(1.0) - f)), jnp.float32(0.0), jnp.float32(1.0))

    nr = jnp.where((i == 0) | (i == 5), maxc, jnp.where(i == 1, q, jnp.where((i == 2) | (i == 3), p, t)))
    ng = jnp.where((i == 1) | (i == 2), maxc, jnp.where(i == 0, t, jnp.where(i == 3, q, p)))
    nb = jnp.where((i == 3) | (i == 4), maxc, jnp.where(i == 2, t, jnp.where(i == 5, q, p)))
    shifted = jnp.stack([nr, ng, nb], axis=-1)
    return jnp.where(hue_val != jnp.float32(0.0), shifted, x)


def _luma_nhwc(x):
    """Rec.601 luminance ``0.299 R + 0.587 G + 0.114 B`` on channel-last ``(..., C)`` array."""
    _, jnp = require_jax()
    if x.shape[-1] == 3:
        return jnp.float32(0.299) * x[..., 0:1] + jnp.float32(0.587) * x[..., 1:2] + jnp.float32(0.114) * x[..., 2:3]
    return jnp.mean(x, axis=-1, keepdims=True)


def _apply_photometry_single_nhwc(
    x,
    jit,
    hue,
    sol,
    sol_thresh,
    mean,
    std,
    *,
    has_jitter: bool,
    has_hue: bool,
    has_solarize: bool,
    apply_norm: bool,
    contrast_pivot: str,
    is_sparse_tokens: bool,
    mu_override=None,
):
    """Apply ``ColorJitter -> Grayscale -> Solarize -> Normalize`` on one sample (``(..., H, W, C)``)."""
    _, jnp = require_jax()
    if has_jitter:
        bri, con, sat, gray = jit[0], jit[1], jit[2], jit[3]
        x = jnp.where(bri != jnp.float32(1.0), jnp.clip(x * bri, jnp.float32(0.0), jnp.float32(1.0)), x)

        if mu_override is not None:
            mu = mu_override
        elif is_sparse_tokens or contrast_pivot == "view":
            reduce_axes = tuple(range(x.ndim))
            mu = jnp.mean(_luma_nhwc(x), axis=reduce_axes, keepdims=True)
        else:
            # Per-image / per-frame luma mean over spatial (H, W) axes (-3, -2)
            mu = jnp.mean(_luma_nhwc(x), axis=(-3, -2), keepdims=True)
        x = jnp.where(con != jnp.float32(1.0), jnp.clip((x - mu) * con + mu, jnp.float32(0.0), jnp.float32(1.0)), x)

        lum = _luma_nhwc(x)
        x = jnp.where(sat != jnp.float32(1.0), jnp.clip((x - lum) * sat + lum, jnp.float32(0.0), jnp.float32(1.0)), x)

        if has_hue and x.shape[-1] == 3:
            x = _rgb_hue_shift_nhwc(x, hue)

        lum2 = _luma_nhwc(x)
        x = jnp.where(gray != jnp.float32(0.0), jnp.broadcast_to(lum2, x.shape), x)

    if has_solarize:
        x = jnp.where(sol & (x >= sol_thresh), jnp.float32(1.0) - x, x)

    if apply_norm:
        x = (x - mean) / std

    return x


def _gaussian_blur_single_nhwc(x, sigma, *, kh: int, kw: int):
    """Separable 1D depthwise Gaussian blur on one ``(H, W, C)`` or ``(T, H, W, C)`` float32 array."""
    jax, jnp = require_jax()
    if x.ndim == 4:
        return jax.vmap(lambda f: _gaussian_blur_single_nhwc(f, sigma, kh=kh, kw=kw))(x)

    h, w, c = x.shape
    py, px = kh // 2, kw // 2
    pad_mode = "reflect" if (h > py and w > px) else "edge"

    safe_sig = jnp.where(sigma > jnp.float32(0.0), sigma, jnp.float32(1.0))
    cy = jnp.arange(kh, dtype=jnp.float32) - jnp.float32((kh - 1) / 2.0)
    gy = jnp.exp(jnp.float32(-0.5) * (cy / safe_sig) ** 2)
    gy = gy / jnp.sum(gy)

    cx = jnp.arange(kw, dtype=jnp.float32) - jnp.float32((kw - 1) / 2.0)
    gx = jnp.exp(jnp.float32(-0.5) * (cx / safe_sig) ** 2)
    gx = gx / jnp.sum(gx)

    padded = jnp.pad(x, ((py, py), (px, px), (0, 0)), mode=pad_mode)[None, ...]  # (1, H+2py, W+2px, C)
    ky = jnp.broadcast_to(gy[:, None, None, None], (kh, 1, 1, c))
    kx = jnp.broadcast_to(gx[None, :, None, None], (1, kw, 1, c))

    y = jax.lax.conv_general_dilated(
        padded,
        ky,
        window_strides=(1, 1),
        padding="VALID",
        dimension_numbers=("NHWC", "HWIO", "NHWC"),
        feature_group_count=c,
    )
    y = jax.lax.conv_general_dilated(
        y,
        kx,
        window_strides=(1, 1),
        padding="VALID",
        dimension_numbers=("NHWC", "HWIO", "NHWC"),
        feature_group_count=c,
    )[0]
    return jnp.where(sigma > jnp.float32(0.0), y, x)


def jax_gaussian_blur(x, sigmas, *, kernel_size: int | tuple[int, int] = 23, layout: LayoutType = "NHWC"):
    """Pure ``jax.jit`` + ``jax.vmap`` separable 2D Gaussian blur for batched 4D images or 5D videos."""
    jax, jnp = require_jax()
    kh, kw = (kernel_size, kernel_size) if isinstance(kernel_size, int) else (int(kernel_size[0]), int(kernel_size[1]))
    key = (kh, kw, layout)
    fn = _BLUR_JIT_CACHE.get(key)
    if fn is None:

        @jax.jit
        def _blur_jit(arr, sig):
            _bump_trace("gaussian_blur")
            y = arr.astype(jnp.float32) * (
                jnp.float32(1.0 / 255.0) if not jnp.issubdtype(arr.dtype, jnp.floating) else jnp.float32(1.0)
            )
            if layout == "NCHW":
                if y.ndim == 4:
                    y = jnp.transpose(y, (0, 2, 3, 1))
                elif y.ndim == 5:
                    y = jnp.transpose(y, (0, 1, 3, 4, 2))
            out = jax.vmap(lambda xi, si: _gaussian_blur_single_nhwc(xi, si, kh=kh, kw=kw))(y, sig)
            if layout == "NCHW":
                if out.ndim == 4:
                    out = jnp.transpose(out, (0, 3, 1, 2))
                elif out.ndim == 5:
                    out = jnp.transpose(out, (0, 1, 4, 2, 3))
            return out

        _BLUR_JIT_CACHE[key] = _blur_jit
        fn = _blur_jit
    return fn(to_jax_array(x), jnp.asarray(sigmas, dtype=jnp.float32))


def _get_dense_view_jit(
    *,
    out_h: int,
    out_w: int,
    is_video: bool,
    ch_last: bool,
    is_uint8: bool,
    has_jitter: bool,
    has_hue: bool,
    has_solarize: bool,
    apply_norm: bool,
    contrast_pivot: str,
    layout: LayoutType,
):
    """Return a cached ``jax.jit`` + ``jax.vmap`` dense view kernel for ``img2d.dense_ssl`` / ``video.dense_clips``."""
    jax, jnp = require_jax()
    key = (
        out_h,
        out_w,
        is_video,
        ch_last,
        is_uint8,
        has_jitter,
        has_hue,
        has_solarize,
        apply_norm,
        contrast_pivot,
        layout,
    )
    fn = _DENSE_JIT_CACHE.get(key)
    if fn is not None:
        return fn

    @jax.jit
    def _dense_jit(src, ly0, lx0, vh, vw, boxes, flips, sr, jit_arr, hue_arr, sol_arr, sol_thresh, mean, std):
        _bump_trace("dense_view")
        if is_video:
            src_cl = src if ch_last else jnp.transpose(src, (0, 1, 3, 4, 2))

            def _one_clip(clip_i, ly0_i, lx0_i, vh_i, vw_i, box_i, fl_i, sr_i, jit_i, hue_i, sol_i):
                frames = jax.vmap(
                    lambda fr: _roi_align_single_frame_nhwc(
                        fr, ly0_i, lx0_i, vh_i, vw_i, box_i, fl_i, sr_i, out_h=out_h, out_w=out_w, is_uint8=is_uint8
                    )
                )(clip_i)
                return _apply_photometry_single_nhwc(
                    frames,
                    jit_i,
                    hue_i,
                    sol_i,
                    sol_thresh,
                    mean,
                    std,
                    has_jitter=has_jitter,
                    has_hue=has_hue,
                    has_solarize=has_solarize,
                    apply_norm=apply_norm,
                    contrast_pivot=contrast_pivot,
                    is_sparse_tokens=False,
                )

            out = jax.vmap(_one_clip)(src_cl, ly0, lx0, vh, vw, boxes, flips, sr, jit_arr, hue_arr, sol_arr)
            if layout == "NCHW":
                out = jnp.transpose(out, (0, 1, 4, 2, 3))
            return out

        src_cl = src if ch_last else jnp.transpose(src, (0, 2, 3, 1))

        def _one_img(img_i, ly0_i, lx0_i, vh_i, vw_i, box_i, fl_i, sr_i, jit_i, hue_i, sol_i):
            crop = _roi_align_single_frame_nhwc(
                img_i, ly0_i, lx0_i, vh_i, vw_i, box_i, fl_i, sr_i, out_h=out_h, out_w=out_w, is_uint8=is_uint8
            )
            return _apply_photometry_single_nhwc(
                crop,
                jit_i,
                hue_i,
                sol_i,
                sol_thresh,
                mean,
                std,
                has_jitter=has_jitter,
                has_hue=has_hue,
                has_solarize=has_solarize,
                apply_norm=apply_norm,
                contrast_pivot=contrast_pivot,
                is_sparse_tokens=False,
            )

        out = jax.vmap(_one_img)(src_cl, ly0, lx0, vh, vw, boxes, flips, sr, jit_arr, hue_arr, sol_arr)
        if layout == "NCHW":
            out = jnp.transpose(out, (0, 3, 1, 2))
        return out

    _DENSE_JIT_CACHE[key] = _dense_jit
    return _dense_jit


def _get_sparse_view_jit(
    *,
    out_h: int,
    out_w: int,
    ph: int,
    pw: int,
    is_video: bool,
    ch_last: bool,
    is_uint8: bool,
    has_jitter: bool,
    has_contrast: bool,
    has_hue: bool,
    has_solarize: bool,
    apply_norm: bool,
    contrast_pivot: str,
    patch_flatten: bool,
    layout: LayoutType,
):
    """Return a cached ``jax.jit`` + ``jax.vmap`` sparse patch kernel for ``img2d`` / ``video`` ``sparse_patches``."""
    jax, jnp = require_jax()
    key = (
        out_h,
        out_w,
        ph,
        pw,
        is_video,
        ch_last,
        is_uint8,
        has_jitter,
        has_contrast,
        has_hue,
        has_solarize,
        apply_norm,
        contrast_pivot,
        patch_flatten,
        layout,
    )
    fn = _SPARSE_JIT_CACHE.get(key)
    if fn is not None:
        return fn

    gh, gw = out_h // ph, out_w // pw
    need_full_pivot = has_jitter and has_contrast and contrast_pivot != "view"

    def _gather_from_dense(dense_nhwc, p_idx):
        # dense_nhwc: (..., out_h, out_w, C) -> (..., S, ph, pw, C)
        lead = dense_nhwc.shape[:-3]
        c = dense_nhwc.shape[-1]
        patches = dense_nhwc.reshape(*lead, gh, ph, gw, pw, c)
        patches = jnp.swapaxes(patches, -4, -3).reshape(*lead, gh * gw, ph, pw, c)
        return jnp.take(patches, p_idx, axis=-4)

    def _format_patches(toks_nhwc):
        # toks_nhwc: (..., S, ph, pw, C)
        c = toks_nhwc.shape[-1]
        if patch_flatten:
            # Canonical PatchEmbed (c, ph, pw) flattened order matching PyTorch PatchMask / view_patches
            toks_nchw = jnp.moveaxis(toks_nhwc, -1, -3)  # (..., S, C, ph, pw)
            return toks_nchw.reshape(*toks_nchw.shape[:-3], c * ph * pw)
        if layout == "NCHW":
            return jnp.moveaxis(toks_nhwc, -1, -3)  # (..., S, C, ph, pw)
        return toks_nhwc  # (..., S, ph, pw, C)

    @jax.jit
    def _sparse_jit(
        src, ly0, lx0, vh, vw, boxes, flips, sr, patch_idx, jit_arr, hue_arr, sol_arr, sol_thresh, mean, std
    ):
        _bump_trace("sparse_view")
        if is_video:
            src_cl = src if ch_last else jnp.transpose(src, (0, 1, 3, 4, 2))

            def _one_clip(clip_i, ly0_i, lx0_i, vh_i, vw_i, box_i, fl_i, sr_i, pidx_i, jit_i, hue_i, sol_i):
                if need_full_pivot:
                    dense = jax.vmap(
                        lambda fr: _roi_align_single_frame_nhwc(
                            fr,
                            ly0_i,
                            lx0_i,
                            vh_i,
                            vw_i,
                            box_i,
                            fl_i,
                            sr_i,
                            out_h=out_h,
                            out_w=out_w,
                            is_uint8=is_uint8,
                        )
                    )(clip_i)
                    dense = _apply_photometry_single_nhwc(
                        dense,
                        jit_i,
                        hue_i,
                        sol_i,
                        sol_thresh,
                        mean,
                        std,
                        has_jitter=has_jitter,
                        has_hue=has_hue,
                        has_solarize=has_solarize,
                        apply_norm=apply_norm,
                        contrast_pivot="image",
                        is_sparse_tokens=False,
                    )
                    toks = _gather_from_dense(dense, pidx_i)
                else:
                    toks = jax.vmap(
                        lambda fr: _roi_align_sparse_patches_single_frame_nhwc(
                            fr,
                            ly0_i,
                            lx0_i,
                            vh_i,
                            vw_i,
                            box_i,
                            fl_i,
                            sr_i,
                            pidx_i,
                            out_h=out_h,
                            out_w=out_w,
                            ph=ph,
                            pw=pw,
                            is_uint8=is_uint8,
                        )
                    )(clip_i)
                    toks = _apply_photometry_single_nhwc(
                        toks,
                        jit_i,
                        hue_i,
                        sol_i,
                        sol_thresh,
                        mean,
                        std,
                        has_jitter=has_jitter,
                        has_hue=has_hue,
                        has_solarize=has_solarize,
                        apply_norm=apply_norm,
                        contrast_pivot=contrast_pivot,
                        is_sparse_tokens=True,
                    )
                return _format_patches(toks)

            return jax.vmap(_one_clip)(
                src_cl, ly0, lx0, vh, vw, boxes, flips, sr, patch_idx, jit_arr, hue_arr, sol_arr
            )

        src_cl = src if ch_last else jnp.transpose(src, (0, 2, 3, 1))

        def _one_img(img_i, ly0_i, lx0_i, vh_i, vw_i, box_i, fl_i, sr_i, pidx_i, jit_i, hue_i, sol_i):
            if need_full_pivot:
                dense = _roi_align_single_frame_nhwc(
                    img_i, ly0_i, lx0_i, vh_i, vw_i, box_i, fl_i, sr_i, out_h=out_h, out_w=out_w, is_uint8=is_uint8
                )
                dense = _apply_photometry_single_nhwc(
                    dense,
                    jit_i,
                    hue_i,
                    sol_i,
                    sol_thresh,
                    mean,
                    std,
                    has_jitter=has_jitter,
                    has_hue=has_hue,
                    has_solarize=has_solarize,
                    apply_norm=apply_norm,
                    contrast_pivot="image",
                    is_sparse_tokens=False,
                )
                toks = _gather_from_dense(dense, pidx_i)
            else:
                toks = _roi_align_sparse_patches_single_frame_nhwc(
                    img_i,
                    ly0_i,
                    lx0_i,
                    vh_i,
                    vw_i,
                    box_i,
                    fl_i,
                    sr_i,
                    pidx_i,
                    out_h=out_h,
                    out_w=out_w,
                    ph=ph,
                    pw=pw,
                    is_uint8=is_uint8,
                )
                toks = _apply_photometry_single_nhwc(
                    toks,
                    jit_i,
                    hue_i,
                    sol_i,
                    sol_thresh,
                    mean,
                    std,
                    has_jitter=has_jitter,
                    has_hue=has_hue,
                    has_solarize=has_solarize,
                    apply_norm=apply_norm,
                    contrast_pivot=contrast_pivot,
                    is_sparse_tokens=True,
                )
            return _format_patches(toks)

        return jax.vmap(_one_img)(src_cl, ly0, lx0, vh, vw, boxes, flips, sr, patch_idx, jit_arr, hue_arr, sol_arr)

    _SPARSE_JIT_CACHE[key] = _sparse_jit
    return _sparse_jit


def _get_paired_nearest_jit(out_h: int, out_w: int, has_channel: bool, layout: LayoutType):
    """Cached ``jax.jit`` + ``jax.vmap`` nearest-neighbor crop + pre/post flip preserving exact mask dtype."""
    jax, jnp = require_jax()
    key = (out_h, out_w, has_channel, layout)
    fn = _NEAREST_JIT_CACHE.get(key)
    if fn is not None:
        return fn

    @jax.jit
    def _nearest_jit(mask, boxes, pre_flip, post_flip):
        _bump_trace("paired_nearest")
        vh, vw = mask.shape[-2], mask.shape[-1]
        ry = jnp.arange(out_h, dtype=jnp.float32) + jnp.float32(0.5)
        rx = jnp.arange(out_w, dtype=jnp.float32) + jnp.float32(0.5)

        def _one(m_i, box_i, pre_i, post_i):
            y0, x0, y1, x1 = box_i[0], box_i[1], box_i[2], box_i[3]
            bin_h = (y1 - y0) / jnp.float32(out_h)
            bin_w = (x1 - x0) / jnp.float32(out_w)
            ys = jnp.clip(jnp.floor(y0 + ry * bin_h).astype(jnp.int32), 0, vh - 1)
            xs = jnp.clip(jnp.floor(x0 + rx * bin_w).astype(jnp.int32), 0, vw - 1)
            xs = jnp.where(post_i, xs[::-1], xs)
            xs = jnp.where(pre_i, (vw - 1) - xs, xs)
            if has_channel:
                return m_i[:, ys[:, None], xs[None, :]]
            return m_i[ys[:, None], xs[None, :]]

        out = jax.vmap(_one)(mask, boxes, pre_flip, post_flip)
        if has_channel and layout == "NHWC":
            out = jnp.transpose(out, (0, 2, 3, 1))
        return out

    _NEAREST_JIT_CACHE[key] = _nearest_jit
    return _nearest_jit


# ===============================================================================================================
# 2. Trailing JAX Op Runner (handles GaussianBlur, Normalize, FittedOp, Flip, ColorJitter, Grayscale, Solarize)
# ===============================================================================================================
def run_trailing_ops_jax(ops, params, x, *, layout: LayoutType = "NHWC"):
    """Run recognized trailing ops purely in JAX (``jax.jit`` + ``jax.vmap``) without PyTorch round-trips."""
    jax, jnp = require_jax()
    from ...transforms.ops import (
        ColorJitter,
        Flip,
        GaussianBlur,
        Grayscale,
        Normalize,
        PercentileScaler,
        Solarize,
        ZScoreScaler,
        _UnmarkedCallable,
    )
    from ..trailing import run_custom_callable_jax

    cur = to_jax_array(x)
    for op, p in zip(ops, params):
        if isinstance(op, GaussianBlur):
            cur = jax_gaussian_blur(cur, p["sigma"], kernel_size=op.kernel_size, layout=layout)
        elif isinstance(op, Normalize):
            y = cur if jnp.issubdtype(cur.dtype, jnp.floating) else cur.astype(jnp.float32)
            if len(op.mean) == 1:
                cur = (y - jnp.float32(op.mean[0])) / jnp.float32(op.std[0])
            else:
                m = jnp.asarray(op.mean, dtype=y.dtype)
                s = jnp.asarray(op.std, dtype=y.dtype)
                if layout == "NHWC" and y.ndim in (4, 5):
                    cur = (y - m) / s
                else:
                    shape = [1] * y.ndim
                    ax = op.channel_axis % y.ndim
                    shape[ax] = len(op.mean)
                    cur = (y - m.reshape(shape)) / s.reshape(shape)
        elif isinstance(op, ZScoreScaler):
            from .audio_ts1d import jax_zscore_scaler

            op._require_fitted()
            cur = jax_zscore_scaler(cur, op.mean_, op.scale_)
        elif isinstance(op, PercentileScaler):
            from .audio_ts1d import jax_percentile_scaler

            op._require_fitted()
            cur = jax_percentile_scaler(cur, op.q_low_, op.scale_, out_range=op.out_range, clip=op.clip)
        elif isinstance(op, Flip):
            fl = jnp.asarray(p["flip"], dtype=jnp.bool_)
            flip_ax = -2 if (layout == "NHWC" and op.axis in (-1, 1) and cur.ndim in (4, 5)) else op.axis
            fl_b = fl.reshape(fl.shape[0], *([1] * (cur.ndim - 1)))
            cur = jnp.where(fl_b, jnp.flip(cur, axis=flip_ax), cur)
        elif isinstance(op, (ColorJitter, Grayscale, Solarize)):
            cur = _apply_standalone_photometry_jax(cur, op, p, layout=layout)
        elif isinstance(op, _UnmarkedCallable):
            cur = run_custom_callable_jax(op, cur)
        else:
            # Generic fallback via PyTorch reference -> JAX array
            import torch

            np_in = np.asarray(cur)
            if layout == "NHWC" and cur.ndim == 4:
                np_in = np.transpose(np_in, (0, 3, 1, 2))
            elif layout == "NHWC" and cur.ndim == 5:
                np_in = np.transpose(np_in, (0, 1, 4, 2, 3))
            t_out = op.apply_batch_tensor(torch.from_numpy(np.ascontiguousarray(np_in)), p)
            cur = to_jax_array(t_out)
            if layout == "NHWC" and cur.ndim == 4:
                cur = jnp.transpose(cur, (0, 2, 3, 1))
            elif layout == "NHWC" and cur.ndim == 5:
                cur = jnp.transpose(cur, (0, 1, 3, 4, 2))
    return cur


def _apply_standalone_photometry_jax(x, op, p, *, layout: LayoutType = "NHWC"):
    jax, jnp = require_jax()
    from ...transforms.ops import ColorJitter, Grayscale, Solarize

    y = to_jax_array(x)
    was_uint8 = not jnp.issubdtype(y.dtype, jnp.floating)
    if layout == "NCHW":
        if y.ndim == 4:
            y = jnp.transpose(y, (0, 2, 3, 1))
        elif y.ndim == 5:
            y = jnp.transpose(y, (0, 1, 3, 4, 2))
    b = y.shape[0]
    if isinstance(op, ColorJitter):
        yf = y.astype(jnp.float32) * (jnp.float32(1.0 / 255.0) if was_uint8 else jnp.float32(1.0))
        jit = jnp.asarray(p["jitter"], dtype=jnp.float32)
        has_hue = "hue" in p and bool(np.any(p["hue"] != 0.0))
        hue = jnp.asarray(p["hue"], dtype=jnp.float32) if has_hue else jnp.zeros(b, dtype=jnp.float32)
        sol = jnp.zeros(b, dtype=jnp.bool_)
        z = jnp.zeros(3, dtype=jnp.float32)
        o = jnp.ones(3, dtype=jnp.float32)
        out = jax.vmap(
            lambda xi, ji, hi, si: _apply_photometry_single_nhwc(
                xi,
                ji,
                hi,
                si,
                jnp.float32(0.5),
                z,
                o,
                has_jitter=True,
                has_hue=has_hue,
                has_solarize=False,
                apply_norm=False,
                contrast_pivot=op.contrast_pivot,
                is_sparse_tokens=False,
            )
        )(yf, jit, hue, sol)
    elif isinstance(op, Grayscale):
        gray = jnp.asarray(p["gray"], dtype=jnp.bool_)
        yf = y.astype(jnp.float32)
        lum = jnp.broadcast_to(_luma_nhwc(yf), yf.shape)
        if was_uint8:
            lum = jnp.clip(jnp.round(lum), 0.0, 255.0).astype(y.dtype)
        gb = gray.reshape(b, *([1] * (y.ndim - 1)))
        out = jnp.where(gb, lum, y)
    elif isinstance(op, Solarize):
        sol = jnp.asarray(p["solarize"], dtype=jnp.bool_).reshape(b, *([1] * (y.ndim - 1)))
        if was_uint8:
            thresh = int(round(op.threshold * 255)) if op.threshold <= 1.0 else int(op.threshold)
            out = jnp.where(sol & (y >= thresh), 255 - y, y)
        else:
            out = jnp.where(sol & (y >= jnp.float32(op.threshold)), jnp.float32(1.0) - y, y)
    else:
        out = y

    if layout == "NCHW":
        if out.ndim == 4:
            out = jnp.transpose(out, (0, 3, 1, 2))
        elif out.ndim == 5:
            out = jnp.transpose(out, (0, 1, 4, 2, 3))
    return out


# ===============================================================================================================
# 3. Direct Low-Level Video API (jax_view_frames / jax_view_patches / draw_views_jax)
# ===============================================================================================================
def draw_views_jax(
    key,
    B: int,
    H: int,
    W: int,
    *,
    views: int = 1,
    size: int = 224,
    scale: tuple[float, float] = (0.8, 1.0),
    ratio: tuple[float, float] = (3 / 4, 4 / 3),
    flip_p: float = 0.5,
    jitter: tuple[float, float, float] | None = None,
    jitter_p: float = 0.8,
    gray_p: float = 0.2,
) -> dict[str, Any]:
    """Pure JAX PRNG draw of view parameters matching ``fast.views.draw_views``."""
    import math

    jax, jnp = require_jax()
    n = views * B
    keys = jax.random.split(key, 10)
    area = jnp.float32(H * W) * jax.random.uniform(keys[0], (n,), minval=scale[0], maxval=scale[1])
    r = jnp.exp(jax.random.uniform(keys[1], (n,), minval=math.log(ratio[0]), maxval=math.log(ratio[1])))
    w = jnp.minimum(jnp.sqrt(area * r), jnp.float32(W))
    h = jnp.minimum(jnp.sqrt(area / r), jnp.float32(H))
    x0 = jax.random.uniform(keys[2], (n,)) * (jnp.float32(W) - w)
    y0 = jax.random.uniform(keys[3], (n,)) * (jnp.float32(H) - h)
    boxes = jnp.stack([y0, x0, y0 + h, x0 + w], axis=1)
    flips = jax.random.uniform(keys[4], (n,)) < flip_p
    jit = None
    if jitter is not None:
        apply_j = jax.random.uniform(keys[5], (n,)) < jitter_p
        cols = [
            jnp.where(apply_j, jax.random.uniform(keys[6 + k], (n,), minval=1.0 - s, maxval=1.0 + s), jnp.ones((n,)))
            for k, s in enumerate(jitter)
        ]
        cols.append((jax.random.uniform(keys[9], (n,)) < gray_p).astype(jnp.float32))
        jit = jnp.stack(cols, axis=1)
    max_side = math.sqrt(scale[1] * H * W * ratio[1])
    sr = max(1, math.ceil(max_side / size))
    return {"boxes": boxes, "flip": flips, "jitter": jit, "size": size, "sampling_ratio": sr, "B": B}


def jax_view_frames(
    clip,
    params: Mapping[str, Any],
    *,
    mean: tuple[float, float, float] = _MEAN,
    std: tuple[float, float, float] = _STD,
    layout: LayoutType = "NHWC",
):
    """Pure ``jax.jit`` + ``jax.vmap`` equivalent of ``fast.views.view_frames``."""
    _, jnp = require_jax()
    src = to_jax_array(clip)
    ch_last = src.shape[-1] == 3 and src.shape[2] != 3
    b_in, _, h, w = (
        (src.shape[0], src.shape[1], src.shape[2], src.shape[3])
        if ch_last
        else (
            src.shape[0],
            src.shape[1],
            src.shape[3],
            src.shape[4],
        )
    )
    boxes = to_jax_array(params["boxes"]).astype(jnp.float32)
    rows = boxes.shape[0]
    if rows != b_in:
        idx = jnp.arange(rows) % b_in
        src = src[idx]
    flips = to_jax_array(params["flip"]).astype(jnp.bool_)
    jit_raw = params.get("jitter")
    has_jitter = jit_raw is not None
    jit = to_jax_array(jit_raw).astype(jnp.float32) if has_jitter else jnp.ones((rows, 4), dtype=jnp.float32)
    size = int(params["size"])
    sr_val = int(params.get("sampling_ratio", 1))

    fn = _get_dense_view_jit(
        out_h=size,
        out_w=size,
        is_video=True,
        ch_last=ch_last,
        is_uint8=not jnp.issubdtype(src.dtype, jnp.floating),
        has_jitter=has_jitter,
        has_hue=False,
        has_solarize=False,
        apply_norm=True,
        contrast_pivot="image",
        layout=layout,
    )
    zeros = jnp.zeros(rows, dtype=jnp.int32)
    return fn(
        src,
        zeros,
        zeros,
        jnp.full(rows, h, dtype=jnp.int32),
        jnp.full(rows, w, dtype=jnp.int32),
        boxes,
        flips,
        jnp.full(rows, sr_val, dtype=jnp.int32),
        jit,
        jnp.zeros(rows, dtype=jnp.float32),
        jnp.zeros(rows, dtype=jnp.bool_),
        jnp.float32(0.5),
        jnp.asarray(mean, dtype=jnp.float32),
        jnp.asarray(std, dtype=jnp.float32),
    )


def jax_view_patches(
    clip,
    params: Mapping[str, Any],
    patch_idx,
    *,
    patch_size: int | tuple[int, int] = _PATCH,
    pivot: str = "view",
    mean: tuple[float, float, float] = _MEAN,
    std: tuple[float, float, float] = _STD,
    flatten: bool = True,
    layout: LayoutType = "NHWC",
):
    """Pure ``jax.jit`` + ``jax.vmap`` equivalent of ``fast.views.view_patches``."""
    _, jnp = require_jax()
    src = to_jax_array(clip)
    ch_last = src.shape[-1] == 3 and src.shape[2] != 3
    b_in, _, h, w = (
        (src.shape[0], src.shape[1], src.shape[2], src.shape[3])
        if ch_last
        else (
            src.shape[0],
            src.shape[1],
            src.shape[3],
            src.shape[4],
        )
    )
    boxes = to_jax_array(params["boxes"]).astype(jnp.float32)
    rows = boxes.shape[0]
    if rows != b_in:
        src = src[jnp.arange(rows) % b_in]
    flips = to_jax_array(params["flip"]).astype(jnp.bool_)
    jit_raw = params.get("jitter")
    has_jitter = jit_raw is not None
    jit = to_jax_array(jit_raw).astype(jnp.float32) if has_jitter else jnp.ones((rows, 4), dtype=jnp.float32)
    size = int(params["size"])
    ph, pw = (patch_size, patch_size) if isinstance(patch_size, int) else (int(patch_size[0]), int(patch_size[1]))
    sr_val = int(params.get("sampling_ratio", 1))
    contrast_pivot = "view" if pivot == "view" else "image"

    fn = _get_sparse_view_jit(
        out_h=size,
        out_w=size,
        ph=ph,
        pw=pw,
        is_video=True,
        ch_last=ch_last,
        is_uint8=not jnp.issubdtype(src.dtype, jnp.floating),
        has_jitter=has_jitter,
        has_contrast=has_jitter,
        has_hue=False,
        has_solarize=False,
        apply_norm=True,
        contrast_pivot=contrast_pivot,
        patch_flatten=flatten,
        layout=layout,
    )
    zeros = jnp.zeros(rows, dtype=jnp.int32)
    return fn(
        src,
        zeros,
        zeros,
        jnp.full(rows, h, dtype=jnp.int32),
        jnp.full(rows, w, dtype=jnp.int32),
        boxes,
        flips,
        jnp.full(rows, sr_val, dtype=jnp.int32),
        to_jax_array(patch_idx).astype(jnp.int32),
        jit,
        jnp.zeros(rows, dtype=jnp.float32),
        jnp.zeros(rows, dtype=jnp.bool_),
        jnp.float32(0.5),
        jnp.asarray(mean, dtype=jnp.float32),
        jnp.asarray(std, dtype=jnp.float32),
    )


# ===============================================================================================================
# 4. Site-2 FAST Entry Runners (img2d.dense_ssl, img2d.sparse_patches, img2d.paired_spatial, video.*)
# ===============================================================================================================
def _unpack_source_jax(source: Any, base_boxes: np.ndarray | None = None):
    """Unpack ``DecodedCanvas`` or 4D/5D array/tensor into JAX array + canvas bounds."""
    from ..gpu_jpeg import DecodedCanvas

    if isinstance(source, DecodedCanvas):
        raw = to_numpy(source.canvas)
        arr = to_jax_array(raw)
        ly0 = (source.boxes[:, 0] - source.origins[:, 0]).astype(np.int32)
        lx0 = (source.boxes[:, 1] - source.origins[:, 1]).astype(np.int32)
        vh = (source.boxes[:, 2] - source.boxes[:, 0]).astype(np.int32)
        vw = (source.boxes[:, 3] - source.boxes[:, 1]).astype(np.int32)
        origins = source.scaled_origin_in_base(base_boxes) if base_boxes is not None else None
        return arr, ly0, lx0, vh, vw, 1, False, origins, True

    arr = to_jax_array(source)
    if arr.ndim == 5:
        if arr.shape[-1] in (1, 3, 4) and arr.shape[2] not in (1, 3, 4):
            b, frames_t, h, w, _ = arr.shape
            ch_last = True
        elif arr.shape[-1] == 3 and arr.shape[2] != 3:
            b, frames_t, h, w, _ = arr.shape
            ch_last = True
        else:
            b, frames_t, _, h, w = arr.shape
            ch_last = False
        return (
            arr,
            np.zeros(b, dtype=np.int32),
            np.zeros(b, dtype=np.int32),
            np.full(b, h, dtype=np.int32),
            np.full(b, w, dtype=np.int32),
            frames_t,
            True,
            None,
            ch_last,
        )

    if arr.ndim == 4:
        if arr.shape[-1] in (1, 3, 4) and arr.shape[1] not in (1, 3, 4):
            b, h, w, _ = arr.shape
            ch_last = True
        elif arr.shape[-1] == 3 and arr.shape[1] != 3:
            b, h, w, _ = arr.shape
            ch_last = True
        else:
            b, _, h, w = arr.shape
            ch_last = False
        return (
            arr,
            np.zeros(b, dtype=np.int32),
            np.zeros(b, dtype=np.int32),
            np.full(b, h, dtype=np.int32),
            np.full(b, w, dtype=np.int32),
            1,
            False,
            None,
            ch_last,
        )

    raise ValueError(f"Unsupported input shape {tuple(arr.shape)} for JAX Site-2 view kernel")


def _execute_single_stream_branch_jax(
    source: Any,
    plan: Any,
    branch_params: Any,
    *,
    base_boxes: np.ndarray | None = None,
    sparse: bool = False,
    layout: LayoutType = "NHWC",
):
    """Execute a matched ``img2d``/``video`` Site-2 branch in pure ``jax.jit`` + ``jax.vmap``."""
    _, jnp = require_jax()
    from ..gpu_jpeg import DecodedCanvas
    from ..views import _extract_branch_arrays

    if isinstance(source, DecodedCanvas):
        ch_set = set(source.channels.tolist())
        if len(ch_set) != 1:
            return None
        ch = next(iter(ch_set))
        if ch != 3 and (plan.cj_idx is not None or plan.gray_idx is not None):
            return None
        if ch != 3 and plan.norm_idx is not None and len(plan.ops[plan.norm_idx].mean) != 1:
            return None

    src_j, ly0, lx0, vh, vw, _, is_video, origins, ch_last = _unpack_source_jax(source, base_boxes=base_boxes)
    info = _extract_branch_arrays(plan, branch_params, origins)

    b = info["B"]
    has_jitter = info["jitter"] is not None
    jit_j = jnp.asarray(info["jitter"], dtype=jnp.float32) if has_jitter else jnp.ones((b, 4), dtype=jnp.float32)
    has_hue = info["hue"] is not None and bool(np.any(info["hue"] != 0.0))
    hue_j = jnp.asarray(info["hue"], dtype=jnp.float32) if has_hue else jnp.zeros(b, dtype=jnp.float32)
    has_sol = info["solarize"] is not None and bool(np.any(info["solarize"]))
    sol_j = jnp.asarray(info["solarize"], dtype=jnp.bool_) if has_sol else jnp.zeros(b, dtype=jnp.bool_)

    ch_count = src_j.shape[-1] if ch_last else src_j.shape[-3]
    mean_vals = info["mean"][:ch_count] if len(info["mean"]) >= ch_count else (info["mean"][0],) * ch_count
    std_vals = info["std"][:ch_count] if len(info["std"]) >= ch_count else (info["std"][0],) * ch_count
    mean_j = jnp.asarray(mean_vals, dtype=jnp.float32)
    std_j = jnp.asarray(std_vals, dtype=jnp.float32)
    is_uint8 = not jnp.issubdtype(src_j.dtype, jnp.floating)

    if sparse:
        ph, pw = info["patch_hw"]
        fn = _get_sparse_view_jit(
            out_h=info["out_h"],
            out_w=info["out_w"],
            ph=ph,
            pw=pw,
            is_video=is_video,
            ch_last=ch_last,
            is_uint8=is_uint8,
            has_jitter=has_jitter,
            has_contrast=bool(info["has_contrast"]),
            has_hue=has_hue,
            has_solarize=has_sol,
            apply_norm=bool(info["apply_norm"]),
            contrast_pivot=info["contrast_pivot"],
            patch_flatten=bool(info["patch_flatten"]),
            layout=layout,
        )
        out = fn(
            src_j,
            jnp.asarray(ly0, dtype=jnp.int32),
            jnp.asarray(lx0, dtype=jnp.int32),
            jnp.asarray(vh, dtype=jnp.int32),
            jnp.asarray(vw, dtype=jnp.int32),
            jnp.asarray(info["boxes"], dtype=jnp.float32),
            jnp.asarray(info["flip"], dtype=jnp.bool_),
            jnp.asarray(info["sr"], dtype=jnp.int32),
            jnp.asarray(info["patch_idx"], dtype=jnp.int32),
            jit_j,
            hue_j,
            sol_j,
            jnp.float32(info["sol_thresh"]),
            mean_j,
            std_j,
        )
    else:
        fn = _get_dense_view_jit(
            out_h=info["out_h"],
            out_w=info["out_w"],
            is_video=is_video,
            ch_last=ch_last,
            is_uint8=is_uint8,
            has_jitter=has_jitter,
            has_hue=has_hue,
            has_solarize=has_sol,
            apply_norm=bool(info["apply_norm"]),
            contrast_pivot=info["contrast_pivot"],
            layout=layout,
        )
        out = fn(
            src_j,
            jnp.asarray(ly0, dtype=jnp.int32),
            jnp.asarray(lx0, dtype=jnp.int32),
            jnp.asarray(vh, dtype=jnp.int32),
            jnp.asarray(vw, dtype=jnp.int32),
            jnp.asarray(info["boxes"], dtype=jnp.float32),
            jnp.asarray(info["flip"], dtype=jnp.bool_),
            jnp.asarray(info["sr"], dtype=jnp.int32),
            jit_j,
            hue_j,
            sol_j,
            jnp.float32(info["sol_thresh"]),
            mean_j,
            std_j,
        )

    if info["trailing_ops"]:
        out = run_trailing_ops_jax(info["trailing_ops"], info["trailing_params"], out, layout=layout)
    return out


def fast_jax_img2d_dense_ssl(
    source: Any,
    plan: Any,
    branch_params: Any,
    *,
    base_boxes: np.ndarray | None = None,
    layout: LayoutType = "NHWC",
    **_kwargs,
):
    """Site-2 JAX ``FAST`` entry for ``img2d.dense_ssl``."""
    return _execute_single_stream_branch_jax(
        source, plan, branch_params, base_boxes=base_boxes, sparse=False, layout=layout
    )


def fast_jax_img2d_sparse_patches(
    source: Any,
    plan: Any,
    branch_params: Any,
    *,
    base_boxes: np.ndarray | None = None,
    layout: LayoutType = "NHWC",
    **_kwargs,
):
    """Site-2 JAX ``FAST`` entry for ``img2d.sparse_patches`` (exact ``image`` and C2 ``view`` contrast pivots)."""
    return _execute_single_stream_branch_jax(
        source, plan, branch_params, base_boxes=base_boxes, sparse=True, layout=layout
    )


def fast_jax_video_dense_clips(
    source: Any,
    plan: Any,
    branch_params: Any,
    *,
    base_boxes: np.ndarray | None = None,
    layout: LayoutType = "NHWC",
    **_kwargs,
):
    """Site-2 JAX ``FAST`` entry for ``video.dense_clips``."""
    return _execute_single_stream_branch_jax(
        source, plan, branch_params, base_boxes=base_boxes, sparse=False, layout=layout
    )


def fast_jax_video_sparse_patches(
    source: Any,
    plan: Any,
    branch_params: Any,
    *,
    base_boxes: np.ndarray | None = None,
    layout: LayoutType = "NHWC",
    **_kwargs,
):
    """Site-2 JAX ``FAST`` entry for ``video.sparse_patches``."""
    return _execute_single_stream_branch_jax(
        source, plan, branch_params, base_boxes=base_boxes, sparse=True, layout=layout
    )


def fast_jax_img2d_paired_spatial(
    batch: Mapping[str, Any],
    plan: Any,
    branch_params: Any,
    *,
    layout: LayoutType = "NHWC",
    **_kwargs,
) -> dict[str, Any]:
    """Site-2 JAX ``FAST`` entry for ``img2d.paired_spatial`` (bilinear image + nearest integer/bool mask)."""
    _, jnp = require_jax()
    from ...transforms._paths import get_path, set_path
    from ...transforms.ops import Op, RandomResizedCrop

    p_list = [branch_params] if plan.is_single_op else branch_params
    spatial_op = plan.ops[plan.rrc_idx]
    p_sp = p_list[plan.rrc_idx]
    out = dict(batch)

    if isinstance(spatial_op, RandomResizedCrop):
        out_h, out_w = spatial_op._out_hw()
        boxes = np.asarray(p_sp["box"], dtype=np.float32)
        b = len(boxes)
        pre_flip = (
            np.asarray(p_list[plan.pre_flip_idx]["flip"], dtype=bool)
            if plan.pre_flip_idx is not None
            else np.zeros(b, dtype=bool)
        )
        post_flip = np.zeros(b, dtype=bool)
        for fi in plan.post_flip_indices:
            post_flip ^= np.asarray(p_list[fi]["flip"], dtype=bool)

        in_shapes = np.asarray(p_sp["_in"], dtype=np.int64)
        img_boxes = boxes.copy()
        if np.any(pre_flip):
            w_full = in_shapes[:, 1].astype(np.float32)
            img_boxes[:, 1] = np.where(pre_flip, w_full - boxes[:, 3], img_boxes[:, 1])
            img_boxes[:, 3] = np.where(pre_flip, w_full - boxes[:, 1], img_boxes[:, 3])
        total_flip = pre_flip ^ post_flip
        sr = np.array([spatial_op.sampling_ratio(in_shapes[i]) for i in range(b)], dtype=np.int32)

        for img_src in plan.paired_image_sources:
            img_val = get_path(out, img_src)
            src_j, ly0, lx0, vh, vw, _, is_video, _, ch_last = _unpack_source_jax(img_val)
            is_uint8 = not jnp.issubdtype(src_j.dtype, jnp.floating)
            fn = _get_dense_view_jit(
                out_h=out_h,
                out_w=out_w,
                is_video=is_video,
                ch_last=ch_last,
                is_uint8=is_uint8,
                has_jitter=False,
                has_hue=False,
                has_solarize=False,
                apply_norm=False,
                contrast_pivot="image",
                layout=layout,
            )
            ch_count = src_j.shape[-1] if ch_last else src_j.shape[-3]
            res = fn(
                src_j,
                jnp.asarray(ly0, dtype=jnp.int32),
                jnp.asarray(lx0, dtype=jnp.int32),
                jnp.asarray(vh, dtype=jnp.int32),
                jnp.asarray(vw, dtype=jnp.int32),
                jnp.asarray(img_boxes, dtype=jnp.float32),
                jnp.asarray(total_flip, dtype=jnp.bool_),
                jnp.asarray(sr, dtype=jnp.int32),
                jnp.ones((b, 4), dtype=jnp.float32),
                jnp.zeros(b, dtype=jnp.float32),
                jnp.zeros(b, dtype=jnp.bool_),
                jnp.float32(0.5),
                jnp.zeros(ch_count, dtype=jnp.float32),
                jnp.ones(ch_count, dtype=jnp.float32),
            )
            out = set_path(out, img_src, res)

        for mask_src in plan.paired_mask_sources:
            mask_j = to_jax_array(get_path(out, mask_src))
            has_channel = mask_j.ndim == 4
            if has_channel and mask_j.shape[-1] in (1, 3, 4) and mask_j.shape[1] not in (1, 3, 4):
                mask_j = jnp.transpose(mask_j, (0, 3, 1, 2))
            fn_m = _get_paired_nearest_jit(out_h, out_w, has_channel, layout)
            res_m = fn_m(
                mask_j,
                jnp.asarray(boxes, dtype=jnp.float32),
                jnp.asarray(pre_flip, dtype=jnp.bool_),
                jnp.asarray(post_flip, dtype=jnp.bool_),
            )
            out = set_path(out, mask_src, res_m)
    else:
        # Paired Resize / RandomCrop / CenterCrop: run via reference then convert to JAX + layout
        import torch

        for si in plan.paired_spatial_indices:
            op = plan.ops[si]
            p = p_list[si]
            for k_idx, (src, tgt) in enumerate(zip(op.sources, op.targets)):
                interp = op.interpolation_for(src, k_idx)
                val = get_path(out, src)
                t_val = val if isinstance(val, torch.Tensor) else torch.from_numpy(np.ascontiguousarray(to_numpy(val)))
                res_t = op.apply_batch_tensor(t_val, p, key=src, interpolation=interp)
                res_j = convert_nchw_to_layout(to_jax_array(res_t), layout, kind="img2d")
                out = set_path(out, tgt, res_j)

    # Trailing single-field ops (ColorJitter, Grayscale, Solarize, GaussianBlur, Normalize on image only)
    for pi in plan.paired_post_indices:
        op = plan.ops[pi]
        p = p_list[pi]
        if isinstance(op, Op):
            first_val = None
            for src, tgt in zip(op.sources, op.targets):
                val = get_path(out, src)
                if first_val is None:
                    first_val = val
                res = run_trailing_ops_jax((op,), (p,), val, layout=layout)
                out = set_path(out, tgt, res)
            if op.extra_targets:
                for ek, ev in zip(op.extra_targets, op.extra_outputs_batch(p, first_val)):
                    out = set_path(out, ek, to_jax_array(ev))

    return out
