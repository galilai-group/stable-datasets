"""JAX kernels of the image augmentations, on batched channels-first ``(B, C, H, W)`` ``jax.Array`` batches.

The functions, signatures and numerics mirror ``stable_datasets.transforms.ops._pixel`` (torch), so each op is written
once against either module. Per-sample parameters are NumPy arrays drawn before decode; nothing here branches on array
values, so every function can run under ``jax.jit``.

This module imports ``jax``; it is only imported when an op meets a ``jax.Array``.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from ._core import stateless_randn_jax, stateless_uniform_jax


def _is_float(x) -> bool:
    return jnp.issubdtype(x.dtype, jnp.floating)


def _bound(x) -> float:
    return 1.0 if _is_float(x) else 255.0


def _levels(x):
    return x if _is_float(x) else x.astype(jnp.float32)


def _cast(y, like):
    return y if _is_float(like) else y.astype(like.dtype)


def rows(arr, x, name=None, dtype=None):
    del name
    a = jnp.asarray(arr, dtype=dtype)
    return a.reshape(a.shape[0], *([1] * (x.ndim - 1)))


def select(on, new, old, name=None):
    return jnp.where(rows(on, old, name, jnp.bool_), new, old)


def take(x, idx):
    return x[jnp.asarray(idx)]


def put(x, idx, values, *, inplace: bool = False):
    del inplace
    return x.at[jnp.asarray(idx)].set(values.astype(x.dtype))


def copy(x):
    return x


def block_images(x, block_bytes) -> int:
    del block_bytes
    return len(x)


def lift(arr, like):
    del like
    return jnp.asarray(arr)


def fuses_randaugment(x) -> bool:
    del x
    return False


def _factor(f, x):
    return float(f) if np.ndim(f) == 0 else rows(f, x, dtype=jnp.float32)


def _gray(x):
    if x.shape[1] == 3:
        return (0.2989 * x[:, 0] + 0.587 * x[:, 1] + 0.114 * x[:, 2])[:, None]
    return x.mean(1, keepdims=True)


def _blend(a, b, ratio, bound):
    return jnp.clip(a * ratio + b * (1.0 - ratio), 0, bound)


def brightness(x, f):
    return _cast(jnp.clip(_levels(x) * _factor(f, x), 0, _bound(x)), x)


def contrast(x, f):
    xf = _levels(x)
    gray = _gray(xf)
    gray = gray if _is_float(x) else jnp.floor(gray)
    return _cast(_blend(xf, gray.mean((1, 2, 3), keepdims=True), _factor(f, x), _bound(x)), x)


def saturation(x, f):
    xf = _levels(x)
    gray = _gray(xf)
    gray = gray if _is_float(x) else jnp.floor(gray)
    return _cast(_blend(xf, gray, _factor(f, x), _bound(x)), x)


def sharpness(x, f):
    h, w = x.shape[2:]
    if h <= 2 or w <= 2:
        return x
    xf = _levels(x)
    tap, centre = 1.0 / 13.0, 5.0 / 13.0
    around = sum(xf[:, :, i : h - 2 + i, j : w - 2 + j] for i in range(3) for j in range(3))
    inner = xf[:, :, 1:-1, 1:-1]
    blur = tap * around + (centre - tap) * inner
    blur = blur if _is_float(x) else jnp.round(blur)
    out = xf.at[:, :, 1:-1, 1:-1].set(inner + (blur - inner) * (1.0 - _factor(f, x)))
    return _cast(jnp.clip(out, 0, _bound(x)), x)


def autocontrast(x):
    xf = _levels(x)
    lo, hi = xf.min((2, 3), keepdims=True), xf.max((2, 3), keepdims=True)
    flat = hi == lo
    scale = jnp.where(flat, 1.0, (hi - lo) * (1.0 / _bound(x)))
    return _cast(jnp.clip((xf - jnp.where(flat, 0.0, lo)) / scale, 0, _bound(x)), x)


def solarize(x, threshold: float):
    return jnp.where(x >= threshold * _bound(x), (1.0 - x) if _is_float(x) else (255 - x), x)


def posterize(x, bits: int):
    if _is_float(x):
        levels = 1 << bits
        return jnp.clip(jnp.floor(x * levels), 0, levels - 1) / levels
    return x if bits >= 8 else x & jnp.uint8(((1 << bits) - 1) << (8 - bits))


def equalize(x):
    b, c, h, w = x.shape
    flat = (x if not _is_float(x) else (x * 255.999).astype(jnp.uint8)).reshape(b * c, h * w).astype(jnp.int32)
    hist = jax.vmap(lambda v: jnp.bincount(v, length=256))(flat)
    cum = jnp.cumsum(hist, 1)
    step = (h * w - jnp.take_along_axis(hist, cum.argmax(1)[:, None], 1)) // 255
    lut = jnp.clip((cum[:, :-1] + step // 2) // jnp.maximum(step, 1), 0, 255)
    equalized = jnp.take_along_axis(jnp.pad(lut, ((0, 0), (1, 0))), flat, 1)
    out = jnp.where(step != 0, equalized, flat).reshape(b, c, h, w).astype(jnp.uint8)
    return out if not _is_float(x) else out.astype(x.dtype) / 255.0


def warp(x, matrix, interpolation="bilinear", fill=(0.0,), name=None, projective=False):
    del name, projective
    b, c, h, w = x.shape
    dt = x.dtype if x.dtype in (jnp.float32, jnp.float64) else jnp.float32
    ys = jnp.arange(h, dtype=dt) - (h - 1) / 2
    xs = jnp.arange(w, dtype=dt) - (w - 1) / 2
    base = jnp.stack((jnp.broadcast_to(xs, (h, w)), jnp.broadcast_to(ys[:, None], (h, w)), jnp.ones((h, w), dt)), -1)
    pts = jnp.einsum("hwk,bjk->bhwj", base, jnp.asarray(matrix, dt))
    sx = pts[..., 0] / pts[..., 2] + (w - 1) / 2
    sy = pts[..., 1] / pts[..., 2] + (h - 1) / 2
    img = _levels(x).astype(dt).reshape(b, c, h * w)

    def tap(ix, iy):
        inside = (ix >= 0) & (ix < w) & (iy >= 0) & (iy < h)
        at = (jnp.clip(iy, 0, h - 1) * w + jnp.clip(ix, 0, w - 1)).reshape(b, 1, h * w)
        got = jnp.take_along_axis(img, jnp.broadcast_to(at, (b, c, h * w)), 2).reshape(b, c, h, w)
        return got, inside[:, None]

    if interpolation == "nearest":
        got, inside = tap(jnp.round(sx).astype(jnp.int32), jnp.round(sy).astype(jnp.int32))
        out, cover = jnp.where(inside, got, 0.0), inside.astype(dt)
    else:
        x0, y0 = jnp.floor(sx), jnp.floor(sy)
        out, cover = 0.0, 0.0
        for dx, dy in ((0, 0), (1, 0), (0, 1), (1, 1)):
            weight = ((sx - x0) if dx else (1.0 - (sx - x0))) * ((sy - y0) if dy else (1.0 - (sy - y0)))
            got, inside = tap((x0 + dx).astype(jnp.int32), (y0 + dy).astype(jnp.int32))
            weight = weight[:, None] * inside
            out, cover = out + got * weight, cover + weight
    fill_t = jnp.asarray(fill, dt).reshape(1, -1, 1, 1) * _bound(x)
    out = jnp.where(cover < 0.5, fill_t, out) if interpolation == "nearest" else (out - fill_t) * cover + fill_t
    return out.astype(x.dtype) if _is_float(x) else jnp.clip(jnp.round(out), 0, 255).astype(x.dtype)


def erase(x, box, value, seed=None):
    b, c, h, w = x.shape
    bx = jnp.asarray(box)
    row = jnp.arange(h).reshape(1, h, 1)
    col = jnp.arange(w).reshape(1, 1, w)
    top, left = bx[:, 0].reshape(b, 1, 1), bx[:, 1].reshape(b, 1, 1)
    mask = (
        (row >= top)
        & (row < top + bx[:, 2].reshape(b, 1, 1))
        & (col >= left)
        & (col < left + bx[:, 3].reshape(b, 1, 1))
    )
    if value is None:
        noise = stateless_randn_jax(tuple(x.shape), jnp.asarray(seed), dtype=jnp.float32)
        new = noise if _is_float(x) else jnp.round(jnp.clip(noise, 0, 1) * 255)
    else:
        new = jnp.asarray(value, jnp.float32).reshape(1, -1, 1, 1) * _bound(x)
        new = new if _is_float(x) else jnp.round(new)
    return jnp.where(mask[:, None], new.astype(x.dtype), x)


def permute_channels(x, seed, on=None):
    b, c = x.shape[:2]
    order = jnp.argsort(stateless_uniform_jax((b, c), jnp.asarray(seed)), axis=1)
    if on is not None:
        order = jnp.where(jnp.asarray(on)[:, None], order, jnp.arange(c))
    return x[jnp.arange(b)[:, None], order]


def gaussian_noise(x, std, mean, seed, clip, scale_uint8):
    """``x + std * N(0, 1) + mean`` per sample, clipped to ``[0, 1]`` where applied when ``clip``. ``uint8`` is scaled to
    ``[0, 1]`` first when ``scale_uint8`` and cast to float otherwise."""
    y = x if _is_float(x) else x.astype(jnp.float32) / (255.0 if scale_uint8 else 1.0)
    sig = rows(std, y, dtype=y.dtype)
    out = y + stateless_randn_jax(y.shape, jnp.asarray(seed), dtype=y.dtype) * sig
    active = sig != 0
    if mean is not None:
        mu = rows(mean, y, dtype=y.dtype)
        out, active = out + mu, active | (mu != 0)
    return jnp.where(active, jnp.clip(out, 0, 1) if clip else out, y)
