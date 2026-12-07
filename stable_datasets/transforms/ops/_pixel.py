"""Torch kernels of the image augmentations, on batched ``(B, C, H, W)`` tensors on any device.

``kernels.jax.augment`` has the same functions with the same signatures, so each op in :mod:`.augment` is written once
against either module. Per-sample parameters arrive as NumPy arrays drawn before decode; ``rows`` / ``device_param``
move them to the device, reusing a staged copy when a batch stager provided one.

Pixels are ``uint8`` (levels ``0..255``) or floating point (``[0, 1]``) and keep their dtype. As in
``torchvision.transforms.v2.functional``, integer results are truncated by the dtype cast, resampling rounds, and
float images are binned to 8 bits for equalization.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from .base import _broadcast_batch_param, device_param


def _bound(x) -> float:
    return 1.0 if x.is_floating_point() else 255.0


def _levels(x):
    """``x`` as floats in its own scale (``uint8`` stays ``0..255``)."""
    return x if x.is_floating_point() else x.float()


def _cast(y, like):
    return y if like.is_floating_point() else y.to(like.dtype)


def rows(arr, x, name: str | None = None, dtype=None):
    """A per-sample ``(B,)`` array as a ``(B, 1, 1, 1)`` tensor on ``x``'s device."""
    return _broadcast_batch_param(np.asarray(arr), x.ndim, device=x.device, dtype=dtype, name=name)


def select(on, new, old, name: str | None = "on"):
    """``new`` for the samples with ``on`` set, ``old`` for the rest."""
    return torch.where(rows(on, old, name, torch.bool), new, old)


def take(x, idx):
    return x.index_select(0, device_param(None, idx, device=x.device, dtype=torch.long))


def put(x, idx, values):
    return x.index_copy(0, device_param(None, idx, device=x.device, dtype=torch.long), values.to(x.dtype))


def _factor(f, x):
    return float(f) if np.ndim(f) == 0 else rows(f, x, dtype=torch.float32)


def _gray(x):
    if x.shape[1] == 3:
        r, g, b = x.unbind(1)
        return (0.2989 * r + 0.587 * g + 0.114 * b).unsqueeze(1)
    return x.mean(1, keepdim=True)


def _blend(a, b, ratio, bound):
    return (a * ratio + b * (1.0 - ratio)).clamp(0, bound)


def brightness(x, f):
    return _cast((_levels(x) * _factor(f, x)).clamp(0, _bound(x)), x)


def contrast(x, f):
    xf = _levels(x)
    gray = _gray(xf)
    gray = gray if x.is_floating_point() else gray.floor()
    return _cast(_blend(xf, gray.mean((1, 2, 3), keepdim=True), _factor(f, x), _bound(x)), x)


def saturation(x, f):
    xf = _levels(x)
    gray = _gray(xf)
    gray = gray if x.is_floating_point() else gray.floor()
    return _cast(_blend(xf, gray, _factor(f, x), _bound(x)), x)


def sharpness(x, f):
    """Blend with the 3x3 ``[[1, 1, 1], [1, 5, 1], [1, 1, 1]] / 13`` blur; the one-pixel border keeps its value."""
    c, h, w = x.shape[1:]
    if h <= 2 or w <= 2:
        return x
    xf = _levels(x)
    tap, centre = 1.0 / 13.0, 5.0 / 13.0
    kernel = torch.full((3, 3), tap, dtype=xf.dtype, device=x.device)
    kernel[1, 1] = centre
    blur = F.conv2d(xf, kernel.expand(c, 1, 3, 3), groups=c)
    blur = blur if x.is_floating_point() else blur.round()
    inner = xf[..., 1:-1, 1:-1]
    out = xf.clone()
    out[..., 1:-1, 1:-1] = inner + (blur - inner) * (1.0 - _factor(f, x))
    return _cast(out.clamp(0, _bound(x)), x)


def autocontrast(x):
    """Stretch each channel of each image to the full range; a constant channel is left as it is."""
    xf = _levels(x)
    lo, hi = xf.amin((2, 3), keepdim=True), xf.amax((2, 3), keepdim=True)
    flat = hi == lo
    scale = torch.where(flat, torch.ones_like(hi), (hi - lo) * (1.0 / _bound(x)))
    return _cast(((xf - torch.where(flat, torch.zeros_like(lo), lo)) / scale).clamp(0, _bound(x)), x)


def solarize(x, threshold: float):
    """Invert the pixels at or above ``threshold``, a fraction of the full range."""
    return torch.where(x >= threshold * _bound(x), (1.0 - x) if x.is_floating_point() else (255 - x), x)


def posterize(x, bits: int):
    """Keep the ``bits`` most significant bits of each pixel."""
    if x.is_floating_point():
        levels = 1 << bits
        return (x * levels).floor().clamp(0, levels - 1) / levels
    return x if bits >= 8 else x & (((1 << bits) - 1) << (8 - bits))


def equalize(x):
    """Histogram equalization of every channel of every image, with PIL's lookup table."""
    b, c, h, w = x.shape
    flat = (x if not x.is_floating_point() else (x * 255.999).to(torch.uint8)).reshape(b * c, h * w).long()
    hist = torch.zeros(b * c, 256, dtype=torch.long, device=x.device).scatter_add_(1, flat, torch.ones_like(flat))
    cum = hist.cumsum(1)
    step = (h * w - hist.gather(1, cum.argmax(1, keepdim=True))) // 255
    lut = ((cum[:, :-1] + step // 2) // step.clamp(min=1)).clamp(0, 255)
    equalized = F.pad(lut, (1, 0)).gather(1, flat)
    out = torch.where(step != 0, equalized, flat).reshape(b, c, h, w).to(torch.uint8)
    return out if not x.is_floating_point() else out.to(x.dtype) / 255.0


def warp(x, matrix, interpolation: str = "bilinear", fill=(0.0,), name: str | None = "matrix"):
    """Resample every image through its ``(3, 3)`` ``matrix``, which maps output pixel coordinates to input ones.

    Coordinates are pixel-centre units with the origin at the image centre. Pixels sampled from outside the image take
    ``fill`` (a fraction of full range, one value or one per channel), blended in by coverage when bilinear.
    """
    b, c, h, w = x.shape
    dt = x.dtype if x.dtype in (torch.float32, torch.float64) else torch.float32
    dev = x.device
    ys = torch.arange(h, device=dev, dtype=dt) - (h - 1) / 2
    xs = torch.arange(w, device=dev, dtype=dt) - (w - 1) / 2
    base = torch.stack((xs.expand(h, w), ys[:, None].expand(h, w), torch.ones(h, w, device=dev, dtype=dt)), -1)
    pts = base.reshape(1, h * w, 3) @ device_param(name, matrix, device=dev, dtype=dt).transpose(1, 2)
    scale = torch.tensor((w / 2, h / 2), device=dev, dtype=dt)
    grid = (pts[..., :2] / pts[..., 2:] / scale).reshape(b, h, w, 2)
    img = torch.cat((_levels(x).to(dt), torch.ones(b, 1, h, w, device=dev, dtype=dt)), 1)
    out = F.grid_sample(img, grid, mode=interpolation, padding_mode="zeros", align_corners=False)
    out, cover = out[:, :-1], out[:, -1:]
    fill_t = torch.tensor(fill, device=dev, dtype=dt).view(1, -1, 1, 1) * _bound(x)
    out = torch.where(cover < 0.5, fill_t, out) if interpolation == "nearest" else (out - fill_t) * cover + fill_t
    if x.is_floating_point():
        return out.to(x.dtype)
    return out.round().clamp(0, 255).to(x.dtype)


def erase(x, box, value, seed=None):
    """Replace the ``(top, left, height, width)`` ``box`` of every image by ``value``: a fraction of full range, one per
    channel or one for all, or ``None`` for standard-normal noise drawn from the per-sample ``seed``."""
    from ..timeseries import _stateless_randn

    b, c, h, w = x.shape
    bx = device_param("box", box, device=x.device, dtype=torch.long)
    row = torch.arange(h, device=x.device).view(1, h, 1)
    col = torch.arange(w, device=x.device).view(1, 1, w)
    top, left = bx[:, 0].view(b, 1, 1), bx[:, 1].view(b, 1, 1)
    mask = (row >= top) & (row < top + bx[:, 2].view(b, 1, 1)) & (col >= left) & (col < left + bx[:, 3].view(b, 1, 1))
    if value is None:
        noise = _stateless_randn(
            tuple(x.shape),
            device_param("seed", seed, device=x.device, dtype=torch.long),
            device=x.device,
            dtype=torch.float32,
        )
        new = noise if x.is_floating_point() else (noise.clamp(0, 1) * 255).round()
    else:
        new = torch.tensor(value, device=x.device, dtype=torch.float32).view(1, -1, 1, 1) * _bound(x)
        new = new if x.is_floating_point() else new.round()
    return torch.where(mask.unsqueeze(1), new.to(x.dtype), x)


def permute_channels(x, seed):
    """Reorder the channels of every image by a random permutation derived from its ``seed``."""
    from ..timeseries import _stateless_uniform

    b, c, h, w = x.shape
    u = _stateless_uniform(
        (b, c), device_param("seed", seed, device=x.device, dtype=torch.long), device=x.device, dtype=torch.float32
    )
    return x.gather(1, u.argsort(1).view(b, c, 1, 1).expand(b, c, h, w))
