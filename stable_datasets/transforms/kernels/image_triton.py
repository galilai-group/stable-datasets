"""Fused Triton kernels of the image augmentations: Gaussian noise, the pointwise colour ops of ``RandAugment`` and ``RandomChannelPermutation``.

``TRITON_INTERPRET=1`` runs the kernels on CPU tensors, which is how the CPU-only test suite checks them.

**Gaussian noise**: ``x + std * z + mean`` in one pass, with ``z`` hashed in registers. The stateless generator of :func:`stable_datasets.transforms.timeseries._stateless_randn` (Murmur3 finalizer over
``(seed, index)``, then Box-Muller) written as one Triton kernel. Reading the pixels, drawing the noise, adding it,
clipping and casting to float32 take one read and one write of the batch, where the torch version materialises
the noise through about 45 elementwise kernels. Each program owns a block of the ``half`` Box-Muller pairs of one sample
and writes both outputs of every pair (``r cos(theta)`` at ``j`` and ``r sin(theta)`` at ``j + half``), so no hash or
transcendental is evaluated twice. The values are those of the torch generator up to float32 rounding of
``log`` / ``cos`` / ``sin``; a sample's noise depends on its seed alone, so resumed and re-batched runs reproduce it.

**Colour ops**: brightness, saturation, contrast, posterize and solarize of a batch whose images each drew one of them, in
one launch (plus one for the contrast means), where torch spends about 40 small kernels. The arithmetic is torch's,
operation by operation with floating-point contraction off, so the result is the same as the torch ops'.

**Channel permutation**: the permutation of an image is the stable argsort of ``(B, C)`` hashes of its seed; the kernel
hashes the channels in registers, ranks them with a small compare matrix and copies each output channel plane from the
channel of that rank, so a batch is one launch that reads and writes each pixel once.
"""

from __future__ import annotations

import functools
import math

from .volume_triton import _interpreting, triton_usable


_SALT = 0x7F4A7C15
_BLOCK = 1024
_PERMUTE_BLOCK = 2048


def usable(x) -> bool:
    """Whether the kernels take ``x``: ``uint8`` or ``float32`` pixels on a Triton-capable device."""
    import torch

    return x.dtype in (torch.uint8, torch.float32) and triton_usable(x.device)


@functools.cache
def _kernel(interpret: bool):
    """The noise kernel; cached on ``interpret`` because ``triton.jit`` decides at decoration time (see ``volume_triton``)."""
    import triton
    import triton.language as tl

    @triton.jit
    def gaussian_noise_kernel(
        x, out, seed, std, mean, n, half,
        UNIT: tl.constexpr, HAS_MEAN: tl.constexpr, CLIP: tl.constexpr, BLOCK: tl.constexpr,
    ):  # fmt: skip
        k = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        b = tl.program_id(1)
        row = b.to(tl.int64) * n

        sd = tl.load(seed + b)
        s1 = (sd & 0xFFFFFFFF).to(tl.uint32)
        s2 = ((sd + 0x7F4A7C15) & 0xFFFFFFFF).to(tl.uint32)
        sig = tl.load(std + b)
        mu = tl.load(mean + b) if HAS_MEAN else 0.0

        ku = k.to(tl.uint32)
        m1 = tl.full([BLOCK], 0x85EBCA6B, tl.uint32)
        m2 = tl.full([BLOCK], 0xC2B2AE35, tl.uint32)
        gold = tl.full([BLOCK], 0x9E3779B1, tl.uint32)

        h = s1 ^ (ku * gold)
        h = (h ^ (h >> 16)) * m1
        h = (h ^ (h >> 13)) * m2
        h = h ^ (h >> 16)
        g = s2 ^ ((k + half).to(tl.uint32) * m1)
        g = (g ^ (g >> 16)) * m1
        g = (g ^ (g >> 13)) * m2
        g = g ^ (g >> 16)

        u1 = (h.to(tl.float32) + 0.5) * (1.0 / 4294967296.0)
        theta = ((g.to(tl.float32) + 0.5) * (1.0 / 4294967296.0)) * (2.0 * math.pi)
        r = tl.sqrt_rn(-2.0 * tl.log(u1))
        z0 = r * tl.cos(theta)
        z1 = r * tl.sin(theta)

        active = (sig != 0.0) | (mu != 0.0)
        for part in tl.static_range(2):
            j = k + part * half
            ok = (k < half) & (j < n)
            v = tl.load(x + row + j, mask=ok, other=0)
            y = tl.math.div_rn(v.to(tl.float32), 255.0) if UNIT else v.to(tl.float32)
            res = y + (z1 if part else z0) * sig
            if HAS_MEAN:
                res = res + mu
            if CLIP:
                res = tl.where(active, tl.minimum(tl.maximum(res, 0.0), 1.0), y)
            tl.store(out + row + j, res, mask=ok)

    return gaussian_noise_kernel


def gaussian_noise(x, seed, std, mean, clip: bool, unit: bool):
    """``x + std * z + mean`` (clipped to ``[0, 1]`` where a sample's noise is active when ``clip``) as float32.

    ``x`` is ``(B, ...)`` ``uint8`` or ``float32``; ``seed`` is ``(B,)`` int64, ``std`` and ``mean`` (or ``None``) are
    ``(B,)`` float32 on the same device. With ``unit``, ``uint8`` pixels are first divided by 255 (as ``x / 255``) so
    ``std`` is a fraction of the full range. A sample with ``std == 0`` and ``mean == 0`` keeps its pixels."""
    import torch

    x = x.contiguous()
    b, n = x.shape[0], x[0].numel()
    out = torch.empty(x.shape, dtype=torch.float32, device=x.device)
    half = (n + 1) // 2
    grid = (-(-half // _BLOCK), b)
    _kernel(_interpreting())[grid](
        x, out, seed, std, std if mean is None else mean, n, half,
        UNIT=unit and x.dtype == torch.uint8, HAS_MEAN=mean is not None, CLIP=clip, BLOCK=_BLOCK,
    )  # fmt: skip
    return out


@functools.cache
def _color_kernels(interpret: bool):
    """``(gray_mean, color)``; cached on ``interpret`` for the reason given at :func:`_kernel`."""
    import triton
    import triton.language as tl

    @triton.jit
    def gray_mean_kernel(x, mean, hw, UINT8: tl.constexpr, BLOCK: tl.constexpr):
        b = tl.program_id(0)
        base = b.to(tl.int64) * 3 * hw
        acc = tl.full([BLOCK], 0.0, tl.float32)
        for start in range(0, hw, BLOCK):
            p = start + tl.arange(0, BLOCK)
            ok = p < hw
            r = tl.load(x + base + p, mask=ok, other=0).to(tl.float32)
            g = tl.load(x + base + hw + p, mask=ok, other=0).to(tl.float32)
            bl = tl.load(x + base + 2 * hw + p, mask=ok, other=0).to(tl.float32)
            gray = 0.2989 * r + 0.587 * g + 0.114 * bl
            if UINT8:
                gray = tl.floor(gray)
            acc += tl.where(ok, gray, 0.0)
        tl.store(mean + b, tl.math.div_rn(tl.sum(acc, 0), hw * 1.0))

    @triton.jit
    def color_kernel(
        x, out, meta, mean, hw, levels, mask, threshold,
        UINT8: tl.constexpr, BLOCK: tl.constexpr,
    ):  # fmt: skip
        p = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        b = tl.program_id(1)
        ok = p < hw
        base = b.to(tl.int64) * 3 * hw
        code = tl.load(meta + 2 * b)
        f = tl.load(meta + 2 * b + 1)
        m = tl.load(mean + b)
        r = tl.load(x + base + p, mask=ok, other=0).to(tl.float32)
        g = tl.load(x + base + hw + p, mask=ok, other=0).to(tl.float32)
        bl = tl.load(x + base + 2 * hw + p, mask=ok, other=0).to(tl.float32)
        gray = 0.2989 * r + 0.587 * g + 0.114 * bl
        if UINT8:
            gray = tl.floor(gray)
        target = tl.where(code == 1.0, gray, tl.where(code == 2.0, m, 0.0))
        bound = 255.0 if UINT8 else 1.0
        for c in tl.static_range(3):
            v = tl.load(x + base + c * hw + p, mask=ok, other=0)
            y = v.to(tl.float32)
            blend = tl.minimum(tl.maximum(y * f + target * (1.0 - f), 0.0), bound)
            if UINT8:
                post = (v.to(tl.int32) & mask).to(tl.float32)
                sol = tl.where(y >= threshold * bound, 255.0 - y, y)
            else:
                post = tl.minimum(tl.maximum(tl.floor(y * levels), 0.0), levels - 1.0) / levels
                sol = tl.where(y >= threshold * bound, 1.0 - y, y)
            res = tl.where(code < 2.5, blend, tl.where(code < 3.5, post, sol))
            tl.store(out + base + c * hw + p, res.to(out.dtype.element_ty), mask=ok)

    return gray_mean_kernel, color_kernel


def color_ops(x, meta, contrast: tuple[int, int], bits: int, threshold: float):
    """Apply to image ``i`` of ``x`` (``(B, 3, H, W)``, ``uint8`` or ``float32``) the op ``meta[i]`` names.

    ``meta`` is a ``(B, 2)`` float32 device tensor of ``(code, factor)``: code 0 brightness, 1 saturation, 2 contrast
    (each by ``factor``), 3 posterize to ``bits`` bits, 4 solarize at ``threshold`` of the full range. The images
    ``contrast[0]:contrast[1]`` are the ones with code 2, so their grayscale means are computed alone."""
    import torch

    x = x.contiguous()
    b, hw = x.shape[0], x.shape[2] * x.shape[3]
    uint8 = x.dtype == torch.uint8
    mean_kernel, color_kernel = _color_kernels(_interpreting())
    mean = torch.empty(b, dtype=torch.float32, device=x.device)
    lo, hi = contrast
    if hi > lo:
        mean_kernel[(hi - lo,)](x[lo:hi], mean[lo:hi], hw, UINT8=uint8, BLOCK=_BLOCK, enable_fp_fusion=False)
    out = torch.empty_like(x)
    color_kernel[(-(-hw // _BLOCK), b)](
        x, out, meta, mean, hw, float(1 << bits), ((1 << bits) - 1) << (8 - bits) if bits < 8 else 255, threshold,
        UINT8=uint8, BLOCK=_BLOCK, enable_fp_fusion=False,
    )  # fmt: skip
    return out


@functools.cache
def _permute_kernel(interpret: bool):
    """The channel permutation kernel; cached on ``interpret`` for the reason given at :func:`_kernel`."""
    import triton
    import triton.language as tl

    @triton.jit
    def permute_kernel(
        x, out, seed, on, hw,
        C: tl.constexpr, CP: tl.constexpr, HAS_ON: tl.constexpr, BLOCK: tl.constexpr,
    ):  # fmt: skip
        p = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        b = tl.program_id(1)
        ok = p < hw
        base = b.to(tl.int64) * C * hw
        sd = tl.load(seed + b)
        s1 = (sd & 0xFFFFFFFF).to(tl.uint32)

        j = tl.arange(0, CP)
        m1 = tl.full([CP], 0x85EBCA6B, tl.uint32)
        m2 = tl.full([CP], 0xC2B2AE35, tl.uint32)
        gold = tl.full([CP], 0x9E3779B1, tl.uint32)
        h = s1 ^ (j.to(tl.uint32) * gold)
        h = (h ^ (h >> 16)) * m1
        h = (h ^ (h >> 13)) * m2
        h = h ^ (h >> 16)
        u = tl.where(j < C, (h.to(tl.float32) + 0.5) * (1.0 / 4294967296.0), 2.0)
        first = (u[None, :] < u[:, None]) | ((u[None, :] == u[:, None]) & (j[None, :] < j[:, None]))
        rank = tl.sum(first.to(tl.int32), 1)
        for oc in tl.static_range(C):
            src = tl.sum(tl.where((rank == oc) & (j < C), j, 0), 0)
            if HAS_ON:
                src = tl.where(tl.load(on + b) != 0, src, oc)
            v = tl.load(x + base + src * hw + p, mask=ok)
            tl.store(out + base + oc * hw + p, v, mask=ok)

    return permute_kernel


def permute_channels(x, seed, on):
    """Reorder the channels of image ``i`` of ``x`` (``(B, C, H, W)``, ``C <= 16``) by the stable argsort of the stateless
    uniform hashes of ``seed[i]`` (``(B,)`` int64), where ``on[i]`` is set (every image when ``on`` is ``None``)."""
    x = x.contiguous()
    b, c, h, w = x.shape
    out = x.new_empty(x.shape)
    permute = _permute_kernel(_interpreting())
    permute[(-(-h * w // _PERMUTE_BLOCK), b)](
        x, out, seed, x if on is None else on, h * w,
        C=c, CP=max(2, 1 << (c - 1).bit_length()), HAS_ON=on is not None, BLOCK=_PERMUTE_BLOCK,
    )  # fmt: skip
    return out
