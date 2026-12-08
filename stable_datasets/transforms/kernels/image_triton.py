"""Fused Triton kernels of the image augmentations: Gaussian noise, ``RandAugment``, ``RandomChannelPermutation`` and the
affine / projective warps.

``TRITON_INTERPRET=1`` runs the kernels on CPU tensors, which is how the CPU-only test suite checks them.

**Gaussian noise**: ``x + std * z + mean`` in one pass, with ``z`` hashed in registers. The stateless generator of :func:`stable_datasets.transforms.timeseries._stateless_randn` (Murmur3 finalizer over
``(seed, index)``, then Box-Muller) written as one Triton kernel. Reading the pixels, drawing the noise, adding it,
clipping and casting to float32 take one read and one write of the batch, where the torch version materialises
the noise through about 45 elementwise kernels. Each program owns a block of the ``half`` Box-Muller pairs of one sample
and writes both outputs of every pair (``r cos(theta)`` at ``j`` and ``r sin(theta)`` at ``j + half``), so no hash or
transcendental is evaluated twice. The values are those of the torch generator up to float32 rounding of
``log`` / ``cos`` / ``sin``; a sample's noise depends on its seed alone, so resumed and re-batched runs reproduce it.

**RandAugment**: every image of the batch draws one op per round, and a round is two launches whatever mix of ops the
batch holds (the torch version sorts the images by op and spends about 70 launches per round on gathers, per-op
passes and scatters). A statistics kernel computes what the batch's ops need from a whole image (the grayscale mean
of contrast, the channel extremes of autocontrast, the lookup table of equalize; programs of the other images return at
once), then one kernel writes every output pixel as its image's op says: the resample of the five geometric ops (an
affine gather, nearest or bilinear with a fill), the colour ops, the 3x3 sharpness stencil, autocontrast, equalize
or a copy. Rounds ping-pong between two buffers, and one ``(B, rounds, 8)`` float32 ``meta`` tensor carries every
image's op id, factor and 2x3 matrix for all rounds. The arithmetic is torch's, operation by operation, with
floating-point contraction off; the resample computes its source coordinates directly, so it can differ from
``grid_sample`` by a float32 rounding. The statistics loops have a trip count fixed at compile time, so a new image size
compiles once (Triton's interpreter cannot take a loop bound from a runtime kernel argument on every version).

**Warp**: ``RandomRotation`` / ``RandomAffine`` / ``RandomPerspective`` in one kernel that reads the source taps once and
writes each output pixel once. It computes the source coordinate of every output pixel from its ``(3, 3)`` matrix, samples
(bilinear taps or the nearest pixel, zeros outside), blends the fill in by coverage and casts to the image dtype, where the
torch version spends an ``affine_grid``, two ``grid_sample`` (pixels, then a ``ones`` image for coverage), a lerp and a cast.
Strided inputs are read in place, ``uint8`` / ``float16`` / ``bfloat16`` / ``float32`` keep their dtype, and the fill is
one value or one per channel. Like the ``RandAugment`` resample, it computes the coordinates directly, so it can differ from
``grid_sample`` by a float32 rounding (a nearest-neighbour tie rounding the other way).

**Channel permutation**: the permutation of an image is the stable argsort of ``(B, C)`` hashes of its seed; the kernel
hashes the channels in registers, ranks them with a small compare matrix and copies each output channel plane from the
channel of that rank, so a batch is one launch that reads and writes each pixel once.
"""

from __future__ import annotations

import functools
import math

import numpy as np

from .volume_triton import _interpreting, triton_usable


_SALT = 0x7F4A7C15
_BLOCK = 1024
_STATS_BLOCK = 2048
_APPLY_BLOCK = 512
_PERMUTE_BLOCK = 2048
_WARP_BLOCK = 512


def usable(x, dtypes=("uint8", "float32")) -> bool:
    """Whether the kernels take ``x``: pixels of one of the named ``dtypes`` on a Triton-capable device."""
    return str(x.dtype).removeprefix("torch.") in dtypes and triton_usable(x.device)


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


_RANDAUGMENT_STATS = (
    8,
    12,
    13,
)  # contrast, autocontrast, equalize: the ops that read a whole image before writing a pixel


@functools.cache
def _randaugment_kernels(interpret: bool):
    """``(stats, apply)``; cached on ``interpret`` for the reason given at :func:`_kernel`."""
    import triton
    import triton.language as tl

    @triton.jit
    def stats_kernel(
        x, meta, lut, st, r, rounds, hw,
        NIT: tl.constexpr, C: tl.constexpr, UINT8: tl.constexpr, BLOCK: tl.constexpr,
    ):  # fmt: skip
        b = tl.program_id(0)
        ch = tl.program_id(1)
        op = tl.load(meta + (b * rounds + r) * 8).to(tl.int32)
        plane = b * C + ch
        base = plane.to(tl.int64) * hw
        ar = tl.arange(0, BLOCK)
        bound = 255.0 if UINT8 else 1.0
        if op == 13:
            hist = tl.full([256], 0, tl.int32)
            for it in range(NIT):
                hp = it * BLOCK + ar
                hok = hp < hw
                hv = tl.load(x + base + hp, mask=hok, other=0)
                hlvl = hv.to(tl.int32) if UINT8 else (hv * 255.999).to(tl.int32)
                hist += tl.histogram(hlvl, 256, mask=hok)
            idx = tl.arange(0, 256)
            cum = tl.cumsum(hist, 0)
            last = tl.max(tl.where(hist > 0, idx, 0), 0)
            top = tl.sum(tl.where(idx == last, hist, 0), 0)
            step = (hw - top) // 255
            level = tl.minimum(tl.maximum(((cum - hist) + step // 2) // tl.maximum(step, 1), 0), 255)
            tl.store(lut + plane * 256 + idx, tl.where(step != 0, level, idx))
        elif op == 12:
            lo = tl.full([BLOCK], 3.0e38, tl.float32)
            hi = tl.full([BLOCK], -3.0e38, tl.float32)
            for ai in range(NIT):
                ap = ai * BLOCK + ar
                aok = ap < hw
                av = tl.load(x + base + ap, mask=aok, other=0).to(tl.float32)
                lo = tl.minimum(lo, tl.where(aok, av, 3.0e38))
                hi = tl.maximum(hi, tl.where(aok, av, -3.0e38))
            lo_s = tl.min(lo, 0)
            its = tl.max(hi, 0)
            flat = its == lo_s
            tl.store(st + plane * 2, tl.where(flat, 0.0, lo_s))
            tl.store(st + plane * 2 + 1, tl.where(flat, 1.0, (its - lo_s) * (1.0 / bound)))
        elif op == 8:
            if ch == 0:
                acc = tl.full([BLOCK], 0.0, tl.float32)
                for ci in range(NIT):
                    cp = ci * BLOCK + ar
                    cok = cp < hw
                    g0 = tl.load(x + base + cp, mask=cok, other=0).to(tl.float32)
                    gray = g0
                    if C == 3:
                        g1 = tl.load(x + base + hw + cp, mask=cok, other=0).to(tl.float32)
                        g2 = tl.load(x + base + 2 * hw + cp, mask=cok, other=0).to(tl.float32)
                        gray = 0.2989 * g0 + 0.587 * g1 + 0.114 * g2
                    if UINT8:
                        gray = tl.floor(gray)
                    acc += tl.where(cok, gray, 0.0)
                tl.store(st + plane * 2, tl.math.div_rn(tl.sum(acc, 0), hw * 1.0))

    @triton.jit
    def apply_kernel(
        x, out, meta, lut, st, r, rounds, H, W, levels, keep, threshold, f0, f1, f2,
        C: tl.constexpr, UINT8: tl.constexpr, NEAREST: tl.constexpr, BLOCK: tl.constexpr,
    ):  # fmt: skip
        hw = H * W
        p = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        b = tl.program_id(1)
        ok = p < hw
        base = b.to(tl.int64) * C * hw
        mb = meta + (b * rounds + r) * 8
        op = tl.load(mb).to(tl.int32)
        f = tl.load(mb + 1)
        bound = 255.0 if UINT8 else 1.0
        row = p // W
        col = p - row * W
        if op == 0:
            for c in tl.static_range(C):
                tl.store(out + base + c * hw + p, tl.load(x + base + c * hw + p, mask=ok), mask=ok)
        elif (op >= 1) & (op <= 5):
            half_w = (W - 1) * 0.5
            half_h = (H - 1) * 0.5
            xo = col.to(tl.float32) - half_w
            yo = row.to(tl.float32) - half_h
            ix = tl.load(mb + 2) * xo + tl.load(mb + 3) * yo + (tl.load(mb + 4) + half_w)
            iy = tl.load(mb + 5) * xo + tl.load(mb + 6) * yo + (tl.load(mb + 7) + half_h)
            fx = tl.floor(ix)
            fy = tl.floor(iy)
            dx = ix - fx
            dy = iy - fy
            if NEAREST:
                odd_x = fx - 2.0 * tl.floor(fx * 0.5) == 1.0
                odd_y = fy - 2.0 * tl.floor(fy * 0.5) == 1.0
                xi = tl.where((dx > 0.5) | ((dx == 0.5) & odd_x), fx + 1.0, fx).to(tl.int32)
                yi = tl.where((dy > 0.5) | ((dy == 0.5) & odd_y), fy + 1.0, fy).to(tl.int32)
                inside = ok & (xi >= 0) & (xi < W) & (yi >= 0) & (yi < H)
            else:
                x0 = fx.to(tl.int32)
                y0 = fy.to(tl.int32)
                has_x0 = (x0 >= 0) & (x0 < W)
                has_x1 = (x0 >= -1) & (x0 < W - 1)
                has_y0 = (y0 >= 0) & (y0 < H)
                has_y1 = (y0 >= -1) & (y0 < H - 1)
                in00 = ok & has_x0 & has_y0
                in01 = ok & has_x1 & has_y0
                in10 = ok & has_x0 & has_y1
                in11 = ok & has_x1 & has_y1
                w00 = (1.0 - dx) * (1.0 - dy)
                w01 = dx * (1.0 - dy)
                w10 = (1.0 - dx) * dy
                w11 = dx * dy
                cover = tl.where(in00, w00, 0.0) + tl.where(in01, w01, 0.0) + tl.where(in10, w10, 0.0)
                cover = cover + tl.where(in11, w11, 0.0)
            for c in tl.static_range(C):
                fill = f0 if c == 0 else (f1 if c == 1 else f2)
                src = x + base + c * hw
                if NEAREST:
                    near = tl.load(src + yi * W + xi, mask=inside, other=0).to(tl.float32)
                    warped = tl.where(inside, near, fill)
                else:
                    v00 = tl.load(src + y0 * W + x0, mask=in00, other=0).to(tl.float32)
                    v01 = tl.load(src + y0 * W + x0 + 1, mask=in01, other=0).to(tl.float32)
                    v10 = tl.load(src + (y0 + 1) * W + x0, mask=in10, other=0).to(tl.float32)
                    v11 = tl.load(src + (y0 + 1) * W + x0 + 1, mask=in11, other=0).to(tl.float32)
                    mix = v00 * w00 + v01 * w01 + v10 * w10 + v11 * w11
                    away = mix - fill
                    warped = tl.where(cover < 0.5, fill + cover * away, mix - away * (1.0 - cover))
                if UINT8:
                    warped = tl.minimum(tl.maximum((warped + 12582912.0) - 12582912.0, 0.0), 255.0)
                tl.store(out + base + c * hw + p, warped.to(out.dtype.element_ty), mask=ok)
        elif op == 9:
            interior = ok & (row >= 1) & (row < H - 1) & (col >= 1) & (col < W - 1)
            for c in tl.static_range(C):
                chan = x + base + c * hw
                centre = tl.load(chan + p, mask=ok, other=0).to(tl.float32)
                total = centre * 0.0
                for step in tl.static_range(-1, 2):
                    line = tl.load(chan + p + step * W - 1, mask=interior, other=0).to(tl.float32)
                    line = line + tl.load(chan + p + step * W, mask=interior, other=0).to(tl.float32)
                    line = line + tl.load(chan + p + step * W + 1, mask=interior, other=0).to(tl.float32)
                    total = total + line
                blur = (total + centre * 4.0) * (1.0 / 13.0)
                if UINT8:
                    blur = (blur + 12582912.0) - 12582912.0
                diff = centre - blur
                sharp = tl.where(f < 0.5, blur + f * diff, centre - diff * (1.0 - f))
                sharp = tl.where(interior, tl.minimum(tl.maximum(sharp, 0.0), bound), centre)
                tl.store(out + base + c * hw + p, sharp.to(out.dtype.element_ty), mask=ok)
        elif op == 12:
            for c in tl.static_range(C):
                low = tl.load(st + (b * C + c) * 2)
                scale = tl.load(st + (b * C + c) * 2 + 1)
                pix = tl.load(x + base + c * hw + p, mask=ok, other=0).to(tl.float32)
                stretched = tl.minimum(tl.maximum(tl.math.div_rn(pix - low, scale), 0.0), bound)
                tl.store(out + base + c * hw + p, stretched.to(out.dtype.element_ty), mask=ok)
        elif op == 13:
            for c in tl.static_range(C):
                raw = tl.load(x + base + c * hw + p, mask=ok, other=0)
                level = raw.to(tl.int32) if UINT8 else (raw * 255.999).to(tl.int32)
                mapped = tl.load(lut + (b * C + c) * 256 + level, mask=ok, other=0)
                if UINT8:
                    tl.store(out + base + c * hw + p, mapped.to(out.dtype.element_ty), mask=ok)
                else:
                    tl.store(out + base + c * hw + p, tl.math.div_rn(mapped.to(tl.float32), 255.0), mask=ok)
        else:
            red = tl.load(x + base + p, mask=ok, other=0).to(tl.float32)
            gray = red
            if C == 3:
                green = tl.load(x + base + hw + p, mask=ok, other=0).to(tl.float32)
                blue = tl.load(x + base + 2 * hw + p, mask=ok, other=0).to(tl.float32)
                gray = 0.2989 * red + 0.587 * green + 0.114 * blue
            if UINT8:
                gray = tl.floor(gray)
            target = tl.where(op == 7, gray, tl.where(op == 8, tl.load(st + b * C * 2), 0.0))
            for c in tl.static_range(C):
                val = tl.load(x + base + c * hw + p, mask=ok, other=0)
                y = val.to(tl.float32)
                blend = tl.minimum(tl.maximum(y * f + target * (1.0 - f), 0.0), bound)
                if UINT8:
                    post = (val.to(tl.int32) & keep).to(tl.float32)
                    sol = tl.where(y >= threshold * bound, 255.0 - y, y)
                else:
                    post = tl.minimum(tl.maximum(tl.floor(y * levels), 0.0), levels - 1.0) / levels
                    sol = tl.where(y >= threshold * bound, 1.0 - y, y)
                colour = tl.where(op <= 8, blend, tl.where(op == 10, post, sol))
                tl.store(out + base + c * hw + p, colour.to(out.dtype.element_ty), mask=ok)

    return stats_kernel, apply_kernel


def randaugment(x, meta, ops, interpolation: str, fill, bits: int, threshold: float):
    """``RandAugment`` of ``x`` (``(B, C, H, W)`` ``uint8`` or ``float32``, ``C`` 1 or 3): image ``i`` of round ``r`` gets
    the op ``meta[i, r]`` names, as ``len(meta[0])`` rounds of two launches each.

    ``meta`` is a ``(B, rounds, 8)`` float32 device tensor of ``(op, factor, a, b, c, d, e, f)``: ``op`` the id of
    :data:`stable_datasets.transforms.ops.randaugment._OPS` (0 identity, 1 to 5 geometric, 6 brightness, 7 saturation,
    8 contrast, 9 sharpness, 10 posterize to ``bits`` bits, 11 solarize at ``threshold`` of the full range, 12
    autocontrast, 13 equalize), ``factor`` the ``1 +/- strength`` of the four factor ops and ``(a, b, c; d, e, f)`` the
    matrix from output to input pixel coordinates (centre origin, pixel-centre units) of the geometric ones. ``ops`` is
    the host copy of ``meta[..., 0]``; ``fill`` is a fraction of the full range per channel (one value for all)."""
    import torch

    x = x.contiguous()
    b, c, h, w = x.shape
    rounds, hw = meta.shape[1], h * w
    uint8 = x.dtype == torch.uint8
    stats, apply = _randaugment_kernels(_interpreting())
    bound = 255.0 if uint8 else 1.0
    fills = [*(np.broadcast_to(np.asarray(fill, np.float64), (c,)) * bound).tolist(), *[0.0] * (3 - c)]
    keep = ((1 << bits) - 1) << (8 - bits) if bits < 8 else 255
    lut = torch.empty((b * c, 256), dtype=torch.int32, device=x.device)
    st = torch.empty((b * c, 2), dtype=torch.float32, device=x.device)
    bufs = [torch.empty_like(x) for _ in range(min(rounds, 2))]
    cur = x
    for r in range(rounds):
        if np.isin(ops[:, r], _RANDAUGMENT_STATS).any():
            stats[(b, c)](
                cur, meta, lut, st, r, rounds, hw,
                NIT=-(-hw // _STATS_BLOCK), C=c, UINT8=uint8, BLOCK=_STATS_BLOCK, enable_fp_fusion=False,
            )  # fmt: skip
        nxt = bufs[r % 2]
        apply[(-(-hw // _APPLY_BLOCK), b)](
            cur, nxt, meta, lut, st, r, rounds, h, w, float(1 << bits), keep, threshold, *fills,
            C=c, UINT8=uint8, NEAREST=interpolation == "nearest", BLOCK=_APPLY_BLOCK, enable_fp_fusion=False,
        )  # fmt: skip
        cur = nxt
    return cur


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


@functools.cache
def _warp_kernel(interpret: bool):
    """The warp kernel; cached on ``interpret`` for the reason given at :func:`_kernel`."""
    import triton
    import triton.language as tl

    @triton.jit
    def warp_kernel(
        x, out, matrix, fill, bound, H, W, sb, sc, sh, sw,
        C: tl.constexpr, FS: tl.constexpr, NEAREST: tl.constexpr, PROJECTIVE: tl.constexpr,
        ROUND: tl.constexpr, BLOCK: tl.constexpr,
    ):  # fmt: skip
        hw = H * W
        blocks = (hw + BLOCK - 1) // BLOCK
        b = tl.program_id(0) // blocks
        p = (tl.program_id(0) - b * blocks) * BLOCK + tl.arange(0, BLOCK)
        ok = p < hw
        row = p // W
        col = p - row * W
        half_w = (W - 1) * 0.5
        half_h = (H - 1) * 0.5
        xo = col.to(tl.float32) - half_w
        yo = row.to(tl.float32) - half_h
        mb = matrix + b * 9
        u = tl.load(mb) * xo + tl.load(mb + 1) * yo + tl.load(mb + 2)
        v = tl.load(mb + 3) * xo + tl.load(mb + 4) * yo + tl.load(mb + 5)
        if PROJECTIVE:
            z = tl.load(mb + 6) * xo + tl.load(mb + 7) * yo + tl.load(mb + 8)
            u = tl.math.div_rn(u, z)
            v = tl.math.div_rn(v, z)
        ix = u + half_w
        iy = v + half_h
        if NEAREST:
            rx = (ix + 12582912.0) - 12582912.0
            ry = (iy + 12582912.0) - 12582912.0
            inside = ok & (rx >= 0) & (rx <= W - 1) & (ry >= 0) & (ry <= H - 1)
            off = ry.to(tl.int32) * sh + rx.to(tl.int32) * sw
        else:
            fx = tl.floor(ix)
            fy = tl.floor(iy)
            dx = ix - fx
            dy = iy - fy
            x0 = fx.to(tl.int32)
            y0 = fy.to(tl.int32)
            has_x0 = (fx >= 0) & (fx <= W - 1)
            has_x1 = (fx >= -1) & (fx <= W - 2)
            has_y0 = (fy >= 0) & (fy <= H - 1)
            has_y1 = (fy >= -1) & (fy <= H - 2)
            in00 = ok & has_x0 & has_y0
            in01 = ok & has_x1 & has_y0
            in10 = ok & has_x0 & has_y1
            in11 = ok & has_x1 & has_y1
            w00 = (1.0 - dx) * (1.0 - dy)
            w01 = dx * (1.0 - dy)
            w10 = (1.0 - dx) * dy
            w11 = dx * dy
            cover = tl.where(in00, w00, 0.0) + tl.where(in01, w01, 0.0) + tl.where(in10, w10, 0.0)
            cover = cover + tl.where(in11, w11, 0.0)
            off = y0 * sh + x0 * sw
        src = x + b.to(tl.int64) * sb
        dst = out + b.to(tl.int64) * C * hw
        for c in tl.static_range(C):
            pad = tl.load(fill + c * FS) * bound
            tap = src + c * sc
            if NEAREST:
                val = tl.where(inside, tl.load(tap + off, mask=inside, other=0).to(tl.float32), pad)
            else:
                v00 = tl.load(tap + off, mask=in00, other=0).to(tl.float32)
                v01 = tl.load(tap + off + sw, mask=in01, other=0).to(tl.float32)
                v10 = tl.load(tap + off + sh, mask=in10, other=0).to(tl.float32)
                v11 = tl.load(tap + off + sh + sw, mask=in11, other=0).to(tl.float32)
                mix = v00 * w00 + v01 * w01 + v10 * w10 + v11 * w11
                away = mix - pad
                val = tl.where(cover < 0.5, pad + cover * away, mix - away * (1.0 - cover))
            if ROUND:
                val = tl.minimum(tl.maximum((val + 12582912.0) - 12582912.0, 0.0), 255.0)
            tl.store(dst + c * hw + p, val.to(out.dtype.element_ty), mask=ok)

    return warp_kernel


def warp(x, matrix, fill, nearest: bool, projective: bool):
    """Resample ``x`` (``(B, C, H, W)``, any strides) through ``matrix``, a ``(B, 3, 3)`` float32 device tensor from
    output to input pixel coordinates (centre origin, pixel-centre units), in the dtype of ``x``.

    Pixels sampled from outside the image take ``fill``, a float32 device tensor of one value or one per channel in
    fractions of the full range, blended in by coverage when bilinear. The last row of ``matrix`` is only read when
    ``projective``. The grid is one flat axis of ``(image, pixel block)`` pairs, whose limit is far above the 65535 of the
    second axis."""
    import torch

    b, c, h, w = x.shape
    out = torch.empty(x.shape, dtype=x.dtype, device=x.device)
    _warp_kernel(_interpreting())[(-(-h * w // _WARP_BLOCK) * b,)](
        x, out, matrix, fill, 255.0 if x.dtype == torch.uint8 else 1.0, h, w, *x.stride(),
        C=c, FS=int(fill.numel() > 1), NEAREST=nearest, PROJECTIVE=projective, ROUND=x.dtype == torch.uint8,
        BLOCK=_WARP_BLOCK, enable_fp_fusion=False,
    )  # fmt: skip
    return out
