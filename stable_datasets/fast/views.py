"""Site-2 fused view fast paths: dense 2D SSL, sparse patch tokens, paired image+mask spatial views, and video clips.

Every view's crop/resample, flip, color jitter (Rec.601 luma contrast + optional hue), grayscale, solarize,
and normalize run fused in one GPU Triton pass (two when contrast jitter is active) directly from a Site-1
padded ``DecodedCanvas`` ``(B, H_max, W_max, C)`` or decoded video clip ``(B, T, H, W, 3)`` / ``(B, T, 3, H, W)``.

Direct low-level video API (kept compatible with LeVJEPA v2)::

    p = draw_views(B, H, W, views=4, size=96, scale=(0.02, 0.4), jitter=(0.4, 0.4, 0.2))
    x = view_frames(clip, p)                        # (4 * B, T, 3, 96, 96) float32, normalized
    x = view_patches(clip, p, idx)                  # (4 * B, S, 768): only kept patches

Registered Site-2 ``FAST`` entries (looked up statically by ``(stage="view", codec, signature, device)``):

- ``video.dense_clips``: fused ``view_frames`` Triton kernel (+ CPU vectorized path)
- ``img2d.dense_ssl``: fused Triton view kernel reading directly from Site-1 padded ``DecodedCanvas``
- ``img2d.sparse_patches`` & ``video.sparse_patches``: fused ``view_patches`` supporting both exact
  ``contrast_pivot="image"`` and C2 approximate ``contrast_pivot="view"``
- ``img2d.paired_spatial``: fused/vectorized bilinear image + nearest-neighbor mask (preserving integer dtype)
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from .trailing import run_trailing_ops


try:
    import triton
    import triton.language as tl
except ImportError:  # parameter draws and CPU fast paths still import cleanly
    triton = None

MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
PATCH = 16


# ===============================================================================================================
# 1. Direct video clip view API (view_frames / view_patches)
# ===============================================================================================================
@dataclass
class Views:
    """One view type's parameters for B clips, row v * B + b: box (rows, 4) x1, y1, x2, y2 in frame pixels; flip
    (rows,) bool; jitter (rows, 4) brightness, contrast, saturation factors (1: none) and grayscale (0 / 1), or None;
    size: the view's side; sampling_ratio: roi_align's samples per output pixel and axis; max_side: the longest box
    side the draw allows (sizes the kernel's source window without reading the boxes back)."""

    box: torch.Tensor
    flip: torch.Tensor
    jitter: torch.Tensor | None
    size: int
    sampling_ratio: int
    B: int
    max_side: float


def draw_views(
    B,
    H,
    W,
    views=1,
    size=224,
    scale=(0.8, 1.0),
    ratio=(3 / 4, 4 / 3),
    flip_p=0.5,
    jitter=None,
    jitter_p=0.8,
    gray_p=0.2,
    device="cuda",
    generator=None,
):
    """Random views of B clips of H x W frames, as ViewBuilder.crop / jitter draw them (one draw per view and clip,
    shared by its frames): jitter (brightness, contrast, saturation) strengths, or None for none."""
    n = views * B

    def u(lo=0.0, hi=1.0):
        return torch.empty(n, device=device).uniform_(lo, hi, generator=generator)

    area = H * W * u(*scale)
    r = u(math.log(ratio[0]), math.log(ratio[1])).exp()
    w = (area * r).sqrt().clamp(max=W)
    h = (area / r).sqrt().clamp(max=H)
    x1 = u() * (W - w)
    y1 = u() * (H - h)
    box = torch.stack([x1, y1, x1 + w, y1 + h], dim=1)
    flip = u() < flip_p
    jit = None
    if jitter is not None:
        apply = u() < jitter_p
        jit = torch.stack(
            [torch.where(apply, u(1 - s, 1 + s), torch.ones(n, device=device)) for s in jitter]
            + [(u() < gray_p).float()],
            dim=1,
        )
    max_side = math.sqrt(scale[1] * H * W * ratio[1])  # ViewBuilder.crop's, for its sampling ratio
    return Views(box, flip, jit, size, max(1, math.ceil(max_side / size)), B, min(max_side, max(H, W)))


# ===============================================================================================================
# 2. Triton kernels (video tensor-core path + general DecodedCanvas / sparse / paired kernels)
# ===============================================================================================================
if triton is not None:

    @triton.jit
    def _roi_rows(start, bin_size, src, KK: tl.constexpr, SR: tl.constexpr):
        """(16, KK) roi_align weights of a window's pixels for output rows src (16,): SR samples per output pixel,
        each bilinear with torchvision's border rules (zero beyond [-1, KK], clamped to the last pixel), averaged."""
        j = tl.arange(0, KK)[None, :]
        r = tl.zeros((16, KK), tl.float32)
        for s in tl.static_range(SR):
            y = start + src[:, None] * bin_size + (s + 0.5) * bin_size / SR
            valid = (y >= -1.0) & (y <= KK)
            y = tl.maximum(y, 0.0)
            lo = y.to(tl.int32)
            top = lo >= KK - 1
            lo = tl.where(top, KK - 1, lo)
            hi = tl.where(top, KK - 1, lo + 1)
            y = tl.where(top, lo.to(tl.float32), y)
            ly = y - lo.to(tl.float32)
            w = tl.where(j == lo, 1.0 - ly, 0.0) + tl.where(j == hi, ly, 0.0)
            r += tl.where(valid, w, 0.0)
        return r / SR

    @triton.jit
    def _where(q, idx, S, T: tl.constexpr, G: tl.constexpr, SIZE: tl.constexpr, DENSE: tl.constexpr):
        """Output patch q -> (view row, frame, patch row, patch col, address of its channel 0 in out, row stride,
        channel stride)."""
        if DENSE:
            row = q // (T * G * G)
            i = q % (T * G * G)
        else:
            row = q // S
            i = tl.load(idx + q).to(tl.int32)
        t = i // (G * G)
        n = i % (G * G)
        prow = n // G
        pcol = n % G
        if DENSE:  # (rows, T, 3, SIZE, SIZE)
            base = ((row * T + t) * 3).to(tl.int64) * (SIZE * SIZE) + prow * 16 * SIZE + pcol * 16
            rs = SIZE
            cs = SIZE * SIZE
        else:  # (rows, S, 3 * 16 * 16), PatchEmbed's (c p1 p2)
            base = q.to(tl.int64) * 768
            rs = 16
            cs = 256
        return row, t, prow, pcol, base, rs, cs

    @triton.jit
    def _view_kernel(
        frames,
        sf,
        sh,
        H,
        W,
        box,
        flip,
        idx,
        jit,
        gsum,
        out,
        B,
        S,
        mean0,
        mean1,
        mean2,
        std0,
        std1,
        std2,
        T: tl.constexpr,
        G: tl.constexpr,
        SIZE: tl.constexpr,
        SR: tl.constexpr,
        KK: tl.constexpr,
        DENSE: tl.constexpr,
        JITTER: tl.constexpr,
        PIVOT_FRAME: tl.constexpr,
    ):
        q = tl.program_id(0)
        ch = tl.program_id(1)
        row, t, prow, pcol, base, rs, cs = _where(q, idx, S, T, G, SIZE, DENSE)
        fl = tl.load(flip + row) != 0
        scol = tl.where(fl, G - 1 - pcol, pcol)  # the flip: output column pcol samples the crop's mirrored column
        x1 = tl.load(box + row * 4)
        y1 = tl.load(box + row * 4 + 1)
        bw = (tl.load(box + row * 4 + 2) - x1) / SIZE * 16  # frame pixels under 16 output pixels
        bh = (tl.load(box + row * 4 + 3) - y1) / SIZE * 16
        px = x1 + scol * bw
        py = y1 + prow * bh
        f = (row % B) * T + t
        # the window: clamped to the frame, a pixel past every bilinear tap from its edges (the frame's own edges
        # where it is clamped, so roi_align's border rules apply unchanged)
        r0 = tl.minimum(tl.maximum(tl.extra.cuda.libdevice.floor(py - 0.5) - 1, 0.0), (H - KK) * 1.0).to(tl.int32)
        c0 = tl.minimum(tl.maximum(tl.extra.cuda.libdevice.floor(px - 0.5) - 1, 0.0), (W - KK) * 1.0).to(tl.int32)
        ys = r0 + tl.arange(0, KK)
        xs = c0 + tl.arange(0, KK)
        win = tl.load(frames + f.to(tl.int64) * sf + ys[:, None] * sh + xs[None, :] * 3 + ch).to(tl.float32)
        a = tl.arange(0, 16).to(tl.float32)
        ry = _roi_rows(py - r0.to(tl.float32) - 0.5, bh / 16, a, KK, SR)  # (16, KK)
        hi = (ry.to(tl.uint32, bitcast=True) & 0xFFFFE000).to(tl.float32, bitcast=True)
        z = tl.dot(hi, win, input_precision="tf32")  # win is integer valued (exact in tf32): split only the weights
        z = tl.dot(ry - hi, win, z, input_precision="tf32")  # (16, KK)
        rx = _roi_rows(px - c0.to(tl.float32) - 0.5, bw / 16, tl.where(fl, 15.0 - a, a), KK, SR)  # (16, KK)
        p = tl.dot(z, tl.trans(rx), input_precision="tf32x3") * (1.0 / 255.0)  # (16, 16)
        if JITTER:  # brightness; contrast etc. in _jitter_kernel, around the pivot group's luma mean
            p = tl.minimum(tl.maximum(p * tl.load(jit + row * 4), 0.0), 1.0)
            if PIVOT_FRAME:
                grp = row * T + t
            else:
                grp = row
            lw = tl.where(ch == 0, 0.299, tl.where(ch == 1, 0.587, 0.114))
            tl.atomic_add(gsum + grp * 2, tl.sum(p) * lw)
            if ch == 0:
                tl.atomic_add(gsum + grp * 2 + 1, 256.0)  # pixel count (kept patches per frame vary)
        else:
            mu = tl.where(ch == 0, mean0, tl.where(ch == 1, mean1, mean2))
            sd = tl.where(ch == 0, std0, tl.where(ch == 1, std1, std2))
            p = (p - mu) / sd
        tl.store(out + base + ch * cs + tl.arange(0, 16)[:, None] * rs + tl.arange(0, 16)[None, :], p)

    @triton.jit
    def _jitter_kernel(
        out,
        idx,
        jit,
        gsum,
        S,
        mean0,
        mean1,
        mean2,
        std0,
        std1,
        std2,
        T: tl.constexpr,
        G: tl.constexpr,
        SIZE: tl.constexpr,
        DENSE: tl.constexpr,
        PIVOT_FRAME: tl.constexpr,
    ):
        """ViewBuilder.jitter after brightness: contrast around the pivot group's mean, saturation, grayscale, then
        normalize, one output patch (all three channels) per program."""
        q = tl.program_id(0)
        row, t, prow, pcol, base, rs, cs = _where(q, idx, S, T, G, SIZE, DENSE)
        if PIVOT_FRAME:
            grp = row * T + t
        else:
            grp = row
        mu = tl.load(gsum + grp * 2) / tl.load(gsum + grp * 2 + 1)
        con = tl.load(jit + row * 4 + 1)
        sat = tl.load(jit + row * 4 + 2)
        gray = tl.load(jit + row * 4 + 3) != 0
        o = out + base + tl.arange(0, 16)[:, None] * rs + tl.arange(0, 16)[None, :]
        r = tl.load(o)
        g = tl.load(o + cs)
        b = tl.load(o + 2 * cs)
        r = tl.minimum(tl.maximum((r - mu) * con + mu, 0.0), 1.0)
        g = tl.minimum(tl.maximum((g - mu) * con + mu, 0.0), 1.0)
        b = tl.minimum(tl.maximum((b - mu) * con + mu, 0.0), 1.0)
        lum = 0.299 * r + 0.587 * g + 0.114 * b
        r = tl.minimum(tl.maximum((r - lum) * sat + lum, 0.0), 1.0)
        g = tl.minimum(tl.maximum((g - lum) * sat + lum, 0.0), 1.0)
        b = tl.minimum(tl.maximum((b - lum) * sat + lum, 0.0), 1.0)
        lum = 0.299 * r + 0.587 * g + 0.114 * b
        r = tl.where(gray, lum, r)
        g = tl.where(gray, lum, g)
        b = tl.where(gray, lum, b)
        tl.store(o, (r - mean0) / std0)
        tl.store(o + cs, (g - mean1) / std1)
        tl.store(o + 2 * cs, (b - mean2) / std2)

    @triton.jit
    def _rgb_hue_shift_tl(r, g, b, hue_val):
        """Exact Triton port of ``transforms.ops._adjust_hue_torch`` (RGB -> HSV -> shift H -> RGB)."""
        maxc = tl.maximum(tl.maximum(r, g), b)
        minc = tl.minimum(tl.minimum(r, g), b)
        eqc = maxc == minc
        cr = maxc - minc
        s = cr / tl.where(eqc, 1.0, maxc)
        cr_div = tl.where(eqc, 1.0, cr)
        rc = (maxc - r) / cr_div
        gc = (maxc - g) / cr_div
        bc = (maxc - b) / cr_div
        hr = tl.where(maxc == r, bc - gc, 0.0)
        hg = tl.where((maxc == g) & (maxc != r), 2.0 + rc - bc, 0.0)
        hb = tl.where((maxc != g) & (maxc != r), 4.0 + gc - rc, 0.0)
        h = (hr + hg + hb) / 6.0 + 1.0
        h = h - tl.floor(h)
        h = h + hue_val
        h = h - tl.floor(h)
        hf = h * 6.0
        i_f = tl.floor(hf)
        f = hf - i_f
        i = i_f.to(tl.int32) % 6
        p = tl.minimum(tl.maximum(maxc * (1.0 - s), 0.0), 1.0)
        q = tl.minimum(tl.maximum(maxc * (1.0 - s * f), 0.0), 1.0)
        t = tl.minimum(tl.maximum(maxc * (1.0 - s * (1.0 - f)), 0.0), 1.0)
        nr = tl.where((i == 0) | (i == 5), maxc, tl.where(i == 1, q, tl.where((i == 2) | (i == 3), p, t)))
        ng = tl.where((i == 1) | (i == 2), maxc, tl.where(i == 0, t, tl.where(i == 3, q, p)))
        nb = tl.where((i == 3) | (i == 4), maxc, tl.where(i == 2, t, tl.where(i == 5, q, p)))
        active = hue_val != 0.0
        return tl.where(active, nr, r), tl.where(active, ng, g), tl.where(active, nb, b)

    @triton.jit
    def _canvas_view_kernel(
        src_ptr,
        sb,
        st,
        sy,
        sx,
        sc,
        sample_idx_ptr,
        ly0_ptr,
        lx0_ptr,
        vh_ptr,
        vw_ptr,
        box_ptr,
        flip_ptr,
        sr_ptr,
        jit_ptr,
        hue_ptr,
        sol_ptr,
        idx_ptr,
        gsum_ptr,
        out_ptr,
        out_h,
        out_w,
        T,
        S,
        ph,
        pw,
        gw,
        ntx,
        nty,
        sol_thresh,
        mean0,
        mean1,
        mean2,
        std0,
        std1,
        std2,
        BH: tl.constexpr,
        BW: tl.constexpr,
        DENSE: tl.constexpr,
        IS_UINT8: tl.constexpr,
        NEED_PASS2: tl.constexpr,
        HAS_JITTER: tl.constexpr,
        HAS_HUE: tl.constexpr,
        HAS_SOLARIZE: tl.constexpr,
        APPLY_NORM: tl.constexpr,
        PIVOT_FRAME: tl.constexpr,
    ):
        """Fused Triton roi_align(aligned=True) + Flip + ColorJitter + Grayscale + Solarize + Normalize kernel
        reading directly from a padded ``DecodedCanvas`` ``(B, H_max, W_max, C)`` or 4D/5D tensor via strides.

        Supports heterogeneous per-sample ``(valid_h, valid_w)``, ``(ly0, lx0)``, per-row ``sampling_ratio``,
        arbitrary ``(out_h, out_w)``, dense SSL views, and sparse ``PatchMask`` token output.
        """
        pid = tl.program_id(0)
        dy = tl.arange(0, BH)[:, None]
        dx = tl.arange(0, BW)[None, :]
        if DENSE:
            tiles_per_frame = nty * ntx
            tiles_per_row = T * tiles_per_frame
            row = pid // tiles_per_row
            rem = pid % tiles_per_row
            t = rem // tiles_per_frame
            tile_id = rem % tiles_per_frame
            ty = tile_id // ntx
            tx = tile_id % ntx
            oy = ty * BH + dy
            ox = tx * BW + dx
            in_tile = (oy < out_h) & (ox < out_w)
            out_base = ((row * T + t) * 3).to(tl.int64) * (out_h * out_w)
            out_rs = out_w
            out_cs = out_h * out_w
            out_off = oy.to(tl.int64) * out_rs + ox.to(tl.int64)
        else:
            row = pid // S
            tok_idx = tl.load(idx_ptr + pid).to(tl.int32)
            gh_gw = (out_h // ph) * gw
            t = tok_idx // gh_gw
            sp = tok_idx % gh_gw
            prow = sp // gw
            pcol = sp % gw
            oy = prow * ph + dy
            ox = pcol * pw + dx
            in_tile = (dy < ph) & (dx < pw)
            out_base = pid.to(tl.int64) * (3 * ph * pw)
            out_rs = pw
            out_cs = ph * pw
            out_off = dy.to(tl.int64) * out_rs + dx.to(tl.int64)

        b = tl.load(sample_idx_ptr + row).to(tl.int32)
        ly0 = tl.load(ly0_ptr + b).to(tl.int32)
        lx0 = tl.load(lx0_ptr + b).to(tl.int32)
        vh = tl.load(vh_ptr + b).to(tl.int32)
        vw = tl.load(vw_ptr + b).to(tl.int32)
        vh_f = vh.to(tl.float32)
        vw_f = vw.to(tl.float32)

        y0 = tl.load(box_ptr + row * 4)
        x0 = tl.load(box_ptr + row * 4 + 1)
        y1 = tl.load(box_ptr + row * 4 + 2)
        x1 = tl.load(box_ptr + row * 4 + 3)
        fl = tl.load(flip_ptr + row) != 0
        sr = tl.load(sr_ptr + row).to(tl.int32)

        bin_h = (y1 - y0) / (out_h * 1.0)
        bin_w = (x1 - x0) / (out_w * 1.0)
        ox_src = tl.where(fl, out_w - 1 - ox, ox)
        y_start = y0 + oy.to(tl.float32) * bin_h
        x_start = x0 + ox_src.to(tl.float32) * bin_w
        step_y = bin_h / sr.to(tl.float32)
        step_x = bin_w / sr.to(tl.float32)

        frame_base = src_ptr + b.to(tl.int64) * sb + t.to(tl.int64) * st
        acc_r = tl.zeros((BH, BW), dtype=tl.float32)
        acc_g = tl.zeros((BH, BW), dtype=tl.float32)
        acc_b = tl.zeros((BH, BW), dtype=tl.float32)

        for isy in range(0, sr):
            y = y_start + (isy + 0.5) * step_y - 0.5
            y_valid = in_tile & (y >= -1.0) & (y <= vh_f)
            yc = tl.maximum(y, 0.0)
            ylo = tl.floor(yc).to(tl.int32)
            ytop = ylo >= vh - 1
            ylo = tl.where(ytop, vh - 1, ylo)
            yhi = tl.where(ytop, vh - 1, ylo + 1)
            ly = tl.where(ytop, 0.0, yc - ylo.to(tl.float32))
            hy = 1.0 - ly
            ry_lo = (ly0 + ylo).to(tl.int64) * sy
            ry_hi = (ly0 + yhi).to(tl.int64) * sy

            for isx in range(0, sr):
                x = x_start + (isx + 0.5) * step_x - 0.5
                valid = y_valid & (x >= -1.0) & (x <= vw_f)
                xc = tl.maximum(x, 0.0)
                xlo = tl.floor(xc).to(tl.int32)
                xtop = xlo >= vw - 1
                xlo = tl.where(xtop, vw - 1, xlo)
                xhi = tl.where(xtop, vw - 1, xlo + 1)
                lx = tl.where(xtop, 0.0, xc - xlo.to(tl.float32))
                hx = 1.0 - lx
                cx_lo = (lx0 + xlo).to(tl.int64) * sx
                cx_hi = (lx0 + xhi).to(tl.int64) * sx

                w00 = hy * hx
                w01 = hy * lx
                w10 = ly * hx
                w11 = ly * lx

                p00 = frame_base + ry_lo + cx_lo
                p01 = frame_base + ry_lo + cx_hi
                p10 = frame_base + ry_hi + cx_lo
                p11 = frame_base + ry_hi + cx_hi

                v00_r = tl.load(p00, mask=valid, other=0).to(tl.float32)
                v01_r = tl.load(p01, mask=valid, other=0).to(tl.float32)
                v10_r = tl.load(p10, mask=valid, other=0).to(tl.float32)
                v11_r = tl.load(p11, mask=valid, other=0).to(tl.float32)
                acc_r += tl.where(valid, w00 * v00_r + w01 * v01_r + w10 * v10_r + w11 * v11_r, 0.0)

                v00_g = tl.load(p00 + sc, mask=valid, other=0).to(tl.float32)
                v01_g = tl.load(p01 + sc, mask=valid, other=0).to(tl.float32)
                v10_g = tl.load(p10 + sc, mask=valid, other=0).to(tl.float32)
                v11_g = tl.load(p11 + sc, mask=valid, other=0).to(tl.float32)
                acc_g += tl.where(valid, w00 * v00_g + w01 * v01_g + w10 * v10_g + w11 * v11_g, 0.0)

                v00_b = tl.load(p00 + 2 * sc, mask=valid, other=0).to(tl.float32)
                v01_b = tl.load(p01 + 2 * sc, mask=valid, other=0).to(tl.float32)
                v10_b = tl.load(p10 + 2 * sc, mask=valid, other=0).to(tl.float32)
                v11_b = tl.load(p11 + 2 * sc, mask=valid, other=0).to(tl.float32)
                acc_b += tl.where(valid, w00 * v00_b + w01 * v01_b + w10 * v10_b + w11 * v11_b, 0.0)

        inv_n = 1.0 / (sr * sr).to(tl.float32)
        if IS_UINT8:
            inv_n = inv_n * (1.0 / 255.0)
        r = acc_r * inv_n
        g = acc_g * inv_n
        bl = acc_b * inv_n

        if NEED_PASS2:
            bri = tl.load(jit_ptr + row * 4)
            bri_on = bri != 1.0
            r = tl.where(bri_on, tl.minimum(tl.maximum(r * bri, 0.0), 1.0), r)
            g = tl.where(bri_on, tl.minimum(tl.maximum(g * bri, 0.0), 1.0), g)
            bl = tl.where(bri_on, tl.minimum(tl.maximum(bl * bri, 0.0), 1.0), bl)
            lum = 0.299 * r + 0.587 * g + 0.114 * bl
            grp = row * T + t if PIVOT_FRAME else row
            tl.atomic_add(gsum_ptr + grp * 2, tl.sum(tl.where(in_tile, lum, 0.0)))
            tl.atomic_add(gsum_ptr + grp * 2 + 1, tl.sum(in_tile.to(tl.float32)))
        else:
            if HAS_JITTER:
                bri = tl.load(jit_ptr + row * 4)
                sat = tl.load(jit_ptr + row * 4 + 2)
                gray = tl.load(jit_ptr + row * 4 + 3) != 0
                bri_on = bri != 1.0
                r = tl.where(bri_on, tl.minimum(tl.maximum(r * bri, 0.0), 1.0), r)
                g = tl.where(bri_on, tl.minimum(tl.maximum(g * bri, 0.0), 1.0), g)
                bl = tl.where(bri_on, tl.minimum(tl.maximum(bl * bri, 0.0), 1.0), bl)
                lum = 0.299 * r + 0.587 * g + 0.114 * bl
                sat_on = sat != 1.0
                r = tl.where(sat_on, tl.minimum(tl.maximum((r - lum) * sat + lum, 0.0), 1.0), r)
                g = tl.where(sat_on, tl.minimum(tl.maximum((g - lum) * sat + lum, 0.0), 1.0), g)
                bl = tl.where(sat_on, tl.minimum(tl.maximum((bl - lum) * sat + lum, 0.0), 1.0), bl)
                if HAS_HUE:
                    hv = tl.load(hue_ptr + row)
                    r, g, bl = _rgb_hue_shift_tl(r, g, bl, hv)
                lum = 0.299 * r + 0.587 * g + 0.114 * bl
                r = tl.where(gray, lum, r)
                g = tl.where(gray, lum, g)
                bl = tl.where(gray, lum, bl)
            if HAS_SOLARIZE:
                sol = tl.load(sol_ptr + row) != 0
                r = tl.where(sol & (r >= sol_thresh), 1.0 - r, r)
                g = tl.where(sol & (g >= sol_thresh), 1.0 - g, g)
                bl = tl.where(sol & (bl >= sol_thresh), 1.0 - bl, bl)
            if APPLY_NORM:
                r = (r - mean0) / std0
                g = (g - mean1) / std1
                bl = (bl - mean2) / std2

        dst = out_ptr + out_base + out_off
        tl.store(dst, r, mask=in_tile)
        tl.store(dst + out_cs, g, mask=in_tile)
        tl.store(dst + 2 * out_cs, bl, mask=in_tile)

    @triton.jit
    def _canvas_jitter_kernel(
        in_ptr,
        out_ptr,
        idx_ptr,
        jit_ptr,
        hue_ptr,
        sol_ptr,
        gsum_ptr,
        out_h,
        out_w,
        T,
        S,
        ph,
        pw,
        gw,
        ntx,
        nty,
        sol_thresh,
        mean0,
        mean1,
        mean2,
        std0,
        std1,
        std2,
        BH: tl.constexpr,
        BW: tl.constexpr,
        DENSE: tl.constexpr,
        GATHER_FROM_DENSE: tl.constexpr,
        HAS_HUE: tl.constexpr,
        HAS_SOLARIZE: tl.constexpr,
        APPLY_NORM: tl.constexpr,
        PIVOT_FRAME: tl.constexpr,
    ):
        """Pass 2 after brightness: Rec.601 luma contrast around ``gsum`` pivot, saturation, optional hue,
        grayscale, optional solarize, and optional normalize. Supports dense in-place, sparse in-place (C2
        view pivot), and dense-to-sparse gather (exact full-image contrast pivot)."""
        pid = tl.program_id(0)
        dy = tl.arange(0, BH)[:, None]
        dx = tl.arange(0, BW)[None, :]
        if DENSE:
            tiles_per_frame = nty * ntx
            tiles_per_row = T * tiles_per_frame
            row = pid // tiles_per_row
            rem = pid % tiles_per_row
            t = rem // tiles_per_frame
            tile_id = rem % tiles_per_frame
            ty = tile_id // ntx
            tx = tile_id % ntx
            oy = ty * BH + dy
            ox = tx * BW + dx
            in_tile = (oy < out_h) & (ox < out_w)
            in_base = ((row * T + t) * 3).to(tl.int64) * (out_h * out_w)
            in_cs = out_h * out_w
            in_off = oy.to(tl.int64) * out_w + ox.to(tl.int64)
            out_base = in_base
            out_cs = in_cs
            out_off = in_off
        else:
            row = pid // S
            tok_idx = tl.load(idx_ptr + pid).to(tl.int32)
            gh_gw = (out_h // ph) * gw
            t = tok_idx // gh_gw
            sp = tok_idx % gh_gw
            prow = sp // gw
            pcol = sp % gw
            in_tile = (dy < ph) & (dx < pw)
            out_base = pid.to(tl.int64) * (3 * ph * pw)
            out_cs = ph * pw
            out_off = dy.to(tl.int64) * pw + dx.to(tl.int64)
            if GATHER_FROM_DENSE:
                oy = prow * ph + dy
                ox = pcol * pw + dx
                in_base = ((row * T + t) * 3).to(tl.int64) * (out_h * out_w)
                in_cs = out_h * out_w
                in_off = oy.to(tl.int64) * out_w + ox.to(tl.int64)
            else:
                in_base = out_base
                in_cs = out_cs
                in_off = out_off

        grp = row * T + t if PIVOT_FRAME else row
        mu = tl.load(gsum_ptr + grp * 2) / tl.maximum(tl.load(gsum_ptr + grp * 2 + 1), 1.0)
        con = tl.load(jit_ptr + row * 4 + 1)
        sat = tl.load(jit_ptr + row * 4 + 2)
        gray = tl.load(jit_ptr + row * 4 + 3) != 0

        src = in_ptr + in_base + in_off
        r = tl.load(src, mask=in_tile, other=0.0)
        g = tl.load(src + in_cs, mask=in_tile, other=0.0)
        bl = tl.load(src + 2 * in_cs, mask=in_tile, other=0.0)

        con_on = con != 1.0
        r = tl.where(con_on, tl.minimum(tl.maximum((r - mu) * con + mu, 0.0), 1.0), r)
        g = tl.where(con_on, tl.minimum(tl.maximum((g - mu) * con + mu, 0.0), 1.0), g)
        bl = tl.where(con_on, tl.minimum(tl.maximum((bl - mu) * con + mu, 0.0), 1.0), bl)
        lum = 0.299 * r + 0.587 * g + 0.114 * bl
        sat_on = sat != 1.0
        r = tl.where(sat_on, tl.minimum(tl.maximum((r - lum) * sat + lum, 0.0), 1.0), r)
        g = tl.where(sat_on, tl.minimum(tl.maximum((g - lum) * sat + lum, 0.0), 1.0), g)
        bl = tl.where(sat_on, tl.minimum(tl.maximum((bl - lum) * sat + lum, 0.0), 1.0), bl)
        if HAS_HUE:
            hv = tl.load(hue_ptr + row)
            r, g, bl = _rgb_hue_shift_tl(r, g, bl, hv)
        lum = 0.299 * r + 0.587 * g + 0.114 * bl
        r = tl.where(gray, lum, r)
        g = tl.where(gray, lum, g)
        bl = tl.where(gray, lum, bl)
        if HAS_SOLARIZE:
            sol = tl.load(sol_ptr + row) != 0
            r = tl.where(sol & (r >= sol_thresh), 1.0 - r, r)
            g = tl.where(sol & (g >= sol_thresh), 1.0 - g, g)
            bl = tl.where(sol & (bl >= sol_thresh), 1.0 - bl, bl)
        if APPLY_NORM:
            r = (r - mean0) / std0
            g = (g - mean1) / std1
            bl = (bl - mean2) / std2

        dst = out_ptr + out_base + out_off
        tl.store(dst, r, mask=in_tile)
        tl.store(dst + out_cs, g, mask=in_tile)
        tl.store(dst + 2 * out_cs, bl, mask=in_tile)

    @triton.jit
    def _paired_nearest_kernel(
        src_ptr,
        out_ptr,
        sb,
        sc,
        sy,
        sx,
        box_ptr,
        pre_flip_ptr,
        post_flip_ptr,
        vh,
        vw,
        C,
        out_h,
        out_w,
        ntx,
        nty,
        BH: tl.constexpr,
        BW: tl.constexpr,
    ):
        """Fused nearest-neighbor crop + pre/post horizontal flip preserving exact integer/bool mask dtype."""
        pid = tl.program_id(0)
        tiles_per_ch = nty * ntx
        tiles_per_b = C * tiles_per_ch
        b = pid // tiles_per_b
        rem = pid % tiles_per_b
        ch = rem // tiles_per_ch
        tile_id = rem % tiles_per_ch
        ty = tile_id // ntx
        tx = tile_id % ntx

        oy = ty * BH + tl.arange(0, BH)[:, None]
        ox = tx * BW + tl.arange(0, BW)[None, :]
        in_tile = (oy < out_h) & (ox < out_w)

        y0 = tl.load(box_ptr + b * 4)
        x0 = tl.load(box_ptr + b * 4 + 1)
        y1 = tl.load(box_ptr + b * 4 + 2)
        x1 = tl.load(box_ptr + b * 4 + 3)
        pre_fl = tl.load(pre_flip_ptr + b) != 0
        post_fl = tl.load(post_flip_ptr + b) != 0

        bin_h = (y1 - y0) / (out_h * 1.0)
        bin_w = (x1 - x0) / (out_w * 1.0)
        ox_src = tl.where(post_fl, out_w - 1 - ox, ox)

        ys = tl.minimum(tl.maximum(tl.floor(y0 + (oy.to(tl.float32) + 0.5) * bin_h).to(tl.int32), 0), vh - 1)
        xs = tl.minimum(tl.maximum(tl.floor(x0 + (ox_src.to(tl.float32) + 0.5) * bin_w).to(tl.int32), 0), vw - 1)
        xs = tl.where(pre_fl, vw - 1 - xs, xs)

        src = src_ptr + b.to(tl.int64) * sb + ch.to(tl.int64) * sc + ys.to(tl.int64) * sy + xs.to(tl.int64) * sx
        val = tl.load(src, mask=in_tile, other=0)
        dst = out_ptr + (b.to(tl.int64) * C + ch.to(tl.int64)) * (out_h * out_w) + oy.to(tl.int64) * out_w + ox
        tl.store(dst, val, mask=in_tile)


def _window(p, H, W):
    """The source window side the kernel loads around a patch: the frame pixels under 16 output pixels at the
    largest box the draw allows, plus bilinear taps."""
    side = 16 * p.max_side / p.size
    for kk in (32, 64):
        if side + 4 <= kk and kk <= min(H, W):
            return kk
    raise ValueError(f"a {p.size}-px view's patches span {side:.0f} frame pixels: more than a 64-px window holds")


def _run(clip, p, idx, out, pivot, mean, std):
    B, T, H, W, C = clip.shape
    if C != 3 or clip.dtype != torch.uint8 or not clip.is_contiguous():
        raise ValueError("clip: a contiguous (B, T, H, W, 3) uint8 tensor")
    if p.size % PATCH:
        raise ValueError(f"view size {p.size}: not a multiple of {PATCH}")
    G = p.size // PATCH
    rows = p.box.shape[0]
    dense = idx is None
    S = T * G * G if dense else idx.shape[1]
    kk = _window(p, H, W)
    jitter = p.jitter is not None
    frame = pivot == "frame"
    if pivot not in ("frame", "view"):
        raise ValueError(f"pivot {pivot!r}: frame or view")
    gsum = torch.zeros(rows * T if frame else rows, 2, device=clip.device) if jitter else out
    idx_ = out if dense else idx
    flip = p.flip.view(torch.uint8)
    jit = p.jitter if jitter else p.box
    n = rows * S
    meta = {"T": T, "G": G, "SIZE": p.size, "DENSE": dense, "PIVOT_FRAME": frame}
    _view_kernel[(n, 3)](
        clip, clip.stride(1), clip.stride(2), H, W, p.box, flip, idx_, jit, gsum, out, p.B, S, *mean, *std,
        SR=p.sampling_ratio, KK=kk, JITTER=jitter, num_warps=2, **meta,
    )  # fmt: skip
    if jitter:
        _jitter_kernel[(n,)](out, idx_, p.jitter, gsum, S, *mean, *std, num_warps=4, **meta)
    return out


def view_frames(clip, p, out=None, mean=MEAN, std=STD):
    """Whole views of every clip: (rows, T, 3, size, size) float32, normalized (rows = views * B, row v * B + b)."""
    T, rows = clip.shape[1], p.box.shape[0]
    out = out if out is not None else torch.empty(rows, T, 3, p.size, p.size, device=clip.device)
    return _run(clip, p, None, out, "frame", mean, std)


def view_patches(clip, p, idx, out=None, pivot="frame", mean=MEAN, std=STD):
    """Only the patches idx (rows, S) keeps of each view (indices into its T * G * G patches, G = size / 16):
    (rows, S, 768) float32 in PatchEmbed's (c p1 p2) order, normalized. pivot: the contrast pivot's group, each frame's
    kept patches ("frame") or the whole view's ("view")."""
    rows, S = idx.shape
    out = out if out is not None else torch.empty(rows, S, 768, device=clip.device)
    return _run(clip, p, idx.contiguous(), out, pivot, mean, std)


# ===============================================================================================================
# 3. Static Site-2 View Matcher (BranchViewPlan / PipelineViewPlan)
# ===============================================================================================================
@dataclass(frozen=True)
class BranchViewPlan:
    """Static Site-2 fast-path match for one linear branch (computed once at loader/pipeline construction)."""

    name: str
    codec: str  # "img2d" | "video"
    signature: tuple[Any, ...]
    ops: tuple[Any, ...]
    sources: tuple[str, ...]
    targets: tuple[str, ...]
    extra_targets: tuple[str, ...] = ()
    is_single_op: bool = False
    rrc_idx: int = -1
    pre_flip_idx: int | None = None
    post_flip_indices: tuple[int, ...] = ()
    cj_idx: int | None = None
    gray_idx: int | None = None
    solarize_idx: int | None = None
    norm_idx: int | None = None
    patch_mask_idx: int | None = None
    trailing_indices: tuple[int, ...] = ()
    contrast_pivot: str = "image"
    # Paired spatial metadata (for img2d.paired_spatial)
    paired_image_sources: tuple[str, ...] = ()
    paired_mask_sources: tuple[str, ...] = ()
    paired_spatial_indices: tuple[int, ...] = ()
    paired_post_indices: tuple[int, ...] = ()


@dataclass(frozen=True)
class PipelineViewPlan:
    """Static Site-2 match for a ``Compose``, ``MultiView``, or single ``Op``."""

    kind: str  # "single" | "multiview"
    codec: str
    signature: tuple[Any, ...] | None  # unified signature if single or homogeneous MultiView, else None
    branches: tuple[BranchViewPlan | None, ...]
    branch_names: tuple[str, ...]
    fallback_reasons: tuple[str | None, ...]
    is_named_multiview: bool = False
    multiview_target: str = "views"

    @property
    def matched_any(self) -> bool:
        return any(b is not None for b in self.branches)

    @property
    def matched_all(self) -> bool:
        return bool(self.branches) and all(b is not None for b in self.branches)


def _infer_modality(transform: Any, modality: str | None = None) -> str:
    if modality is not None:
        return str(modality)
    srcs = getattr(transform, "sources", ())
    if any(s in ("video", "frames", "clip") for s in srcs):
        return "video"
    return "img2d"


def _match_paired_branch(name: str, ops: tuple[Any, ...], *, is_single_op: bool) -> BranchViewPlan | None:
    """Match paired spatial ops (e.g. ``source=['image', 'mask']`` with bilinear image + nearest mask)."""
    from ..transforms.ops import CenterCrop, Flip, Op, RandomCrop, RandomResizedCrop, Resize

    if not ops:
        return None
    # Find leading multi-source spatial ops sharing the same source tuple.
    shared_sources: tuple[str, ...] | None = None
    spatial_indices: list[int] = []
    rrc_idx = -1
    pre_flip_idx: int | None = None
    post_flip_indices: list[int] = []
    interp_by_src: dict[str, str] = {}

    idx = 0
    while idx < len(ops):
        op = ops[idx]
        if not isinstance(op, Op):
            break
        if len(op.sources) > 1 and isinstance(op, (Flip, RandomResizedCrop, Resize, RandomCrop, CenterCrop)):
            if shared_sources is None:
                shared_sources = op.sources
            elif op.sources != shared_sources:
                return None
            if op.targets != op.sources:
                return None
            if isinstance(op, Flip):
                if op.axis not in (-1, 1):
                    return None
                if rrc_idx == -1:
                    if pre_flip_idx is not None:
                        return None
                    pre_flip_idx = idx
                else:
                    post_flip_indices.append(idx)
            elif isinstance(op, RandomResizedCrop):
                if rrc_idx != -1:
                    return None
                rrc_idx = idx
                for s_i, s in enumerate(op.sources):
                    interp_by_src[s] = op.interpolation_for(s, s_i)
            else:
                # Resize / RandomCrop / CenterCrop paired spatial: supported via vectorized paired path
                if rrc_idx != -1:
                    return None
                rrc_idx = idx
                for s_i, s in enumerate(op.sources):
                    interp_by_src[s] = op.interpolation_for(s, s_i) or "nearest"
            spatial_indices.append(idx)
            idx += 1
        else:
            break

    if shared_sources is None or rrc_idx == -1:
        return None
    # Require at least one bilinear field and one nearest field (or explicit paired spatial op).
    img_srcs = tuple(s for s in shared_sources if interp_by_src.get(s, "bilinear") != "nearest")
    mask_srcs = tuple(s for s in shared_sources if interp_by_src.get(s, "bilinear") == "nearest")
    if not mask_srcs or not img_srcs:
        return None

    post_indices = tuple(range(idx, len(ops)))
    # Verify remaining ops only act on single keys (e.g. photometry on image) and are recognized Ops.
    for pi in post_indices:
        if not isinstance(ops[pi], Op):
            return None

    all_targets: list[str] = []
    all_extras: list[str] = []
    for op in ops:
        for t in op.targets:
            if t not in all_targets:
                all_targets.append(t)
        for et in getattr(op, "extra_targets", ()):
            if et not in all_extras:
                all_extras.append(et)

    return BranchViewPlan(
        name=name,
        codec="img2d",
        signature=("img2d.paired_spatial",),
        ops=ops,
        sources=shared_sources,
        targets=tuple(all_targets),
        extra_targets=tuple(all_extras),
        is_single_op=is_single_op,
        rrc_idx=rrc_idx,
        pre_flip_idx=pre_flip_idx,
        post_flip_indices=tuple(post_flip_indices),
        paired_image_sources=img_srcs,
        paired_mask_sources=mask_srcs,
        paired_spatial_indices=tuple(spatial_indices),
        paired_post_indices=post_indices,
    )


def _match_single_stream_branch(
    name: str,
    ops: tuple[Any, ...],
    *,
    modality: str,
    is_single_op: bool,
) -> tuple[BranchViewPlan | None, str | None]:
    """Match a single-stream branch against ``img2d.dense_ssl``, ``img2d.sparse_patches``,
    ``video.dense_clips``, or ``video.sparse_patches``."""
    from ..transforms.ops import (
        ColorJitter,
        Flip,
        Grayscale,
        Normalize,
        Op,
        PatchMask,
        RandomResizedCrop,
        Solarize,
    )

    if not ops:
        return None, "empty pipeline"

    # Check paired spatial first when any leading op has multiple sources.
    if isinstance(ops[0], Op) and len(ops[0].sources) > 1:
        paired = _match_paired_branch(name, ops, is_single_op=is_single_op)
        if paired is not None:
            return paired, None
        return None, f"unsupported multi-source spatial sequence starting with {type(ops[0]).__name__}"

    # Single-stream SSL / video / sparse-patch pattern:
    #   [Flip(axis=-1)?] -> RandomResizedCrop(bilinear) ->
    #   [Flip(axis=-1), ColorJitter, Grayscale, Solarize, Normalize] (in canonical order; Flip commutes) ->
    #   [PatchMask?] -> [trailing ops...]
    idx = 0
    pre_flip_idx: int | None = None
    if idx < len(ops) and isinstance(ops[idx], Flip):
        fl = ops[idx]
        if len(fl.sources) != 1 or fl.axis not in (-1, 1):
            return None, "non-horizontal Flip cannot fuse into Site-2 view"
        pre_flip_idx = idx
        idx += 1

    if idx >= len(ops) or not isinstance(ops[idx], RandomResizedCrop):
        first_name = type(ops[idx]).__name__ if idx < len(ops) else type(ops[0]).__name__
        return None, f"leading op {first_name} has no Site-2 fused view kernel"

    rrc = ops[idx]
    if len(rrc.sources) != 1 or rrc.interpolation_for(rrc.sources[0], 0) != "bilinear":
        return None, "Site-2 dense/sparse view requires single-source bilinear RandomResizedCrop"
    rrc_idx = idx
    stream_src = ops[0].sources[0]
    cur_key = rrc.targets[0]
    if pre_flip_idx is not None and ops[pre_flip_idx].targets[0] != rrc.sources[0]:
        return None, "disconnected source/target stream before RandomResizedCrop"
    idx += 1

    # Stage order inside fused kernel: 0=after RRC, 1=after ColorJitter, 2=after Grayscale, 3=after Solarize, 4=after Normalize.
    # Flip commutes with all of stages 0..4!
    stage = 0
    post_flip_indices: list[int] = []
    cj_idx: int | None = None
    gray_idx: int | None = None
    solarize_idx: int | None = None
    norm_idx: int | None = None
    patch_mask_idx: int | None = None
    contrast_pivot = "image"

    while idx < len(ops):
        op = ops[idx]
        if not isinstance(op, Op) or len(op.sources) != 1 or op.sources[0] != cur_key:
            break
        if isinstance(op, Flip):
            if op.axis not in (-1, 1):
                break
            post_flip_indices.append(idx)
            cur_key = op.targets[0]
            idx += 1
            continue
        if isinstance(op, ColorJitter) and stage < 1:
            cj_idx = idx
            contrast_pivot = op.contrast_pivot if op.contrast > 0.0 else "image"
            stage = 1
            cur_key = op.targets[0]
            idx += 1
            continue
        if isinstance(op, Grayscale) and stage < 2:
            gray_idx = idx
            stage = 2
            cur_key = op.targets[0]
            idx += 1
            continue
        if isinstance(op, Solarize) and stage < 3:
            solarize_idx = idx
            stage = 3
            cur_key = op.targets[0]
            idx += 1
            continue
        if isinstance(op, Normalize) and stage < 4:
            if op.channel_axis not in (-3, 0, 1) or len(op.mean) not in (1, 3):
                break
            norm_idx = idx
            stage = 4
            cur_key = op.targets[0]
            idx += 1
            continue
        if isinstance(op, PatchMask):
            patch_mask_idx = idx
            cur_key = op.targets[0]
            idx += 1
            break
        # Any remaining op (e.g. GaussianBlur(23), trailing Normalize, Opaque) becomes a trailing op!
        break

    trailing_indices = tuple(range(idx, len(ops)))
    # Ensure trailing ops remain on the same single stream (no cross-branch surprises).
    for ti in trailing_indices:
        top = ops[ti]
        if not isinstance(top, Op) or len(top.sources) != 1 or top.sources[0] != cur_key:
            return None, f"trailing op {type(top).__name__} breaks single-stream Site-2 composition"
        cur_key = top.targets[0]

    extra_targets: tuple[str, ...] = ()
    if patch_mask_idx is not None:
        extra_targets = ops[patch_mask_idx].extra_targets
        sig = (f"{modality}.sparse_patches", contrast_pivot)
    else:
        sig = ("video.dense_clips",) if modality == "video" else ("img2d.dense_ssl",)

    return (
        BranchViewPlan(
            name=name,
            codec=modality,
            signature=sig,
            ops=ops,
            sources=(stream_src,),
            targets=(cur_key,),
            extra_targets=extra_targets,
            is_single_op=is_single_op,
            rrc_idx=rrc_idx,
            pre_flip_idx=pre_flip_idx,
            post_flip_indices=tuple(post_flip_indices),
            cj_idx=cj_idx,
            gray_idx=gray_idx,
            solarize_idx=solarize_idx,
            norm_idx=norm_idx,
            patch_mask_idx=patch_mask_idx,
            trailing_indices=trailing_indices,
            contrast_pivot=contrast_pivot,
        ),
        None,
    )


def match_view_plan(transform: Any, *, modality: str | None = None) -> PipelineViewPlan:
    """Statically match a transform tree against Site-2 ``FAST`` view signatures."""
    from ..transforms.combinators import Compose, MultiView
    from ..transforms.compiler import CompiledPipeline
    from ..transforms.ops import Op

    raw = transform.transform if isinstance(transform, CompiledPipeline) else transform
    mod = _infer_modality(raw, modality)

    if isinstance(raw, MultiView):
        b_plans: list[BranchViewPlan | None] = []
        b_reasons: list[str | None] = []
        for b_name, br in zip(raw.names, raw.branches):
            bp, reason = _match_single_stream_branch(b_name, br.ops, modality=mod, is_single_op=False)
            b_plans.append(bp)
            b_reasons.append(reason)
        matched_sigs = {(bp.codec, bp.signature) for bp in b_plans if bp is not None}
        if len(matched_sigs) == 1 and all(bp is not None for bp in b_plans):
            u_codec, u_sig = next(iter(matched_sigs))
        else:
            u_codec, u_sig = mod, None
        return PipelineViewPlan(
            kind="multiview",
            codec=u_codec,
            signature=u_sig,
            branches=tuple(b_plans),
            branch_names=tuple(raw.names),
            fallback_reasons=tuple(b_reasons),
            is_named_multiview=raw.is_named,
            multiview_target=raw.target,
        )

    if isinstance(raw, Compose):
        bp, reason = _match_single_stream_branch("main", raw.ops, modality=mod, is_single_op=False)
        return PipelineViewPlan(
            kind="single",
            codec=bp.codec if bp is not None else mod,
            signature=bp.signature if bp is not None else None,
            branches=(bp,),
            branch_names=("main",),
            fallback_reasons=(reason,),
        )

    if isinstance(raw, Op):
        bp, reason = _match_single_stream_branch("main", (raw,), modality=mod, is_single_op=True)
        return PipelineViewPlan(
            kind="single",
            codec=bp.codec if bp is not None else mod,
            signature=bp.signature if bp is not None else None,
            branches=(bp,),
            branch_names=("main",),
            fallback_reasons=(reason,),
        )

    return PipelineViewPlan(
        kind="single",
        codec=mod,
        signature=None,
        branches=(None,),
        branch_names=("main",),
        fallback_reasons=(f"combinator {type(raw).__name__} uses reference execution",),
    )


def select_view_fast(
    transform: Any,
    device: Any = "cpu",
    *,
    modality: str | None = None,
    reference: bool = False,
) -> tuple[Any | None, tuple[tuple[str, Any], ...], PipelineViewPlan | None]:
    """Statically select Site-2 ``FAST`` entry/entries for ``transform`` at construction time.

    Returns ``(top_selection, branch_selections, view_plan)`` where ``top_selection`` is a
    :class:`FastSelection` (or ``None`` when ``transform`` is empty/None) and ``branch_selections`` lists
    per-branch ``(branch_name, FastSelection)`` pairs for ``MultiView`` pipelines.
    """
    from .registry import FastSelection, normalize_device, select_fast

    if transform is None:
        return None, (), None
    from ..transforms.combinators import Compose
    from ..transforms.compiler import CompiledPipeline

    raw = transform.transform if isinstance(transform, CompiledPipeline) else transform
    if isinstance(raw, Compose) and len(raw.ops) == 0:
        return None, (), None

    norm_dev = normalize_device(device)
    if norm_dev == "jax":
        from .jax import match_jax_view_plan

        plan = match_jax_view_plan(raw, modality=modality)
    else:
        plan = match_view_plan(raw, modality=modality)

    branch_sels: list[tuple[str, FastSelection]] = []
    for b_name, bp, reason in zip(plan.branch_names, plan.branches, plan.fallback_reasons):
        if bp is None:
            fb = "reference=True" if reference else (reason or "no matching Site-2 view signature")
            sel = FastSelection(
                stage="view",
                codec=plan.codec,
                signature=("unmatched",),
                device=norm_dev,
                entry=None,
                fallback_reason=fb,
            )
        else:
            sel = select_fast("view", bp.codec, bp.signature, norm_dev, reference=reference)
        branch_sels.append((b_name, sel))

    if plan.kind == "single":
        return branch_sels[0][1], (), plan

    # MultiView: if all branches resolved to the same FAST entry, surface it directly as top_selection too.
    if plan.signature is not None:
        top_sel = select_fast("view", plan.codec, plan.signature, norm_dev, reference=reference)
    else:
        matched_names = [s.name for _, s in branch_sels if s.matched]
        if reference:
            fb_reason = "reference=True"
        elif matched_names:
            fb_reason = f"mixed MultiView branches ({len(matched_names)}/{len(branch_sels)} matched)"
        else:
            fb_reason = branch_sels[0][1].fallback_reason if branch_sels else "no matching Site-2 view signature"
        top_sel = FastSelection(
            stage="view",
            codec=plan.codec,
            signature=("multiview",),
            device=norm_dev,
            entry=None,
            fallback_reason=fb_reason,
        )
    return top_sel, tuple(branch_sels), plan


# ===============================================================================================================
# 4. Unified CPU + GPU Site-2 View Kernels & Runners
# ===============================================================================================================
def _next_pow2(n: int) -> int:
    p = 1
    while p < n:
        p <<= 1
    return p


def _extract_branch_arrays(
    plan: BranchViewPlan,
    branch_params: Any,
    origins: np.ndarray | None,
) -> dict[str, Any]:
    """Extract normalized numpy parameter arrays for one matched single-stream branch."""
    p_list = [branch_params] if plan.is_single_op else branch_params
    rrc = plan.ops[plan.rrc_idx]
    p_rrc = p_list[plan.rrc_idx]
    out_h, out_w = rrc._out_hw()
    in_shapes = np.asarray(p_rrc["_in"], dtype=np.int64)
    b = len(in_shapes)

    boxes = np.asarray(p_rrc["box"], dtype=np.float32).copy()  # (B, 4) [y0, x0, y1, x1]
    pre_flip = (
        np.asarray(p_list[plan.pre_flip_idx]["flip"], dtype=bool)
        if plan.pre_flip_idx is not None
        else np.zeros(b, dtype=bool)
    )
    post_flip = np.zeros(b, dtype=bool)
    for fi in plan.post_flip_indices:
        post_flip ^= np.asarray(p_list[fi]["flip"], dtype=bool)

    # Commute pre-RRC horizontal Flip into mirrored box coordinates + XOR'd post-flip!
    if np.any(pre_flip):
        w_full = in_shapes[:, 1].astype(np.float32)
        new_x0 = w_full - boxes[:, 3]
        new_x1 = w_full - boxes[:, 1]
        boxes[:, 1] = np.where(pre_flip, new_x0, boxes[:, 1])
        boxes[:, 3] = np.where(pre_flip, new_x1, boxes[:, 3])
    total_flip = pre_flip ^ post_flip

    if origins is not None:
        orig = np.asarray(origins, dtype=np.float32)
        boxes[:, 0] -= orig[:, 0]
        boxes[:, 2] -= orig[:, 0]
        boxes[:, 1] -= orig[:, 1]
        boxes[:, 3] -= orig[:, 1]

    sr = np.array([rrc.sampling_ratio(in_shapes[i]) for i in range(b)], dtype=np.int32)

    jitter = None
    hue = None
    has_contrast = False
    if plan.cj_idx is not None:
        p_cj = p_list[plan.cj_idx]
        jitter = np.asarray(p_cj["jitter"], dtype=np.float32).copy()
        if "hue" in p_cj:
            hue = np.asarray(p_cj["hue"], dtype=np.float32)
        has_contrast = bool(np.any(jitter[:, 1] != 1.0))

    if plan.gray_idx is not None:
        gray_arr = np.asarray(p_list[plan.gray_idx]["gray"], dtype=bool)
        if jitter is None:
            jitter = np.ones((b, 4), dtype=np.float32)
            jitter[:, 3] = gray_arr.astype(np.float32)
        else:
            jitter[:, 3] = np.where((jitter[:, 3] != 0.0) | gray_arr, 1.0, 0.0)

    solarize = None
    sol_thresh = 0.5
    if plan.solarize_idx is not None:
        sol_op = plan.ops[plan.solarize_idx]
        solarize = np.asarray(p_list[plan.solarize_idx]["solarize"], dtype=bool)
        sol_thresh = float(sol_op.threshold)

    apply_norm = plan.norm_idx is not None
    if apply_norm:
        norm_op = plan.ops[plan.norm_idx]
        mean = norm_op.mean if len(norm_op.mean) == 3 else (norm_op.mean[0],) * 3
        std = norm_op.std if len(norm_op.std) == 3 else (norm_op.std[0],) * 3
    else:
        mean, std = (0.0, 0.0, 0.0), (1.0, 1.0, 1.0)

    patch_idx = None
    patch_hw = (PATCH, PATCH)
    patch_flatten = True
    if plan.patch_mask_idx is not None:
        pm_op = plan.ops[plan.patch_mask_idx]
        patch_idx = np.asarray(p_list[plan.patch_mask_idx]["patch_idx"], dtype=np.int64)
        patch_hw = pm_op._patch_hw()
        patch_flatten = bool(pm_op.flatten)

    trailing_ops = tuple(plan.ops[ti] for ti in plan.trailing_indices)
    trailing_params = [p_list[ti] for ti in plan.trailing_indices]

    return {
        "B": b,
        "out_h": out_h,
        "out_w": out_w,
        "boxes": boxes,
        "flip": total_flip,
        "sr": sr,
        "jitter": jitter,
        "hue": hue,
        "has_contrast": has_contrast,
        "solarize": solarize,
        "sol_thresh": sol_thresh,
        "apply_norm": apply_norm,
        "mean": mean,
        "std": std,
        "patch_idx": patch_idx,
        "patch_hw": patch_hw,
        "patch_flatten": patch_flatten,
        "trailing_ops": trailing_ops,
        "trailing_params": trailing_params,
        "contrast_pivot": plan.contrast_pivot,
        "in_shapes": in_shapes,
    }


def _apply_photometry_torch(
    x: torch.Tensor,
    info: dict[str, Any],
    *,
    is_sparse_tokens: bool = False,
    mu_override: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact vectorized PyTorch photometry matching ``ColorJitter -> Grayscale -> Solarize -> Normalize``.

    Supports dense ``(B, [T,] 3, H, W)`` and sparse ``(B, [T,] S, 3, ph, pw)`` tensors.
    """
    from ..transforms.ops import _adjust_hue_torch

    b = info["B"]
    jit = info["jitter"]
    hue = info["hue"]
    sol = info["solarize"]
    dev = x.device
    dtype = x.dtype

    def _bcast(arr: np.ndarray, dt=None) -> torch.Tensor:
        return torch.as_tensor(arr, device=dev, dtype=dt or dtype).view(b, *([1] * (x.ndim - 1)))

    def _lum(y: torch.Tensor) -> torch.Tensor:
        return 0.299 * y[..., 0:1, :, :] + 0.587 * y[..., 1:2, :, :] + 0.114 * y[..., 2:3, :, :]

    if jit is not None:
        b_fac = jit[:, 0]
        if np.any(b_fac != 1.0):
            bf = _bcast(b_fac)
            x = torch.where(bf != 1.0, (x * bf).clamp(0.0, 1.0), x)

        c_fac = jit[:, 1]
        if np.any(c_fac != 1.0):
            cf = _bcast(c_fac)
            if mu_override is not None:
                mu = mu_override
            elif is_sparse_tokens or info["contrast_pivot"] == "view":
                # C2 view-level contrast pivot across all kept tokens/frames in the view
                reduce_dims = tuple(range(1, x.ndim))
                mu = _lum(x).mean(dim=reduce_dims, keepdim=True)
            else:
                # Exact per-image / per-frame contrast pivot
                mu = _lum(x).mean(dim=(-2, -1), keepdim=True)
            x = torch.where(cf != 1.0, ((x - mu) * cf + mu).clamp(0.0, 1.0), x)

        s_fac = jit[:, 2]
        if np.any(s_fac != 1.0):
            sf = _bcast(s_fac)
            lu = _lum(x)
            x = torch.where(sf != 1.0, ((x - lu) * sf + lu).clamp(0.0, 1.0), x)

        if hue is not None and np.any(hue != 0.0) and x.shape[-3] == 3:
            hf = torch.as_tensor(hue, device=dev, dtype=dtype).view(b, *([1] * (x.ndim - 2)))
            nz = _bcast(hue != 0.0, dt=torch.bool)
            x = torch.where(nz, _adjust_hue_torch(x, hf), x)

        g_fac = jit[:, 3]
        if np.any(g_fac != 0.0):
            gm = _bcast(g_fac != 0.0, dt=torch.bool)
            x = torch.where(gm, _lum(x).expand_as(x), x)

    if sol is not None and np.any(sol):
        sm = _bcast(sol, dt=torch.bool)
        x = torch.where(sm & (x >= info["sol_thresh"]), 1.0 - x, x)

    if info["apply_norm"]:
        m = torch.tensor(info["mean"], device=dev, dtype=dtype).view(3, 1, 1)
        s = torch.tensor(info["std"], device=dev, dtype=dtype).view(3, 1, 1)
        x = (x - m) / s

    return x


def _unpack_source_for_canvas(source: Any, base_boxes: np.ndarray | None = None):
    """Normalize ``DecodedCanvas`` or 4D/5D tensor into ``(tensor, ly0, lx0, vh, vw, T, is_video, origins)``."""
    from .gpu_jpeg import DecodedCanvas

    if isinstance(source, DecodedCanvas):
        raw = source.canvas
        t = torch.from_numpy(raw) if isinstance(raw, np.ndarray) else raw
        ly0 = (source.boxes[:, 0] - source.origins[:, 0]).astype(np.int32)
        lx0 = (source.boxes[:, 1] - source.origins[:, 1]).astype(np.int32)
        vh = (source.boxes[:, 2] - source.boxes[:, 0]).astype(np.int32)
        vw = (source.boxes[:, 3] - source.boxes[:, 1]).astype(np.int32)
        origins = source.scaled_origin_in_base(base_boxes) if base_boxes is not None else None
        return t, ly0, lx0, vh, vw, 1, False, origins, True

    t = source if isinstance(source, torch.Tensor) else torch.as_tensor(source)
    if t.ndim == 5:
        # Support both (B, T, C, H, W) and (B, T, H, W, 3)
        if t.shape[-1] == 3 and t.shape[2] != 3:
            b, frames_t, h, w, _ = t.shape
            ch_last = True
        else:
            b, frames_t, _, h, w = t.shape
            ch_last = False
        ly0 = np.zeros(b, dtype=np.int32)
        lx0 = np.zeros(b, dtype=np.int32)
        vh = np.full(b, h, dtype=np.int32)
        vw = np.full(b, w, dtype=np.int32)
        return t, ly0, lx0, vh, vw, frames_t, True, None, ch_last

    if t.ndim == 4:
        # Support (B, C, H, W) and (B, H, W, 3)
        if t.shape[-1] == 3 and t.shape[1] != 3:
            b, h, w, _ = t.shape
            ch_last = True
        else:
            b, _, h, w = t.shape
            ch_last = False
        ly0 = np.zeros(b, dtype=np.int32)
        lx0 = np.zeros(b, dtype=np.int32)
        vh = np.full(b, h, dtype=np.int32)
        vw = np.full(b, w, dtype=np.int32)
        return t, ly0, lx0, vh, vw, 1, False, None, ch_last

    raise ValueError(f"Unsupported input shape {tuple(t.shape)} for Site-2 view kernel")


def _launch_canvas_triton(
    src_t: torch.Tensor,
    ly0: np.ndarray,
    lx0: np.ndarray,
    vh: np.ndarray,
    vw: np.ndarray,
    frames_t: int,
    ch_last: bool,
    info: dict[str, Any],
    *,
    sparse: bool,
) -> torch.Tensor:
    """Launch fused Triton ``_canvas_view_kernel`` (+ pass 2 when contrast jitter is active) on CUDA."""
    dev = src_t.device
    b = info["B"]
    out_h, out_w = info["out_h"], info["out_w"]
    ph, pw = info["patch_hw"]
    gh, gw = out_h // ph, out_w // pw

    if src_t.ndim == 5:
        if ch_last:
            sb, st, sy, sx, sc = src_t.stride(0), src_t.stride(1), src_t.stride(2), src_t.stride(3), src_t.stride(4)
        else:
            sb, st, sc, sy, sx = src_t.stride(0), src_t.stride(1), src_t.stride(2), src_t.stride(3), src_t.stride(4)
    else:
        st = 0
        if ch_last:
            sb, sy, sx, sc = src_t.stride(0), src_t.stride(1), src_t.stride(2), src_t.stride(3)
        else:
            sb, sc, sy, sx = src_t.stride(0), src_t.stride(1), src_t.stride(2), src_t.stride(3)

    sample_idx_t = torch.arange(b, dtype=torch.int32, device=dev)
    ly0_t = torch.as_tensor(ly0, dtype=torch.int32, device=dev)
    lx0_t = torch.as_tensor(lx0, dtype=torch.int32, device=dev)
    vh_t = torch.as_tensor(vh, dtype=torch.int32, device=dev)
    vw_t = torch.as_tensor(vw, dtype=torch.int32, device=dev)
    box_t = torch.as_tensor(info["boxes"], dtype=torch.float32, device=dev).contiguous()
    flip_t = torch.as_tensor(info["flip"].astype(np.uint8), dtype=torch.uint8, device=dev)
    sr_t = torch.as_tensor(info["sr"], dtype=torch.int32, device=dev)

    has_jitter = info["jitter"] is not None
    need_pass2 = bool(info["has_contrast"])
    jit_t = torch.as_tensor(info["jitter"], dtype=torch.float32, device=dev).contiguous() if has_jitter else box_t
    has_hue = info["hue"] is not None and bool(np.any(info["hue"] != 0.0))
    hue_t = torch.as_tensor(info["hue"], dtype=torch.float32, device=dev) if has_hue else box_t
    has_sol = info["solarize"] is not None and bool(np.any(info["solarize"]))
    sol_t = torch.as_tensor(info["solarize"].astype(np.uint8), dtype=torch.uint8, device=dev) if has_sol else flip_t

    is_uint8 = src_t.dtype == torch.uint8
    apply_norm = bool(info["apply_norm"])
    pivot_frame = info["contrast_pivot"] != "view"
    mean = info["mean"]
    std = info["std"]

    # Fast dispatch to tensor-core video _view_kernel when uniform clip meets all tensor-core preconditions.
    if (
        frames_t >= 1
        and src_t.ndim == 5
        and ch_last
        and src_t.is_contiguous()
        and is_uint8
        and out_h == out_w
        and out_h % PATCH == 0
        and (not sparse or (ph == PATCH and pw == PATCH))
        and not has_hue
        and not has_sol
        and apply_norm
        and len(set(info["sr"].tolist())) == 1
        and (not sparse or not need_pass2 or not pivot_frame)
    ):
        h_in, w_in = int(vh[0]), int(vw[0])
        max_side = float(
            max(np.max(info["boxes"][:, 2] - info["boxes"][:, 0]), np.max(info["boxes"][:, 3] - info["boxes"][:, 1]))
        )
        if 16 * max_side / out_h + 4 <= 64 and 64 <= min(h_in, w_in):
            box_xyxy = box_t[:, [1, 0, 3, 2]].contiguous()
            views_p = Views(
                box=box_xyxy,
                flip=flip_t.bool(),
                jitter=jit_t if has_jitter else None,
                size=out_h,
                sampling_ratio=int(info["sr"][0]),
                B=b,
                max_side=max_side,
            )
            if not sparse:
                return view_frames(src_t, views_p, mean=mean, std=std)
            sp_idx = torch.as_tensor(info["patch_idx"], dtype=torch.int64, device=dev)  # (B, S_sp)
            t_off = torch.arange(frames_t, dtype=torch.int64, device=dev) * (gh * gw)
            st_idx = (t_off[None, :, None] + sp_idx[:, None, :]).reshape(b, frames_t * sp_idx.shape[1])
            piv = "view" if not pivot_frame else "frame"
            toks = view_patches(src_t, views_p, st_idx, pivot=piv, mean=mean, std=std)
            s_sp = sp_idx.shape[1]
            if info["patch_flatten"]:
                return toks.view(b, frames_t, s_sp, 3 * PATCH * PATCH)
            return toks.view(b, frames_t, s_sp, 3, PATCH, PATCH)

    # General Triton _canvas_view_kernel path (handles DecodedCanvas, heterogeneous bounds, hue, solarize, any size/patch)
    if sparse:
        sp_idx = torch.as_tensor(info["patch_idx"], dtype=torch.int32, device=dev)  # (B, S_sp)
        s_sp = sp_idx.shape[1]
        if frames_t > 1:
            t_off = torch.arange(frames_t, dtype=torch.int32, device=dev) * (gh * gw)
            idx_t = (t_off[None, :, None] + sp_idx[:, None, :]).reshape(b, frames_t * s_sp).contiguous()
            total_s = frames_t * s_sp
        else:
            idx_t = sp_idx.contiguous()
            total_s = s_sp
        bh_p = max(4, _next_pow2(ph))
        bw_p = max(4, _next_pow2(pw))
    else:
        idx_t = sr_t
        total_s = 0
        bh_p = bw_p = 16

    # Case A: Sparse + exact full-image contrast pivot ("image") -> pass 1 dense into temp buffer, pass 2 gathers S patches!
    gather_from_dense = sparse and need_pass2 and pivot_frame
    run_pass1_dense = (not sparse) or gather_from_dense

    if run_pass1_dense:
        bh1, bw1 = 16, 16
        nty = (out_h + bh1 - 1) // bh1
        ntx = (out_w + bw1 - 1) // bw1
        buf1 = torch.empty((b, frames_t, 3, out_h, out_w), dtype=torch.float32, device=dev)
        grid1 = (b * frames_t * nty * ntx,)
    else:
        bh1, bw1 = bh_p, bw_p
        nty = ntx = 1
        buf1 = torch.empty((b, total_s, 3, ph, pw), dtype=torch.float32, device=dev)
        grid1 = (b * total_s,)

    gsum = (
        torch.zeros((b * frames_t if pivot_frame else b, 2), dtype=torch.float32, device=dev) if need_pass2 else buf1
    )

    _canvas_view_kernel[grid1](
        src_t,
        sb,
        st,
        sy,
        sx,
        sc,
        sample_idx_t,
        ly0_t,
        lx0_t,
        vh_t,
        vw_t,
        box_t,
        flip_t,
        sr_t,
        jit_t,
        hue_t,
        sol_t,
        idx_t,
        gsum,
        buf1,
        out_h,
        out_w,
        frames_t,
        total_s,
        ph,
        pw,
        gw,
        ntx,
        nty,
        float(info["sol_thresh"]),
        float(mean[0]),
        float(mean[1]),
        float(mean[2]),
        float(std[0]),
        float(std[1]),
        float(std[2]),
        BH=bh1,
        BW=bw1,
        DENSE=run_pass1_dense,
        IS_UINT8=is_uint8,
        NEED_PASS2=need_pass2,
        HAS_JITTER=has_jitter,
        HAS_HUE=has_hue,
        HAS_SOLARIZE=has_sol,
        APPLY_NORM=apply_norm,
        PIVOT_FRAME=pivot_frame,
        num_warps=4,
    )

    if need_pass2:
        if sparse:
            out_t = (
                torch.empty((b, total_s, 3, ph, pw), dtype=torch.float32, device=dev) if gather_from_dense else buf1
            )
            grid2 = (b * total_s,)
            bh2, bw2 = bh_p, bw_p
        else:
            out_t = buf1
            grid2 = grid1
            bh2, bw2 = bh1, bw1
        _canvas_jitter_kernel[grid2](
            buf1,
            out_t,
            idx_t,
            jit_t,
            hue_t,
            sol_t,
            gsum,
            out_h,
            out_w,
            frames_t,
            total_s,
            ph,
            pw,
            gw,
            ntx,
            nty,
            float(info["sol_thresh"]),
            float(mean[0]),
            float(mean[1]),
            float(mean[2]),
            float(std[0]),
            float(std[1]),
            float(std[2]),
            BH=bh2,
            BW=bw2,
            DENSE=not sparse,
            GATHER_FROM_DENSE=gather_from_dense,
            HAS_HUE=has_hue,
            HAS_SOLARIZE=has_sol,
            APPLY_NORM=apply_norm,
            PIVOT_FRAME=pivot_frame,
            num_warps=4,
        )
    else:
        out_t = buf1

    if sparse:
        s_sp = info["patch_idx"].shape[1]
        if frames_t > 1:
            if info["patch_flatten"]:
                return out_t.reshape(b, frames_t, s_sp, 3 * ph * pw)
            return out_t.reshape(b, frames_t, s_sp, 3, ph, pw)
        if info["patch_flatten"]:
            return out_t.reshape(b, s_sp, 3 * ph * pw)
        return out_t.reshape(b, s_sp, 3, ph, pw)

    return out_t if frames_t > 1 else out_t.squeeze(1)


def _run_dense_cpu_or_torch(
    src_t: torch.Tensor,
    ly0: np.ndarray,
    lx0: np.ndarray,
    vh: np.ndarray,
    vw: np.ndarray,
    frames_t: int,
    is_video: bool,
    ch_last: bool,
    info: dict[str, Any],
) -> torch.Tensor:
    """Vectorized PyTorch dense view path (CPU or CUDA fallback) reading directly from ``DecodedCanvas`` or tensor."""
    from torchvision.ops import roi_align

    b = info["B"]
    out_h, out_w = info["out_h"], info["out_w"]
    boxes = info["boxes"]
    sr_arr = info["sr"]
    dev = src_t.device

    uniform_bounds = (
        len(set(ly0.tolist())) == 1
        and len(set(lx0.tolist())) == 1
        and len(set(vh.tolist())) == 1
        and len(set(vw.tolist())) == 1
        and int(ly0[0]) == 0
        and int(lx0[0]) == 0
        and int(vh[0]) == (src_t.shape[-3] if ch_last else src_t.shape[-2])
        and int(vw[0]) == (src_t.shape[-2] if ch_last else src_t.shape[-1])
        and len(set(sr_arr.tolist())) == 1
    )

    if uniform_bounds:
        if is_video:
            frames = src_t.permute(0, 1, 4, 2, 3) if ch_last else src_t
            frames = frames.reshape(b * frames_t, *frames.shape[-3:])
        else:
            frames = src_t.permute(0, 3, 1, 2) if ch_last else src_t
        frames_f = frames.float() if frames.is_floating_point() else frames.float().div(255.0)
        box_xyxy = torch.as_tensor(boxes[:, [1, 0, 3, 2]], dtype=torch.float32, device=dev)
        if frames_t > 1:
            box_xyxy = box_xyxy.repeat_interleave(frames_t, dim=0)
        b_ids = torch.arange(b * frames_t, dtype=torch.float32, device=dev).unsqueeze(1)
        rois = torch.cat([b_ids, box_xyxy], dim=1)
        crops = roi_align(frames_f, rois, (out_h, out_w), 1.0, int(sr_arr[0]), aligned=True)
        if is_video:
            crops = crops.view(b, frames_t, *crops.shape[-3:])
    else:
        # Heterogeneous DecodedCanvas slices: extract each sample's valid sub-region once, then roi_align.
        per_sample = []
        for i in range(b):
            y0_c, x0_c = int(ly0[i]), int(lx0[i])
            y1_c, x1_c = y0_c + int(vh[i]), x0_c + int(vw[i])
            if is_video:
                sl = (
                    src_t[i, :, y0_c:y1_c, x0_c:x1_c, :].permute(0, 3, 1, 2)
                    if ch_last
                    else src_t[i, :, :, y0_c:y1_c, x0_c:x1_c]
                )
                f_i = sl.float() if sl.is_floating_point() else sl.float().div(255.0)
                by0, bx0, by1, bx1 = (float(v) for v in boxes[i])
                rois = torch.tensor(
                    [[k, bx0, by0, bx1, by1] for k in range(frames_t)], dtype=torch.float32, device=dev
                )
                per_sample.append(roi_align(f_i, rois, (out_h, out_w), 1.0, int(sr_arr[i]), aligned=True))
            else:
                sl = (
                    src_t[i, y0_c:y1_c, x0_c:x1_c, :].permute(2, 0, 1)
                    if ch_last
                    else src_t[i, :, y0_c:y1_c, x0_c:x1_c]
                )
                f_i = (sl.float() if sl.is_floating_point() else sl.float().div(255.0)).unsqueeze(0)
                by0, bx0, by1, bx1 = (float(v) for v in boxes[i])
                rois = torch.tensor([[0.0, bx0, by0, bx1, by1]], dtype=torch.float32, device=dev)
                per_sample.append(roi_align(f_i, rois, (out_h, out_w), 1.0, int(sr_arr[i]), aligned=True).squeeze(0))
        crops = torch.stack(per_sample, dim=0)

    flips = info["flip"]
    if np.any(flips):
        if np.all(flips):
            crops = crops.flip(-1)
        else:
            fm = torch.as_tensor(flips, dtype=torch.bool, device=dev).view(b, *([1] * (crops.ndim - 1)))
            crops = torch.where(fm, crops.flip(-1), crops)

    return _apply_photometry_torch(crops, info, is_sparse_tokens=False)


def _run_sparse_cpu_or_torch(
    src_t: torch.Tensor,
    ly0: np.ndarray,
    lx0: np.ndarray,
    vh: np.ndarray,
    vw: np.ndarray,
    frames_t: int,
    is_video: bool,
    ch_last: bool,
    info: dict[str, Any],
) -> torch.Tensor:
    """Sparse patch view path (CPU or CUDA fallback) driven directly by ``PatchMask`` ``token_footprints``.

    When ``contrast_pivot == 'view'`` or contrast is inactive, NEVER materializes or reads unkept pixels:
    samples only the ``S`` kept patch footprints via batched ``roi_align(..., output_size=(ph, pw))``.
    When ``contrast_pivot == 'image'`` and contrast is active, computes the exact full-frame contrast pivot
    first and gathers the ``S`` kept patches.
    """
    from torchvision.ops import roi_align

    b = info["B"]
    out_h, out_w = info["out_h"], info["out_w"]
    ph, pw = info["patch_hw"]
    gh, gw = out_h // ph, out_w // pw
    patch_idx = info["patch_idx"]  # (B, S)
    s = patch_idx.shape[1]
    dev = src_t.device

    # Exact full-image contrast pivot with active contrast needs full frame luma mean
    if info["has_contrast"] and info["contrast_pivot"] != "view":
        dense = _run_dense_cpu_or_torch(src_t, ly0, lx0, vh, vw, frames_t, is_video, ch_last, info)
        c = dense.shape[-3]
        lead = dense.shape[:-3]
        patches = (
            dense.reshape(*lead, c, gh, ph, gw, pw).movedim((-4, -2), (-5, -4)).reshape(*lead, gh * gw, c * ph * pw)
        )
        idx_t = torch.as_tensor(patch_idx, dtype=torch.long, device=dev)
        view_shape = (b, *([1] * (len(lead) - 1)), s, 1)
        kept = torch.gather(patches, dim=len(lead), index=idx_t.view(*view_shape).expand(*lead, s, c * ph * pw))
        return kept if info["patch_flatten"] else kept.reshape(*lead, s, c, ph, pw)

    # True sparse path: compute ONLY the S kept patch footprints (never touches unkept pixels!)
    boxes = info["boxes"]
    flips = info["flip"]
    sr_arr = info["sr"]
    prow = patch_idx // gw  # (B, S)
    pcol = patch_idx % gw
    scol = np.where(flips[:, None], gw - 1 - pcol, pcol)

    by0 = boxes[:, 0:1]
    bx0 = boxes[:, 1:2]
    bh = (boxes[:, 2:3] - by0) * (ph / float(out_h))
    bw = (boxes[:, 3:4] - bx0) * (pw / float(out_w))
    py0 = by0 + prow * bh
    px0 = bx0 + scol * bw
    py1 = py0 + bh
    px1 = px0 + bw
    # (B, S, 4) in [x0, y0, x1, y1] order for torchvision roi_align
    patch_boxes = np.stack([px0, py0, px1, py1], axis=-1).astype(np.float32)

    uniform_bounds = (
        len(set(ly0.tolist())) == 1
        and len(set(lx0.tolist())) == 1
        and len(set(vh.tolist())) == 1
        and len(set(vw.tolist())) == 1
        and int(ly0[0]) == 0
        and int(lx0[0]) == 0
        and int(vh[0]) == (src_t.shape[-3] if ch_last else src_t.shape[-2])
        and int(vw[0]) == (src_t.shape[-2] if ch_last else src_t.shape[-1])
        and len(set(sr_arr.tolist())) == 1
    )

    if uniform_bounds:
        if is_video:
            frames = src_t.permute(0, 1, 4, 2, 3) if ch_last else src_t
            frames = frames.reshape(b * frames_t, *frames.shape[-3:])
        else:
            frames = src_t.permute(0, 3, 1, 2) if ch_last else src_t
        frames_f = frames.float() if frames.is_floating_point() else frames.float().div(255.0)
        pb_t = torch.as_tensor(patch_boxes, dtype=torch.float32, device=dev)  # (B, S, 4)
        if is_video:
            pb_t = pb_t[:, None, :, :].expand(b, frames_t, s, 4).reshape(b * frames_t * s, 4)
            f_ids = torch.arange(b * frames_t, dtype=torch.float32, device=dev).repeat_interleave(s).unsqueeze(1)
        else:
            pb_t = pb_t.reshape(b * s, 4)
            f_ids = torch.arange(b, dtype=torch.float32, device=dev).repeat_interleave(s).unsqueeze(1)
        rois = torch.cat([f_ids, pb_t], dim=1)
        toks = roi_align(frames_f, rois, (ph, pw), 1.0, int(sr_arr[0]), aligned=True)
        c = toks.shape[1]
        toks = toks.view(b, frames_t, s, c, ph, pw) if is_video else toks.view(b, s, c, ph, pw)
    else:
        per_sample = []
        for i in range(b):
            y0_c, x0_c = int(ly0[i]), int(lx0[i])
            y1_c, x1_c = y0_c + int(vh[i]), x0_c + int(vw[i])
            pb_i = torch.as_tensor(patch_boxes[i], dtype=torch.float32, device=dev)  # (S, 4)
            if is_video:
                sl = (
                    src_t[i, :, y0_c:y1_c, x0_c:x1_c, :].permute(0, 3, 1, 2)
                    if ch_last
                    else src_t[i, :, :, y0_c:y1_c, x0_c:x1_c]
                )
                f_i = sl.float() if sl.is_floating_point() else sl.float().div(255.0)
                f_ids = torch.arange(frames_t, dtype=torch.float32, device=dev).repeat_interleave(s).unsqueeze(1)
                rois = torch.cat([f_ids, pb_i.unsqueeze(0).expand(frames_t, s, 4).reshape(frames_t * s, 4)], dim=1)
                tk = roi_align(f_i, rois, (ph, pw), 1.0, int(sr_arr[i]), aligned=True)
                per_sample.append(tk.view(frames_t, s, tk.shape[1], ph, pw))
            else:
                sl = (
                    src_t[i, y0_c:y1_c, x0_c:x1_c, :].permute(2, 0, 1)
                    if ch_last
                    else src_t[i, :, y0_c:y1_c, x0_c:x1_c]
                )
                f_i = (sl.float() if sl.is_floating_point() else sl.float().div(255.0)).unsqueeze(0)
                rois = torch.cat([torch.zeros((s, 1), dtype=torch.float32, device=dev), pb_i], dim=1)
                per_sample.append(roi_align(f_i, rois, (ph, pw), 1.0, int(sr_arr[i]), aligned=True))
        toks = torch.stack(per_sample, dim=0)

    if np.any(flips):
        if np.all(flips):
            toks = toks.flip(-1)
        else:
            fm = torch.as_tensor(flips, dtype=torch.bool, device=dev).view(b, *([1] * (toks.ndim - 1)))
            toks = torch.where(fm, toks.flip(-1), toks)

    toks = _apply_photometry_torch(toks, info, is_sparse_tokens=True)
    if info["patch_flatten"]:
        return toks.reshape(*toks.shape[:-3], toks.shape[-3] * ph * pw)
    return toks


def _can_use_triton_canvas(src_t: torch.Tensor, channels_ok: bool) -> bool:
    return triton is not None and src_t.is_cuda and channels_ok and src_t.dtype in (torch.uint8, torch.float32)


def _execute_single_stream_branch(
    source: Any,
    plan: BranchViewPlan,
    branch_params: Any,
    *,
    base_boxes: np.ndarray | None = None,
    sparse: bool = False,
    compile_trailing: bool = False,
    reference: bool = False,
) -> torch.Tensor | None:
    """Execute one matched single-stream Site-2 branch on a ``DecodedCanvas`` or batched tensor.

    Returns ``None`` if the runtime tensor has incompatible channels (e.g. mixed 1-ch and 3-ch images in
    one batch) so the caller falls back cleanly to per-sample execution.
    """
    from .gpu_jpeg import DecodedCanvas

    if isinstance(source, DecodedCanvas):
        ch_set = set(source.channels.tolist())
        if len(ch_set) != 1:
            return None
        ch = next(iter(ch_set))
        if ch != 3 and (plan.cj_idx is not None or plan.gray_idx is not None):
            return None
        if ch != 3 and plan.norm_idx is not None and len(plan.ops[plan.norm_idx].mean) != 1:
            return None
    else:
        t_chk = source if isinstance(source, torch.Tensor) else torch.as_tensor(source)
        ch = (
            t_chk.shape[-1]
            if (t_chk.ndim in (4, 5) and t_chk.shape[-1] == 3 and t_chk.shape[-3] != 3)
            else t_chk.shape[-3]
        )

    src_t, ly0, lx0, vh, vw, frames_t, is_video, origins, ch_last = _unpack_source_for_canvas(
        source, base_boxes=base_boxes
    )
    info = _extract_branch_arrays(plan, branch_params, origins)

    if _can_use_triton_canvas(src_t, channels_ok=(ch == 3)):
        out = _launch_canvas_triton(src_t, ly0, lx0, vh, vw, frames_t, ch_last, info, sparse=sparse)
    elif sparse:
        out = _run_sparse_cpu_or_torch(src_t, ly0, lx0, vh, vw, frames_t, is_video, ch_last, info)
    else:
        out = _run_dense_cpu_or_torch(src_t, ly0, lx0, vh, vw, frames_t, is_video, ch_last, info)

    if info["trailing_ops"]:
        out = run_trailing_ops(
            info["trailing_ops"],
            info["trailing_params"],
            out,
            compile_trailing=compile_trailing,
            reference=reference,
        )
    return out


def _paired_nearest_crop_flip(
    mask: torch.Tensor,
    boxes: np.ndarray,
    pre_flip: np.ndarray,
    post_flip: np.ndarray,
    out_h: int,
    out_w: int,
) -> torch.Tensor:
    """Nearest-neighbor crop + pre/post horizontal flip preserving exact integer/bool mask dtype."""
    b = mask.shape[0]
    vh, vw = mask.shape[-2], mask.shape[-1]
    dev = mask.device

    if triton is not None and mask.is_cuda and mask.ndim in (3, 4):
        squeeze_c = mask.ndim == 3
        m4 = mask.unsqueeze(1) if squeeze_c else mask
        c = m4.shape[1]
        out = torch.empty((b, c, out_h, out_w), dtype=mask.dtype, device=dev)
        bh, bw = 16, 16
        nty = (out_h + bh - 1) // bh
        ntx = (out_w + bw - 1) // bw
        box_t = torch.as_tensor(boxes, dtype=torch.float32, device=dev).contiguous()
        pre_t = torch.as_tensor(pre_flip.astype(np.uint8), dtype=torch.uint8, device=dev)
        post_t = torch.as_tensor(post_flip.astype(np.uint8), dtype=torch.uint8, device=dev)
        _paired_nearest_kernel[(b * c * nty * ntx,)](
            m4,
            out,
            m4.stride(0),
            m4.stride(1),
            m4.stride(2),
            m4.stride(3),
            box_t,
            pre_t,
            post_t,
            vh,
            vw,
            c,
            out_h,
            out_w,
            ntx,
            nty,
            BH=bh,
            BW=bw,
            num_warps=4,
        )
        return out.squeeze(1) if squeeze_c else out

    # Vectorized PyTorch exact nearest-neighbor gather (CPU or arbitrary leading dims)
    box_t = torch.as_tensor(boxes, dtype=torch.float32, device=dev)
    y0, x0, y1, x1 = box_t[:, 0:1], box_t[:, 1:2], box_t[:, 2:3], box_t[:, 3:4]
    bin_h = (y1 - y0) / out_h
    bin_w = (x1 - x0) / out_w
    ry = torch.arange(out_h, device=dev, dtype=torch.float32).unsqueeze(0) + 0.5
    rx = torch.arange(out_w, device=dev, dtype=torch.float32).unsqueeze(0) + 0.5
    ys = torch.floor(y0 + ry * bin_h).long().clamp(0, vh - 1)  # (B, out_h)
    xs = torch.floor(x0 + rx * bin_w).long().clamp(0, vw - 1)  # (B, out_w)

    if np.any(post_flip):
        pf_t = torch.as_tensor(post_flip, dtype=torch.bool, device=dev).unsqueeze(1)
        xs = torch.where(pf_t, xs.flip(-1), xs)
    if np.any(pre_flip):
        pr_t = torch.as_tensor(pre_flip, dtype=torch.bool, device=dev).unsqueeze(1)
        xs = torch.where(pr_t, (vw - 1) - xs, xs)

    b_idx = torch.arange(b, device=dev, dtype=torch.long)
    if mask.ndim == 3:
        return mask[b_idx[:, None, None], ys[:, :, None], xs[:, None, :]]
    lead_mid = mask.shape[1:-2]
    flat = mask.reshape(b, -1, vh, vw)
    out = flat[
        b_idx[:, None, None, None],
        torch.arange(flat.shape[1], device=dev)[None, :, None, None],
        ys[:, None, :, None],
        xs[:, None, None, :],
    ]
    return out.reshape(b, *lead_mid, out_h, out_w)


def fast_img2d_dense_ssl(
    source: Any,
    plan: BranchViewPlan,
    branch_params: Any,
    *,
    base_boxes: np.ndarray | None = None,
    compile_trailing: bool = False,
    reference: bool = False,
) -> torch.Tensor | None:
    """Site-2 ``FAST`` entry for ``img2d.dense_ssl``."""
    return _execute_single_stream_branch(
        source,
        plan,
        branch_params,
        base_boxes=base_boxes,
        sparse=False,
        compile_trailing=compile_trailing,
        reference=reference,
    )


def fast_img2d_sparse_patches(
    source: Any,
    plan: BranchViewPlan,
    branch_params: Any,
    *,
    base_boxes: np.ndarray | None = None,
    compile_trailing: bool = False,
    reference: bool = False,
) -> torch.Tensor | None:
    """Site-2 ``FAST`` entry for ``img2d.sparse_patches`` (exact ``image`` and C2 ``view`` contrast pivots)."""
    return _execute_single_stream_branch(
        source,
        plan,
        branch_params,
        base_boxes=base_boxes,
        sparse=True,
        compile_trailing=compile_trailing,
        reference=reference,
    )


def fast_video_dense_clips(
    source: Any,
    plan: BranchViewPlan,
    branch_params: Any,
    *,
    base_boxes: np.ndarray | None = None,
    compile_trailing: bool = False,
    reference: bool = False,
) -> torch.Tensor | None:
    """Site-2 ``FAST`` entry for ``video.dense_clips`` (fused ``view_frames`` Triton kernel + CPU path)."""
    return _execute_single_stream_branch(
        source,
        plan,
        branch_params,
        base_boxes=base_boxes,
        sparse=False,
        compile_trailing=compile_trailing,
        reference=reference,
    )


def fast_video_sparse_patches(
    source: Any,
    plan: BranchViewPlan,
    branch_params: Any,
    *,
    base_boxes: np.ndarray | None = None,
    compile_trailing: bool = False,
    reference: bool = False,
) -> torch.Tensor | None:
    """Site-2 ``FAST`` entry for ``video.sparse_patches`` (fused ``view_patches`` with exact or C2 pivot)."""
    return _execute_single_stream_branch(
        source,
        plan,
        branch_params,
        base_boxes=base_boxes,
        sparse=True,
        compile_trailing=compile_trailing,
        reference=reference,
    )


def fast_img2d_paired_spatial(
    batch: Mapping[str, Any],
    plan: BranchViewPlan,
    branch_params: Any,
    *,
    compile_trailing: bool = False,
    reference: bool = False,
) -> dict[str, Any]:
    """Site-2 ``FAST`` entry for ``img2d.paired_spatial``: bilinear images + nearest integer masks under shared
    ``Flip`` / ``RandomResizedCrop`` (or ``Resize`` / ``RandomCrop`` / ``CenterCrop``) params, plus fused
    photometry on image fields only."""
    from ..transforms._paths import get_path, set_path
    from ..transforms.ops import Op, RandomResizedCrop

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

        # Bilinear image fields: build a mini single-stream plan if post-ops fuse, or run fused spatial + post ops.
        # First check which post-ops apply to each image field in order.
        for img_src in plan.paired_image_sources:
            img_t = get_path(out, img_src)
            # Build fused bilinear + flip via single-stream RRC+Flip runner
            in_shapes = np.asarray(p_sp["_in"], dtype=np.int64)
            img_boxes = boxes.copy()
            if np.any(pre_flip):
                w_full = in_shapes[:, 1].astype(np.float32)
                img_boxes[:, 1] = np.where(pre_flip, w_full - boxes[:, 3], img_boxes[:, 1])
                img_boxes[:, 3] = np.where(pre_flip, w_full - boxes[:, 1], img_boxes[:, 3])
            total_flip = pre_flip ^ post_flip
            sr = np.array([spatial_op.sampling_ratio(in_shapes[i]) for i in range(b)], dtype=np.int32)
            src_t, ly0, lx0, vh, vw, frames_t, is_video, _, ch_last = _unpack_source_for_canvas(img_t)
            ch = src_t.shape[-1] if ch_last else src_t.shape[-3]
            info = {
                "B": b,
                "out_h": out_h,
                "out_w": out_w,
                "boxes": img_boxes,
                "flip": total_flip,
                "sr": sr,
                "jitter": None,
                "hue": None,
                "has_contrast": False,
                "solarize": None,
                "sol_thresh": 0.5,
                "apply_norm": False,
                "mean": (0.0, 0.0, 0.0),
                "std": (1.0, 1.0, 1.0),
                "patch_idx": None,
                "patch_hw": (PATCH, PATCH),
                "patch_flatten": True,
                "trailing_ops": (),
                "trailing_params": [],
                "contrast_pivot": "image",
                "in_shapes": in_shapes,
            }
            if _can_use_triton_canvas(src_t, channels_ok=(ch == 3)):
                res = _launch_canvas_triton(src_t, ly0, lx0, vh, vw, frames_t, ch_last, info, sparse=False)
            else:
                res = _run_dense_cpu_or_torch(src_t, ly0, lx0, vh, vw, frames_t, is_video, ch_last, info)
            out = set_path(out, img_src, res)

        # Nearest-neighbor mask fields: preserve exact integer/bool dtype!
        for mask_src in plan.paired_mask_sources:
            mask_t = get_path(out, mask_src)
            res_m = _paired_nearest_crop_flip(mask_t, boxes, pre_flip, post_flip, out_h, out_w)
            out = set_path(out, mask_src, res_m)
    else:
        # Resize / RandomCrop / CenterCrop paired spatial: run vectorized spatial ops in order
        for si in plan.paired_spatial_indices:
            op = plan.ops[si]
            p = p_list[si]
            for k_idx, (src, tgt) in enumerate(zip(op.sources, op.targets)):
                interp = op.interpolation_for(src, k_idx)
                val = get_path(out, src)
                out = set_path(out, tgt, op.apply_batch_tensor(val, p, key=src, interpolation=interp))

    # Execute trailing single-field photometric / blur / normalize ops cleanly (e.g. ColorJitter + GaussianBlur + Normalize on image only)
    for pi in plan.paired_post_indices:
        op = plan.ops[pi]
        p = p_list[pi]
        if isinstance(op, Op):
            first_val = None
            for k_idx, (src, tgt) in enumerate(zip(op.sources, op.targets)):
                val = get_path(out, src)
                if first_val is None:
                    first_val = val
                res = run_trailing_ops((op,), (p,), val, compile_trailing=compile_trailing, reference=reference)
                out = set_path(out, tgt, res)
            if op.extra_targets:
                for ek, ev in zip(op.extra_targets, op.extra_outputs_batch(p, first_val)):
                    out = set_path(out, ek, ev)

    return out


# ===============================================================================================================
# 5. High-level execution helpers for PlanLoader (DecodedCanvas) & CompiledPipeline (dict batches)
# ===============================================================================================================
def execute_view_fast_canvas(
    canvas: Any,
    view_plan: PipelineViewPlan,
    params: Any,
    *,
    base_boxes: np.ndarray | None = None,
    device: Any = "cpu",
    reference: bool = False,
    compile_trailing: bool = False,
) -> Any | None:
    """Execute matched Site-2 ``FAST`` entries directly on a Site-1 ``DecodedCanvas`` (raw-tensor / codec-plan mode).

    Returns ``None`` if any branch cannot run via Site-2 (caller falls back cleanly to per-sample apply).
    """
    from .registry import select_fast

    if reference or not view_plan.matched_all:
        return None

    if view_plan.kind == "single":
        bp = view_plan.branches[0]
        assert bp is not None
        sel = select_fast("view", bp.codec, bp.signature, device, reference=reference)
        if not sel.matched or sel.entry is None:
            return None
        return sel.entry.fn(
            canvas,
            bp,
            params,
            base_boxes=base_boxes,
            compile_trailing=compile_trailing,
            reference=reference,
        )

    # MultiView over shared DecodedCanvas: zero re-decode and zero per-sample slicing!
    branch_params = params["branches"]
    results: list[Any] = []
    for bp, b_param in zip(view_plan.branches, branch_params):
        assert bp is not None
        sel = select_fast("view", bp.codec, bp.signature, device, reference=reference)
        if not sel.matched or sel.entry is None:
            return None
        res = sel.entry.fn(
            canvas,
            bp,
            b_param,
            base_boxes=base_boxes,
            compile_trailing=compile_trailing,
            reference=reference,
        )
        if res is None:
            return None
        results.append(res)

    if view_plan.is_named_multiview:
        return dict(zip(view_plan.branch_names, results))
    return results


def execute_view_fast_dict(
    batch: Mapping[str, Any],
    view_plan: PipelineViewPlan,
    params: Any,
    *,
    device: Any = "cpu",
    reference: bool = False,
    compile_trailing: bool = False,
    keep_unused: bool = True,
) -> dict[str, Any] | None:
    """Execute matched Site-2 ``FAST`` entries on a batched dict of tensors (``CompiledPipeline.apply_batch`` /
    ``PlanLoader.from_dataset``). Returns ``None`` to signal fallback when not all branches match."""
    from ..transforms._paths import get_path, set_path
    from .registry import select_fast

    if reference or not view_plan.matched_all:
        return None

    def _run_branch_dict(bp: BranchViewPlan, b_param: Any) -> dict[str, Any] | None:
        sel = select_fast("view", bp.codec, bp.signature, device, reference=reference)
        if not sel.matched or sel.entry is None:
            return None
        if bp.signature == ("img2d.paired_spatial",):
            return sel.entry.fn(
                batch,
                bp,
                b_param,
                compile_trailing=compile_trailing,
                reference=reference,
            )
        src_val = get_path(batch, bp.sources[0])
        res = sel.entry.fn(
            src_val,
            bp,
            b_param,
            compile_trailing=compile_trailing,
            reference=reference,
        )
        if res is None:
            return None
        out_b: dict[str, Any] = {}
        out_b = set_path(out_b, bp.targets[0], res)
        if bp.patch_mask_idx is not None and bp.extra_targets:
            p_list = [b_param] if bp.is_single_op else b_param
            pm_op = bp.ops[bp.patch_mask_idx]
            for ek, ev in zip(bp.extra_targets, pm_op.extra_outputs_batch(p_list[bp.patch_mask_idx], res)):
                out_b = set_path(out_b, ek, ev)
        return out_b

    if view_plan.kind == "single":
        bp = view_plan.branches[0]
        assert bp is not None
        branch_out = _run_branch_dict(bp, params)
        if branch_out is None:
            return None
        if bp.signature == ("img2d.paired_spatial",):
            return branch_out
        out = dict(batch)
        for k, v in branch_out.items():
            out[k] = v
        return out

    # MultiView dict batch
    branch_params = params["branches"]
    branch_dicts: list[dict[str, Any]] = []
    consumed_roots: set[str] = set()
    for bp, b_param in zip(view_plan.branches, branch_params):
        assert bp is not None
        for s in bp.sources:
            consumed_roots.add(s.split(".", 1)[0])
        bd = _run_branch_dict(bp, b_param)
        if bd is None:
            return None
        branch_dicts.append(bd)

    out_mv: dict[str, Any] = {}
    if keep_unused:
        for k, v in batch.items():
            if k not in consumed_roots and k != "_params":
                out_mv[k] = v
    if view_plan.is_named_multiview:
        for name, bd in zip(view_plan.branch_names, branch_dicts):
            out_mv[name] = bd
    else:
        out_mv[view_plan.multiview_target] = branch_dicts
    return out_mv


# ===============================================================================================================
# 6. Site-2 FAST Registry Registration
# ===============================================================================================================
def register_view_fast_paths() -> None:
    """Register all built-in Site-2 (``"view"``) entries into ``stable_datasets.fast.registry.FAST``."""
    from .registry import cuda_triton_available, register_fast

    specs = [
        # 1. img2d.dense_ssl: DecodedCanvas -> dense SSL views (RRC, Flip, ColorJitter, Grayscale, Solarize, Normalize)
        (
            "img2d",
            ("img2d.dense_ssl",),
            "img2d.dense_ssl",
            fast_img2d_dense_ssl,
            False,
            {"max_abs_diff": 1.0 / 255.0},
            "Fused 2D SSL view kernel reading directly from Site-1 DecodedCanvas",
        ),
        # 2. img2d.sparse_patches (exact full-image contrast pivot)
        (
            "img2d",
            ("img2d.sparse_patches", "image"),
            "img2d.sparse_patches",
            fast_img2d_sparse_patches,
            False,
            {"max_abs_diff": 1.0 / 255.0},
            "Fused 2D sparse patch token view (exact full-image contrast pivot)",
        ),
        # 3. img2d.sparse_patches (C2 sparse view-level contrast pivot)
        (
            "img2d",
            ("img2d.sparse_patches", "view"),
            "img2d.sparse_patches_c2",
            fast_img2d_sparse_patches,
            True,
            {"contrast_pivot": "view", "max_abs_diff": 1.0 / 255.0},
            "Fused 2D sparse patch token view (C2 visible-patches contrast pivot)",
        ),
        # 4. img2d.paired_spatial (bilinear image + nearest-neighbor integer mask)
        (
            "img2d",
            ("img2d.paired_spatial",),
            "img2d.paired_spatial",
            fast_img2d_paired_spatial,
            False,
            {"mask_exact": True, "max_abs_diff": 1.0 / 255.0},
            "Fused paired spatial view (bilinear image + exact nearest-neighbor integer mask)",
        ),
        # 5. video.dense_clips (fused view_frames Triton kernel + CPU path)
        (
            "video",
            ("video.dense_clips",),
            "video.dense_clips",
            fast_video_dense_clips,
            False,
            {"max_abs_diff": 1.0 / 255.0},
            "Fused video clip view kernel (view_frames)",
        ),
        # 6. video.sparse_patches (exact full-frame contrast pivot)
        (
            "video",
            ("video.sparse_patches", "image"),
            "video.sparse_patches",
            fast_video_sparse_patches,
            False,
            {"max_abs_diff": 1.0 / 255.0},
            "Fused video sparse patch token view (exact full-frame contrast pivot)",
        ),
        # 7. video.sparse_patches (C2 view-level contrast pivot)
        (
            "video",
            ("video.sparse_patches", "view"),
            "video.sparse_patches_c2",
            fast_video_sparse_patches,
            True,
            {"contrast_pivot": "view", "max_abs_diff": 1.0 / 255.0},
            "Fused video sparse patch token view (C2 visible-patches contrast pivot)",
        ),
    ]

    for codec, sig, base_name, fn, approx, tol, desc in specs:
        register_fast(
            "view",
            codec,
            sig,
            "cpu",
            name=f"{base_name}.cpu",
            fn=fn,
            approximate=approx,
            tolerance=tol,
            description=f"CPU {desc}",
            overwrite=True,
        )
        register_fast(
            "view",
            codec,
            sig,
            "cuda",
            name=f"{base_name}.gpu",
            fn=fn,
            approximate=approx,
            tolerance=tol,
            description=f"GPU Triton {desc}",
            available=cuda_triton_available,
            overwrite=True,
        )


register_view_fast_paths()
