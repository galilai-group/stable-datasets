"""Video clip ``view_frames`` / ``view_patches`` kernels and the Triton kernels shared by every view."""

from __future__ import annotations

from dataclasses import dataclass

import torch


try:
    import triton
    import triton.language as tl
except ImportError:  # parameter draws and CPU fast paths still import cleanly
    triton = None


MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
PATCH = 16


# ===============================================================================================================
# 1. Video clip view kernels (view_frames / view_patches)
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
        r0 = tl.minimum(tl.maximum(tl.floor(py - 0.5) - 1, 0.0), (H - KK) * 1.0).to(tl.int32)
        c0 = tl.minimum(tl.maximum(tl.floor(px - 0.5) - 1, 0.0), (W - KK) * 1.0).to(tl.int32)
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
        grayscale, optional solarize, and optional normalize. Supports dense in-place, sparse in-place (view-level
        contrast pivot), and dense-to-sparse gather (exact full-image contrast pivot)."""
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
    for name, t in (("box", p.box), ("flip", p.flip), ("jitter", p.jitter)):
        if t is not None and not t.is_contiguous():  # the kernels index these by row * width
            raise ValueError(f"Views.{name}: a contiguous tensor (call .contiguous() after column indexing)")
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
