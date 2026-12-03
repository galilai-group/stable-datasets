"""CPU Site-2 view kernels (numba): ``roi_align`` crop + ``Flip`` + ``ColorJitter`` + ``Grayscale`` + ``Solarize`` +
``Normalize`` fused over a batch of decoded images or video clips, the CPU twin of the Triton ``_canvas_view_kernel``,
and the separable Gaussian blur that follows them.

``roi_align(aligned=True)`` with ``sampling_ratio=sr`` averages ``sr x sr`` bilinear samples per output pixel; that is a
separable, banded weighting of the source rows and columns. Each output row is a short weighted sum of source rows
(a vectorized ``axpy`` over the whole contiguous row), whose few distinct columns then give the output pixels, so a
view reads each source pixel it needs once and never converts the unused rest of the canvas to float. Photometry runs
over the planar float32 output (cache resident), with the per-sample parameters the loader drew.

Dense views fill ``(B, 3, out_h, out_w)``; sparse views fill ``(B, S, 3, ph, pw)`` for the kept patches only. Clips
(``(B, T, H, W, 3)`` canvases, one box / flip / jitter draw per clip) compute their taps once per clip and fill
``(B, T, 3, out_h, out_w)`` (dense), ``(B, T, S, 3, ph, pw)`` (kept patches of every frame) or, for a tubelet
``PatchMask``, the kept ``(B, S, 3, tt, ph, pw)`` tubelets only -- decoded uint8 canvas to final tokens in one pass,
without a float ``(B, T, 3, H, W)`` temporary.

Every scalar in the inner loops is float32 (``F0`` / ``F1`` / ``np.float32(...)``): one float64 operand turns a loop
into scalar double arithmetic, several times slower than the vectorized float32 one.
"""

from __future__ import annotations

import numpy as np


try:
    import numba
except ImportError:  # the torch path in runners.py takes over
    numba = None


AVAILABLE = numba is not None

F0, F1 = np.float32(0.0), np.float32(1.0)
U1, U2, U3, U4, U5, U6, U7, U8, U9, U10, U11 = (np.uint64(i) for i in range(1, 12))  # unsigned: no negative-index wrap
LUMA = (np.float32(0.299), np.float32(0.587), np.float32(0.114))


if numba is not None:
    # No ``reassoc`` / ``contract``: with them a kernel JIT-compiled in this process and the same kernel loaded from the
    # on-disk cache by a spawned DataLoader worker differ in the last bit, so batches would depend on the worker count.
    _jit = numba.njit(cache=True, nogil=True, fastmath={"nnan", "ninf", "nsz", "arcp"})

    @_jit
    def _axis_taps(start, bin_, sr, extent, g0, n, rev, lo, w, weight):
        """Banded weights of output indices ``g0 .. g0 + n - 1`` along one axis (stored reversed when ``rev``):
        output ``g`` takes ``sum_k w[k, g - g0] * source[lo[g - g0] + k]``, torchvision's border rules (samples beyond
        ``[-1, extent]`` are zero, the last pixel is replicated), each of the ``sr`` samples weighing ``weight / sr``."""
        step = bin_ / sr
        kmax = w.shape[0]
        for i in range(n):
            o = n - 1 - i if rev else i
            ys = start + (g0 + i) * bin_
            base = 1 << 40
            for s in range(sr):
                pos = ys + (s + 0.5) * step - 0.5
                if pos >= -1.0 and pos <= extent:
                    lo_s = int(np.floor(max(pos, 0.0)))
                    base = min(base, min(lo_s, extent - 1))
            for k in range(kmax):
                w[k, o] = F0
            if base == 1 << 40:
                lo[o] = 0
                continue
            lo[o] = base
            for s in range(sr):
                pos = ys + (s + 0.5) * step - 0.5
                if pos >= -1.0 and pos <= extent:
                    yc = max(pos, 0.0)
                    lo_s = int(np.floor(yc))
                    if lo_s >= extent - 1:
                        lo_s = extent - 1
                        hi_s = lo_s
                        frac = 0.0
                    else:
                        hi_s = lo_s + 1
                        frac = yc - lo_s
                    w[min(lo_s - base, kmax - 1), o] += np.float32((1.0 - frac) * weight / sr)
                    w[min(hi_s - base, kmax - 1), o] += np.float32(frac * weight / sr)

    @_jit
    def _tile_taps(box, vh, vw, sr, flip, out_h, out_w, oy0, oh, ox0, ow, scale, wy, lo_y, wx, lo_x, ix, kx):
        """Taps of output rows ``oy0 .. oy0 + oh`` x columns ``ox0 .. ox0 + ow`` of one view (``roi_align`` of ``box`` to
        ``out_h x out_w``, mirrored when ``flip``) over a valid region of ``vh x vw``; returns the first source column
        the tile reads and the length in floats of the interleaved RGB row span it needs. A clip's frames share one
        view, so its tiles' taps are computed once and applied to every frame by ``_tile_apply``."""
        y0, x0 = box[0], box[1]
        bin_h = (box[2] - y0) / out_h
        bin_w = (box[3] - x0) / out_w
        _axis_taps(y0, bin_h, sr, vh, oy0, oh, False, lo_y, wy, scale)
        _axis_taps(x0, bin_w, sr, vw, out_w - ox0 - ow if flip else ox0, ow, flip, lo_x, wx, 1.0)
        cmin = vw
        cmax = -1
        for i in range(ow):
            cmin = min(cmin, lo_x[i])
            cmax = max(cmax, lo_x[i] + kx - 1)
        cmax = min(cmax, vw - 1)
        for i in range(ow):
            ix[i] = np.uint64((lo_x[i] - cmin) * 3)
        return cmin, (cmax - cmin + 1) * 3

    @_jit
    def _tile_apply(frame, ly0, lx0, vh, cmin, row_len, oh, ow, ky, kx, wy, lo_y, wx, ix, acc, dst):
        """One frame's tile into ``dst`` (3, oh, ow) float32 (values in [0, 1] for uint8 frames) with the taps of
        ``_tile_taps``; ``frame`` is the (H, W, 3) canvas, its valid region at (ly0, lx0). ``ky`` and ``kx`` are
        multiples of four (``_tap_counts``), the surplus taps weigh zero.

        Per output row: the weighted sum of its source rows over the contiguous RGB span (four rows per pass, one
        store per element), then the horizontal taps of every output pixel read twelve contiguous floats (four
        pixels x RGB) and write the three planes -- no gather, no per-channel pass over the span."""
        flat = frame.reshape(-1)
        stride = frame.shape[1] * 3
        c0 = (lx0 + cmin) * 3
        for j in range(row_len, row_len + 3 * kx):
            acc[j] = F0
        for oy in range(oh):
            for k0 in range(0, ky, 4):
                o0 = (ly0 + min(lo_y[oy] + k0, vh - 1)) * stride + c0
                o1 = (ly0 + min(lo_y[oy] + k0 + 1, vh - 1)) * stride + c0
                o2 = (ly0 + min(lo_y[oy] + k0 + 2, vh - 1)) * stride + c0
                o3 = (ly0 + min(lo_y[oy] + k0 + 3, vh - 1)) * stride + c0
                r0 = flat[o0 : o0 + row_len]
                r1 = flat[o1 : o1 + row_len]
                r2 = flat[o2 : o2 + row_len]
                r3 = flat[o3 : o3 + row_len]
                w0, w1, w2, w3 = wy[k0, oy], wy[k0 + 1, oy], wy[k0 + 2, oy], wy[k0 + 3, oy]
                if k0 == 0:
                    for j in range(row_len):
                        acc[j] = w0 * r0[j] + w1 * r1[j] + w2 * r2[j] + w3 * r3[j]
                else:
                    for j in range(row_len):
                        acc[j] += w0 * r0[j] + w1 * r1[j] + w2 * r2[j] + w3 * r3[j]
            pr, pg, pb = dst[0, oy], dst[1, oy], dst[2, oy]
            for g in range(0, kx, 4):
                for ox in range(ow):
                    p = ix[ox] + np.uint64(3 * g)
                    a0, a1, a2, a3 = wx[g, ox], wx[g + 1, ox], wx[g + 2, ox], wx[g + 3, ox]
                    vr = a0 * acc[p] + a1 * acc[p + U3] + a2 * acc[p + U6] + a3 * acc[p + U9]
                    vg = a0 * acc[p + U1] + a1 * acc[p + U4] + a2 * acc[p + U7] + a3 * acc[p + U10]
                    vb = a0 * acc[p + U2] + a1 * acc[p + U5] + a2 * acc[p + U8] + a3 * acc[p + U11]
                    if g == 0:
                        pr[ox], pg[ox], pb[ox] = vr, vg, vb
                    else:
                        pr[ox] += vr
                        pg[ox] += vg
                        pb[ox] += vb

    @_jit
    def _resample_tile(
        frame, ly0, lx0, vh, vw, box, sr, flip, out_h, out_w, oy0, oh, ox0, ow, scale, ky, kx,
        wy, lo_y, wx, lo_x, ix, acc, dst,
    ):  # fmt: skip
        """Output rows ``oy0 .. oy0 + oh`` x columns ``ox0 .. ox0 + ow`` of one view into ``dst`` (3, oh, ow) float32,
        values in [0, 1] for uint8 frames. ``frame`` is the sample's (H, W, 3) canvas, the valid region at (ly0, lx0)
        of size (vh, vw); ``ky`` / ``kx`` bound the taps an output pixel uses; the rest are scratch."""
        cmin, row_len = _tile_taps(
            box, vh, vw, sr, flip, out_h, out_w, oy0, oh, ox0, ow, scale, wy, lo_y, wx, lo_x, ix, kx
        )  # fmt: skip
        _tile_apply(frame, ly0, lx0, vh, cmin, row_len, oh, ow, ky, kx, wy, lo_y, wx, ix, acc, dst)

    @_jit
    def _brightness_luma(dst, bri, want_sum):
        """Brightness on a tile, and the sum of its Rec.601 luma when the contrast pivot needs it."""
        r = dst[0].reshape(-1)
        g = dst[1].reshape(-1)
        b = dst[2].reshape(-1)
        n = r.shape[0]
        if bri != F1:
            for i in range(n):
                r[i] = min(max(r[i] * bri, F0), F1)
                g[i] = min(max(g[i] * bri, F0), F1)
                b[i] = min(max(b[i] * bri, F0), F1)
        total = F0
        if want_sum:
            for i in range(n):
                total += LUMA[0] * r[i] + LUMA[1] * g[i] + LUMA[2] * b[i]
        return total

    @_jit
    def _hue_shift(r, g, b, hue):
        """``transforms.ops._adjust_hue_torch`` on planar float32 channels, in place: RGB -> HSV, hue + ``hue`` (mod 1),
        and back with the closed form ``v - v * s * clamp(min(k, 4 - k), 0, 1)``, ``k = (n + 6h) mod 6`` for the
        channels n = 5, 3, 1 -- branch-free arithmetic, so the loop vectorizes."""
        two, four, six, sixth = np.float32(2.0), np.float32(4.0), np.float32(6.0), np.float32(1.0 / 6.0)
        for i in range(r.shape[0]):
            rr, gg, bb = r[i], g[i], b[i]
            maxc = max(max(rr, gg), bb)
            cr = maxc - min(min(rr, gg), bb)
            eqc = cr == F0
            s = cr / (F1 if eqc else maxc)
            inv = F1 / (F1 if eqc else cr)
            rc = (maxc - rr) * inv
            gc = (maxc - gg) * inv
            bc = (maxc - bb) * inv
            hr = (bc - gc) if maxc == rr else F0
            hg = (two + rc - bc) if (maxc == gg and maxc != rr) else F0
            hb = (four + gc - rc) if (maxc != gg and maxc != rr) else F0
            h = (hr + hg + hb) * sixth + F1
            h = h - np.floor(h) + hue
            h = h - np.floor(h)
            hf = h * six
            vs = maxc * s
            k = hf + np.float32(5.0)
            k = k - six * np.floor(k * sixth)
            r[i] = maxc - vs * min(max(min(k, four - k), F0), F1)
            k = hf + np.float32(3.0)
            k = k - six * np.floor(k * sixth)
            g[i] = maxc - vs * min(max(min(k, four - k), F0), F1)
            k = hf + F1
            k = k - six * np.floor(k * sixth)
            b[i] = maxc - vs * min(max(min(k, four - k), F0), F1)

    @_jit
    def _photometry(dst, mu, con, sat, hue, gray, sol, sol_thresh, norm, mean, std):
        """Contrast around ``mu``, saturation, hue, grayscale, solarize, normalize on a tile, in place (brightness
        was applied by ``_brightness_luma``)."""
        r = dst[0].reshape(-1)
        g = dst[1].reshape(-1)
        b = dst[2].reshape(-1)
        n = r.shape[0]
        if con != F1 or sat != F1:
            for i in range(n):
                rr, gg, bb = r[i], g[i], b[i]
                if con != F1:
                    rr = min(max((rr - mu) * con + mu, F0), F1)
                    gg = min(max((gg - mu) * con + mu, F0), F1)
                    bb = min(max((bb - mu) * con + mu, F0), F1)
                if sat != F1:
                    lum = LUMA[0] * rr + LUMA[1] * gg + LUMA[2] * bb
                    rr = min(max((rr - lum) * sat + lum, F0), F1)
                    gg = min(max((gg - lum) * sat + lum, F0), F1)
                    bb = min(max((bb - lum) * sat + lum, F0), F1)
                r[i], g[i], b[i] = rr, gg, bb
        if hue != F0:
            _hue_shift(r, g, b, hue)
        if norm and not (gray or sol):
            m0, m1, m2, s0, s1, s2 = mean[0], mean[1], mean[2], std[0], std[1], std[2]
            for i in range(n):
                r[i] = (r[i] - m0) / s0
            for i in range(n):
                g[i] = (g[i] - m1) / s1
            for i in range(n):
                b[i] = (b[i] - m2) / s2
        elif gray or sol or norm:
            for i in range(n):
                rr, gg, bb = r[i], g[i], b[i]
                if gray:
                    lum = LUMA[0] * rr + LUMA[1] * gg + LUMA[2] * bb
                    rr, gg, bb = lum, lum, lum
                if sol:
                    rr = F1 - rr if rr >= sol_thresh else rr
                    gg = F1 - gg if gg >= sol_thresh else gg
                    bb = F1 - bb if bb >= sol_thresh else bb
                if norm:
                    rr = (rr - mean[0]) / std[0]
                    gg = (gg - mean[1]) / std[1]
                    bb = (bb - mean[2]) / std[2]
                r[i], g[i], b[i] = rr, gg, bb

    @_jit
    def _tap_counts(box, out_h, out_w):
        """Taps along y and x an output pixel can use over the batch's boxes (the widest source span per output pixel
        plus the bilinear neighbour and slack), rounded up to a multiple of four."""
        my = 0.0
        mx = 0.0
        for i in range(box.shape[0]):
            my = max(my, (box[i, 2] - box[i, 0]) / out_h)
            mx = max(mx, (box[i, 3] - box[i, 1]) / out_w)
        return (int(my) + 6) // 4 * 4, (int(mx) + 6) // 4 * 4

    @_jit
    def view_dense(
        canvas, ly0, lx0, vh, vw, box, flip, sr, jit, hue, sol, out_h, out_w, scale, sol_thresh, norm, mean, std, out,
    ):  # fmt: skip
        """Dense views of every sample of ``canvas`` (B, H, W, 3) into ``out`` (B, 3, out_h, out_w) float32.

        ``jit`` (B, 4) brightness / contrast / saturation factors and grayscale flag, ``hue`` (B,) and ``sol`` (B,)
        are empty arrays when the chain has no such op."""
        ky, kx = _tap_counts(box, out_h, out_w)
        wy = np.zeros((ky, out_h), np.float32)
        lo_y = np.zeros(out_h, np.int64)
        wx = np.zeros((kx, out_w), np.float32)
        lo_x = np.zeros(out_w, np.int64)
        ix = np.zeros(out_w, np.uint64)
        acc = np.zeros((canvas.shape[2] + kx) * 3, np.float32)
        has_j = jit.shape[0] > 0
        for b in range(canvas.shape[0]):
            _resample_tile(
                canvas[b], ly0[b], lx0[b], vh[b], vw[b], box[b], sr[b], flip[b], out_h, out_w, 0, out_h, 0, out_w,
                scale, ky, kx, wy, lo_y, wx, lo_x, ix, acc, out[b],
            )  # fmt: skip
            bri, con, sat, gray = F1, F1, F1, False
            if has_j:
                bri, con, sat, gray = jit[b, 0], jit[b, 1], jit[b, 2], jit[b, 3] != F0
            mu = F0
            if has_j:
                mu = _brightness_luma(out[b], bri, con != F1) / np.float32(out_h * out_w)
            _photometry(
                out[b], mu, con, sat, hue[b] if hue.shape[0] > 0 else F0, gray, sol.shape[0] > 0 and sol[b],
                sol_thresh, norm, mean, std,
            )  # fmt: skip

    @_jit
    def view_sparse(
        canvas, ly0, lx0, vh, vw, box, flip, sr, jit, hue, sol, patch_idx, out_h, out_w, ph, pw, scale, sol_thresh,
        norm, mean, std, out,
    ):  # fmt: skip
        """The ``patch_idx`` (B, S) patches of every sample's view into ``out`` (B, S, 3, ph, pw) float32, reading
        only their footprints. Contrast pivots on the mean luma of the kept patches (``contrast_pivot="view"``)."""
        s_n = patch_idx.shape[1]
        ky, kx = _tap_counts(box, out_h, out_w)
        gw = out_w // pw
        wy = np.zeros((ky, ph), np.float32)
        lo_y = np.zeros(ph, np.int64)
        wx = np.zeros((kx, pw), np.float32)
        lo_x = np.zeros(pw, np.int64)
        ix = np.zeros(pw, np.uint64)
        acc = np.zeros((canvas.shape[2] + kx) * 3, np.float32)
        has_j = jit.shape[0] > 0
        for b in range(canvas.shape[0]):
            bri, con, sat, gray = F1, F1, F1, False
            if has_j:
                bri, con, sat, gray = jit[b, 0], jit[b, 1], jit[b, 2], jit[b, 3] != F0
            total = F0
            for s in range(s_n):
                pi = patch_idx[b, s]
                _resample_tile(
                    canvas[b], ly0[b], lx0[b], vh[b], vw[b], box[b], sr[b], flip[b], out_h, out_w,
                    (pi // gw) * ph, ph, (pi % gw) * pw, pw, scale, ky, kx, wy, lo_y, wx, lo_x, ix, acc, out[b, s],
                )  # fmt: skip
                if has_j:
                    total += _brightness_luma(out[b, s], bri, con != F1)
            mu = total / np.float32(s_n * ph * pw) if con != F1 else F0
            for s in range(s_n):
                _photometry(
                    out[b, s], mu, con, sat, hue[b] if hue.shape[0] > 0 else F0, gray, sol.shape[0] > 0 and sol[b],
                    sol_thresh, norm, mean, std,
                )  # fmt: skip

    @_jit
    def view_dense_clips(
        canvas, ly0, lx0, vh, vw, box, flip, sr, jit, hue, sol, out_h, out_w, scale, sol_thresh, norm, mean, std,
        clip_pivot, out,
    ):  # fmt: skip
        """Dense views of every clip of ``canvas`` (B, T, H, W, 3) into ``out`` (B, T, 3, out_h, out_w) float32.

        A clip's frames share one box, flip and jitter draw, so its taps are computed once and each frame is
        resampled and colour-processed straight into ``out``, one frame at a time (the frame stays cache resident
        between the resample and the photometry). Contrast pivots on each frame's own mean luma, or on the whole clip's
        with ``clip_pivot`` (``contrast_pivot="view"``), which needs a second pass over the clip's frames."""
        n_t = canvas.shape[1]
        ky, kx = _tap_counts(box, out_h, out_w)
        wy = np.zeros((ky, out_h), np.float32)
        lo_y = np.zeros(out_h, np.int64)
        wx = np.zeros((kx, out_w), np.float32)
        lo_x = np.zeros(out_w, np.int64)
        ix = np.zeros(out_w, np.uint64)
        acc = np.zeros((canvas.shape[3] + kx) * 3, np.float32)
        has_j = jit.shape[0] > 0
        n_px = np.float32(out_h * out_w)
        for b in range(canvas.shape[0]):
            cmin, row_len = _tile_taps(
                box[b], vh[b], vw[b], sr[b], flip[b], out_h, out_w, 0, out_h, 0, out_w, scale, wy, lo_y, wx, lo_x, ix, kx
            )  # fmt: skip
            bri, con, sat, gray = F1, F1, F1, False
            if has_j:
                bri, con, sat, gray = jit[b, 0], jit[b, 1], jit[b, 2], jit[b, 3] != F0
            hue_b = hue[b] if hue.shape[0] > 0 else F0
            sol_b = sol.shape[0] > 0 and sol[b]
            total = F0
            for t in range(n_t):
                _tile_apply(canvas[b, t], ly0[b], lx0[b], vh[b], cmin, row_len, out_h, out_w, ky, kx, wy, lo_y, wx, ix, acc, out[b, t])  # fmt: skip
                mu = F0
                if has_j:
                    luma = _brightness_luma(out[b, t], bri, con != F1)
                    if clip_pivot:
                        total += luma
                        continue
                    mu = luma / n_px
                _photometry(out[b, t], mu, con, sat, hue_b, gray, sol_b, sol_thresh, norm, mean, std)
            if clip_pivot and has_j:
                mu = total / np.float32(n_t * out_h * out_w) if con != F1 else F0
                for t in range(n_t):
                    _photometry(out[b, t], mu, con, sat, hue_b, gray, sol_b, sol_thresh, norm, mean, std)

    @_jit
    def view_sparse_clips(
        canvas, ly0, lx0, vh, vw, box, flip, sr, jit, hue, sol, patch_idx, out_h, out_w, ph, pw, scale, sol_thresh,
        norm, mean, std, out,
    ):  # fmt: skip
        """The ``patch_idx`` (B, S) patches of every frame of every clip of ``canvas`` (B, T, H, W, 3) into ``out``
        (B, T, S, 3, ph, pw) float32, reading only their footprints, with the taps of each patch computed once per
        clip. Contrast pivots on the mean luma of every kept patch of the clip (``contrast_pivot="view"``)."""
        n_t = canvas.shape[1]
        s_n = patch_idx.shape[1]
        ky, kx = _tap_counts(box, out_h, out_w)
        gw = out_w // pw
        wy = np.zeros((ky, ph), np.float32)
        lo_y = np.zeros(ph, np.int64)
        wx = np.zeros((kx, pw), np.float32)
        lo_x = np.zeros(pw, np.int64)
        ix = np.zeros(pw, np.uint64)
        acc = np.zeros((canvas.shape[3] + kx) * 3, np.float32)
        has_j = jit.shape[0] > 0
        for b in range(canvas.shape[0]):
            bri, con, sat, gray = F1, F1, F1, False
            if has_j:
                bri, con, sat, gray = jit[b, 0], jit[b, 1], jit[b, 2], jit[b, 3] != F0
            total = F0
            for s in range(s_n):
                pi = patch_idx[b, s]
                cmin, row_len = _tile_taps(
                    box[b], vh[b], vw[b], sr[b], flip[b], out_h, out_w, (pi // gw) * ph, ph, (pi % gw) * pw, pw, scale,
                    wy, lo_y, wx, lo_x, ix, kx,
                )  # fmt: skip
                for t in range(n_t):
                    _tile_apply(canvas[b, t], ly0[b], lx0[b], vh[b], cmin, row_len, ph, pw, ky, kx, wy, lo_y, wx, ix, acc, out[b, t, s])  # fmt: skip
                    if has_j:
                        total += _brightness_luma(out[b, t, s], bri, con != F1)
            mu = total / np.float32(n_t * s_n * ph * pw) if con != F1 else F0
            for t in range(n_t):
                for s in range(s_n):
                    _photometry(
                        out[b, t, s], mu, con, sat, hue[b] if hue.shape[0] > 0 else F0, gray, sol.shape[0] > 0 and sol[b],
                        sol_thresh, norm, mean, std,
                    )  # fmt: skip

    @_jit
    def view_tubelets(
        canvas, ly0, lx0, vh, vw, box, flip, sr, jit, hue, sol, tube_idx, tt, out_h, out_w, ph, pw, scale, sol_thresh,
        norm, mean, std, out,
    ):  # fmt: skip
        """The kept tubelets ``tube_idx`` (B, S) (index ``(g_t * Gh + row) * Gw + col`` on the ``(T / tt, Gh, Gw)``
        grid) of every clip of ``canvas`` (B, T, H, W, 3) straight into ``out`` (B, S, 3, tt, ph, pw) float32, the
        ``(c, t, ph, pw)`` order of a Conv3d patch embedding: only the ``S * tt`` kept patch footprints are resampled,
        each with the cell's taps computed once for its ``tt`` frames. Needs no frame-level statistic, so the jitter's
        contrast must be inactive (the caller takes the dense path otherwise)."""
        s_n = tube_idx.shape[1]
        ky, kx = _tap_counts(box, out_h, out_w)
        gw = out_w // pw
        cells = (out_h // ph) * gw
        wy = np.zeros((ky, ph), np.float32)
        lo_y = np.zeros(ph, np.int64)
        wx = np.zeros((kx, pw), np.float32)
        lo_x = np.zeros(pw, np.int64)
        ix = np.zeros(pw, np.uint64)
        acc = np.zeros((canvas.shape[3] + kx) * 3, np.float32)
        tile = np.zeros((3, ph, pw), np.float32)
        has_j = jit.shape[0] > 0
        for b in range(canvas.shape[0]):
            bri, con, sat, gray = F1, F1, F1, False
            if has_j:
                bri, con, sat, gray = jit[b, 0], jit[b, 1], jit[b, 2], jit[b, 3] != F0
            hue_b = hue[b] if hue.shape[0] > 0 else F0
            sol_b = sol.shape[0] > 0 and sol[b]
            for s in range(s_n):
                ti = tube_idx[b, s]
                cell = ti % cells
                cmin, row_len = _tile_taps(
                    box[b], vh[b], vw[b], sr[b], flip[b], out_h, out_w, (cell // gw) * ph, ph, (cell % gw) * pw, pw,
                    scale, wy, lo_y, wx, lo_x, ix, kx,
                )  # fmt: skip
                for k in range(tt):
                    _tile_apply(canvas[b, (ti // cells) * tt + k], ly0[b], lx0[b], vh[b], cmin, row_len, ph, pw, ky, kx, wy, lo_y, wx, ix, acc, tile)  # fmt: skip
                    if has_j:
                        _brightness_luma(tile, bri, False)
                    _photometry(tile, F0, con, sat, hue_b, gray, sol_b, sol_thresh, norm, mean, std)
                    for c in range(3):
                        for y in range(ph):
                            for x in range(pw):
                                out[b, s, c, k, y, x] = tile[c, y, x]

    @_jit
    def _taps_pass(dst, taps, src, step):
        """``dst[p] += sum_k taps[k] * src[p + k * step]`` over all of ``dst``: long contiguous passes, four taps at a
        time."""
        m = dst.shape[0]
        nt = taps.shape[0]
        for k0 in range(0, nt, 4):
            k1, k2, k3 = min(k0 + 1, nt - 1), min(k0 + 2, nt - 1), min(k0 + 3, nt - 1)
            a0 = taps[k0]
            a1 = taps[k1] if k0 + 1 < nt else F0
            a2 = taps[k2] if k0 + 2 < nt else F0
            a3 = taps[k3] if k0 + 3 < nt else F0
            s0 = src[k0 * step : k0 * step + m]
            s1 = src[k1 * step : k1 * step + m]
            s2 = src[k2 * step : k2 * step + m]
            s3 = src[k3 * step : k3 * step + m]
            for p in range(m):
                dst[p] += a0 * s0[p] + a1 * s1[p] + a2 * s2[p] + a3 * s3[p]

    @_jit
    def _gauss_taps(sigma, size, out):
        half = (size - 1) / 2.0
        total = 0.0
        for k in range(size):
            v = np.exp(-0.5 * ((k - half) / sigma) ** 2)
            out[k] = v
            total += v
        for k in range(size):
            out[k] = np.float32(out[k] / total)

    @_jit
    def _pad_index(i, n, mirror):
        """Source index of padded position ``i``: torch's ``reflect`` (the edge pixel is not repeated), or
        ``replicate`` for images no larger than the half-kernel."""
        if i < 0:
            return -i if mirror else 0
        if i >= n:
            return 2 * (n - 1) - i if mirror else n - 1
        return i

    @_jit
    def _blur_planes(x, sigma, kh, kw, out):
        """Separable Gaussian blur of the samples of ``x`` (N, C, H, W) float32 with ``sigma > 0`` into ``out``, a
        kernel of ``kh x kw`` taps per sample. Each plane is padded once per pass, so every tap is one contiguous
        pass."""
        n, c, h, w = x.shape
        py, px = kh // 2, kw // 2
        mirror = h > py and w > px
        wp = w + 2 * px
        gy = np.empty(kh, np.float32)
        gx = np.empty(kw, np.float32)
        padh = np.zeros(h * wp + kw, np.float32)
        mid = np.empty(h * wp, np.float32)
        padv = np.empty((h + 2 * py) * w, np.float32)
        for i in range(n):
            if sigma[i] <= 0.0:
                continue
            _gauss_taps(sigma[i], kh, gy)
            _gauss_taps(sigma[i], kw, gx)
            for ch in range(c):
                src = x[i, ch]
                for y in range(h):
                    base = y * wp
                    padh[base + px : base + px + w] = src[y]
                    for xx in range(px):
                        padh[base + xx] = src[y, _pad_index(xx - px, w, mirror)]
                        padh[base + px + w + xx] = src[y, _pad_index(w + xx, w, mirror)]
                mid[:] = F0
                _taps_pass(mid, gx, padh, 1)
                for yy in range(h + 2 * py):
                    r = _pad_index(yy - py, h, mirror)
                    padv[yy * w : (yy + 1) * w] = mid[r * wp : r * wp + w]
                flat = out[i, ch].reshape(-1)
                flat[:] = F0
                _taps_pass(flat, gy, padv, w)


def _empty_out(shape):
    """``(tensor, array)``: an uninitialised float32 tensor and its numpy view. Inside a ``DataLoader`` worker the tensor
    is allocated directly in shared memory, so the batch crosses to the main process by file descriptor instead of being
    copied into shared memory when it is queued (a dense video batch is hundreds of megabytes)."""
    import torch

    if torch.utils.data.get_worker_info() is None:
        out = torch.empty(shape, dtype=torch.float32)
    else:
        n = int(np.prod(shape))
        out = torch.empty(0, dtype=torch.float32).set_(torch.UntypedStorage._new_shared(4 * n), 0, tuple(shape))
    return out, out.numpy()


def _canvas_array(src, ch_last: bool):
    """``src`` (B, H, W, 3) / (B, 3, H, W), uint8 or float32, on the CPU, as a contiguous channels-last numpy array;
    ``None`` for anything else (video clips, other dtypes or channel counts, CUDA)."""
    import torch

    if (
        not AVAILABLE
        or not isinstance(src, torch.Tensor)
        or src.device.type != "cpu"
        or src.ndim != 4
        or src.dtype not in (torch.uint8, torch.float32)
    ):
        return None
    x = src if ch_last else src.permute(0, 2, 3, 1)
    if x.shape[-1] != 3 or x.shape[0] == 0:
        return None
    return x.contiguous().numpy()


def _view_args(canvas, info, geometry):
    """The kernels' per-sample arrays and trailing scalars from a branch's ``extract_branch_arrays`` result."""
    ly0, lx0, vh, vw = (np.ascontiguousarray(a, np.int64) for a in geometry)
    jit, hue, sol = info["jitter"], info["hue"], info["solarize"]
    per_sample = (
        ly0,
        lx0,
        vh,
        vw,
        np.ascontiguousarray(info["boxes"], np.float32),
        np.ascontiguousarray(info["flip"], np.bool_),
        np.ascontiguousarray(info["sr"], np.int64),
        np.zeros((0, 4), np.float32) if jit is None else np.ascontiguousarray(jit, np.float32),
        np.zeros(0, np.float32) if hue is None else np.ascontiguousarray(hue, np.float32),
        np.zeros(0, np.bool_) if sol is None else np.ascontiguousarray(sol, np.bool_),
    )
    tail = (
        np.float32(1.0 / 255.0 if canvas.dtype == np.uint8 else 1.0),
        np.float32(0.0 if info["sol_thresh"] is None else info["sol_thresh"]),
        bool(info["apply_norm"]),
        np.zeros(3, np.float32) if info["mean"] is None else np.asarray(info["mean"], np.float32),
        np.ones(3, np.float32) if info["std"] is None else np.asarray(info["std"], np.float32),
    )
    return per_sample, tail


def dense_views(src, geometry, ch_last: bool, info):
    """Dense views of every image of ``src`` as a (B, 3, out_h, out_w) float32 tensor, or ``None`` when the numba
    kernel does not cover this input (the torch path then runs)."""

    canvas = _canvas_array(src, ch_last)
    if canvas is None:
        return None
    per_sample, (scale, thresh, norm, mean, std) = _view_args(canvas, info, geometry)
    out_h, out_w = info["out_h"], info["out_w"]
    out, arr = _empty_out((canvas.shape[0], 3, out_h, out_w))
    view_dense(canvas, *per_sample, out_h, out_w, scale, thresh, norm, mean, std, arr)
    return out


def sparse_views(src, geometry, ch_last: bool, info):
    """The kept patches of every image of ``src`` as (B, S, 3, ph, pw) float32, or ``None`` (see ``dense_views``)."""

    canvas = _canvas_array(src, ch_last)
    if canvas is None:
        return None
    per_sample, (scale, thresh, norm, mean, std) = _view_args(canvas, info, geometry)
    ph, pw = info["patch_hw"]
    idx = np.ascontiguousarray(info["patch_idx"], np.int64)
    out, arr = _empty_out((canvas.shape[0], idx.shape[1], 3, ph, pw))
    view_sparse(canvas, *per_sample, idx, info["out_h"], info["out_w"], ph, pw, scale, thresh, norm, mean, std, arr)
    return out


def _clip_array(src, ch_last: bool):
    """``src`` (B, T, H, W, 3) / (B, T, 3, H, W), uint8 or float32, on the CPU, as a contiguous channels-last numpy
    array; ``None`` for anything else (see ``_canvas_array``)."""
    import torch

    if (
        not AVAILABLE
        or not isinstance(src, torch.Tensor)
        or src.device.type != "cpu"
        or src.ndim != 5
        or src.dtype not in (torch.uint8, torch.float32)
    ):
        return None
    x = src if ch_last else src.permute(0, 1, 3, 4, 2)
    if x.shape[-1] != 3 or x.shape[0] == 0 or x.shape[1] == 0:
        return None
    return x.contiguous().numpy()


def dense_clips(src, geometry, ch_last: bool, info):
    """Dense views of every clip of ``src`` as a (B, T, 3, out_h, out_w) float32 tensor, or ``None`` when the numba
    kernel does not cover this input (the torch path then runs)."""

    canvas = _clip_array(src, ch_last)
    if canvas is None:
        return None
    per_sample, (scale, thresh, norm, mean, std) = _view_args(canvas, info, geometry)
    out_h, out_w = info["out_h"], info["out_w"]
    out, arr = _empty_out((*canvas.shape[:2], 3, out_h, out_w))
    clip_pivot = info["contrast_pivot"] == "view"
    view_dense_clips(canvas, *per_sample, out_h, out_w, scale, thresh, norm, mean, std, clip_pivot, arr)
    return out


def sparse_clips(src, geometry, ch_last: bool, info):
    """The kept patches of every frame of every clip of ``src`` as (B, T, S, 3, ph, pw) float32, or ``None``."""

    canvas = _clip_array(src, ch_last)
    if canvas is None:
        return None
    per_sample, (scale, thresh, norm, mean, std) = _view_args(canvas, info, geometry)
    ph, pw = info["patch_hw"]
    idx = np.ascontiguousarray(info["patch_idx"], np.int64)
    out, arr = _empty_out((*canvas.shape[:2], idx.shape[1], 3, ph, pw))
    view_sparse_clips(
        canvas, *per_sample, idx, info["out_h"], info["out_w"], ph, pw, scale, thresh, norm, mean, std, arr
    )
    return out


def tubelet_tokens(src, geometry, ch_last: bool, info, tube_idx, tubelet_size: int):
    """The kept tubelets ``tube_idx`` (B, S) of every clip of ``src`` as (B, S, 3, tt, ph, pw) float32 in one pass
    (see ``view_tubelets``), or ``None`` when the kernel does not cover this input or the jitter's contrast is
    active (it pivots on whole frames)."""

    if info["has_contrast"]:
        return None
    canvas = _clip_array(src, ch_last)
    if canvas is None:
        return None
    per_sample, (scale, thresh, norm, mean, std) = _view_args(canvas, info, geometry)
    ph, pw = info["patch_hw"]
    idx = np.ascontiguousarray(tube_idx, np.int64)
    out, arr = _empty_out((canvas.shape[0], idx.shape[1], 3, tubelet_size, ph, pw))
    view_tubelets(
        canvas, *per_sample, idx, tubelet_size, info["out_h"], info["out_w"], ph, pw, scale, thresh, norm, mean, std, arr
    )  # fmt: skip
    return out


def gaussian_blur(x, sigma, kernel_hw):
    """``x`` (N, C, H, W) float32 CPU tensor: its samples with ``sigma > 0`` Gaussian-blurred (``kernel_hw`` taps),
    the others unchanged, as a new tensor; ``None`` when numba is unavailable or ``x`` is not a float32 CPU tensor."""
    import torch

    if not AVAILABLE or x.device.type != "cpu" or x.dtype != torch.float32 or x.ndim != 4:
        return None
    src = x.contiguous()
    out = src.clone()
    _blur_planes(src.numpy(), np.ascontiguousarray(sigma, np.float32), kernel_hw[0], kernel_hw[1], out.numpy())
    return out
