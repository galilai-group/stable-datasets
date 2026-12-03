"""``torchvision.ops.roi_align`` (aligned, one box per frame) on uint8 channels-last frames, in numba.

torchvision's CPU kernel is one scalar loop over float32 NCHW frames: it needs the whole canvas converted to float and
costs ~2.5 ms for a 224 x 224 x 3 view with 2 x 2 samples per bin. This one reads the uint8 frames where they are,
with per-axis taps computed once per frame, and writes the NCHW float32 crops in [0, 1] (the same samples, the same
weights: equal to roi_align of ``frames.float() / 255`` up to float rounding). Single-threaded and GIL-free: the
loader's workers are the parallelism.
"""

from __future__ import annotations

import numpy as np


try:
    import numba
except ImportError:  # the torchvision path stays
    numba = None


def available() -> bool:
    return numba is not None


if numba is not None:

    @numba.njit(cache=True, nogil=True)
    def _taps(start, bin_size, grid, n_out, size):
        """For every sample along one axis (n_out * grid of them): the two source indices, the weight of the second,
        and whether the sample is inside (torchvision's bilinear_interpolate, float32)."""
        total = n_out * grid
        lo = np.empty(total, np.int64)
        hi = np.empty(total, np.int64)
        frac = np.empty(total, np.float32)
        ok = np.empty(total, np.bool_)
        half = np.float32(0.5)
        for p in range(n_out):
            for i in range(grid):
                v = start + np.float32(p) * bin_size + (np.float32(i) + half) * bin_size / np.float32(grid)
                k = p * grid + i
                ok[k] = not (v < np.float32(-1.0) or v > np.float32(size))
                if v <= np.float32(0.0):
                    v = np.float32(0.0)
                a = int(v)
                if a >= size - 1:
                    a = size - 1
                    b = a
                    v = np.float32(a)
                else:
                    b = a + 1
                lo[k], hi[k], frac[k] = a, b, v - np.float32(a)
        return lo, hi, frac, ok

    @numba.njit(cache=True, nogil=True)
    def _roi_align_u8(src, geo, boxes, sr, out):
        """src (N, H, W, C) uint8; geo (N, 4) int64: each frame's valid region (y0, x0, h, w); boxes (N, 4) float32:
        (y0, x0, y1, x1) in that region; sr (N,): samples per bin side (<= 0: ceil(box / bin)); out (N, C, oh, ow)."""
        n, C, oh, ow = out.shape
        one = np.float32(1.0)
        scale = np.float32(1.0 / 255.0)
        off = np.float32(0.5)
        for f in range(n):
            gy0, gx0, h, w = geo[f]
            by = boxes[f, 0] - off
            bx = boxes[f, 1] - off
            rh = boxes[f, 2] - boxes[f, 0]
            rw = boxes[f, 3] - boxes[f, 1]
            bh = rh / np.float32(oh)
            bw = rw / np.float32(ow)
            gh = sr[f] if sr[f] > 0 else int(np.ceil(rh / np.float32(oh)))
            gw = sr[f] if sr[f] > 0 else int(np.ceil(rw / np.float32(ow)))
            count = np.float32(max(gh * gw, 1))
            ylo, yhi, yfr, yok = _taps(by, bh, gh, oh, h)
            xlo, xhi, xfr, xok = _taps(bx, bw, gw, ow, w)
            for py in range(oh):
                for px in range(ow):
                    a0 = a1 = a2 = np.float32(0.0)
                    for iy in range(gh):
                        ky = py * gh + iy
                        if not yok[ky]:
                            continue
                        r0 = gy0 + ylo[ky]
                        r1 = gy0 + yhi[ky]
                        ly = yfr[ky]
                        hy = one - ly
                        for ix in range(gw):
                            kx = px * gw + ix
                            if not xok[kx]:
                                continue
                            c0 = gx0 + xlo[kx]
                            c1 = gx0 + xhi[kx]
                            lx = xfr[kx]
                            hx = one - lx
                            w1, w2, w3, w4 = hy * hx, hy * lx, ly * hx, ly * lx
                            a0 += (
                                w1 * np.float32(src[f, r0, c0, 0])
                                + w2 * np.float32(src[f, r0, c1, 0])
                                + w3 * np.float32(src[f, r1, c0, 0])
                                + w4 * np.float32(src[f, r1, c1, 0])
                            )
                            a1 += (
                                w1 * np.float32(src[f, r0, c0, 1])
                                + w2 * np.float32(src[f, r0, c1, 1])
                                + w3 * np.float32(src[f, r1, c0, 1])
                                + w4 * np.float32(src[f, r1, c1, 1])
                            )
                            a2 += (
                                w1 * np.float32(src[f, r0, c0, 2])
                                + w2 * np.float32(src[f, r0, c1, 2])
                                + w3 * np.float32(src[f, r1, c0, 2])
                                + w4 * np.float32(src[f, r1, c1, 2])
                            )
                    out[f, 0, py, px] = a0 / count * scale
                    out[f, 1, py, px] = a1 / count * scale
                    out[f, 2, py, px] = a2 / count * scale


def roi_align_u8(src, geo, boxes, sr, out_hw):
    """(N, C, oh, ow) float32 crops of ``src`` (N, H, W, C) uint8: see ``_roi_align_u8``."""
    out = np.empty((src.shape[0], src.shape[3], *out_hw), np.float32)
    _roi_align_u8(src, geo, np.ascontiguousarray(boxes, np.float32), np.ascontiguousarray(sr, np.int64), out)
    return out
