"""Decoding restart-coded JPEGs on the GPU, one lane per MCU for the entropy decode.

A converted frame store (storage._video_convert or storage._video_build) has a restart marker after every MCU: each MCU's
entropy-coded bits start at a known byte, with every DC predictor reset. So MCUs decode independently, with no
search for where a code starts (what general-purpose parallel Huffman decoders have to solve), and one lane per MCU
decodes its blocks' quantized DCT coefficients -- on the CUDA cores, where a GPU without JPEG engines leaves this to a
CPU core (nvJPEG's Huffman stage) and a GPU with them caps out at their rate.

    hdr = header(jpeg)                                  # tables and block layout of a frame (or a packed clip)
    coefs = decode_mcus(data, mcu_off, hdr)             # (n, blocks per MCU, 64) int16, natural order (Triton)
    coefs = decode_mcus_np(data, mcu_off, hdr)          # the same lane-parallel algorithm in numpy (the reference)

data: the bytes (a uint8 tensor / array, padded by at least 8 bytes); mcu_off: the byte where each MCU's entropy data
starts. Baseline, 8-bit, Huffman-coded, up to 3 components and 10 blocks per MCU; every table a frame's scan uses
(header() raises otherwise).

    pix = color_np(idct_np(coefs, hdr), hdr)            # (n, mcu_h, mcu_w, 3) uint8: libjpeg-turbo's pixels
    frame = frames_from_mcus(pix, rows, cols, h, w)     # a whole frame's MCUs, in raster order -> (h, w, 3)
"""

from contextlib import nullcontext
from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from .jpeg_restart import decode_mcus as decode_mcus_native


ZIGZAG = np.array(  # zigzag index -> natural index
    [0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20, 13, 6, 7, 14, 21,
     28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59, 52, 45, 38, 31, 39, 46, 53, 60, 61,
     54, 47, 55, 62, 63],
    np.int32,
)  # fmt: skip
MAX_BLOCKS = 10


def _lut(counts, symbols):
    """A Huffman table as a 16-bit lookup: entry (length << 8) | symbol for every 16-bit window starting with a code."""
    lut = np.zeros(1 << 16, np.uint16)
    code, k = 0, 0
    for length in range(1, 17):
        for _ in range(counts[length - 1]):
            lo = code << (16 - length)
            lut[lo : lo + (1 << (16 - length))] = (length << 8) | symbols[k]
            code, k = code + 1, k + 1
        code <<= 1
    return lut


def header(jpeg):
    """A baseline JPEG's entropy-decoding facts: {"lut": (4, 65536) uint16 -- DC 0, DC 1, AC 0, AC 1 --, "blocks":
    (MAX_BLOCKS, 3) int32 per block of an MCU (DC table, AC table, component), "nblocks", "quant": (4, 64) natural
    order, "comps": [(h, v, quant table)], "mcus": (rows, cols), "size": (h, w), "sos_end": where the scan's data starts}."""
    b = np.frombuffer(bytes(jpeg), np.uint8)
    assert b[0] == 0xFF and b[1] == 0xD8, "not a JPEG"
    i, tabs, quant, comps, scan, size = 2, {}, np.zeros((4, 64), np.int32), [], None, None
    while scan is None:
        m, L = b[i + 1], (int(b[i + 2]) << 8) | int(b[i + 3])
        seg = b[i + 4 : i + 2 + L]
        if m == 0xC4:  # DHT
            j = 0
            while j < len(seg):
                tc, th = seg[j] >> 4, seg[j] & 15
                counts = seg[j + 1 : j + 17].astype(int)
                n = int(counts.sum())
                tabs[(int(tc), int(th))] = _lut(counts, seg[j + 17 : j + 17 + n].astype(int))
                j += 17 + n
        elif m == 0xDB:  # DQT
            j = 0
            while j < len(seg):
                pq, tq = seg[j] >> 4, seg[j] & 15
                assert pq == 0, "16-bit quantization tables"
                quant[tq, ZIGZAG] = seg[j + 1 : j + 65]
                j += 65
        elif m == 0xC0:  # SOF0
            size = ((int(seg[1]) << 8) | int(seg[2]), (int(seg[3]) << 8) | int(seg[4]))
            for c in range(seg[5]):
                cid, hv, tq = seg[6 + 3 * c : 9 + 3 * c]
                comps.append((int(cid), int(hv >> 4), int(hv & 15), int(tq)))
        elif 0xC1 <= m <= 0xCF and m not in (0xC4, 0xC8, 0xCC):
            raise ValueError(f"not baseline Huffman (SOF {m:#x})")
        elif m == 0xDA:  # SOS
            scan = [(int(seg[1 + 2 * c]), int(seg[2 + 2 * c] >> 4), int(seg[2 + 2 * c] & 15)) for c in range(seg[0])]
        i += 2 + L
    assert size is not None and len(scan) == len(comps), "one interleaved scan of every component"
    lut = np.zeros((4, 1 << 16), np.uint16)
    for (tc, th), t in tabs.items():
        assert th < 2, "table ids 0 and 1 only"
        lut[2 * tc + th] = t
    blocks = []
    ids = [c[0] for c in comps]
    for cid, td, ta in scan:
        _, h, v, _ = comps[ids.index(cid)]
        for _ in range(h * v):
            blocks.append((td, 2 + ta, ids.index(cid)))
    assert len(blocks) <= MAX_BLOCKS
    hmax, vmax = max(c[1] for c in comps), max(c[2] for c in comps)
    rows, cols = -(-size[0] // (8 * vmax)), -(-size[1] // (8 * hmax))
    bl = np.zeros((MAX_BLOCKS, 3), np.int32)
    bl[: len(blocks)] = blocks
    return {
        "lut": lut,
        "blocks": bl,
        "nblocks": len(blocks),
        "quant": quant,
        "comps": [(h, v, tq) for _, h, v, tq in comps],
        "mcus": (rows, cols),
        "size": size,
        "sos_end": i,
    }


def mcu_offsets(jpeg, seg_len, sos_end):
    """Where each MCU's entropy data starts in a restart-coded JPEG: after the scan header, each segment followed by
    its 2-byte restart marker."""
    return sos_end + np.concatenate(([0], np.cumsum(np.asarray(seg_len, np.int64) + 2)[:-1]))


def decode_mcus_np(data, mcu_off, hdr):
    """The lane-parallel algorithm of the Triton kernel, in numpy: every MCU's blocks' coefficients, (n, nblocks, 64)
    int16 in natural order. Each step, every lane refills its bit buffer and decodes one Huffman symbol (and its
    value bits)."""
    data = np.concatenate([np.asarray(data, np.uint8), np.zeros(16, np.uint8)])
    n, nb_mcu = len(mcu_off), hdr["nblocks"]
    lut, blocks = hdr["lut"].astype(np.int64), hdr["blocks"]
    out = np.zeros((n, nb_mcu, 64), np.int16)
    bp = np.asarray(mcu_off, np.int64).copy()
    bb = np.zeros(n, np.uint64)
    nbits = np.zeros(n, np.int64)
    blk = np.zeros(n, np.int64)
    k = np.zeros(n, np.int64)
    pred = np.zeros((n, 3), np.int64)
    marker = np.zeros(n, bool)
    lanes = np.arange(n)
    active = np.ones(n, bool)
    while active.any():
        for _ in range(4):  # refill to at least 49 bits (a symbol and its value take at most 32)
            need = active & (nbits <= 48)
            byte = data[bp].astype(np.int64)
            nxt = data[bp + 1].astype(np.int64)
            ff = byte == 0xFF
            marker |= need & ff & (nxt != 0)  # a restart marker: the segment ended, feed zeros
            byte = np.where(marker, 0, byte)
            step = np.where(marker, 0, np.where(ff, 2, 1))
            bb = np.where(need, bb | (byte.astype(np.uint64) << (56 - nbits).astype(np.uint64)), bb)
            bp = np.where(need, bp + step, bp)
            nbits = np.where(need, nbits + 8, nbits)
        cur = np.minimum(blk, nb_mcu - 1)
        dc = k == 0
        tab = np.where(dc, blocks[cur, 0], blocks[cur, 1])
        e = lut[tab, (bb >> np.uint64(48)).astype(np.int64)]
        length, sym = e >> 8, e & 255
        bb = bb << length.astype(np.uint64)
        nbits -= length
        r, s = np.where(dc, 0, sym >> 4), np.where(dc, sym, sym & 15)
        val = (bb >> (64 - s).astype(np.uint64)).astype(np.int64)
        val = np.where(s == 0, 0, val)
        bb = np.where(s > 0, bb << s.astype(np.uint64), bb)
        nbits -= s
        val = np.where(val < (1 << np.maximum(s - 1, 0)), val - (1 << s) + 1, val)
        val = np.where(s == 0, 0, val)
        comp = blocks[cur, 2]
        p = pred[lanes, comp] + val
        pred[lanes, comp] = np.where(active & dc, p, pred[lanes, comp])
        kk = np.where(dc, 0, k + r)
        put = active & (dc | (s > 0)) & (kk < 64)
        out[lanes[put], cur[put], ZIGZAG[kk[put]]] = np.where(dc, p, val)[put]
        k = np.where(dc, 1, np.where(s > 0, kk + 1, np.where(r == 15, k + 16, 64)))  # ZRL or EOB
        nxt_blk = active & (k >= 64)
        blk = np.where(nxt_blk, blk + 1, blk)
        k = np.where(nxt_blk, 0, k)
        active &= blk < nb_mcu
    return out


# ---------------------------------------------------------------------------------------------------------------
# dequantization + IDCT (libjpeg's accurate integer IDCT, jidctint.c) and upsampling + colour (jdcolor.c / jdmerge.c):
# bit-exact with libjpeg-turbo's islow IDCT and its plain (not "fancy") upsampling, the mode nvJPEG also matches
# ---------------------------------------------------------------------------------------------------------------
CONST_BITS, PASS1_BITS = 13, 2
F = {  # FIX(x) = round(x * 2^13)
    "0_298631336": 2446, "0_390180644": 3196, "0_541196100": 4433, "0_765366865": 6270, "0_899976223": 7373,
    "1_175875602": 9633, "1_501321110": 12299, "1_847759065": 15137, "1_961570560": 16069, "2_053119869": 16819,
    "2_562915447": 20995, "3_072711026": 25172,
}  # fmt: skip


def _descale(x, n):
    return x if n == 0 else (x + (1 << (n - 1))) >> n


def _idct_1d(x, n_out, xp=np):
    """One 1-D pass of jpeg_idct_islow on x[0..7] (arrays), outputs descaled by n_out bits."""
    z1 = (x[2] + x[6]) * F["0_541196100"]
    tmp2 = z1 + x[6] * -F["1_847759065"]
    tmp3 = z1 + x[2] * F["0_765366865"]
    tmp0 = (x[0] + x[4]) << CONST_BITS
    tmp1 = (x[0] - x[4]) << CONST_BITS
    t10, t13, t11, t12 = tmp0 + tmp3, tmp0 - tmp3, tmp1 + tmp2, tmp1 - tmp2
    o0, o1, o2, o3 = x[7], x[5], x[3], x[1]
    z1, z2, z3, z4 = o0 + o3, o1 + o2, o0 + o2, o1 + o3
    z5 = (z3 + z4) * F["1_175875602"]
    o0, o1, o2, o3 = o0 * F["0_298631336"], o1 * F["2_053119869"], o2 * F["3_072711026"], o3 * F["1_501321110"]
    z1, z2 = z1 * -F["0_899976223"], z2 * -F["2_562915447"]
    z3, z4 = z3 * -F["1_961570560"] + z5, z4 * -F["0_390180644"] + z5
    o0, o1, o2, o3 = o0 + z1 + z3, o1 + z2 + z4, o2 + z2 + z3, o3 + z1 + z4
    return [
        _descale(t10 + o3, n_out), _descale(t11 + o2, n_out), _descale(t12 + o1, n_out), _descale(t13 + o0, n_out),
        _descale(t13 - o0, n_out), _descale(t12 - o1, n_out), _descale(t11 - o2, n_out), _descale(t10 - o3, n_out),
    ]  # fmt: skip


def _idct_matrix():
    """jpeg_idct_islow's 1-D pass as an exact integer matrix: within a pass it only adds and multiplies by constants,
    rounding once at the end, so pass(x) = descale(IDCT_M @ x, n). (8, 8) int64, out x in."""
    eye = [np.eye(8, dtype=np.int64)[k] for k in range(8)]
    return np.stack(_idct_1d(eye, 0), 0)


IDCT_M = None  # set below, once _idct_1d is defined


def idct_matrix_np(coefs, hdr):
    """idct_np through IDCT_M (the fused kernel's formulation): equal to it bit for bit."""
    q = hdr["quant"][block_quant(hdr)].astype(np.int64)
    x = (coefs.astype(np.int64) * q).reshape(*coefs.shape[:2], 8, 8)  # [..., k (row), c]
    ws = _descale(np.einsum("jk,...kc->...jc", IDCT_M, x), CONST_BITS - PASS1_BITS)  # columns
    out = _descale(np.einsum("...rc,jc->...rj", ws, IDCT_M), CONST_BITS + PASS1_BITS + 3)  # rows
    return _range_limit(out).astype(np.uint8).reshape(coefs.shape)


def fusable(hdr):
    """Whether the fused pixel kernel takes this layout: gray, or luma at the MCU's full size with each chroma
    component one block per MCU (4:2:0, 4:2:2, 4:4:0, 4:4:4)."""
    comps = hdr["comps"]
    return len(comps) == 1 or (
        len(comps) == 3
        and (comps[0][0], comps[0][1]) == (max(c[0] for c in comps), max(c[1] for c in comps))
        and all((h, v) == (1, 1) for h, v, _ in comps[1:])
    )


def pixels_np(coefs, hdr):
    """color_np(idct_np(coefs)) as the fused kernel computes it: per luma block, its upsampled chroma tiles come from
    the chroma IDCT with row- and column-selected copies of IDCT_M (plain upsampling picks rows and columns, and picking
    rows of a matrix product is the product with picked rows), so no gather is needed. Equal bit for bit."""
    comps = hdr["comps"]
    H0, V0 = comps[0][0], comps[0][1]
    q = hdr["quant"][block_quant(hdr)].astype(np.int64)
    x = (coefs.astype(np.int64) * q).reshape(*coefs.shape[:2], 8, 8)
    n = coefs.shape[0]

    def idct8(xb, mr, mc):
        ws = _descale(np.einsum("rk,nkc->nrc", mr, xb), CONST_BITS - PASS1_BITS)
        return _range_limit(_descale(np.einsum("nrc,jc->nrj", ws, mc), CONST_BITS + PASS1_BITS + 3))

    out = np.zeros((n, 8 * V0, 8 * H0, 1 if len(comps) == 1 else 3), np.uint8)
    rr = np.arange(8)
    for by in range(V0):
        for bx in range(H0):
            y = idct8(x[:, by * H0 + bx], IDCT_M, IDCT_M)
            if len(comps) == 1:
                out[:, by * 8 : by * 8 + 8, bx * 8 : bx * 8 + 8, 0] = y
                continue
            mr, mc = IDCT_M[(by * 8 + rr) // V0], IDCT_M[(bx * 8 + rr) // H0]
            cb = idct8(x[:, H0 * V0], mr, mc) - 128
            cr = idct8(x[:, H0 * V0 + 1], mr, mc) - 128
            half = 1 << 15
            r = y + ((_fix16(1.40200) * cr + half) >> 16)
            b = y + ((_fix16(1.77200) * cb + half) >> 16)
            g = y + ((-_fix16(0.34414) * cb + half - _fix16(0.71414) * cr) >> 16)
            out[:, by * 8 : by * 8 + 8, bx * 8 : bx * 8 + 8] = np.clip(np.stack([r, g, b], -1), 0, 255)
    return out


def _range_limit(x):
    """libjpeg's post-IDCT range limit: x + 128 clamped to 0..255 (wrapping as its 1024-entry table does)."""
    m = x & 1023
    return np.where(m < 128, m + 128, np.where(m < 512, 255, np.where(m < 896, 0, m - 896)))


IDCT_M = _idct_matrix()


def _reduced_idct_matrix(n_out: int) -> np.ndarray:
    """Exact anti-aliased ``(n_out, n_out)`` integer IDCT matrix obtained by averaging groups of ``8 // n_out``
    rows of ``IDCT_M`` and keeping the top ``n_out`` DCT frequencies."""
    if n_out == 8:
        return IDCT_M
    scale = 8 // n_out
    return np.round(IDCT_M.reshape(n_out, scale, 8).mean(axis=1)[:, :n_out]).astype(np.int64)


IDCT_MATS: dict[int, np.ndarray] = {n_out: _reduced_idct_matrix(n_out) for n_out in (8, 4, 2, 1)}


def _idct_rect_np(xb: np.ndarray, mr: np.ndarray, mc: np.ndarray) -> np.ndarray:
    """(n, 8, 8) dequantized coefficients -> (n, ny, nx) range-limited samples using top (ky, kx) DCT coeffs."""
    kr, kc = mr.shape[1], mc.shape[1]
    ws = _descale(np.einsum("rk,nkc->nrc", mr, xb[:, :kr, :kc]), CONST_BITS - PASS1_BITS)
    return _range_limit(_descale(np.einsum("nrc,jc->nrj", ws, mc), CONST_BITS + PASS1_BITS + 3))


def pixels_scaled_np(coefs: np.ndarray, hdr: dict, scale: int = 1) -> np.ndarray:
    """Reduced-size (or exact ``scale=1``) fused IDCT + chroma + RGB in numpy.

    ``scale`` in ``(1, 2, 4, 8)`` corresponds to 8x8 (``1/1``, bit-exact with ``pixels_np`` / libjpeg-turbo),
    4x4 (``1/2``), 2x2 (``1/4``), and 1x1 DC-only (``1/8``) luma IDCT, with chroma decoded at matched
    effective resolution ``min(8, N * V_max // v_c) x min(8, N * H_max // h_c)`` so 4:2:0 / 4:2:2 / 4:4:0
    retain full target chroma resolution without blurring.
    """
    if scale not in (1, 2, 4, 8):
        raise ValueError(f"scale must be one of (1, 2, 4, 8), got {scale!r}")
    if scale == 1:
        return pixels_np(coefs, hdr) if fusable(hdr) else color_np(idct_np(coefs, hdr), hdr)

    n = coefs.shape[0]
    comps = hdr["comps"]
    n_out = 8 // scale
    hmax, vmax = max(c[0] for c in comps), max(c[1] for c in comps)
    mh, mw = n_out * vmax, n_out * hmax
    ch = 1 if len(comps) == 1 else 3
    if n == 0:
        return np.zeros((0, mh, mw, ch), np.uint8)

    q = hdr["quant"][block_quant(hdr)].astype(np.int64)
    x = (coefs.astype(np.int64) * q).reshape(*coefs.shape[:2], 8, 8)
    half = 1 << 15

    if fusable(hdr):
        H0, V0 = comps[0][0], comps[0][1]
        my = IDCT_MATS[n_out]
        out = np.zeros((n, n_out * V0, n_out * H0, ch), np.uint8)
        rr = np.arange(n_out)
        if len(comps) > 1:
            ncy, ncx = min(8, n_out * V0), min(8, n_out * H0)
            mcy, mcx = IDCT_MATS[ncy], IDCT_MATS[ncx]
        for by in range(V0):
            for bx in range(H0):
                y = _idct_rect_np(x[:, by * H0 + bx], my, my)
                if len(comps) == 1:
                    out[:, by * n_out : by * n_out + n_out, bx * n_out : bx * n_out + n_out, 0] = y
                    continue
                mr = mcy[(by * n_out + rr) * ncy // (n_out * V0)]
                mc = mcx[(bx * n_out + rr) * ncx // (n_out * H0)]
                cb = _idct_rect_np(x[:, H0 * V0], mr, mc) - 128
                cr = _idct_rect_np(x[:, H0 * V0 + 1], mr, mc) - 128
                r = y + ((_fix16(1.40200) * cr + half) >> 16)
                b = y + ((_fix16(1.77200) * cb + half) >> 16)
                g = y + ((-_fix16(0.34414) * cb + half - _fix16(0.71414) * cr) >> 16)
                out[:, by * n_out : by * n_out + n_out, bx * n_out : bx * n_out + n_out] = np.clip(
                    np.stack([r, g, b], -1), 0, 255
                )
        return out

    # General fallback for non-fusable component sampling layouts (e.g. 4:1:1).
    py, px = np.mgrid[:mh, :mw]
    first = np.cumsum([0] + [h * v for h, v, _ in comps])
    planes = []
    for c_idx, (hc, vc, _) in enumerate(comps):
        ny_c = min(8, max(1, n_out * vmax // vc))
        nx_c = min(8, max(1, n_out * hmax // hc))
        # Clamp to supported power-of-2 IDCT matrix sizes.
        ny_c = min((s for s in (1, 2, 4, 8) if s >= ny_c), default=8)
        nx_c = min((s for s in (1, 2, 4, 8) if s >= nx_c), default=8)
        mr_c, mc_c = IDCT_MATS[ny_c], IDCT_MATS[nx_c]
        plane_blocks = np.empty((n, vc * hc, ny_c, nx_c), np.int64)
        for bi in range(vc * hc):
            plane_blocks[:, bi] = _idct_rect_np(x[:, first[c_idx] + bi], mr_c, mc_c)
        sy = py * (vc * ny_c) // mh
        sx = px * (hc * nx_c) // mw
        planes.append(plane_blocks[:, (sy // ny_c) * hc + sx // nx_c, sy % ny_c, sx % nx_c])
    if len(comps) == 1:
        return planes[0].astype(np.uint8)[..., None]
    y, cb, cr = planes[0], planes[1] - 128, planes[2] - 128
    r = y + ((_fix16(1.40200) * cr + half) >> 16)
    b = y + ((_fix16(1.77200) * cb + half) >> 16)
    g = y + ((-_fix16(0.34414) * cb + half - _fix16(0.71414) * cr) >> 16)
    return np.clip(np.stack([r, g, b], -1), 0, 255).astype(np.uint8)


def block_quant(hdr):
    """Per block of an MCU, its quantization table's index."""
    return np.array([hdr["comps"][c][2] for c in hdr["blocks"][: hdr["nblocks"], 2]], np.int32)


def idct_np(coefs, hdr):
    """(n, nblocks, 64) quantized coefficients -> (n, nblocks, 64) uint8 samples (row-major 8 x 8 per block)."""
    q = hdr["quant"][block_quant(hdr)].astype(np.int64)  # (nblocks, 64)
    x = (coefs.astype(np.int64) * q).reshape(*coefs.shape[:2], 8, 8)  # [..., row, col]
    ws = _idct_1d([x[..., k, :] for k in range(8)], CONST_BITS - PASS1_BITS)  # columns: ws[k][..., col]
    rows = [np.stack([ws[k][..., c] for c in range(8)], -1) for k in range(8)]  # rows[r][..., col]
    out = np.zeros(x.shape, np.int64)
    for r in range(8):
        res = _idct_1d([rows[r][..., c] for c in range(8)], CONST_BITS + PASS1_BITS + 3)
        for c in range(8):
            out[..., r, c] = res[c]
    return _range_limit(out).astype(np.uint8).reshape(coefs.shape)


def _fix16(x):
    return int(x * 65536 + 0.5)


def color_np(samples, hdr):
    """(n, nblocks, 64) samples -> (n, mcu_h, mcu_w, channels) uint8: chroma replicated (libjpeg-turbo's plain
    upsampling), YCbCr -> RGB with libjpeg's fixed-point tables; gray frames give one channel."""
    comps = hdr["comps"]
    hmax, vmax = max(c[0] for c in comps), max(c[1] for c in comps)
    MH, MW = 8 * vmax, 8 * hmax
    py, px = np.mgrid[:MH, :MW]
    first = np.cumsum([0] + [h * v for h, v, _ in comps])
    planes = []
    for c, (h, v, _) in enumerate(comps):
        sy, sx = py * v // vmax, px * h // hmax
        planes.append(samples[:, first[c] + (sy // 8) * h + sx // 8, (sy % 8) * 8 + sx % 8].astype(np.int64))
    if len(comps) == 1:
        return planes[0].astype(np.uint8)[..., None]
    y, cb, cr = planes[0], planes[1] - 128, planes[2] - 128
    half = 1 << 15
    r = y + ((_fix16(1.40200) * cr + half) >> 16)
    b = y + ((_fix16(1.77200) * cb + half) >> 16)
    g = y + ((-_fix16(0.34414) * cb + half - _fix16(0.71414) * cr) >> 16)
    return np.clip(np.stack([r, g, b], -1), 0, 255).astype(np.uint8)


def frames_from_mcus(tiles, rows, cols, h, w):
    """MCU tiles (rows * cols, mcu_h, mcu_w, ch) of one frame, in raster order -> the (h, w, ch) frame."""
    _, mh, mw, ch = tiles.shape
    return tiles.reshape(rows, cols, mh, mw, ch).transpose(0, 2, 1, 3, 4).reshape(rows * mh, cols * mw, ch)[:h, :w]


try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None

if triton is not None:

    @triton.jit
    def _decode_kernel(data, mcu_off, n, lut, blocks, zigzag, out, NB: tl.constexpr, LANES: tl.constexpr):
        lane = tl.program_id(0) * LANES + tl.arange(0, LANES)
        active = lane < n
        bp = tl.load(mcu_off + lane, mask=active, other=0)
        bb = tl.zeros([LANES], tl.uint64)
        nbits = tl.zeros([LANES], tl.int32)
        blk = tl.zeros([LANES], tl.int32)
        k = tl.zeros([LANES], tl.int32)
        p0 = tl.zeros([LANES], tl.int32)
        p1 = tl.zeros([LANES], tl.int32)
        p2 = tl.zeros([LANES], tl.int32)
        marker = tl.zeros([LANES], tl.int1)
        base = out + lane.to(tl.int64) * (NB * 64)
        while tl.max(active.to(tl.int32), 0) > 0:
            for _ in tl.static_range(4):
                need = active & (nbits <= 48)
                byte = tl.load(data + bp, mask=need, other=0).to(tl.int32)
                nxt = tl.load(data + bp + 1, mask=need, other=0).to(tl.int32)
                ff = byte == 0xFF
                marker = marker | (need & ff & (nxt != 0))
                byte = tl.where(marker, 0, byte)
                step = tl.where(marker, 0, tl.where(ff, 2, 1))
                bb = tl.where(need, bb | (byte.to(tl.uint64) << (56 - nbits).to(tl.uint64)), bb)
                bp = tl.where(need, bp + step, bp)
                nbits = tl.where(need, nbits + 8, nbits)
            cur = tl.minimum(blk, NB - 1)
            dc = k == 0
            tdc = tl.load(blocks + cur * 3, mask=active, other=0)
            tac = tl.load(blocks + cur * 3 + 1, mask=active, other=0)
            comp = tl.load(blocks + cur * 3 + 2, mask=active, other=0)
            tab = tl.where(dc, tdc, tac)
            e = tl.load(lut + tab * 65536 + (bb >> 48).to(tl.int32), mask=active, other=0).to(tl.int32)
            length = e >> 8
            sym = e & 255
            bb = bb << length.to(tl.uint64)
            nbits -= length
            r = tl.where(dc, 0, sym >> 4)
            s = tl.where(dc, sym, sym & 15)
            val = tl.where(s > 0, (bb >> (64 - s).to(tl.uint64)).to(tl.int32), 0)
            bb = tl.where(s > 0, bb << s.to(tl.uint64), bb)
            nbits -= s
            half = tl.where(s > 0, 1 << tl.maximum(s - 1, 0), 0)
            val = tl.where((s > 0) & (val < half), val - (1 << s) + 1, val)
            pred = tl.where(comp == 0, p0, tl.where(comp == 1, p1, p2)) + val
            upd = active & dc
            p0 = tl.where(upd & (comp == 0), pred, p0)
            p1 = tl.where(upd & (comp == 1), pred, p1)
            p2 = tl.where(upd & (comp == 2), pred, p2)
            kk = tl.where(dc, 0, k + r)
            put = active & (dc | (s > 0)) & (kk < 64)
            zz = tl.load(zigzag + tl.minimum(kk, 63), mask=put, other=0)
            tl.store(base + cur * 64 + zz, tl.where(dc, pred, val).to(tl.int16), mask=put)
            k = tl.where(dc, 1, tl.where(s > 0, kk + 1, tl.where(r == 15, k + 16, 64)))
            nb = active & (k >= 64)
            blk = tl.where(nb, blk + 1, blk)
            k = tl.where(nb, 0, k)
            active = active & (blk < NB)

    @triton.jit
    def _idct_1d_tl(x0, x1, x2, x3, x4, x5, x6, x7, N_OUT: tl.constexpr):
        z1 = (x2 + x6) * 4433
        tmp2 = z1 + x6 * -15137
        tmp3 = z1 + x2 * 6270
        tmp0 = (x0 + x4) << 13
        tmp1 = (x0 - x4) << 13
        t10 = tmp0 + tmp3
        t13 = tmp0 - tmp3
        t11 = tmp1 + tmp2
        t12 = tmp1 - tmp2
        z1 = x7 + x1
        z2 = x5 + x3
        z3 = x7 + x3
        z4 = x5 + x1
        z5 = (z3 + z4) * 9633
        o0 = x7 * 2446
        o1 = x5 * 16819
        o2 = x3 * 25172
        o3 = x1 * 12299
        z1 = z1 * -7373
        z2 = z2 * -20995
        z3 = z3 * -16069 + z5
        z4 = z4 * -3196 + z5
        o0 = o0 + z1 + z3
        o1 = o1 + z2 + z4
        o2 = o2 + z2 + z3
        o3 = o3 + z1 + z4
        r: tl.constexpr = 1 << (N_OUT - 1)
        return (
            (t10 + o3 + r) >> N_OUT,
            (t11 + o2 + r) >> N_OUT,
            (t12 + o1 + r) >> N_OUT,
            (t13 + o0 + r) >> N_OUT,
            (t13 - o0 + r) >> N_OUT,
            (t12 - o1 + r) >> N_OUT,
            (t11 - o2 + r) >> N_OUT,
            (t10 - o3 + r) >> N_OUT,
        )

    @triton.jit
    def _range_limit_tl(x):
        m = x & 1023
        return tl.where(m < 128, m + 128, tl.where(m < 512, 255, tl.where(m < 896, 0, m - 896)))

    @triton.jit
    def _idct_kernel(coefs, bq, quant, scratch, out, total, NB: tl.constexpr, P: tl.constexpr):
        g = tl.program_id(0) * P + tl.arange(0, P)[:, None]  # blocks
        c = tl.arange(0, 8)[None, :]
        ok = (g < total) & (c < 8)
        qb = quant + tl.load(bq + g % NB, mask=g < total, other=0) * 64
        src = coefs + g.to(tl.int64) * 64
        ws = scratch + g.to(tl.int64) * 64
        # pass 1: columns; x_k = row k of every column
        w0, w1, w2, w3, w4, w5, w6, w7 = _idct_1d_tl(
            tl.load(src + c, mask=ok, other=0).to(tl.int32) * tl.load(qb + c, mask=ok, other=0),
            tl.load(src + 8 + c, mask=ok, other=0).to(tl.int32) * tl.load(qb + 8 + c, mask=ok, other=0),
            tl.load(src + 16 + c, mask=ok, other=0).to(tl.int32) * tl.load(qb + 16 + c, mask=ok, other=0),
            tl.load(src + 24 + c, mask=ok, other=0).to(tl.int32) * tl.load(qb + 24 + c, mask=ok, other=0),
            tl.load(src + 32 + c, mask=ok, other=0).to(tl.int32) * tl.load(qb + 32 + c, mask=ok, other=0),
            tl.load(src + 40 + c, mask=ok, other=0).to(tl.int32) * tl.load(qb + 40 + c, mask=ok, other=0),
            tl.load(src + 48 + c, mask=ok, other=0).to(tl.int32) * tl.load(qb + 48 + c, mask=ok, other=0),
            tl.load(src + 56 + c, mask=ok, other=0).to(tl.int32) * tl.load(qb + 56 + c, mask=ok, other=0),
            11,
        )
        tl.store(ws + c, w0, mask=ok)
        tl.store(ws + 8 + c, w1, mask=ok)
        tl.store(ws + 16 + c, w2, mask=ok)
        tl.store(ws + 24 + c, w3, mask=ok)
        tl.store(ws + 32 + c, w4, mask=ok)
        tl.store(ws + 40 + c, w5, mask=ok)
        tl.store(ws + 48 + c, w6, mask=ok)
        tl.store(ws + 56 + c, w7, mask=ok)
        tl.debug_barrier()
        # pass 2: rows (now indexed by c); y_j = column j of every row
        r = c * 8
        y0, y1, y2, y3, y4, y5, y6, y7 = _idct_1d_tl(
            tl.load(ws + r, mask=ok, other=0),
            tl.load(ws + r + 1, mask=ok, other=0),
            tl.load(ws + r + 2, mask=ok, other=0),
            tl.load(ws + r + 3, mask=ok, other=0),
            tl.load(ws + r + 4, mask=ok, other=0),
            tl.load(ws + r + 5, mask=ok, other=0),
            tl.load(ws + r + 6, mask=ok, other=0),
            tl.load(ws + r + 7, mask=ok, other=0),
            18,
        )
        dst = out + g.to(tl.int64) * 64 + r
        tl.store(dst, _range_limit_tl(y0).to(tl.uint8), mask=ok)
        tl.store(dst + 1, _range_limit_tl(y1).to(tl.uint8), mask=ok)
        tl.store(dst + 2, _range_limit_tl(y2).to(tl.uint8), mask=ok)
        tl.store(dst + 3, _range_limit_tl(y3).to(tl.uint8), mask=ok)
        tl.store(dst + 4, _range_limit_tl(y4).to(tl.uint8), mask=ok)
        tl.store(dst + 5, _range_limit_tl(y5).to(tl.uint8), mask=ok)
        tl.store(dst + 6, _range_limit_tl(y6).to(tl.uint8), mask=ok)
        tl.store(dst + 7, _range_limit_tl(y7).to(tl.uint8), mask=ok)

    @triton.jit
    def _plane(samples, m, py, px, ok, FIRST: tl.constexpr, H: tl.constexpr, V: tl.constexpr, HMAX: tl.constexpr,
               VMAX: tl.constexpr, NB: tl.constexpr):  # fmt: skip
        sy = py * V // VMAX
        sx = px * H // HMAX
        blk = FIRST + (sy // 8) * H + sx // 8
        return tl.load(samples + m * (NB * 64) + blk * 64 + (sy % 8) * 8 + sx % 8, mask=ok, other=0).to(tl.int32)

    @triton.jit
    def _color_kernel(samples, out, out_off, sy, sx, sc, n, NB: tl.constexpr, NCOMP: tl.constexpr, H0: tl.constexpr,
                      V0: tl.constexpr, H1: tl.constexpr, V1: tl.constexpr, H2: tl.constexpr, V2: tl.constexpr,
                      HMAX: tl.constexpr, VMAX: tl.constexpr, P: tl.constexpr, PIX: tl.constexpr):  # fmt: skip
        """Upsampling + colour of P MCUs, written at out + out_off[m] + y * sy + x * sx + channel * sc (MCU tiles, or
        the frame canvas)."""
        m = tl.program_id(0) * P + tl.arange(0, P)[:, None]
        pix = tl.arange(0, PIX)[None, :]
        MW: tl.constexpr = 8 * HMAX
        py = pix // MW
        px = pix % MW
        ok = (m < n) & (pix < PIX)
        m64 = m.to(tl.int64)
        dst = out + tl.load(out_off + m, mask=m < n, other=0) + py * sy + px * sx
        y = _plane(samples, m64, py, px, ok, 0, H0, V0, HMAX, VMAX, NB)
        if NCOMP == 1:
            tl.store(dst, y.to(tl.uint8), mask=ok)
        else:
            cb = _plane(samples, m64, py, px, ok, H0 * V0, H1, V1, HMAX, VMAX, NB) - 128
            cr = _plane(samples, m64, py, px, ok, H0 * V0 + H1 * V1, H2, V2, HMAX, VMAX, NB) - 128
            r = tl.minimum(tl.maximum(y + ((91881 * cr + 32768) >> 16), 0), 255)
            b = tl.minimum(tl.maximum(y + ((116130 * cb + 32768) >> 16), 0), 255)
            g = tl.minimum(tl.maximum(y + ((-22554 * cb + 32768 - 46802 * cr) >> 16), 0), 255)
            tl.store(dst, r.to(tl.uint8), mask=ok)
            tl.store(dst + sc, g.to(tl.uint8), mask=ok)
            tl.store(dst + 2 * sc, b.to(tl.uint8), mask=ok)

    @triton.jit
    def _idct8_tl(x, mr, mc):
        """x (P, 8, 8) dequantized coefficients -> samples: descale(descale(mr @ x) @ mc^T), range-limited."""
        ws = (tl.sum(mr[None, :, :, None] * x[:, None, :, :], axis=2) + 1024) >> 11
        o = (tl.sum(ws[:, :, None, :] * mc[None, None, :, :], axis=3) + 131072) >> 18
        return _range_limit_tl(o)

    @triton.jit
    def _pixels_kernel(coefs, bq, quant, mat, out, out_off, n, sy, sx, sc, NB: tl.constexpr, NCOMP: tl.constexpr,
                       H0: tl.constexpr, V0: tl.constexpr, P: tl.constexpr):  # fmt: skip
        """Dequantization, the IDCT, plain upsampling and colour of P MCUs, written at out + out_off[m] + y * sy +
        x * sx + channel * sc (MCU tiles, or the frame canvas). Chroma tiles per luma block come from the chroma IDCT
        with row/column-selected IDCT matrices (pixels_np)."""
        m = tl.program_id(0) * P + tl.arange(0, P)[:, None, None]
        ok = m < n
        k = tl.arange(0, 8)[None, :, None]
        c = tl.arange(0, 8)[None, None, :]
        rr = tl.arange(0, 8)
        full = tl.load(mat + rr[:, None] * 8 + rr[None, :])
        src = coefs + m.to(tl.int64) * (NB * 64)
        dst = out + tl.load(out_off + m, mask=ok, other=0)
        for by in tl.static_range(V0):
            for bx in tl.static_range(H0):
                b = by * H0 + bx
                qy = quant + tl.load(bq + b) * 64
                x = tl.load(src + b * 64 + k * 8 + c, mask=ok, other=0).to(tl.int32) * tl.load(qy + k * 8 + c)
                y = _idct8_tl(x, full, full)
                at = dst + (by * 8 + k) * sy + (bx * 8 + c) * sx
                if NCOMP == 1:
                    tl.store(at, y.to(tl.uint8), mask=ok)
                else:
                    mr = tl.load(mat + ((by * 8 + rr) // V0)[:, None] * 8 + rr[None, :])
                    mc = tl.load(mat + ((bx * 8 + rr) // H0)[:, None] * 8 + rr[None, :])
                    qb = quant + tl.load(bq + H0 * V0) * 64
                    qr = quant + tl.load(bq + H0 * V0 + 1) * 64
                    xb = tl.load(src + (H0 * V0) * 64 + k * 8 + c, mask=ok, other=0).to(tl.int32)
                    xr = tl.load(src + (H0 * V0 + 1) * 64 + k * 8 + c, mask=ok, other=0).to(tl.int32)
                    cb = _idct8_tl(xb * tl.load(qb + k * 8 + c), mr, mc) - 128
                    cr = _idct8_tl(xr * tl.load(qr + k * 8 + c), mr, mc) - 128
                    red = tl.minimum(tl.maximum(y + ((91881 * cr + 32768) >> 16), 0), 255)
                    blue = tl.minimum(tl.maximum(y + ((116130 * cb + 32768) >> 16), 0), 255)
                    green = tl.minimum(tl.maximum(y + ((-22554 * cb + 32768 - 46802 * cr) >> 16), 0), 255)
                    tl.store(at, red.to(tl.uint8), mask=ok)
                    tl.store(at + sc, green.to(tl.uint8), mask=ok)
                    tl.store(at + 2 * sc, blue.to(tl.uint8), mask=ok)

    @triton.jit
    def _pixels_scaled_kernel(
        coefs,
        bq,
        quant,
        mat_y,
        mat_cy,
        mat_cx,
        out,
        out_off,
        n,
        sy,
        sx,
        sc,
        NB: tl.constexpr,
        NCOMP: tl.constexpr,
        H0: tl.constexpr,
        V0: tl.constexpr,
        N: tl.constexpr,
        NCY: tl.constexpr,
        NCX: tl.constexpr,
        P: tl.constexpr,
    ):
        """Reduced-size 4x4 (1/2) or 2x2 (1/4) IDCT + matched chroma + RGB written straight to canvas/tiles."""
        m = tl.program_id(0) * P + tl.arange(0, P)[:, None, None]
        ok = m < n
        ky = tl.arange(0, N)[None, :, None]
        kx = tl.arange(0, N)[None, None, :]
        rr_n = tl.arange(0, N)
        full_y = tl.load(mat_y + rr_n[:, None] * N + rr_n[None, :])
        src = coefs + m.to(tl.int64) * (NB * 64)
        dst = out + tl.load(out_off + m, mask=ok, other=0)
        if NCOMP > 1:
            rr_cy = tl.arange(0, NCY)
            rr_cx = tl.arange(0, NCX)
            cy_k = rr_cy[None, :, None]
            cx_k = rr_cx[None, None, :]
            qb = quant + tl.load(bq + H0 * V0) * 64
            qr = quant + tl.load(bq + H0 * V0 + 1) * 64
            xb = tl.load(src + (H0 * V0) * 64 + cy_k * 8 + cx_k, mask=ok, other=0).to(tl.int32) * tl.load(
                qb + cy_k * 8 + cx_k
            )
            xr = tl.load(src + (H0 * V0 + 1) * 64 + cy_k * 8 + cx_k, mask=ok, other=0).to(tl.int32) * tl.load(
                qr + cy_k * 8 + cx_k
            )
        for by in tl.static_range(V0):
            for bx in tl.static_range(H0):
                b = by * H0 + bx
                qy = quant + tl.load(bq + b) * 64
                xy = tl.load(src + b * 64 + ky * 8 + kx, mask=ok, other=0).to(tl.int32) * tl.load(qy + ky * 8 + kx)
                y = _idct8_tl(xy, full_y, full_y)
                at = dst + (by * N + ky) * sy + (bx * N + kx) * sx
                if NCOMP == 1:
                    tl.store(at, y.to(tl.uint8), mask=ok)
                else:
                    mr = tl.load(mat_cy + ((by * N + rr_n) * NCY // (N * V0))[:, None] * NCY + rr_cy[None, :])
                    mc = tl.load(mat_cx + ((bx * N + rr_n) * NCX // (N * H0))[:, None] * NCX + rr_cx[None, :])
                    cb = _idct8_tl(xb, mr, mc) - 128
                    cr = _idct8_tl(xr, mr, mc) - 128
                    red = tl.minimum(tl.maximum(y + ((91881 * cr + 32768) >> 16), 0), 255)
                    blue = tl.minimum(tl.maximum(y + ((116130 * cb + 32768) >> 16), 0), 255)
                    green = tl.minimum(tl.maximum(y + ((-22554 * cb + 32768 - 46802 * cr) >> 16), 0), 255)
                    tl.store(at, red.to(tl.uint8), mask=ok)
                    tl.store(at + sc, green.to(tl.uint8), mask=ok)
                    tl.store(at + 2 * sc, blue.to(tl.uint8), mask=ok)

    @triton.jit
    def _dc_chroma_2x2_tl(x00, x01, x10, x11, sy_sign: tl.constexpr, sx_sign: tl.constexpr):
        w0 = (x00 * 8192 + sy_sign * x10 * 7423 + 1024) >> 11
        w1 = (x01 * 8192 + sy_sign * x11 * 7423 + 1024) >> 11
        return _range_limit_tl((w0 * 8192 + sx_sign * w1 * 7423 + 131072) >> 18) - 128

    @triton.jit
    def _pixels_dc_kernel(
        coefs,
        bq,
        quant,
        out,
        out_off,
        n,
        sy,
        sx,
        sc,
        NB: tl.constexpr,
        NCOMP: tl.constexpr,
        H0: tl.constexpr,
        V0: tl.constexpr,
        P: tl.constexpr,
    ):
        """1/8 DC-only luma IDCT (1x1 per 8x8 luma block) + matched 1x1/1x2/2x1/2x2 chroma IDCT in registers."""
        m = tl.program_id(0) * P + tl.arange(0, P)
        ok = m < n
        src = coefs + m.to(tl.int64) * (NB * 64)
        dst = out + tl.load(out_off + m, mask=ok, other=0)
        if NCOMP > 1:
            qb = quant + tl.load(bq + H0 * V0) * 64
            qr = quant + tl.load(bq + H0 * V0 + 1) * 64
            cb_base = src + (H0 * V0) * 64
            cr_base = src + (H0 * V0 + 1) * 64
            b00 = tl.load(cb_base, mask=ok, other=0).to(tl.int32) * tl.load(qb)
            r00 = tl.load(cr_base, mask=ok, other=0).to(tl.int32) * tl.load(qr)
            if H0 == 2:
                b01 = tl.load(cb_base + 1, mask=ok, other=0).to(tl.int32) * tl.load(qb + 1)
                r01 = tl.load(cr_base + 1, mask=ok, other=0).to(tl.int32) * tl.load(qr + 1)
            if V0 == 2:
                b10 = tl.load(cb_base + 8, mask=ok, other=0).to(tl.int32) * tl.load(qb + 8)
                r10 = tl.load(cr_base + 8, mask=ok, other=0).to(tl.int32) * tl.load(qr + 8)
            if H0 == 2 and V0 == 2:
                b11 = tl.load(cb_base + 9, mask=ok, other=0).to(tl.int32) * tl.load(qb + 9)
                r11 = tl.load(cr_base + 9, mask=ok, other=0).to(tl.int32) * tl.load(qr + 9)
        for by in tl.static_range(V0):
            for bx in tl.static_range(H0):
                b = by * H0 + bx
                qy = quant + tl.load(bq + b) * 64
                dc_y = tl.load(src + b * 64, mask=ok, other=0).to(tl.int32) * tl.load(qy)
                y = _range_limit_tl((dc_y + 4) >> 3)
                at = dst + by * sy + bx * sx
                if NCOMP == 1:
                    tl.store(at, y.to(tl.uint8), mask=ok)
                else:
                    if H0 == 2 and V0 == 2:
                        s_y = 1 if by == 0 else -1
                        s_x = 1 if bx == 0 else -1
                        cb = _dc_chroma_2x2_tl(b00, b01, b10, b11, s_y, s_x)
                        cr = _dc_chroma_2x2_tl(r00, r01, r10, r11, s_y, s_x)
                    elif H0 == 2 and V0 == 1:
                        s_x = 1 if bx == 0 else -1
                        wb0 = (b00 * 8192 + 1024) >> 11
                        wb1 = (b01 * 8192 + 1024) >> 11
                        wr0 = (r00 * 8192 + 1024) >> 11
                        wr1 = (r01 * 8192 + 1024) >> 11
                        cb = _range_limit_tl((wb0 * 8192 + s_x * wb1 * 7423 + 131072) >> 18) - 128
                        cr = _range_limit_tl((wr0 * 8192 + s_x * wr1 * 7423 + 131072) >> 18) - 128
                    elif H0 == 1 and V0 == 2:
                        s_y = 1 if by == 0 else -1
                        wb = (b00 * 8192 + s_y * b10 * 7423 + 1024) >> 11
                        wr = (r00 * 8192 + s_y * r10 * 7423 + 1024) >> 11
                        cb = _range_limit_tl((wb * 8192 + 131072) >> 18) - 128
                        cr = _range_limit_tl((wr * 8192 + 131072) >> 18) - 128
                    else:
                        cb = _range_limit_tl((b00 + 4) >> 3) - 128
                        cr = _range_limit_tl((r00 + 4) >> 3) - 128
                    red = tl.minimum(tl.maximum(y + ((91881 * cr + 32768) >> 16), 0), 255)
                    blue = tl.minimum(tl.maximum(y + ((116130 * cb + 32768) >> 16), 0), 255)
                    green = tl.minimum(tl.maximum(y + ((-22554 * cb + 32768 - 46802 * cr) >> 16), 0), 255)
                    tl.store(at, red.to(tl.uint8), mask=ok)
                    tl.store(at + sc, green.to(tl.uint8), mask=ok)
                    tl.store(at + 2 * sc, blue.to(tl.uint8), mask=ok)


def decode_mcus(data, mcu_off, hdr, lanes=64):
    """decode_mcus_np on the GPU (Triton): data a uint8 CUDA tensor (padded by 8 bytes), mcu_off int64. The header's
    tables are copied to the device once and kept in hdr."""
    import torch

    lut, blocks, zz, *_ = _device_tables(hdr, data.device)
    dev = data.device
    n, nb = len(mcu_off), hdr["nblocks"]
    out = torch.zeros(n, nb, 64, dtype=torch.int16, device=dev)
    _decode_kernel[(triton.cdiv(n, lanes),)](data, mcu_off, n, lut, blocks, zz, out, NB=nb, LANES=lanes)
    return out


def _device_tables(hdr, dev):
    import torch

    cache = hdr.setdefault("_device", {})
    if dev not in cache:
        cache[dev] = (
            torch.from_numpy(hdr["lut"].astype(np.int32)).to(dev),
            torch.from_numpy(hdr["blocks"]).to(dev),
            torch.from_numpy(ZIGZAG).to(dev),
            torch.from_numpy(block_quant(hdr)).to(dev),
            torch.from_numpy(hdr["quant"].astype(np.int32)).to(dev),
        )
    return cache[dev]


def idct(coefs, hdr, blocks_per_program=32):
    """idct_np on the GPU: (n, nblocks, 64) int16 -> (n, nblocks, 64) uint8 samples."""
    import torch

    *_, bq, quant = _device_tables(hdr, coefs.device)
    total = coefs.shape[0] * coefs.shape[1]
    scratch = torch.empty(total, 64, dtype=torch.int32, device=coefs.device)
    out = torch.empty(coefs.shape, dtype=torch.uint8, device=coefs.device)
    P = blocks_per_program
    _idct_kernel[(triton.cdiv(total, P),)](coefs, bq, quant, scratch, out, total, NB=hdr["nblocks"], P=P)
    return out


def color_into(samples, hdr, out, out_off, sy, sx, sc, mcus_per_program=4):
    """color_np on the GPU, written at out's element out_off[m] + y * sy + x * sx + channel * sc for MCU m (MCU
    tiles, or straight into a frame canvas)."""
    comps = hdr["comps"]
    hmax, vmax = max(c[0] for c in comps), max(c[1] for c in comps)
    hv = [(h, v) for h, v, _ in comps] + [(1, 1)] * (3 - len(comps))
    n, P = samples.shape[0], mcus_per_program
    _color_kernel[(triton.cdiv(n, P),)](
        samples, out, out_off, sy, sx, sc, n, NB=hdr["nblocks"], NCOMP=len(comps), H0=hv[0][0], V0=hv[0][1],
        H1=hv[1][0], V1=hv[1][1], H2=hv[2][0], V2=hv[2][1], HMAX=hmax, VMAX=vmax, P=P, PIX=64 * hmax * vmax,
    )  # fmt: skip


def color(samples, hdr, mcus_per_program=4):
    """color_np on the GPU: (n, nblocks, 64) uint8 samples -> (n, mcu_h, mcu_w, channels) uint8."""
    import torch

    comps = hdr["comps"]
    hmax, vmax = max(c[0] for c in comps), max(c[1] for c in comps)
    n, ch = samples.shape[0], 1 if len(comps) == 1 else 3
    mh, mw = 8 * vmax, 8 * hmax
    out = torch.empty(n, mh, mw, ch, dtype=torch.uint8, device=samples.device)
    off = torch.arange(n, device=samples.device, dtype=torch.int64) * (mh * mw * ch)
    color_into(samples, hdr, out, off, mw * ch, ch, 1, mcus_per_program)
    return out


def pixels_into(coefs, hdr, out, out_off, sy, sx, sc, mcus_per_program=1, num_warps=1):
    """pixels_np on the GPU, one kernel (fusable(hdr) layouts): MCU m's pixels written at out's element out_off[m] +
    y * sy + x * sx + channel * sc -- MCU tiles, or straight into a frame canvas. One MCU and one warp per program is
    fastest (H100, a 64-clip token batch of 238k MCUs: 0.98 ms, against 4.4 ms at 4 warps and 1.9 ms for the IDCT and
    colour kernels apart)."""
    import torch

    *_, bq, quant = _device_tables(hdr, coefs.device)
    cache = hdr.setdefault("_device", {})
    if ("mat", coefs.device) not in cache:
        cache[("mat", coefs.device)] = torch.from_numpy(IDCT_M.astype(np.int32)).to(coefs.device)
    comps = hdr["comps"]
    n, P = coefs.shape[0], mcus_per_program
    _pixels_kernel[(triton.cdiv(n, P),)](
        coefs, bq, quant, cache[("mat", coefs.device)], out, out_off, n, sy, sx, sc, NB=hdr["nblocks"],
        NCOMP=len(comps), H0=comps[0][0], V0=comps[0][1], P=P, num_warps=num_warps,
    )  # fmt: skip


def decode_rgb(data, mcu_off, hdr):
    """Every MCU's pixels on the GPU: (n, mcu_h, mcu_w, channels) uint8, libjpeg-turbo's (islow IDCT, plain
    upsampling)."""
    import torch

    coefs = decode_mcus(data, mcu_off, hdr)
    if not fusable(hdr):
        return color(idct(coefs, hdr), hdr)
    comps = hdr["comps"]
    mh, mw, ch = 8 * comps[0][1], 8 * comps[0][0], 1 if len(comps) == 1 else 3
    tiles = torch.empty(coefs.shape[0], mh, mw, ch, dtype=torch.uint8, device=coefs.device)
    off = torch.arange(coefs.shape[0], device=coefs.device, dtype=torch.int64) * (mh * mw * ch)
    pixels_into(coefs, hdr, tiles, off, mw * ch, ch, 1)
    return tiles


def _device_idct_mat(hdr, dev, n_out: int):
    import torch

    cache = hdr.setdefault("_device", {})
    key = ("mat", n_out, dev)
    if key not in cache:
        cache[key] = torch.from_numpy(IDCT_MATS[n_out].astype(np.int32)).to(dev)
    return cache[key]


def pixels_scaled_into(
    coefs,
    hdr,
    out,
    out_off,
    sy,
    sx,
    sc,
    *,
    scale: int = 1,
    mcus_per_program: int = 1,
    num_warps: int = 1,
):
    """Reduced-size (or exact ``scale=1``) fused IDCT + chroma + RGB on the GPU, written directly at
    ``out + out_off[m] + y * sy + x * sx + channel * sc`` (MCU tiles or a padded batch canvas).

    Supports ``scale`` in ``(1, 2, 4, 8)`` (8x8, 4x4, 2x2, and 1x1 DC-only IDCT) for all ``fusable(hdr)``
    layouts (4:2:0, 4:2:2, 4:4:0, 4:4:4, and gray). Bit-exact with ``pixels_scaled_np(coefs, hdr, scale)``.
    """
    if scale not in (1, 2, 4, 8):
        raise ValueError(f"scale must be one of (1, 2, 4, 8), got {scale!r}")
    if scale == 1:
        pixels_into(coefs, hdr, out, out_off, sy, sx, sc, mcus_per_program=mcus_per_program, num_warps=num_warps)
        return

    n = coefs.shape[0]
    if n == 0:
        return
    *_, bq, quant = _device_tables(hdr, coefs.device)
    comps = hdr["comps"]
    h0, v0 = comps[0][0], comps[0][1]
    n_out = 8 // scale
    if n_out == 1:
        p = 32 if mcus_per_program == 1 else mcus_per_program
        _pixels_dc_kernel[(triton.cdiv(n, p),)](
            coefs,
            bq,
            quant,
            out,
            out_off,
            n,
            sy,
            sx,
            sc,
            NB=hdr["nblocks"],
            NCOMP=len(comps),
            H0=h0,
            V0=v0,
            P=p,
            num_warps=max(num_warps, 1),
        )
        return

    ncy = min(8, n_out * v0) if len(comps) > 1 else n_out
    ncx = min(8, n_out * h0) if len(comps) > 1 else n_out
    mat_y = _device_idct_mat(hdr, coefs.device, n_out)
    mat_cy = _device_idct_mat(hdr, coefs.device, ncy)
    mat_cx = _device_idct_mat(hdr, coefs.device, ncx)
    p = mcus_per_program
    _pixels_scaled_kernel[(triton.cdiv(n, p),)](
        coefs,
        bq,
        quant,
        mat_y,
        mat_cy,
        mat_cx,
        out,
        out_off,
        n,
        sy,
        sx,
        sc,
        NB=hdr["nblocks"],
        NCOMP=len(comps),
        H0=h0,
        V0=v0,
        N=n_out,
        NCY=ncy,
        NCX=ncx,
        P=p,
        num_warps=num_warps,
    )


def decode_rgb_scaled(data, mcu_off, hdr, scale: int = 1):
    """Every MCU's pixels on the GPU at DCT scale ``1/scale``: ``(n, mcu_h // scale, mcu_w // scale, ch)`` uint8."""
    import torch

    if scale == 1:
        return decode_rgb(data, mcu_off, hdr)
    coefs = decode_mcus(data, mcu_off, hdr)
    comps = hdr["comps"]
    hmax, vmax = max(c[0] for c in comps), max(c[1] for c in comps)
    n_out = 8 // scale
    mh, mw, ch = n_out * vmax, n_out * hmax, 1 if len(comps) == 1 else 3
    if not fusable(hdr):
        return torch.from_numpy(pixels_scaled_np(coefs.cpu().numpy(), hdr, scale=scale)).to(coefs.device)
    tiles = torch.empty(coefs.shape[0], mh, mw, ch, dtype=torch.uint8, device=coefs.device)
    off = torch.arange(coefs.shape[0], device=coefs.device, dtype=torch.int64) * (mh * mw * ch)
    pixels_scaled_into(coefs, hdr, tiles, off, mw * ch, ch, 1, scale=scale)
    return tiles


# ---------------------------------------------------------------------------------------------------------------
# whole frames: the loaders' entry point
# ---------------------------------------------------------------------------------------------------------------
def _table_keys(buf, off, sos_end):
    """Per frame, a key of its header with the frame size left out (equal keys: equal tables and sampling)."""
    import hashlib

    keys = []
    for f in range(len(off) - 1):
        h = bytes(buf[off[f] : sos_end[f]])
        i, parts = 2, []
        while i + 4 <= len(h):
            m, L = h[i + 1], (h[i + 2] << 8) | h[i + 3]
            if m in (0xC4, 0xDB, 0xDA):
                parts.append(h[i : i + 2 + L])
            elif m == 0xC0:
                parts.append(h[i + 9 : i + 2 + L])  # components and sampling, not the size
            i += 2 + L
        keys.append(hashlib.blake2b(b"".join(parts), digest_size=8).digest())
    return keys


def decode_buffer(buf, off, device="cuda", stream=None, prof=None):
    """Whole restart-coded frames on the GPU: buf a uint8 CPU tensor holding the frames back to back (page-locked
    for an asynchronous copy), off their offsets (len + 1) -> list of (3, h, w) uint8 tensors on the device,
    libjpeg-turbo's pixels (islow IDCT, plain upsampling).

    The headers are read on the CPU; every MCU's start is found on the GPU, from the restart markers (0xFF 0xD0-D7
    occur in entropy-coded data only as markers: a data 0xFF is followed by a stuffed 0x00), so no segment lengths
    are needed. Frames whose tables differ decode in separate launches. ValueError for a frame without a restart
    marker after every MCU (convert the store first). prof: a dict that collects each step's synchronized seconds
    (for profiling; it slows the decode)."""
    import time

    import torch

    from . import jpeg_restart as codec

    t = [time.perf_counter()]

    def mark(step):
        if prof is not None:
            torch.cuda.synchronize()
            now = time.perf_counter()
            prof[step] = prof.get(step, 0.0) + now - t[0]
            t[0] = now

    off = np.asarray(off, np.int64)
    host = buf.numpy()
    info = codec.probe(host, off)
    if not (info["ok"] == 1).all():
        raise ValueError("a frame is not a baseline JPEG this decoder reads")
    sos, nm = info["sos_end"], info["rows"] * info["cols"]
    n = int(off[-1])
    mark("headers (CPU)")
    with torch.cuda.stream(stream) if stream is not None else nullcontext():
        d = torch.zeros(n + 16, dtype=torch.uint8, device=device)
        d[:n].copy_(buf[:n], non_blocking=True)
        mark("bytes to the GPU")
        rst = torch.nonzero((d[: n - 1] == 0xFF) & (d[1:n] >= 0xD0) & (d[1:n] <= 0xD7)).squeeze(1) + 2
        f = torch.searchsorted(torch.from_numpy(off[1:]).to(device), rst, right=True)
        rst = rst[rst >= torch.from_numpy(sos).to(device)[f]]  # markers in the scans, not in a header's bytes
        starts = torch.sort(torch.cat([torch.from_numpy(sos).to(device), rst])).values
        if len(starts) != int(nm.sum()):
            raise ValueError("frames without a restart marker after every MCU: convert the store first")
        mark("MCU starts (restart markers)")
        first = np.concatenate(([0], np.cumsum(nm)))
        keys = _table_keys(host, off, sos)
        mark("table keys (CPU)")
        out = [None] * (len(off) - 1)
        for key in dict.fromkeys(keys):
            fr = [i for i, k in enumerate(keys) if k == key]
            hdr = _HEADERS.get(key)
            if hdr is None:
                hdr = _HEADERS[key] = header(host[off[fr[0]] : sos[fr[0]]].tobytes() + b"\xff\xd9")
            if len(fr) == len(keys):
                sel = starts
            else:
                sel = starts[
                    torch.from_numpy(np.concatenate([np.arange(first[i], first[i + 1]) for i in fr])).to(device)
                ]
            if prof is None:
                tiles = decode_rgb(d, sel, hdr)
            else:
                coefs = decode_mcus(d, sel, hdr)
                mark("entropy decode")
                samples = idct(coefs, hdr)
                mark("IDCT")
                tiles = color(samples, hdr)
                mark("colour")
            k = 0
            for i in fr:
                rows, cols = int(info["rows"][i]), int(info["cols"][i])
                t = tiles[k : k + rows * cols]
                k += rows * cols
                _, mh, mw, ch = t.shape
                img = t.reshape(rows, cols, mh, mw, ch).permute(0, 2, 1, 3, 4).reshape(rows * mh, cols * mw, ch)
                out[i] = img[: int(info["h"][i]), : int(info["w"][i])].permute(2, 0, 1)
        mark("tiles -> images")
    return out


_HEADERS = {}


def table_headers(host, off):
    """The tables of each JPEG host[off[i]:off[i + 1]] (only its header is read): (keys, {key: header}), equal keys
    for equal tables and sampling; headers parsed once per process and kept."""
    from . import jpeg_restart as codec

    off = np.asarray(off, np.int64)
    sos = codec.probe(host, off)["sos_end"]
    keys = _table_keys(host, off, sos)
    for i, k in enumerate(keys):
        if k not in _HEADERS:
            _HEADERS[k] = header(host[off[i] : sos[i]].tobytes() + b"\xff\xd9")
    return keys, {k: _HEADERS[k] for k in dict.fromkeys(keys)}


# ---------------------------------------------------------------------------------------------------------------
# decode-stage selective multi-box Regions decode into a padded batch canvas (CPU + GPU Triton)
# ---------------------------------------------------------------------------------------------------------------
def _table_key_bytes(head_bytes: bytes) -> bytes:
    """Hash of a JPEG header's DHT/DQT/SOS tables and component sampling (excluding H, W)."""
    import hashlib

    i, parts = 2, []
    n = len(head_bytes)
    while i + 4 <= n:
        m, length = head_bytes[i + 1], (head_bytes[i + 2] << 8) | head_bytes[i + 3]
        if m in (0xC4, 0xDB, 0xDA):
            parts.append(head_bytes[i : i + 2 + length])
        elif m == 0xC0:
            parts.append(head_bytes[i + 9 : i + 2 + length])
        i += 2 + length
    return hashlib.blake2b(b"".join(parts), digest_size=8).digest()


def _get_cached_header(head_bytes: bytes) -> tuple[bytes, dict]:
    key = _table_key_bytes(head_bytes)
    hdr = _HEADERS.get(key)
    if hdr is None:
        hdr = _HEADERS[key] = header(head_bytes + b"\xff\xd9")
    return key, hdr


@dataclass(frozen=True)
class DecodedCanvas:
    """Batch of selectively decoded JPEG regions written directly into one padded ``(B, H_max, W_max, C)`` canvas.

    Supports heterogeneous ``(H_i, W_i)`` images, dense crops, multi-view union ``Regions``, sparse ``PatchMask``
    ``token_footprints``, and per-sample reduced-size DCT scales ``(1, 2, 4, 8)``.
    """

    canvas: Any  # np.ndarray (CPU) or torch.Tensor (CUDA), shape (B, H_max, W_max, C) uint8; a video clip batch (B, T, ...)
    origins: np.ndarray  # (B, 2) int64 MCU-aligned canvas origin (y0, x0) in scaled record coords
    boxes: np.ndarray  # (B, 4) int64 enclosing requested box (y0, x0, y1, x1) in scaled record coords
    channels: np.ndarray  # (B,) int64 actual channel count per sample (1 or 3)
    dct_scales: np.ndarray  # (B,) int32 effective DCT denominator per sample (1, 2, 4, 8)
    full_shapes: np.ndarray  # (B, 2) int64 original (unscaled) (H_i, W_i) per sample

    def __len__(self) -> int:
        return len(self.channels)

    def scaled_origin_in_base(self, base_boxes: np.ndarray) -> np.ndarray:
        """Per-sample region origin relative to ``base_boxes`` in scaled record coordinates, shape ``(B, 2)``."""
        base = np.asarray(base_boxes, dtype=np.int64)
        scales = self.dct_scales.astype(np.int64)[:, None]
        base_lo_s = np.where(scales == 1, base[:, :2], np.maximum(base[:, :2], 0) // scales)
        return self.boxes[:, :2] - base_lo_s

    def to_numpy_slice(self, i: int) -> np.ndarray:
        """Extract sample ``i``'s valid region as a ``(h_s, w_s, ch)`` (video: ``(T, h_s, w_s, ch)``) uint8 numpy array."""
        ly0 = int(self.boxes[i, 0] - self.origins[i, 0])
        lx0 = int(self.boxes[i, 1] - self.origins[i, 1])
        ly1 = int(self.boxes[i, 2] - self.origins[i, 0])
        lx1 = int(self.boxes[i, 3] - self.origins[i, 1])
        ch = int(self.channels[i])
        sl = self.canvas[i][..., ly0:ly1, lx0:lx1, :ch]
        if isinstance(sl, np.ndarray):
            return sl
        return sl.detach().cpu().numpy()

    def slice_sample(self, i: int):
        """Extract sample ``i``'s valid region as a ``(ch, h_s, w_s)`` (video: ``(T, ch, h_s, w_s)``) uint8 torch tensor
        on the canvas device."""
        import torch

        ly0 = int(self.boxes[i, 0] - self.origins[i, 0])
        lx0 = int(self.boxes[i, 1] - self.origins[i, 1])
        ly1 = int(self.boxes[i, 2] - self.origins[i, 0])
        lx1 = int(self.boxes[i, 3] - self.origins[i, 1])
        ch = int(self.channels[i])
        sl = self.canvas[i][..., ly0:ly1, lx0:lx1, :ch]
        if isinstance(sl, np.ndarray):
            sl = torch.from_numpy(np.ascontiguousarray(sl))
        return sl.movedim(-1, -3)


@dataclass(frozen=True)
class CanvasGroup:
    """The MCUs of a batch that share JPEG tables and a DCT scale, so one kernel launch decodes them together.

    ``buf_off`` / ``buf_len``: where each MCU's entropy data starts in the fetched byte buffer and how long it is;
    ``out_off``: where its first pixel goes in the flat ``(B, H_max, W_max, C)`` canvas. All int64 arrays or, after the
    batch crosses a process boundary, tensors. ``header`` is the JPEG header of the group's first sample (parsed once
    per process, by ``key``).
    """

    key: bytes
    header: bytes
    scale: int
    mh_s: int
    mw_s: int
    ch: int
    buf_off: Any
    buf_len: Any
    out_off: Any


@dataclass(frozen=True)
class CanvasPlan:
    """Everything the decode kernels need about a batch's canvas, computed from the plan on the CPU (arrays only).

    ``shape`` is the padded canvas ``(B, H_max, W_max, C)``; ``origins`` / ``boxes`` / ``channels`` / ``scales`` /
    ``full_shapes`` become the :class:`DecodedCanvas` fields of the same names. A CUDA loader builds this in a CPU
    worker (:func:`prepare_canvas`), so the main process only copies the offsets to the GPU and launches kernels.
    """

    shape: tuple[int, int, int, int]
    origins: np.ndarray
    boxes: np.ndarray
    channels: np.ndarray
    scales: np.ndarray
    full_shapes: np.ndarray
    groups: tuple[CanvasGroup, ...]

    def to_tensors(self) -> "CanvasPlan":
        """The per-MCU offsets as CPU tensors, which ``DataLoader`` workers hand over through shared memory (the
        pickle of a NumPy array would be copied through a pipe)."""
        import torch

        return replace(
            self,
            groups=tuple(
                replace(
                    g,
                    buf_off=torch.from_numpy(g.buf_off),
                    buf_len=torch.from_numpy(g.buf_len),
                    out_off=torch.from_numpy(g.out_off),
                )
                for g in self.groups
            ),
        )


def group_header(group: CanvasGroup) -> dict:
    """The parsed JPEG tables of ``group`` (cached per process by table key)."""
    hdr = _HEADERS.get(group.key)
    if hdr is None:
        hdr = _HEADERS[group.key] = header(group.header + b"\xff\xd9")
    return hdr


def _segment_reduce(ufunc, values: np.ndarray, offsets: np.ndarray, fill: int) -> np.ndarray:
    """``ufunc.reduce`` of each CSR segment ``values[offsets[i]:offsets[i + 1]]``; ``fill`` for empty segments."""
    out = np.full(len(offsets) - 1, fill, dtype=values.dtype)
    nonempty = np.diff(offsets) > 0
    if nonempty.any():
        out[nonempty] = ufunc.reduceat(values, offsets[:-1][nonempty])
    return out


def prepare_canvas(
    plan,
    records,
    buf: np.ndarray,
    piece_start: np.ndarray,
    dct_scales: np.ndarray | None = None,
) -> CanvasPlan:
    """Padded canvas geometry, table groups and per-MCU buffer / canvas offsets of ``plan`` (vectorized over MCUs)."""
    n = len(plan)
    if dct_scales is None:
        scales = np.ones(n, dtype=np.int32)
    else:
        scales = np.asarray(dct_scales, dtype=np.int32).reshape(-1)
        if len(scales) != n:
            raise ValueError(f"dct_scales length {len(scales)} != batch size {n}")
    d = scales.astype(np.int64)

    rec_ids = np.asarray(plan.record, dtype=np.int64)
    full_h = np.asarray(records.meta["h"], dtype=np.int64)[rec_ids]
    full_w = np.asarray(records.meta["w"], dtype=np.int64)[rec_ids]
    mcu_h = np.asarray(records.meta["mcu_h"], dtype=np.int64)[rec_ids]
    mcu_w = np.asarray(records.meta["mcu_w"], dtype=np.int64)[rec_ids]
    cols = -(-full_w // mcu_w)
    full_shapes = np.stack([full_h, full_w], axis=1)

    piece_sample = np.asarray(plan.piece_sample, dtype=np.int64)
    piece_unit = np.asarray(plan.piece_unit, dtype=np.int64)
    piece_size = np.asarray(plan.size, dtype=np.int64)
    piece_start = np.asarray(piece_start, dtype=np.int64)

    # Canonical Planner layout: the first n pieces are the headers 0..n-1, the rest are units in CSR order.
    canonical = (
        len(piece_unit) >= n
        and np.all(piece_unit[:n] == -1)
        and np.array_equal(piece_sample[:n], np.arange(n, dtype=np.int64))
        and (len(piece_unit) == n or np.all(piece_unit[n:] >= 0))
    )
    if canonical:
        head_pieces = np.arange(n, dtype=np.int64)
        unit_pieces = np.arange(n, len(piece_unit), dtype=np.int64)
        unit_off = np.asarray(plan.units.offsets, dtype=np.int64)
    else:
        head_idx = np.flatnonzero(piece_unit == -1)
        head_pieces = np.empty(n, dtype=np.int64)
        head_pieces[piece_sample[head_idx]] = head_idx
        unit_idx = np.flatnonzero(piece_unit != -1)
        unit_pieces = unit_idx[np.argsort(piece_sample[unit_idx], kind="stable")]
        unit_off = np.zeros(n + 1, dtype=np.int64)
        np.cumsum(np.bincount(piece_sample[unit_pieces], minlength=n), out=unit_off[1:])

    keys: list[bytes] = []
    headers: list[bytes] = []
    channels = np.full(n, 3, dtype=np.int64)
    seen: dict[
        tuple[int, int], tuple[bytes, bytes, int]
    ] = {}  # a header piece shared by many images (a clip's frames)
    for i in range(n):
        at = (int(piece_start[head_pieces[i]]), int(piece_size[head_pieces[i]]))
        if at not in seen:
            head_bytes = bytes(buf[at[0] : at[0] + at[1]])
            key, hdr = _get_cached_header(head_bytes)
            seen[at] = (key, head_bytes, 1 if len(hdr["comps"]) == 1 else 3)
        key, head_bytes, channels[i] = seen[at]
        keys.append(key)
        headers.append(head_bytes)

    mh_s, mw_s = mcu_h // d, mcu_w // d
    box = np.asarray(plan.boxes, dtype=np.int64)
    y0, x0, y1, x1 = box[:, 0], box[:, 1], box[:, 2], box[:, 3]
    one = d == 1
    h_s, w_s = -(-full_h // d), -(-full_w // d)
    y0_s = np.where(one, y0, np.maximum(y0, 0) // d)
    x0_s = np.where(one, x0, np.maximum(x0, 0) // d)
    y1_s = np.where(one, y1, np.minimum(h_s, -(-np.maximum(y1, 0) // d)))
    x1_s = np.where(one, x1, np.minimum(w_s, -(-np.maximum(x1, 0) // d)))
    scaled_boxes = np.stack([y0_s, x0_s, y1_s, x1_s], axis=1)

    counts = np.diff(unit_off)
    active = (counts > 0) & (y1_s > y0_s) & (x1_s > x0_s)
    unit_sample = np.repeat(np.arange(n, dtype=np.int64), counts)
    unit_id = piece_unit[unit_pieces]
    unit_row, unit_col = np.divmod(unit_id, cols[unit_sample])

    big = np.iinfo(np.int64).max
    r0 = np.minimum(_segment_reduce(np.minimum, unit_row, unit_off, big), y0_s // mh_s)
    c0 = np.minimum(_segment_reduce(np.minimum, unit_col, unit_off, big), x0_s // mw_s)
    r1 = np.maximum(_segment_reduce(np.maximum, unit_row, unit_off, -1), (y1_s - 1) // mh_s)
    c1 = np.maximum(_segment_reduce(np.maximum, unit_col, unit_off, -1), (x1_s - 1) // mw_s)
    origins = np.where(active[:, None], np.stack([r0 * mh_s, c0 * mw_s], axis=1), np.stack([y0_s, x0_s], axis=1))
    grid_h = np.where(active, (r1 - r0 + 1) * mh_s, 0)
    grid_w = np.where(active, (c1 - c0 + 1) * mw_s, 0)

    canvas_h = int(grid_h.max()) if n > 0 else 0
    canvas_w = int(grid_w.max()) if n > 0 else 0
    canvas_c = int(channels.max()) if n > 0 else 3
    stride_b, stride_y, stride_x = canvas_h * canvas_w * canvas_c, canvas_w * canvas_c, canvas_c

    group_of: dict[tuple[bytes, int], int] = {}
    group_first: list[int] = []
    sample_group = np.full(n, -1, dtype=np.int64)
    for i in np.flatnonzero(active):
        gkey = (keys[i], int(d[i]))
        g = group_of.get(gkey)
        if g is None:
            g = group_of[gkey] = len(group_first)
            group_first.append(int(i))
        sample_group[i] = g

    groups = []
    if group_first:
        unit_group = sample_group[unit_sample]
        out_off_all = (
            unit_sample * stride_b
            + (unit_row - r0[unit_sample]) * (mh_s[unit_sample] * stride_y)
            + (unit_col - c0[unit_sample]) * (mw_s[unit_sample] * stride_x)
        )
        buf_off_all = piece_start[unit_pieces]
        buf_len_all = piece_size[unit_pieces]
        every_unit = len(group_first) == 1 and bool(active.all())
        for g, i in enumerate(group_first):
            sel = slice(None) if every_unit else np.flatnonzero(unit_group == g)
            groups.append(
                CanvasGroup(
                    key=keys[i],
                    header=headers[i],
                    scale=int(d[i]),
                    mh_s=int(mh_s[i]),
                    mw_s=int(mw_s[i]),
                    ch=int(channels[i]),
                    buf_off=np.ascontiguousarray(buf_off_all[sel]),
                    buf_len=np.ascontiguousarray(buf_len_all[sel]),
                    out_off=np.ascontiguousarray(out_off_all[sel]),
                )
            )

    return CanvasPlan(
        (n, canvas_h, canvas_w, canvas_c), origins, scaled_boxes, channels, scales, full_shapes, tuple(groups)
    )


def decode_canvas_np(
    plan,
    records,
    buf: np.ndarray,
    piece_start: np.ndarray,
    *,
    dct_scales: np.ndarray | None = None,
    prepared: CanvasPlan | None = None,
) -> DecodedCanvas:
    """CPU selective multi-box CSR ``Regions`` decode directly into a padded ``(B, H_max, W_max, C)`` canvas.

    Groups all fetched MCUs across heterogeneous ``(H_i, W_i)`` images by JPEG header table + DCT scale, runs
    batched vectorized entropy decode and (exact or reduced-size) IDCT/colour, and scatters directly into the canvas.
    ``prepared`` is the batch's :class:`CanvasPlan` when a worker already built it.
    """
    cp = prepared if prepared is not None else prepare_canvas(plan, records, buf, piece_start, dct_scales)
    _, canvas_h, canvas_w, canvas_c = cp.shape
    canvas = np.zeros(cp.shape, dtype=np.uint8)
    stride_b, stride_y = canvas_h * canvas_w * canvas_c, canvas_w * canvas_c
    for grp in cp.groups:
        hdr = group_header(grp)
        out_off = np.asarray(grp.out_off)
        if grp.scale == 1 and decode_mcus_native(
            buf, np.frombuffer(grp.header, np.uint8), np.asarray(grp.buf_off), np.asarray(grp.buf_len), out_off,
            canvas, stride_y, canvas_c,
        ):  # fmt: skip
            continue
        coefs = decode_mcus_np(buf, np.asarray(grp.buf_off), hdr)
        tiles = pixels_scaled_np(coefs, hdr, scale=grp.scale)
        sample, rem = np.divmod(out_off, stride_b)
        py, px = np.divmod(rem, stride_y)
        px //= canvas_c
        dy = np.arange(grp.mh_s, dtype=np.int64)[None, :, None]
        dx = np.arange(grp.mw_s, dtype=np.int64)[None, None, :]
        canvas[sample[:, None, None], py[:, None, None] + dy, px[:, None, None] + dx, : grp.ch] = tiles

    return DecodedCanvas(
        canvas=canvas,
        origins=cp.origins,
        boxes=cp.boxes,
        channels=cp.channels,
        dct_scales=cp.scales,
        full_shapes=cp.full_shapes,
    )


def _to_device(x: Any, device: Any) -> Any:
    import torch

    t = x if isinstance(x, torch.Tensor) else torch.from_numpy(np.ascontiguousarray(x, dtype=np.int64))
    return t.to(device, non_blocking=True)


def decode_canvas(
    plan,
    records,
    buf: np.ndarray,
    piece_start: np.ndarray,
    *,
    device: str = "cuda",
    dct_scales: np.ndarray | None = None,
    stream=None,
    prepared: CanvasPlan | None = None,
) -> DecodedCanvas:
    """GPU (Triton) selective multi-box CSR ``Regions`` decode directly into a padded ``(B, H_max, W_max, C)`` canvas.

    Copies fetched bytes to ``device`` once (with 16-byte zero tail padding), decodes all covered MCUs for dense
    crops, ``MultiView`` union boxes, or sparse ``PatchMask`` ``token_footprints``, and writes pixels directly into
    the padded GPU canvas via per-MCU offsets (zero intermediate tile buffer, zero scatter copy kernel).
    ``prepared`` is the batch's :class:`CanvasPlan` when a worker already built it (its offsets may be pinned tensors).
    """
    import torch

    cp = prepared if prepared is not None else prepare_canvas(plan, records, buf, piece_start, dct_scales)
    n, canvas_h, canvas_w, canvas_c = cp.shape
    with torch.cuda.stream(stream) if stream is not None else nullcontext():
        canvas = torch.zeros(cp.shape, dtype=torch.uint8, device=device)
        if not cp.groups:
            return DecodedCanvas(
                canvas=canvas,
                origins=cp.origins,
                boxes=cp.boxes,
                channels=cp.channels,
                dct_scales=cp.scales,
                full_shapes=cp.full_shapes,
            )

        host_buf = np.ascontiguousarray(buf, dtype=np.uint8)
        d_buf = torch.zeros(len(host_buf) + 16, dtype=torch.uint8, device=device)
        if len(host_buf) > 0:
            d_buf[: len(host_buf)].copy_(torch.from_numpy(host_buf), non_blocking=True)

        stride_y = canvas_w * canvas_c
        stride_x = canvas_c
        stride_c = 1

        for grp in cp.groups:
            hdr = group_header(grp)
            scale = grp.scale
            mcu_off_gpu = _to_device(grp.buf_off, device)
            out_off_gpu = _to_device(grp.out_off, device)
            coefs = decode_mcus(d_buf, mcu_off_gpu, hdr)
            if fusable(hdr):
                pixels_scaled_into(
                    coefs,
                    hdr,
                    canvas,
                    out_off_gpu,
                    stride_y,
                    stride_x,
                    stride_c,
                    scale=scale,
                )
            elif scale == 1:
                color_into(idct(coefs, hdr), hdr, canvas, out_off_gpu, stride_y, stride_x, stride_c)
            else:
                tiles_np = pixels_scaled_np(coefs.cpu().numpy(), hdr, scale=scale)
                tiles_gpu = torch.from_numpy(tiles_np).to(device)
                stride_b = canvas_h * canvas_w * canvas_c
                host_off = grp.out_off.numpy() if isinstance(grp.out_off, torch.Tensor) else grp.out_off
                for m_idx, off in enumerate(host_off.tolist()):
                    si, rem = divmod(off, stride_b)
                    py0, px0 = divmod(rem, stride_y)
                    px0 //= stride_x
                    canvas[si, py0 : py0 + grp.mh_s, px0 : px0 + grp.mw_s, : grp.ch] = tiles_gpu[m_idx]

    return DecodedCanvas(
        canvas=canvas,
        origins=cp.origins,
        boxes=cp.boxes,
        channels=cp.channels,
        dct_scales=cp.scales,
        full_shapes=cp.full_shapes,
    )


def _resolve_plan_dct_scales(plan, planner, dct_scale_mode: str) -> np.ndarray:
    """Resolve per-sample DCT scale denominators ``(B,)`` int32 for a batch plan."""
    from .jpeg import DCT_SCALE_DENOM, select_dct_scales

    n = len(plan)
    if dct_scale_mode == "auto":
        nd = plan.base.shape[1] // 2
        base_shapes = plan.base[:, nd:] - plan.base[:, :nd]
        return select_dct_scales(planner.chain, plan.params, base_shapes)
    denom = DCT_SCALE_DENOM[dct_scale_mode]
    return np.full(n, denom, dtype=np.int32)


def prepare_jpeg_plan(
    plan, planner, buf: np.ndarray, piece_start: np.ndarray, *, dct_scale_mode: str | None = None
) -> CanvasPlan:
    """Decode-stage ``prepare`` hook of ``RestartJpeg``: the CPU half of the decode (canvas geometry and MCU offsets)."""
    mode = dct_scale_mode if dct_scale_mode is not None else getattr(planner.codec, "dct_scale", "1/1")
    scales = _resolve_plan_dct_scales(plan, planner, mode)
    return prepare_canvas(plan, planner.records, buf, piece_start, scales)


def fast_decode_jpeg_plan(
    plan,
    planner,
    buf: np.ndarray,
    piece_start: np.ndarray,
    *,
    device: str = "cpu",
    dct_scale_mode: str | None = None,
    prepared: CanvasPlan | None = None,
) -> DecodedCanvas:
    """Decode-stage ``FAST`` decode entry point for ``RestartJpeg``: returns a padded :class:`DecodedCanvas`."""
    from ..transforms.kernels.registry import normalize_device

    if prepared is None:
        prepared = prepare_jpeg_plan(plan, planner, buf, piece_start, dct_scale_mode=dct_scale_mode)
    if normalize_device(device) == "cuda":
        return decode_canvas(plan, planner.records, buf, piece_start, device=device, prepared=prepared)
    return decode_canvas_np(plan, planner.records, buf, piece_start, prepared=prepared)


def _make_jpeg_fast_fn(dct_scale_mode: str, target_device: str):
    def _decode(plan, planner, buf, piece_start, *, device: str | None = None, prepared=None) -> DecodedCanvas:
        return fast_decode_jpeg_plan(
            plan,
            planner,
            buf,
            piece_start,
            device=target_device if device is None else device,
            dct_scale_mode=dct_scale_mode,
            prepared=prepared,
        )

    return _decode


def _make_jpeg_prepare_fn(dct_scale_mode: str):
    def _prepare(plan, planner, buf, piece_start) -> CanvasPlan:
        return prepare_jpeg_plan(plan, planner, buf, piece_start, dct_scale_mode=dct_scale_mode)

    return _prepare


def register_jpeg_fast_paths() -> None:
    """Register decode-stage ``decode`` entries for ``jpeg-restart`` across exact and reduced DCT scales."""
    from ..transforms.kernels.registry import cuda_triton_available, register_fast

    scale_specs = [
        (
            "1/1",
            "canvas",
            False,
            {"exact": True},
            "Selective multi-box MCU decode into padded canvas (exact 8x8 IDCT)",
        ),
        (
            "1/2",
            "canvas_dct_1_2",
            True,
            {"min_psnr_db": 28.0},
            "Selective multi-box MCU decode with 4x4 (1/2) IDCT into padded canvas",
        ),
        (
            "1/4",
            "canvas_dct_1_4",
            True,
            {"min_psnr_db": 24.0},
            "Selective multi-box MCU decode with 2x2 (1/4) IDCT into padded canvas",
        ),
        (
            "1/8",
            "canvas_dct_1_8",
            True,
            {"min_psnr_db": 20.0},
            "Selective multi-box MCU decode with 1x1 DC-only (1/8) IDCT into padded canvas",
        ),
        (
            "auto",
            "canvas_dct_auto",
            True,
            {"min_psnr_db": 24.0},
            "Selective multi-box MCU decode with auto target-safe DCT scale into padded canvas",
        ),
    ]

    for mode, suffix, approx, tol, desc in scale_specs:
        register_fast(
            "decode",
            "jpeg-restart",
            ("regions", mode),
            "cpu",
            name=f"jpeg_restart.cpu_{suffix}",
            fn=_make_jpeg_fast_fn(mode, "cpu"),
            prepare=_make_jpeg_prepare_fn(mode),
            approximate=approx,
            tolerance=tol,
            description=desc,
            overwrite=True,
        )
        register_fast(
            "decode",
            "jpeg-restart",
            ("regions", mode),
            "cuda",
            name=f"jpeg_restart.gpu_{suffix}",
            fn=_make_jpeg_fast_fn(mode, "cuda"),
            prepare=_make_jpeg_prepare_fn(mode),
            approximate=approx,
            tolerance=tol,
            description=f"GPU Triton {desc}",
            available=cuda_triton_available,
            overwrite=True,
        )


register_jpeg_fast_paths()
