"""Lookup tables of the MP4 stores' H.264 decoder, shared by ``codecs.gpu_h264`` and the numba test oracle.

CAVLC code tables turned into lookup tables over fixed-width bit windows (``(length << 8) | value``, 0 where no code
starts), the zigzag and coded-block-pattern maps, the 4x4 block order, and ``PAD``, the zero bytes appended to every
slice so that bit reads need no bounds checks. Built once at import time from the code tables of ``codecs.h264``.
"""

import numpy as np

from . import h264


def _lut(lens, bits, values, width):
    """A lookup table over `width`-bit windows: (length << 8) | value, 0 where no code starts."""
    t = np.zeros(1 << width, np.int32)
    for n, b, v in zip(lens, bits, values):
        if n:
            base = b << (width - n)
            t[base : base + (1 << (width - n))] = (n << 8) | v
    return t


COEFF_TOKEN_LUT = np.stack(
    [_lut(h264.COEFF_TOKEN_LEN[t], h264.COEFF_TOKEN_BITS[t], [(i // 4) << 2 | (i % 4) for i in range(68)], 16)
     for t in range(4)]
)  # fmt: skip
CHROMA_DC_COEFF_TOKEN_LUT = _lut(
    h264.CHROMA_DC_COEFF_TOKEN_LEN, h264.CHROMA_DC_COEFF_TOKEN_BITS, [(i // 4) << 2 | (i % 4) for i in range(20)], 8
)
TOTAL_ZEROS_LUT = np.stack(
    [_lut(n, b, range(len(n)), 9) for n, b in zip(h264.TOTAL_ZEROS_LEN, h264.TOTAL_ZEROS_BITS)]
)  # fmt: skip
CHROMA_DC_TOTAL_ZEROS_LUT = np.stack(
    [_lut(n, b, range(len(n)), 3) for n, b in zip(h264.CHROMA_DC_TOTAL_ZEROS_LEN, h264.CHROMA_DC_TOTAL_ZEROS_BITS)]
)
RUN_LUT = np.stack([_lut(n, b, range(len(n)), 11) for n, b in zip(h264.RUN_LEN, h264.RUN_BITS)])
ZIGZAG = np.array(h264.ZIGZAG, np.int64)
INTRA_CBP = np.array(h264.GOLOMB_TO_INTRA4X4_CBP, np.int64)
INTER_CBP = np.array(h264.GOLOMB_TO_INTER_CBP, np.int64)
# decoding order -> (x, y) of the 4x4 luma blocks
BLK_X = np.array([h264.BLK_XY[n][0] for n in range(16)], np.int64)
BLK_Y = np.array([h264.BLK_XY[n][1] for n in range(16)], np.int64)


PAD = 8  # zero bytes after a slice's data, so reads need no bounds checks
