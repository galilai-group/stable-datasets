"""H.264 pieces the MP4 stores' decoders share: the CAVLC code tables, bit reader, SPS / PPS / slice header parsers and
MP4 box walking (storage._mp4_store.encode writes the subset: Baseline-style streams, CAVLC, 4:2:0, 8-bit, no B slices,
one reference frame, no deblocking, one slice per macroblock row). The GPU decoder (codecs.gpu_h264) decodes from
these; the pure-Python reference decoder it is checked against is in tests/codecs/_h264_reference.py.
"""

# --- CAVLC tables (ITU-T H.264 9.2; values as ffmpeg's h264_cavlc.c lists them) ---------------------------------

COEFF_TOKEN_LEN = [
    [1, 0, 0, 0, 6, 2, 0, 0, 8, 6, 3, 0, 9, 8, 7, 5, 10, 9, 8, 6, 11, 10, 9, 7, 13, 11, 10, 8, 13, 13, 11, 9, 13, 13,
     13, 10, 14, 14, 13, 11, 14, 14, 14, 13, 15, 15, 14, 14, 15, 15, 15, 14, 16, 15, 15, 15, 16, 16, 16, 15, 16, 16,
     16, 16, 16, 16, 16, 16],
    [2, 0, 0, 0, 6, 2, 0, 0, 6, 5, 3, 0, 7, 6, 6, 4, 8, 6, 6, 4, 8, 7, 7, 5, 9, 8, 8, 6, 11, 9, 9, 6, 11, 11, 11, 7,
     12, 11, 11, 9, 12, 12, 12, 11, 12, 12, 12, 11, 13, 13, 13, 12, 13, 13, 13, 13, 13, 14, 13, 13, 14, 14, 14, 13, 14,
     14, 14, 14],
    [4, 0, 0, 0, 6, 4, 0, 0, 6, 5, 4, 0, 6, 5, 5, 4, 7, 5, 5, 4, 7, 5, 5, 4, 7, 6, 6, 4, 7, 6, 6, 4, 8, 7, 7, 5, 8, 8,
     7, 6, 9, 8, 8, 7, 9, 9, 8, 8, 9, 9, 9, 8, 10, 9, 9, 9, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10],
    [6, 0, 0, 0, 6, 6, 0, 0, 6, 6, 6, 0] + [6] * 56,
]  # fmt: skip
COEFF_TOKEN_BITS = [
    [1, 0, 0, 0, 5, 1, 0, 0, 7, 4, 1, 0, 7, 6, 5, 3, 7, 6, 5, 3, 7, 6, 5, 4, 15, 6, 5, 4, 11, 14, 5, 4, 8, 10, 13, 4,
     15, 14, 9, 4, 11, 10, 13, 12, 15, 14, 9, 12, 11, 10, 13, 8, 15, 1, 9, 12, 11, 14, 13, 8, 7, 10, 9, 12, 4, 6, 5,
     8],
    [3, 0, 0, 0, 11, 2, 0, 0, 7, 7, 3, 0, 7, 10, 9, 5, 7, 6, 5, 4, 4, 6, 5, 6, 7, 6, 5, 8, 15, 6, 5, 4, 11, 14, 13, 4,
     15, 10, 9, 4, 11, 14, 13, 12, 8, 10, 9, 8, 15, 14, 13, 12, 11, 10, 9, 12, 7, 11, 6, 8, 9, 8, 10, 1, 7, 6, 5, 4],
    [15, 0, 0, 0, 15, 14, 0, 0, 11, 15, 13, 0, 8, 12, 14, 12, 15, 10, 11, 11, 11, 8, 9, 10, 9, 14, 13, 9, 8, 10, 9, 8,
     15, 14, 13, 13, 11, 14, 10, 12, 15, 10, 13, 12, 11, 14, 9, 12, 8, 10, 13, 8, 13, 7, 9, 12, 9, 12, 11, 10, 5, 8, 7,
     6, 1, 4, 3, 2],
    [3, 0, 0, 0, 0, 1, 0, 0, 4, 5, 6, 0] + list(range(8, 64)),
]  # fmt: skip
CHROMA_DC_COEFF_TOKEN_LEN = [2, 0, 0, 0, 6, 1, 0, 0, 6, 6, 3, 0, 6, 7, 7, 6, 6, 8, 8, 7]
CHROMA_DC_COEFF_TOKEN_BITS = [1, 0, 0, 0, 7, 1, 0, 0, 4, 6, 1, 0, 3, 3, 2, 5, 2, 3, 2, 0]
TOTAL_ZEROS_LEN = [
    [1, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 9], [3, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 6, 6, 6, 6],
    [4, 3, 3, 3, 4, 4, 3, 3, 4, 5, 5, 6, 5, 6], [5, 3, 4, 4, 3, 3, 3, 4, 3, 4, 5, 5, 5], [4, 4, 4, 3, 3, 3, 3, 3, 4, 5, 4, 5],
    [6, 5, 3, 3, 3, 3, 3, 3, 4, 3, 6], [6, 5, 3, 3, 3, 2, 3, 4, 3, 6], [6, 4, 5, 3, 2, 2, 3, 3, 6], [6, 6, 4, 2, 2, 3, 2, 5],
    [5, 5, 3, 2, 2, 2, 4], [4, 4, 3, 3, 1, 3], [4, 4, 2, 1, 3], [3, 3, 1, 2], [2, 2, 1], [1, 1],
]  # fmt: skip
TOTAL_ZEROS_BITS = [
    [1, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 1], [7, 6, 5, 4, 3, 5, 4, 3, 2, 3, 2, 3, 2, 1, 0],
    [5, 7, 6, 5, 4, 3, 4, 3, 2, 3, 2, 1, 1, 0], [3, 7, 5, 4, 6, 5, 4, 3, 3, 2, 2, 1, 0], [5, 4, 3, 7, 6, 5, 4, 3, 2, 1, 1, 0],
    [1, 1, 7, 6, 5, 4, 3, 2, 1, 1, 0], [1, 1, 5, 4, 3, 3, 2, 1, 1, 0], [1, 1, 1, 3, 3, 2, 2, 1, 0], [1, 0, 1, 3, 2, 1, 1, 1],
    [1, 0, 1, 3, 2, 1, 1], [0, 1, 1, 2, 1, 3], [0, 1, 1, 1, 1], [0, 1, 1, 1], [0, 1, 1], [0, 1],
]  # fmt: skip
CHROMA_DC_TOTAL_ZEROS_LEN = [[1, 2, 3, 3], [1, 2, 2], [1, 1]]
CHROMA_DC_TOTAL_ZEROS_BITS = [[1, 1, 1, 0], [1, 1, 0], [1, 0]]
RUN_LEN = [[1, 1], [1, 2, 2], [2, 2, 2, 2], [2, 2, 2, 3, 3], [2, 2, 3, 3, 3, 3], [2, 3, 3, 3, 3, 3, 3],
           [3, 3, 3, 3, 3, 3, 3, 4, 5, 6, 7, 8, 9, 10, 11]]  # fmt: skip
RUN_BITS = [[1, 0], [1, 1, 0], [3, 2, 1, 0], [3, 2, 1, 1, 0], [3, 2, 3, 2, 1, 0], [3, 0, 1, 3, 2, 5, 4],
            [7, 6, 5, 4, 3, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1]]  # fmt: skip

GOLOMB_TO_INTRA4X4_CBP = [47, 31, 15, 0, 23, 27, 29, 30, 7, 11, 13, 14, 39, 43, 45, 46, 16, 3, 5, 10, 12, 19, 21, 26,
                          28, 35, 37, 42, 44, 1, 2, 4, 8, 17, 18, 20, 24, 6, 9, 22, 25, 32, 33, 34, 36, 40, 38, 41]  # fmt: skip
GOLOMB_TO_INTER_CBP = [0, 16, 1, 2, 4, 8, 32, 3, 5, 10, 12, 15, 47, 7, 11, 13, 14, 6, 9, 31, 35, 37, 42, 44, 33, 34, 36,
                       40, 39, 43, 45, 46, 17, 18, 20, 24, 19, 21, 26, 28, 23, 27, 29, 30, 22, 25, 38, 41]  # fmt: skip
# zig-zag scan: coefficient index -> raster position x + 4 y in the 4x4 block
ZIGZAG = [0, 1, 4, 8, 5, 2, 3, 6, 9, 12, 13, 10, 7, 11, 14, 15]
DEQUANT = [[10, 13, 16], [11, 14, 18], [13, 16, 20], [14, 18, 23], [16, 20, 25], [18, 23, 29]]
CHROMA_QP = list(range(30)) + [29, 30, 31, 32, 32, 33, 34, 34, 35, 35, 36, 36, 37, 37, 37, 38, 38, 38, 39, 39, 39, 39]


def _vlc(lens, bits, values):
    """{(length, code): value} of a VLC table (length 0: no such code)."""
    return {(n, b): v for n, b, v in zip(lens, bits, values) if n}


COEFF_TOKEN = [_vlc(COEFF_TOKEN_LEN[t], COEFF_TOKEN_BITS[t], [(i // 4, i % 4) for i in range(68)]) for t in range(4)]
CHROMA_DC_COEFF_TOKEN = _vlc(
    CHROMA_DC_COEFF_TOKEN_LEN, CHROMA_DC_COEFF_TOKEN_BITS, [(i // 4, i % 4) for i in range(20)]
)
TOTAL_ZEROS = [_vlc(n, b, range(len(n))) for n, b in zip(TOTAL_ZEROS_LEN, TOTAL_ZEROS_BITS)]
CHROMA_DC_TOTAL_ZEROS = [
    _vlc(n, b, range(len(n))) for n, b in zip(CHROMA_DC_TOTAL_ZEROS_LEN, CHROMA_DC_TOTAL_ZEROS_BITS)
]
RUN = [_vlc(n, b, range(len(n))) for n, b in zip(RUN_LEN, RUN_BITS)]


class UnsupportedStream(ValueError):
    """The stream uses a feature outside the subset (see the module docstring)."""


# --- bitstream -------------------------------------------------------------------------------------------------


def unescape(nal):
    """A NAL unit's payload with its emulation prevention bytes (00 00 03 -> 00 00) removed."""
    b = bytes(nal)
    if b.find(b"\x00\x00\x03") < 0:
        return b
    out, i, zeros = bytearray(), 0, 0
    for c in b:
        if zeros >= 2 and c == 3:
            zeros = 0
            continue
        out.append(c)
        zeros = zeros + 1 if c == 0 else 0
        i += 1
    return bytes(out)


class Bits:
    def __init__(self, data, pos=0):
        self.data, self.pos = data, pos
        self.n = len(data) * 8

    def u(self, k):
        v = 0
        for _ in range(k):
            v = (v << 1) | ((self.data[self.pos >> 3] >> (7 - (self.pos & 7))) & 1)
            self.pos += 1
        return v

    def ue(self):
        z = 0
        while not self.u(1):
            z += 1
        return (1 << z) - 1 + self.u(z)

    def se(self):
        k = self.ue()
        return (k + 1) >> 1 if k & 1 else -(k >> 1)

    def vlc(self, table, maxlen=16):
        code = 0
        for n in range(1, maxlen + 1):
            code = (code << 1) | self.u(1)
            if (n, code) in table:
                return table[(n, code)]
        raise ValueError(f"no VLC code at bit {self.pos}")

    def more_rbsp_data(self):
        """Whether data is left before the rbsp trailing bits (the last 1 bit of the payload)."""
        last = self.n - 1
        while last >= 0 and not (self.data[last >> 3] >> (7 - (last & 7))) & 1:
            last -= 1
        return self.pos < last


# --- parameter sets and slice headers --------------------------------------------------------------------------


def parse_sps(rbsp):
    b = Bits(rbsp, 8)  # after the NAL header byte
    s = {"profile_idc": b.u(8)}
    b.u(16)  # constraint flags, level
    s["id"] = b.ue()
    if s["profile_idc"] in (100, 110, 122, 244, 44, 83, 86, 118, 128, 138, 139, 134, 135):
        if b.ue() != 1:
            raise UnsupportedStream("chroma format other than 4:2:0")
        if b.ue() or b.ue():
            raise UnsupportedStream("bit depth other than 8")
        b.u(1)  # qpprime_y_zero_transform_bypass
        if b.u(1):
            raise UnsupportedStream("scaling matrices")
    s["log2_max_frame_num"] = b.ue() + 4
    s["poc_type"] = b.ue()
    if s["poc_type"] == 0:
        s["log2_max_poc_lsb"] = b.ue() + 4
    elif s["poc_type"] == 1:
        b.u(1)
        b.se()
        b.se()
        for _ in range(b.ue()):
            b.se()
    s["max_ref_frames"] = b.ue()
    b.u(1)
    s["mb_w"], s["mb_h"] = b.ue() + 1, b.ue() + 1
    if not b.u(1):
        raise UnsupportedStream("field pictures")
    b.u(1)  # direct_8x8_inference
    crop = [0, 0, 0, 0]
    if b.u(1):
        crop = [b.ue() for _ in range(4)]  # left, right, top, bottom, in units of 2 (4:2:0 frames)
    s["crop"] = crop
    return s


def parse_pps(rbsp):
    b = Bits(rbsp, 8)
    p = {"id": b.ue(), "sps_id": b.ue()}
    if b.u(1):
        raise UnsupportedStream("CABAC")
    p["bottom_field_poc_present"] = b.u(1)
    if b.ue():
        raise UnsupportedStream("slice groups")
    p["num_ref_idx_default"] = b.ue() + 1
    b.ue()
    if b.u(1) or b.u(2):
        raise UnsupportedStream("weighted prediction")
    p["init_qp"] = 26 + b.se()
    b.se()
    p["chroma_qp_offset"] = b.se()
    p["deblocking_control"] = b.u(1)
    p["constrained_intra"] = b.u(1)
    p["redundant_pic_cnt"] = b.u(1)
    if b.more_rbsp_data():
        if b.u(1):
            raise UnsupportedStream("8x8 transform")
        if b.u(1):
            raise UnsupportedStream("scaling matrices")
        b.se()
    return p


def parse_slice_header(rbsp, sps, pps):
    """The slice header's fields and the bit position where its slice data starts."""
    nal_ref_idc, nal_type = (rbsp[0] >> 5) & 3, rbsp[0] & 31
    b = Bits(rbsp, 8)
    h = {"first_mb": b.ue(), "type": b.ue() % 5, "pps_id": b.ue(), "idr": nal_type == 5}
    if h["type"] not in (0, 2):  # P, I
        raise UnsupportedStream("B, SP or SI slices")
    h["frame_num"] = b.u(sps["log2_max_frame_num"])
    if h["idr"]:
        b.ue()
    if sps["poc_type"] == 0:
        b.u(sps["log2_max_poc_lsb"])
        if pps["bottom_field_poc_present"]:
            b.se()
    elif sps["poc_type"] == 1:
        raise UnsupportedStream("picture order count type 1")
    if pps["redundant_pic_cnt"]:
        b.ue()
    h["num_ref_idx"] = pps["num_ref_idx_default"]
    if h["type"] == 0:
        if b.u(1):
            h["num_ref_idx"] = b.ue() + 1
        if b.u(1):
            raise UnsupportedStream("reference list modification")
    if h["num_ref_idx"] != 1 and h["type"] == 0:
        raise UnsupportedStream("more than one reference frame")
    if nal_ref_idc:
        if h["idr"]:
            b.u(2)
        elif b.u(1):
            raise UnsupportedStream("memory management control operations")
    h["qp"] = pps["init_qp"] + b.se()
    if pps["deblocking_control"]:
        if b.ue() != 1:
            raise UnsupportedStream("deblocking")
    else:
        raise UnsupportedStream("deblocking")
    h["data_bit"] = b.pos
    return h


# --- MP4 -------------------------------------------------------------------------------------------------------


def _boxes(data, start, end):
    while start + 8 <= end:
        size = int.from_bytes(data[start : start + 4], "big")
        kind = bytes(data[start + 4 : start + 8])
        head = 8
        if size == 1:
            size, head = int.from_bytes(data[start + 8 : start + 16], "big"), 16
        elif size == 0:
            size = end - start
        yield kind, start + head, start + size
        start += size


def _find(data, start, end, path):
    for kind, a, b in _boxes(data, start, end):
        if kind == path[0]:
            return (a, b) if len(path) == 1 else _find(data, a, b, path[1:])
    return None


def _video_track(data):
    """(sample table box range, SPS NAL, PPS NAL, NAL length size) of an MP4's first H.264 track."""
    moov = _find(data, 0, len(data), [b"moov"])
    for kind, a, b in _boxes(data, *moov):
        if kind != b"trak":
            continue
        stbl = _find(data, a, b, [b"mdia", b"minf", b"stbl"])
        stsd = _find(data, *stbl, [b"stsd"])
        entry = stsd[0] + 8  # version/flags, entry count
        if bytes(data[entry + 4 : entry + 8]) != b"avc1":
            continue
        avcc = _find(data, entry + 8 + 78, int.from_bytes(data[entry : entry + 4], "big") + entry, [b"avcC"])
        c = data[avcc[0] : avcc[1]]
        nal_len = (c[4] & 3) + 1
        p = 6
        n = int.from_bytes(c[p : p + 2], "big")
        sps = bytes(c[p + 2 : p + 2 + n])
        p += 2 + n + 1
        n = int.from_bytes(c[p : p + 2], "big")
        return stbl, sps, bytes(c[p + 2 : p + 2 + n]), nal_len
    raise ValueError("no H.264 video track")


def mp4_config(data):
    """(SPS NAL, PPS NAL, NAL length size) from an MP4's header alone (the bytes before its first frame)."""
    _, sps, pps, nal_len = _video_track(data)
    return sps, pps, nal_len


def mp4_samples(data):
    """(SPS NAL, PPS NAL, NAL length size, [(offset, size)] per frame) of an MP4's first video track."""
    stbl, sps, pps, nal_len = _video_track(data)
    a2, _ = _find(data, *stbl, [b"stsz"])
    fixed, count = int.from_bytes(data[a2 + 4 : a2 + 8], "big"), int.from_bytes(data[a2 + 8 : a2 + 12], "big")
    sizes = (
        [fixed] * count
        if fixed
        else [int.from_bytes(data[a2 + 12 + 4 * i : a2 + 16 + 4 * i], "big") for i in range(count)]
    )
    co = _find(data, *stbl, [b"stco"])
    w = 4
    if co is None:
        co, w = _find(data, *stbl, [b"co64"]), 8
    nchunks = int.from_bytes(data[co[0] + 4 : co[0] + 8], "big")
    chunk_off = [int.from_bytes(data[co[0] + 8 + w * i : co[0] + 8 + w * (i + 1)], "big") for i in range(nchunks)]
    a3, _ = _find(data, *stbl, [b"stsc"])
    runs = [[int.from_bytes(data[a3 + 8 + 12 * i + 4 * k : a3 + 12 + 12 * i + 4 * k], "big") for k in range(3)]
            for i in range(int.from_bytes(data[a3 + 4 : a3 + 8], "big"))]  # fmt: skip
    samples, s = [], 0
    for ci in range(nchunks):
        per = [r[1] for r in runs if r[0] <= ci + 1][-1]
        off = chunk_off[ci]
        for _ in range(per):
            samples.append((off, sizes[s]))
            off += sizes[s]
            s += 1
    return sps, pps, nal_len, samples


def sample_nals(data, off, size, nal_len):
    out, p = [], off
    while p < off + size:
        n = int.from_bytes(data[p : p + nal_len], "big")
        out.append(data[p + nal_len : p + nal_len + n])
        p += nal_len + n
    return out


def _blk(x, y):
    """4x4 luma block index (decoding order) of the block at (x, y) in a macroblock."""
    return (x >> 1) * 4 + (y >> 1) * 8 + (x & 1) + (y & 1) * 2


BLK_XY = [None] * 16
for _y in range(4):
    for _x in range(4):
        BLK_XY[_blk(_x, _y)] = (_x, _y)
