"""JPEG header inspection: what a file declares, read from its marker segments without decoding a pixel.

    header = jpeg_header(data)              # None when ``data`` is not a JPEG
    header.plain_rgb                        # baseline, 8-bit, 3 components, upright: usable as stored
    header.restart_interval                 # MCUs per restart marker (0: none)

``ImagePrep`` uses it to pass an image that already satisfies a materialize straight through (a few microseconds,
no decode, no re-encode). The entropy-coded data is never read, so a corrupt scan is not seen here; a truncated
file is (``complete`` is False without the closing EOI marker).
"""

from __future__ import annotations

import struct
from dataclasses import dataclass


_SOF_BASELINE = 0xC0
_SOF_MARKERS = frozenset(range(0xC0, 0xD0)) - {0xC4, 0xC8, 0xCC}  # SOF0..SOF15 without DHT, JPG, DAC
_NO_LENGTH = frozenset({0x01, *range(0xD0, 0xDA)})  # TEM, RSTn, SOI, EOI


@dataclass(frozen=True)
class JpegHeader:
    width: int
    height: int
    precision: int
    components: int
    sof: int  # 0xC0 baseline sequential, 0xC1 extended, 0xC2 progressive, ...
    restart_interval: int
    orientation: int | None  # EXIF orientation 1-8, None when absent
    complete: bool  # the file ends with the EOI marker

    @property
    def baseline(self) -> bool:
        return self.sof == _SOF_BASELINE and self.precision == 8

    @property
    def upright(self) -> bool:
        """No EXIF orientation that asks for the pixels to be rotated or flipped."""
        return self.orientation in (None, 1)

    @property
    def plain_rgb(self) -> bool:
        """Baseline 8-bit, three components (RGB or YCbCr), upright and not truncated: the stored bytes already
        are what an RGB baseline JPEG is."""
        return self.baseline and self.components == 3 and self.upright and self.complete


def jpeg_header(data: bytes | bytearray | memoryview) -> JpegHeader | None:
    """The header facts of a JPEG, or None when ``data`` is not one (or has no frame header before its scan)."""
    data = bytes(data) if not isinstance(data, bytes) else data
    if data[:2] != b"\xff\xd8":
        return None
    pos, end = 2, len(data)
    frame = None
    restart = 0
    orientation = None
    while pos + 4 <= end:
        if data[pos] != 0xFF:
            return None
        marker = data[pos + 1]
        if marker == 0xFF:  # fill byte
            pos += 1
            continue
        if marker in _NO_LENGTH:
            pos += 2
            continue
        size = struct.unpack_from(">H", data, pos + 2)[0]
        body = data[pos + 4 : pos + 2 + size]
        if marker in _SOF_MARKERS and len(body) >= 6:
            precision, height, width, components = struct.unpack_from(">BHHB", body)
            frame = (marker, precision, height, width, components)
        elif marker == 0xDD and len(body) >= 2:
            restart = struct.unpack_from(">H", body)[0]
        elif marker == 0xE1 and orientation is None:
            orientation = _exif_orientation(body)
        elif marker == 0xDA:  # the scan: nothing after it is a header
            break
        pos += 2 + size
    if frame is None:
        return None
    sof, precision, height, width, components = frame
    return JpegHeader(
        width=width,
        height=height,
        precision=precision,
        components=components,
        sof=sof,
        restart_interval=restart,
        orientation=orientation,
        complete=data.rstrip(b"\x00")[-2:] == b"\xff\xd9",
    )


def _exif_orientation(body: bytes) -> int | None:
    """The orientation tag (0x0112) of an APP1 Exif segment's first IFD, or None."""
    if body[:6] != b"Exif\x00\x00" or len(body) < 20:
        return None
    tiff = body[6:]
    order = {b"II": "<", b"MM": ">"}.get(tiff[:2])
    if order is None:
        return None
    ifd = struct.unpack_from(order + "I", tiff, 4)[0]
    if ifd + 2 > len(tiff):
        return None
    for i in range(struct.unpack_from(order + "H", tiff, ifd)[0]):
        at = ifd + 2 + 12 * i
        if at + 12 > len(tiff):
            return None
        tag, kind = struct.unpack_from(order + "HH", tiff, at)
        if tag == 0x0112 and kind == 3:
            value = struct.unpack_from(order + "H", tiff, at + 8)[0]
            return value if 1 <= value <= 8 else None
    return None
