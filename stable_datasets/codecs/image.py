"""Image prep: resize and re-encode as baseline JPEG with restart markers (the units of ``RestartJpeg``).

    ImagePrep.prepare(raw, max_side=256)                         # longest side <= 256
    ImagePrep.prepare(raw, max_size=(224, 320), quality=85)      # fits a 224 x 320 box
    ImagePrep.prepare(jpeg_bytes)                                # no resize: a lossless restart re-code

Images are only ever made smaller: one that already fits is left as it is. A baseline JPEG that needs no resize and
no explicit ``quality`` is never decoded; its header (:mod:`~stable_datasets.codecs.jpeg_header`) decides:

- baseline 8-bit RGB / YCbCr, upright, already coded with the asked ``restart_interval``: the bytes pass through as they
  are ("passthrough");
- the same with another restart interval: re-coded bit for bit, restart markers changed, pixels untouched ("recode");
- anything else (progressive, CMYK / grayscale, too large, an EXIF orientation that rotates the pixels, ``quality``
  set, not a JPEG): decoded (EXIF orientation applied), resized (Lanczos) and encoded as RGB at ``quality`` (90 unless
  set) ("decoded").

``image_prep_stats()`` counts the three outcomes of this process.
"""

from __future__ import annotations

import io
import threading
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .jpeg_header import jpeg_header
from .prepare import Prep


_DEFAULT_QUALITY = 90

_stats: Counter = Counter()
_stats_lock = threading.Lock()


def _count(outcome: str) -> None:
    with _stats_lock:
        _stats[outcome] += 1


def image_prep_stats() -> dict[str, int]:
    """How many images ``ImagePrep`` passed through untouched, re-coded losslessly or decoded since the last
    :func:`reset_image_prep_stats`."""
    with _stats_lock:
        return {k: _stats[k] for k in ("passthrough", "recode", "decoded")}


def reset_image_prep_stats() -> None:
    with _stats_lock:
        _stats.clear()


@dataclass(frozen=True)
class ImagePrep(Prep):
    """max_side: longest side cap. max_size: (height, width) box to fit (an int is a square box); one of the two.
    quality: JPEG quality 1-100; setting it re-encodes even when no resize is needed. restart_interval: MCUs per
    restart marker (1 makes every MCU a unit that decodes alone, which ``RestartJpeg`` needs)."""

    feature = "Image"
    stored_format = "raw"

    max_side: int | None = None
    max_size: int | tuple[int, int] | None = None
    quality: int | None = None
    restart_interval: int = 1

    def __post_init__(self):
        if self.max_side is not None and self.max_size is not None:
            raise ValueError("pass max_side or max_size, not both")
        if self.max_side is not None:
            _positive(self.max_side, "max_side")
        if self.max_size is not None:
            size = (self.max_size, self.max_size) if isinstance(self.max_size, int) else tuple(self.max_size)
            if len(size) != 2:
                raise ValueError(f"max_size must be an int or (height, width), got {self.max_size!r}")
            for v in size:
                _positive(v, "max_size")
            object.__setattr__(self, "max_size", size)
        if self.quality is not None and not (isinstance(self.quality, int) and 1 <= self.quality <= 100):
            raise ValueError(f"quality must be an int in [1, 100], got {self.quality!r}")
        _positive(self.restart_interval, "restart_interval")

    @property
    def box(self) -> tuple[int, int] | None:
        """The (height, width) box images are fitted into, or None."""
        if self.max_side is not None:
            return (self.max_side, self.max_side)
        return self.max_size

    def __call__(self, raw) -> bytes:
        from PIL import Image as PILImage
        from PIL import ImageOps

        if isinstance(raw, np.ndarray):
            img = PILImage.fromarray(raw)
        elif isinstance(raw, PILImage.Image):
            img = raw
        else:
            data = _as_bytes(raw)
            header = jpeg_header(data)
            if header is not None and header.plain_rgb and self.quality is None:
                if self._target(header.height, header.width) is None:
                    if header.restart_interval == self.restart_interval:
                        _count("passthrough")
                        return data
                    out = self.recode(data)
                    if out is not None:
                        _count("recode")
                        return out
            img = PILImage.open(io.BytesIO(data))
            if header is not None and not header.upright:
                img = ImageOps.exif_transpose(img)
        width, height = img.size
        target = self._target(height, width)
        if target is not None:
            img.draft("RGB", (target[1], target[0]))  # JPEG: decode at a reduced DCT scale, still >= the target
        img = img.convert("RGB")
        if target is not None and img.size != (target[1], target[0]):
            img = img.resize((target[1], target[0]), PILImage.LANCZOS)
        _count("decoded")
        return self._encode(img)

    def _target(self, height: int, width: int) -> tuple[int, int] | None:
        """(height, width) after resizing, or None when the image already fits (never upscales)."""
        box = self.box
        if box is None:
            return None
        scale = min(box[0] / height, box[1] / width)
        if scale >= 1:
            return None
        return max(1, round(height * scale)), max(1, round(width * scale))

    def recode(self, data: bytes) -> bytes | None:
        """A baseline JPEG re-coded bit for bit with ``restart_interval`` (pixels untouched), or None when it cannot
        be (progressive, 12-bit, ...)."""
        from . import jpeg_restart

        buf = np.frombuffer(data, np.uint8)
        try:
            out, off, status = jpeg_restart.to_restart(buf, np.array([0, len(buf)], np.int64), self.restart_interval)
        except OSError:  # nothing here can re-code this frame losslessly: the caller encodes it with Pillow
            from ..core.fallbacks import warn_once

            warn_once(
                "imageprep:lossy-recode",
                "ImagePrep re-encoded a JPEG that needs libjpeg to re-code losslessly (progressive or non-standard "
                "tables) with Pillow, which is lossy",
                fix=jpeg_restart.install_hint(jpegtran=True),
            )
            return None
        return out[: off[1]].tobytes() if status[0] >= 0 else None

    def _encode(self, img) -> bytes:
        from . import jpeg_restart

        quality = self.quality or _DEFAULT_QUALITY
        out, off = jpeg_restart.encode(np.asarray(img)[None], quality, self.restart_interval)
        return out[: off[1]].tobytes()

    def output_feature(self, feature):
        from ..core.features.image import Image

        return Image(encode_format="JPEG")

    def check_chain(self, previous: dict) -> list[str]:
        """Upscaling and double lossy re-encoding of an image column that ``previous`` already prepared."""
        bound = _bound(previous)
        mine = _bound(self.describe())
        out = []
        if mine is not None and bound is not None and mine > bound:
            out.append(
                f"asked for a longest side of {mine}px but the source images were already reduced to {bound}px: "
                "images are never upscaled, so they stay at that size"
            )
        was_lossy = previous.get("quality") is not None or bound is not None
        reencodes = self.quality is not None or (mine is not None and (bound is None or mine < bound))
        if was_lossy and reencodes:
            out.append(
                "re-encoding images that were already JPEG-compressed by materialize loses quality twice; "
                "materialize from the canonical dataset (load_dataset(...) without materialize) to compress once"
            )
        return out


def _bound(desc: dict) -> int | None:
    side, size = desc.get("max_side"), desc.get("max_size")
    if side is not None:
        return int(side)
    return None if size is None else int(max(size))


def _positive(value, name: str) -> None:
    if not isinstance(value, int) or isinstance(value, bool) or value < 1:
        raise ValueError(f"{name} must be a positive int, got {value!r}")


def _as_bytes(raw) -> bytes:
    if isinstance(raw, bytes | bytearray | memoryview):
        return bytes(raw)
    if isinstance(raw, str | Path):
        return Path(raw).read_bytes()
    raise TypeError(f"cannot prepare an image from {type(raw).__name__}")
