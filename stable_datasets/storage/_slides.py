"""Slides: multi-level images read a region at a time, and the tissue test that tells slide from glass.

    slide = open_slide("tumor_001.tif")           # or arrays, a PIL image, or a path read by OpenSlide / tifffile
    slide.levels                                  # [(height, width)] finest first
    rgb = slide.read(1, y, x, 512, 512)           # uint8 (h, w, 3) of level 1 (a mask: (h, w))
    jpeg = slide.jpeg_tile(1, y, x, 512)          # the source's own JPEG of exactly that tile, or None

Readers: ``ArraySlide`` (levels held as numpy arrays: synthetic pyramids, small images), ``TiffSlide`` (tifffile: tiled
and pyramidal TIFF / SVS, with raw JPEG tiles for the lossless path) and ``OpenSlideSlide`` (any format OpenSlide
reads). tifffile and OpenSlide are optional and imported when a path is opened.
"""

from __future__ import annotations

import threading
from collections import OrderedDict
from pathlib import Path

import numpy as np


_TIFF_SUFFIXES = (".tif", ".tiff")
_JPEG_COMPRESSION, _YCBCR = 7, 6  # TIFF tag values
_MIN_SATURATION = 15  # below this a pixel is grey or white, however empty the slide


class Slide:
    """A multi-level image. ``levels``: (height, width) per level, finest first. ``mpp``: microns per pixel of level
    0 (None if the file does not say)."""

    levels: list[tuple[int, int]]
    mpp: float | None = None

    def read(self, level: int, y: int, x: int, h: int, w: int) -> np.ndarray:
        raise NotImplementedError

    def jpeg_tile(self, level: int, y: int, x: int, size: int) -> bytes | None:
        """The source's own JPEG bytes of the ``size`` x ``size`` tile at (y, x) of ``level``, when the source stores
        exactly that tile as a YCbCr JPEG (so it can be re-coded without touching its pixels), else None."""
        return None

    def downsample(self, level: int) -> float:
        return self.levels[0][1] / self.levels[level][1]

    def close(self) -> None:
        pass


class ArraySlide(Slide):
    """Levels as numpy arrays (height, width[, 3]), finest first."""

    def __init__(self, levels, mpp: float | None = None):
        self.arrays = [np.asarray(a) for a in levels]
        if not self.arrays:
            raise ValueError("a slide needs at least one level")
        self.levels = [a.shape[:2] for a in self.arrays]
        self.mpp = mpp

    def read(self, level, y, x, h, w):
        return self.arrays[level][y : y + h, x : x + w]


class TiffSlide(Slide):
    """A pyramidal / tiled TIFF (or SVS) through tifffile, decoding only the source tiles a region touches."""

    _CACHED_TILES = 64

    def __init__(self, path):
        tifffile = _import("tifffile", "tifffile imagecodecs", path)
        self.tif = tifffile.TiffFile(path)
        self.pages = [level.pages[0] for level in self.tif.series[0].levels]
        self.levels = [tuple(int(n) for n in p.shape[:2]) for p in self.pages]
        self.mpp = _tiff_mpp(self.pages[0])
        self._lock = threading.Lock()
        self._tiles: OrderedDict = OrderedDict()
        self._whole: dict[int, np.ndarray] = {}

    def read(self, level, y, x, h, w):
        page = self.pages[level]
        if not page.is_tiled:
            with self._lock:
                if level not in self._whole:
                    self._whole = {level: page.asarray()}
                whole = self._whole[level]
            return _channels(whole[y : y + h, x : x + w])
        th, tw = page.tilelength, page.tilewidth
        across = -(-self.levels[level][1] // tw)
        samples = page.samplesperpixel
        out = np.zeros((h, w, samples), page.dtype)
        for r in range(y // th, -(-(y + h) // th)):
            for c in range(x // tw, -(-(x + w) // tw)):
                tile = self._decode(level, r * across + c)
                y0, x0 = max(y, r * th), max(x, c * tw)
                y1, x1 = min(y + h, (r + 1) * th), min(x + w, (c + 1) * tw)
                out[y0 - y : y1 - y, x0 - x : x1 - x] = tile[y0 - r * th : y1 - r * th, x0 - c * tw : x1 - c * tw]
        return _channels(out)

    def _decode(self, level: int, index: int) -> np.ndarray:
        key = level, index
        with self._lock:
            if key in self._tiles:
                self._tiles.move_to_end(key)
                return self._tiles[key]
        page = self.pages[level]
        data = self._raw(page, index)
        tile = page.decode(data, index, jpegtables=page.jpegtables)[0][0]
        with self._lock:
            self._tiles[key] = tile
            while len(self._tiles) > self._CACHED_TILES:
                self._tiles.popitem(last=False)
        return tile

    def _raw(self, page, index: int) -> bytes:
        with self._lock:
            fh = self.tif.filehandle
            fh.seek(page.dataoffsets[index])
            return fh.read(page.databytecounts[index])

    def jpeg_tile(self, level, y, x, size):
        page = self.pages[level]
        height, width = self.levels[level]
        if not (
            page.is_tiled
            and page.compression == _JPEG_COMPRESSION
            and int(page.photometric) == _YCBCR
            and page.tilelength == page.tilewidth == size
            and y % size == 0
            and x % size == 0
            and y + size <= height
            and x + size <= width
        ):
            return None
        data = self._raw(page, (y // size) * -(-width // size) + x // size)
        tables = page.jpegtables
        return data if not tables else data[:2] + tables[2:-2] + data[2:]  # SOI, the shared tables, the rest

    def close(self):
        self.tif.close()


class OpenSlideSlide(Slide):
    """Any format OpenSlide reads (SVS, NDPI, MRXS, ...); regions are ``OpenSlide.read_region`` at the level."""

    def __init__(self, path):
        openslide = _import("openslide", "openslide-python (and the OpenSlide library)", path)
        self.slide = openslide.OpenSlide(str(path))
        self.levels = [(int(h), int(w)) for w, h in self.slide.level_dimensions]
        self.downsamples = list(self.slide.level_downsamples)
        mpp = self.slide.properties.get("openslide.mpp-x")
        self.mpp = float(mpp) if mpp else None

    def read(self, level, y, x, h, w):
        scale = self.downsamples[level]
        region = self.slide.read_region((round(x * scale), round(y * scale)), level, (w, h))
        return np.asarray(region.convert("RGB"))

    def close(self):
        self.slide.close()


def open_slide(source, reader: str = "auto", *, mask: bool = False) -> Slide:
    """A :class:`Slide` of a path (read by ``reader``: "openslide", "tifffile", "pil", or "auto"), a numpy array or PIL
    image (one level), or a list of arrays (the levels, finest first). ``mask=True`` reads a label image: palette,
    bilevel, grey and integer PIL modes keep their pixel values as class IDs (a colour mask is rejected, not
    converted), where an image is always read as RGB."""
    if isinstance(source, Slide):
        return source
    if isinstance(source, list | tuple) and source and all(isinstance(a, np.ndarray) for a in source):
        return ArraySlide(source)
    if isinstance(source, np.ndarray):
        return ArraySlide([source])
    if not isinstance(source, str | Path):
        from PIL import Image as PILImage

        if isinstance(source, PILImage.Image):
            return ArraySlide([_pil_pixels(source, mask)])
        raise TypeError(f"cannot open a slide from {type(source).__name__}")
    path = Path(source)
    if reader == "pil":
        return _pil_slide(path, mask)
    if reader == "tifffile":
        return TiffSlide(path)
    if reader == "openslide":
        return OpenSlideSlide(path)
    if reader != "auto":
        raise ValueError(f"reader must be 'auto', 'openslide', 'tifffile' or 'pil', got {reader!r}")
    tiff = path.suffix.lower() in _TIFF_SUFFIXES
    errors = []
    for cls in (TiffSlide, OpenSlideSlide) if tiff else (OpenSlideSlide, TiffSlide):
        try:
            return cls(path)
        except Exception as e:  # not installed, or a format this reader does not know: try the next
            errors.append(e)
    if path.suffix.lower() in (*_TIFF_SUFFIXES, ".png", ".jpg", ".jpeg", ".bmp"):
        return _pil_slide(path, mask)
    if all(isinstance(e, ImportError) for e in errors):
        raise ImportError(
            f"reading {path.name} needs OpenSlide or tifffile: pip install openslide-python (plus the OpenSlide "
            "library) or pip install tifffile imagecodecs"
        )
    raise ValueError(f"cannot read {path}: " + "; ".join(f"{type(e).__name__}: {e}" for e in errors)) from errors[-1]


_LABEL_MODES = ("1", "P", "L", "I", "I;16", "I;16L", "I;16B")


def _pil_pixels(im, mask: bool) -> np.ndarray:
    """The pixels of a PIL image: RGB for an image, the single label plane of a mask (palette indices, not colours)."""
    if not mask:
        return np.asarray(im if im.mode in ("L", "I;16") else im.convert("RGB"))
    if im.mode not in _LABEL_MODES:
        raise ValueError(
            f"a mask must hold one class ID per pixel (PIL mode one of {', '.join(_LABEL_MODES)}), got mode {im.mode!r}"
        )
    return np.asarray(im)


def _pil_slide(path: Path, mask: bool = False) -> ArraySlide:
    from PIL import Image as PILImage

    pages = []
    with PILImage.open(path) as im:
        for k in range(getattr(im, "n_frames", 1)):
            im.seek(k)
            pages.append(_pil_pixels(im, mask))
    return ArraySlide(pages)


def _import(module: str, install: str, path):
    import importlib

    try:
        return importlib.import_module(module)
    except ImportError as e:
        raise ImportError(f"reading {Path(path).name} with {module} needs {install}: pip install {install}") from e


def _channels(a: np.ndarray) -> np.ndarray:
    """A region as (h, w, 3) for colour (an alpha channel dropped) or (h, w) for a mask."""
    if a.ndim == 3 and a.shape[2] == 1:
        return a[:, :, 0]
    return a[:, :, :3] if a.ndim == 3 else a


def _tiff_mpp(page) -> float | None:
    tags = page.tags
    if "XResolution" not in tags:
        return None
    num, den = tags["XResolution"].value
    unit = int(tags["ResolutionUnit"].value) if "ResolutionUnit" in tags else 2
    per_micron = {2: 25400.0, 3: 10000.0}.get(unit)
    if per_micron is None or num == 0:
        return None
    return per_micron * den / num


# -- tissue ------------------------------------------------------------------------------------------------------


def saturation(rgb: np.ndarray) -> np.ndarray:
    """HSV saturation of uint8 RGB pixels, 0-255: stained tissue is colourful, glass is grey or white."""
    hi, lo = rgb.max(-1).astype(np.int32), rgb.min(-1).astype(np.int32)
    return np.where(hi > 0, (hi - lo) * 255 // np.maximum(hi, 1), 0).astype(np.uint8)


def otsu(hist: np.ndarray) -> int:
    """Otsu's threshold of a 256-bin histogram: the level that best splits it into two classes."""
    p = hist / max(hist.sum(), 1)
    omega = np.cumsum(p)
    mu = np.cumsum(p * np.arange(256))
    between = (mu[-1] * omega - mu) ** 2 / np.maximum(omega * (1 - omega), 1e-12)
    return int(np.argmax(between))


def tissue_threshold(slide: Slide) -> int:
    """The saturation above which a pixel of this slide is tissue: Otsu over its coarsest level (read in strips), never
    below a floor that keeps grey and white glass out however empty the slide is."""
    level = len(slide.levels) - 1
    height, width = slide.levels[level]
    hist = np.zeros(256, np.int64)
    for y in range(0, height, 512):
        rgb = slide.read(level, y, 0, min(512, height - y), width)
        hist += np.bincount(saturation(rgb).ravel(), minlength=256)
    return max(otsu(hist), _MIN_SATURATION)


def tissue_fraction(rgb: np.ndarray, threshold: int) -> float:
    """The fraction of the pixels of an RGB region that are tissue."""
    return float((saturation(rgb) > threshold).mean())
