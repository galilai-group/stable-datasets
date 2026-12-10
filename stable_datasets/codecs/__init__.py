"""Codecs: what a stored record's bytes mean, and which of its units a region needs.

    codec = get("jpeg-restart")
    units = codec.cover(meta, record, boxes)      # the MCUs (chunks, frames) each box needs, as CSR Units

A codec also says how a canonical value becomes a task's stored one, ``codec.prepare(raw, **opts)`` (``RestartJpeg``:
resize and re-encode; the other modalities' preps are ``AudioPrep``, ``SeriesPrep``, ``TextPrep`` and ``VideoPrep``).

A codec states its units so the planner never parses a format. Reference decoders here are plain numpy or library
calls; fast paths (GPU decoders, fused kernels) are checked against them.
"""

from .audio import AudioPrep
from .base import Codec, Units, cover_grid_or_regions, grid_cover, grid_cover_regions
from .chunks import Chunks
from .image import ImagePrep, image_prep_stats, reset_image_prep_stats
from .jpeg import (
    DCT_SCALE_DENOM,
    VALID_DCT_SCALES,
    RestartJpeg,
    choose_dct_scale,
    normalize_dct_scale,
    select_dct_scales,
)
from .jpeg_header import JpegHeader, jpeg_header
from .prepare import Prep, prep_class, prep_classes
from .series import SeriesPrep
from .text import TextPrep
from .video import H264, JpegFrames, Mp4Clips, VideoPrep, yuv420_to_rgb
from .volume import VolumeChunks, VolumeData, VolumePrep, load_volume


_CODECS = {c.name: c for c in (RestartJpeg, Chunks, VolumeChunks, H264, Mp4Clips, JpegFrames)}


def get(name: str) -> Codec:
    """The codec registered under ``name``."""
    if name not in _CODECS:
        raise KeyError(f"unknown codec {name!r}; known: {sorted(_CODECS)}")
    return _CODECS[name]()


__all__ = [
    "AudioPrep",
    "Chunks",
    "Codec",
    "DCT_SCALE_DENOM",
    "H264",
    "ImagePrep",
    "JpegFrames",
    "JpegHeader",
    "Mp4Clips",
    "Prep",
    "RestartJpeg",
    "SeriesPrep",
    "TextPrep",
    "Units",
    "VideoPrep",
    "VolumeChunks",
    "VolumeData",
    "VolumePrep",
    "VALID_DCT_SCALES",
    "choose_dct_scale",
    "cover_grid_or_regions",
    "get",
    "image_prep_stats",
    "jpeg_header",
    "grid_cover",
    "grid_cover_regions",
    "load_volume",
    "normalize_dct_scale",
    "prep_class",
    "prep_classes",
    "reset_image_prep_stats",
    "select_dct_scales",
    "yuv420_to_rgb",
]
