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
from .chunks import Chunks, chunk_boxes, decompressor
from .gpu_jpeg import CanvasPlan, DecodedCanvas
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
from .nvdec import close_pools
from .prepare import Prep, prep_class, prep_classes
from .series import SeriesPrep
from .text import TextPrep
from .video import H264, JpegFrames, Mp4Clips, VideoPrep, yuv420_to_rgb
from .video_decode import finish_deferred_h264
from .volume import (
    _NVCOMP_ALGORITHMS,
    NVCOMP_ALGORITHMS,
    VolumeChunks,
    VolumeData,
    VolumePrep,
    load_volume,
    nvcomp_alignment,
    nvcomp_available,
    nvcomp_codec,
    nvcomp_decode,
    nvcomp_decode_into,
)
from .volume_gather import (
    MODE_COPY,
    MODE_F32_NORM,
    MODE_LUT,
    GatherSpec,
    gather,
    native,
    zstd_native,
)


_CODECS = {c.name: c for c in (RestartJpeg, Chunks, VolumeChunks, H264, Mp4Clips, JpegFrames)}


def get(name: str) -> Codec:
    """The codec registered under ``name``."""
    if name not in _CODECS:
        raise KeyError(f"unknown codec {name!r}; known: {sorted(_CODECS)}")
    return _CODECS[name]()


__all__ = [
    "AudioPrep",
    "CanvasPlan",
    "Chunks",
    "Codec",
    "DCT_SCALE_DENOM",
    "DecodedCanvas",
    "GatherSpec",
    "H264",
    "ImagePrep",
    "JpegFrames",
    "JpegHeader",
    "MODE_COPY",
    "MODE_F32_NORM",
    "MODE_LUT",
    "Mp4Clips",
    "NVCOMP_ALGORITHMS",
    "_NVCOMP_ALGORITHMS",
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
    "chunk_boxes",
    "close_pools",
    "decompressor",
    "cover_grid_or_regions",
    "finish_deferred_h264",
    "gather",
    "get",
    "image_prep_stats",
    "jpeg_header",
    "grid_cover",
    "grid_cover_regions",
    "load_volume",
    "native",
    "normalize_dct_scale",
    "nvcomp_alignment",
    "nvcomp_available",
    "nvcomp_codec",
    "nvcomp_decode",
    "nvcomp_decode_into",
    "prep_class",
    "prep_classes",
    "reset_image_prep_stats",
    "select_dct_scales",
    "yuv420_to_rgb",
    "zstd_native",
]
