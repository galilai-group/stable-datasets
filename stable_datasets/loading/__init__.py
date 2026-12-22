"""Decode-only loading: samplers, byte plans, fetch and :class:`DecodeLoader`.

A batch goes sampler -> codec units -> byte ranges -> coalesced reads -> decode -> collate. Each step's output is
arrays, decided before any byte is read.
"""

from ..codecs.gpu_jpeg import CanvasPlan, DecodedCanvas
from ..codecs.nvdec import close_pools
from ..codecs.video_decode import finish_deferred_h264
from .collate import collate_samples, collate_values
from .decode_loader import DecodeLoader, DecodeSession
from .plan import (
    DecodeBinding,
    DecodePlan,
    MappedBytes,
    Records,
    RegionBoxes,
    decode_batch,
    decode_plan,
    fetch,
    fetch_mapped,
    reference_decode,
)
from .sampling import (
    ClassBalanced,
    ClipWindows,
    EpochSampler,
    Foreground,
    Sampler,
    SamplingIndex,
    Tissue,
    Uniform,
    Weighted,
    coerce_sampler,
)


__all__ = [
    "CanvasPlan",
    "ClassBalanced",
    "ClipWindows",
    "DecodeBinding",
    "DecodeLoader",
    "DecodePlan",
    "DecodeSession",
    "DecodedCanvas",
    "EpochSampler",
    "Foreground",
    "MappedBytes",
    "Records",
    "RegionBoxes",
    "Sampler",
    "SamplingIndex",
    "Tissue",
    "Uniform",
    "Weighted",
    "coerce_sampler",
    "collate_samples",
    "collate_values",
    "close_pools",
    "decode_batch",
    "decode_plan",
    "fetch",
    "fetch_mapped",
    "finish_deferred_h264",
    "reference_decode",
]
