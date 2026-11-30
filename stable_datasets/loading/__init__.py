"""Loading: sampling, plans, collation, and unified PlanLoader execution.

A batch goes sampler -> transform draws -> regions -> codec units -> byte ranges -> coalesced reads -> decode ->
apply -> collate. Each step's output is arrays, decided before any byte is read, so reads can be merged, planned
ahead, and served from any ByteSource or Storage.
"""

from .collate import collate_samples, collate_values
from .engine import AnalyzeStats, LoaderExplainReport, PlanLoader, build_batch, build_dataset_batch
from .plan import Plan, Planner, Records, decode_sample, fetch, fetch_and_decode
from .sampling import (
    ClassBalanced,
    EpochSampler,
    Foreground,
    Sampler,
    SamplingIndex,
    Tissue,
    Uniform,
    Weighted,
    clip_windows,
    coerce_sampler,
)


__all__ = [
    "AnalyzeStats",
    "ClassBalanced",
    "EpochSampler",
    "Foreground",
    "LoaderExplainReport",
    "Plan",
    "PlanLoader",
    "Planner",
    "Records",
    "Sampler",
    "SamplingIndex",
    "Tissue",
    "Uniform",
    "Weighted",
    "build_batch",
    "build_dataset_batch",
    "clip_windows",
    "coerce_sampler",
    "collate_samples",
    "collate_values",
    "decode_sample",
    "fetch",
    "fetch_and_decode",
]
