"""Loading: sampling, plans, collation, and unified PlanLoader execution.

A batch goes sampler -> transform draws -> regions -> codec units -> byte ranges -> coalesced reads -> decode ->
apply -> collate. Each step's output is arrays, decided before any byte is read, so reads can be merged, planned
ahead, and served from any ByteSource or Storage.
"""

from .collate import collate_samples, collate_values
from .engine import AnalyzeStats, LoaderExplainReport, PlanLoader, build_batch, build_dataset_batch
from .locality import ShardLayout, rank_slot, resolve_shuffle, windowed_epoch_order
from .mixing import DatasetMixer, MixedLoader, MixerExplainReport, MixerSourceReport
from .plan import Plan, Planner, Records, decode_sample, fetch, fetch_and_decode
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
from .scaling import ShmEstimate, ShmHeadroomWarning, estimate_shm
from .shards import ParquetShardStream, ShardSamples, ShardStream, TarShardStream, stream_shards


__all__ = [
    "AnalyzeStats",
    "ClassBalanced",
    "ClipWindows",
    "DatasetMixer",
    "EpochSampler",
    "Foreground",
    "LoaderExplainReport",
    "MixedLoader",
    "MixerExplainReport",
    "MixerSourceReport",
    "Plan",
    "PlanLoader",
    "Planner",
    "ParquetShardStream",
    "Records",
    "Sampler",
    "SamplingIndex",
    "ShardLayout",
    "ShardSamples",
    "ShardStream",
    "ShmEstimate",
    "ShmHeadroomWarning",
    "TarShardStream",
    "Tissue",
    "Uniform",
    "Weighted",
    "build_batch",
    "build_dataset_batch",
    "coerce_sampler",
    "collate_samples",
    "collate_values",
    "decode_sample",
    "estimate_shm",
    "fetch",
    "fetch_and_decode",
    "rank_slot",
    "resolve_shuffle",
    "stream_shards",
    "windowed_epoch_order",
]
