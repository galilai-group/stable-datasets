"""Batch loading: samplers, the planner (``Plan`` / ``Planner``), ``PlanLoader``, collation, locality-aware shuffle, raw
shard streaming, dataset mixing and auto-tuning.

A batch goes sampler -> transform draws -> regions -> codec units -> byte ranges -> coalesced reads -> decode ->
apply -> collate. Each step's output is arrays, decided before any byte is read, so reads can be merged, planned
ahead, and served from any ByteSource or Storage.
"""

import importlib
from typing import TYPE_CHECKING


if TYPE_CHECKING:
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


_WHERE = {
    "AnalyzeStats": "engine",
    "ClassBalanced": "sampling",
    "ClipWindows": "sampling",
    "DatasetMixer": "mixing",
    "EpochSampler": "sampling",
    "Foreground": "sampling",
    "LoaderExplainReport": "engine",
    "MixedLoader": "mixing",
    "MixerExplainReport": "mixing",
    "MixerSourceReport": "mixing",
    "ParquetShardStream": "shards",
    "Plan": "plan",
    "PlanLoader": "engine",
    "Planner": "plan",
    "Records": "plan",
    "Sampler": "sampling",
    "SamplingIndex": "sampling",
    "ShardLayout": "locality",
    "ShardSamples": "shards",
    "ShardStream": "shards",
    "ShmEstimate": "scaling",
    "ShmHeadroomWarning": "scaling",
    "TarShardStream": "shards",
    "Tissue": "sampling",
    "Uniform": "sampling",
    "Weighted": "sampling",
    "build_batch": "engine",
    "build_dataset_batch": "engine",
    "coerce_sampler": "sampling",
    "collate_samples": "collate",
    "collate_values": "collate",
    "decode_sample": "plan",
    "estimate_shm": "scaling",
    "fetch": "plan",
    "fetch_and_decode": "plan",
    "rank_slot": "locality",
    "resolve_shuffle": "locality",
    "stream_shards": "shards",
    "windowed_epoch_order": "locality",
}


def __getattr__(
    name,
):  # lazy: the engine pulls in torch and the kernels, but ``loading.iterable`` must import without them
    if name not in _WHERE:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return getattr(importlib.import_module(f"{__name__}.{_WHERE[name]}"), name)


def __dir__():
    return sorted({*globals(), *_WHERE})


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
