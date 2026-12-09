"""``PlanLoader``: batches of decoded, transformed multi-column samples, identical for any number of workers.

Supports two execution surfaces through one ``PlanLoader`` class:

1. **Codec-plan mode** (``PlanLoader(planner, source, batch_size, ...)``): plans multi-box ``Regions``,
   deduplicates codec units (MCUs / chunks), coalesces byte ranges, fetches via any ``ByteSource``, decodes
   only the covered units, and applies transforms.
2. **Dataset / storage mode** (``PlanLoader.from_dataset(dataset, batch_size, ...)``, returned by
   ``ds.loader(...)`` and ``Storage.loader(...)``): reads multi-column batches through ``Storage``, compiles
   dict transforms into integer slots, and collates uniform tensors, nested ``MultiView`` outputs, metadata,
   and ragged 1D sequences (with right-padding and ``<col>_lengths``).

Either mode shards each epoch across ranks, can resume mid-epoch (``state_dict`` / ``load_state_dict``), and on CUDA
overlaps the host-to-device copy, GPU decode and fused views with the consumer's step (``stages.py``).

Lossless speedups (partial multi-box decode, vectorized planner, slot compiler) are on by default
(``optimize="exact"``). ``optimize="approx"`` adds reduced-size DCT decode and the view-level contrast pivot for
sparse patches, ``optimize="off"`` (alias ``reference=True``) forces full-record decode and uncompiled reference
``apply``, and ``disable={...}`` removes single rules (see :mod:`stable_datasets.loading.optimize`). Call
``loader.explain(analyze=True)`` for real byte/read/unit/ms profiling.
"""

from __future__ import annotations

import sys
import time
from collections import Counter
from collections.abc import Collection, Mapping, Sequence
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, replace
from typing import Any, Literal

import numpy as np
from loguru import logger as logging

from ..core.auto import hint
from ..core.fallbacks import active_fallbacks, warn_once
from ..storage.sources.stats import CacheStats, SourceStats
from ..transforms import Compose, MultiView, Op, PatchMask, RandomApply, RandomChoice
from ..transforms._custom_ops import custom_ops_reference
from ..transforms._paths import get_path
from ..transforms.compiler import (
    CompiledPipeline,
    apply_torch_layout,
    compile_pipeline,
    draw_root,
    unflat_patch_target_keys,
)
from ..transforms.explain import ExplainReport, emit_fusion_break_warnings
from ..transforms.explain import explain as explain_transform
from ..transforms.kernels.jax._core import resolve_backend_layout
from ..transforms.kernels.registry import (
    FastSelection,
    cuda_available,
    decode_signature,
    lookup_fast,
    normalize_device,
    select_fast,
    unavailable_reason,
)
from ..transforms.kernels.views import (
    branch_result,
    execute_view_fast_canvas,
    execute_view_fast_dict,
    select_view_fast,
)
from ..transforms.kernels.volume import execute_regions, fused_batch, fused_batch_gpu, gpu_gather_ok
from ..transforms.multiview import carry_unused, direct_multiview
from ..transforms.node import first_ops_by_key, node_of, walk
from ..transforms.ops import _UnmarkedCallable
from ..transforms.random import fold_random_apply
from ..transforms.sources import resolve_sources
from ._rng import SampleRngs, draw_params
from .collate import _is_audio_mapping, collate_samples, collate_values
from .decode_split import DecodeCounts, DecodeSplit, OffloadPacer, backend_label, check_cpu_decode_offload
from .locality import PathSource, ShardLayout, directory_bytes, layout_from_fragments
from .optimize import OptimizeMode, resolve_optimization
from .plan import (
    MappedBytes,
    Plan,
    Planner,
    _chain_apply,
    decode_plan_canvas,
    fetch,
    fetch_mapped,
    rescale_params_for_dct,
)
from .sampling import EpochSampler, Sampler, SamplingIndex, coerce_sampler
from .scaling import ShmEstimate, batch_nbytes, check_shm, estimate_shm, shm_free
from .stages import (
    PIN_AHEAD_MIN_BYTES,
    StagedBatch,
    check_prefix_cuda_free,
    check_worker_stage_cpu,
    hoist_window_ops,
    pin_ahead,
    prefetch_cuda,
    split_cpu_prefix,
    to_device,
    unpack_staged,
)


_STATE_VERSION = 1
_V2_TRANSFORM_TYPES = (Op, Compose, MultiView, RandomApply, RandomChoice, CompiledPipeline)


def _side_output_column(chain: Any, key: str) -> str | None:
    """The column name a codec-plan chain reads when it also writes beyond that column (an op with a ``target`` of its
    own or extra outputs, such as ``PatchMask(target="patches")`` and its ``mask_visible``), else ``None``: the chain then
    runs on the bare decoded tensor and its result is the column."""
    raw = node_of(chain)
    if raw is None or direct_multiview(raw) is not None:
        return None
    ops = [n for n in walk(raw) if isinstance(n, Op)]
    if not any(op.extra_targets or op.targets != op.sources for op in ops):
        return None
    sources = getattr(raw, "sources", ())
    return sources[0] if len(sources) == 1 else key


def _gather_kept(view_plan: Any, params: Any, res: Any) -> Any:
    """``res``, a fused volume batch, with the tokens of the ``PatchMask`` that keeps its source (``res`` itself without one)."""
    if res is None or view_plan is None or view_plan.kind != "single" or view_plan.branches[0].gather is None:
        return res
    return branch_result(view_plan.branches[0], params, res)


def _log_selective_decode(transform: Any, key: str | None) -> None:
    """Say once that ``PatchMask`` overwrites its source, so the unkept patches are never decoded from disk. ``key`` is the
    column a codec-plan loader decodes, which an unbound op reads."""
    sources = dict.fromkeys(
        key if key is not None and op.source is None else op.sources[0]
        for op in walk(node_of(transform))
        if isinstance(op, PatchMask) and op.overwrites
    )
    if not sources:
        return
    names = ", ".join(repr(s) for s in sources)
    logging.info(
        f"PatchMask: selective decoding is active and replaced {names} with the kept patch tokens; the unkept "
        "pixels / regions were not decoded from disk. Pass a separate target, e.g. "
        f'PatchMask(..., target="patches"), to keep the full {names} alongside the patches.'
    )


def _format_dct_scales(scales: set[int]) -> str | None:
    if not scales:
        return None
    return ", ".join(f"1/{d}" for d in sorted(scales))


def _select_site1_decode(planner: Planner | None, device: str, reference: bool) -> FastSelection | None:
    if planner is None:
        return None
    codec = planner.codec
    codec_name = getattr(codec, "name", type(codec).__name__)
    codec_dct = getattr(codec, "dct_scale", None)
    eff_dct = "1/1" if (reference and codec_dct == "auto") else codec_dct
    return select_fast(
        "decode",
        codec_name,
        decode_signature(codec),
        device,
        reference=reference,
        effective_dct_scale=eff_dct,
    )


def _infer_loader_modality(planner: Planner | None, dataset: Any, transform: Any) -> str | None:
    if planner is not None:
        if getattr(planner.codec, "lead_dims", 0):
            return "video"
        cname = str(getattr(planner.codec, "name", "")).lower()
        if "volume" in cname:
            return "vol3d"
        if "jpeg" in cname or "image" in cname or "png" in cname:
            return "img2d"
        if "mp4" in cname or "video" in cname or "h264" in cname or "hevc" in cname:
            return "video"
        return None
    if dataset is not None and transform is not None and hasattr(dataset, "features"):
        from ..core.features.image import Image
        from ..core.features.video import Video

        raw = transform.transform if isinstance(transform, CompiledPipeline) else transform
        sources = getattr(raw, "sources", ())
        for src in sources:
            root = src.split(".", 1)[0]
            feat = dataset.features.get(root)
            if isinstance(feat, Video):
                return "video"
            if isinstance(feat, Image):
                return "img2d"
    return None


def _select_site2_view(
    transform: Any,
    device: str,
    reference: bool,
    *,
    modality: str | None = None,
) -> tuple[FastSelection | None, tuple[tuple[str, FastSelection], ...], Any]:
    if transform is None or not isinstance(transform, _V2_TRANSFORM_TYPES):
        return None, (), None
    raw = transform.transform if isinstance(transform, CompiledPipeline) else transform
    if isinstance(raw, Compose) and len(raw) == 0:
        return None, (), None
    return select_view_fast(raw, device=device, modality=modality, reference=reference)


def _dataset_shards(dataset, index: SamplingIndex, shard_rows: int | None) -> ShardLayout:
    """Shards of a dataset's sampling index for a windowed order: its Lance fragments, else runs of ``shard_rows`` rows."""
    layout = layout_from_fragments(dataset, index.record) if shard_rows is None else None
    if layout is not None:
        return layout
    n = len(index)
    per = int(shard_rows) if shard_rows else max(1, n // 32)
    return ShardLayout.from_ids(np.arange(n, dtype=np.int64) // per)


def _describe_source(source: Any) -> str | None:
    describe = getattr(source, "describe", None)
    return describe() if callable(describe) else None


@dataclass(frozen=True)
class AnalyzeStats:
    """Live runtime profiling metrics collected by ``PlanLoader.explain(analyze=True)``."""

    batches: int
    samples: int
    bytes_read: int
    full_record_bytes: int
    read_calls: int
    decoded_units: int
    total_units: int
    plan_ms: float
    io_ms: float
    decode_ms: float
    transform_ms: float
    collate_ms: float
    total_ms: float
    effective_dct_scale: str | None = None
    fast_decode_name: str | None = None
    fast_view_name: str | None = None
    cpu_batches: int = 0
    gpu_batches: int = 0
    """Batches decoded by the CPU workers and on the CUDA stream, when ``cpu_decode_offload`` splits the decoding."""
    remote: SourceStats | CacheStats | None = None
    """What the batches cost on the network (requests, useful vs fetched bytes, requests/s): set when the loader's source
    keeps ``stats()`` (``ObjectSource``)."""

    @property
    def byte_ratio(self) -> float:
        return self.bytes_read / self.full_record_bytes if self.full_record_bytes > 0 else 1.0

    @property
    def unit_ratio(self) -> float:
        return self.decoded_units / self.total_units if self.total_units > 0 else 1.0

    @property
    def samples_per_sec(self) -> float:
        return self.samples / (self.total_ms / 1000.0) if self.total_ms > 0 else 0.0


@dataclass(frozen=True)
class LoaderExplainReport:
    """Static + optional live runtime explanation for a :class:`PlanLoader`."""

    mode: str
    backend: str
    sampler: str
    batch_size: int
    workers: int
    reference: bool
    transform_report: ExplainReport | None = None
    analyze: AnalyzeStats | None = None
    device: str = "cpu"
    decode_fast: FastSelection | None = None
    dct_scale: str | None = None
    view_fast: FastSelection | None = None
    branch_view_fast: tuple[tuple[str, FastSelection], ...] = ()
    array_backend: str = "torch"
    layout: str = "NCHW"
    worker_stages: tuple[str, ...] = ()
    main_stages: tuple[str, ...] = ()
    pin_memory: bool = False
    persistent_workers: bool = False
    prefetch: int = 2
    stage_note: str | None = None
    shm: ShmEstimate | None = None
    source: str | None = None
    """``describe()`` of the loader's byte source, when it has one (``ObjectSource``)."""
    video: tuple[str, ...] = ()
    """A video loader's store (preset, profile, keyframe interval), the decoder in use and why a faster one is not
    (:meth:`PlanLoader.video_report`); empty for other loaders."""
    fallbacks: tuple[tuple[str, str], ...] = ()
    """``(key, message)`` of every ``PerformanceWarning`` fallback taken in this process (``stable_datasets.core.fallbacks``)."""
    tip: str | None = None
    """What materializing would change, when it would speed this loader up (see :mod:`stable_datasets.core.auto`)."""
    decode_split: str | None = None
    """What ``cpu_decode_offload`` does (:meth:`DecodeSplit.describe`); ``None`` when decoding is not split."""
    cpu_decode_fast: FastSelection | None = None
    gpu_decode_fast: FastSelection | None = None
    offload_share: float | None = None
    """The share of batches decoding on the CPU workers: the fixed ``cpu_decode_offload``, or what ``"auto"`` asks for now."""
    decoded: DecodeCounts | None = None
    """Batches the loader has decoded on each device so far (the split actually taken), once it has yielded any."""

    def __str__(self) -> str:
        lines = [
            f"PlanLoader(mode={self.mode!r}, backend={self.backend!r}, array_backend={self.array_backend!r}, "
            f"layout={self.layout!r}, device={self.device!r}, "
            f"batch_size={self.batch_size}, workers={self.workers}, reference={self.reference})",
            f"  sampler: {self.sampler}",
        ]
        where = f"{self.workers} DataLoader worker(s)" if self.workers > 0 else "the main process"
        if self.main_stages:
            opts = ", ".join(
                [
                    f"prefetch_factor={self.prefetch}" if self.workers > 0 else "in-process",
                    "persistent" if self.persistent_workers else "not persistent",
                    "pin_memory" if self.pin_memory else "pageable",
                ]
            )
            lines.append(
                f"  execution: CPU stage in {where} ({opts}) -> CUDA stage on a dedicated stream in the main "
                f"process ({self.device}, 1 batch ahead)"
            )
            lines.append(f"    cpu workers: {' -> '.join(self.worker_stages)}")
            lines.append(f"    cuda stream: {' -> '.join(self.main_stages)}")
            if self.stage_note:
                lines.append(f"    note: {self.stage_note}")
        elif self.worker_stages:
            lines.append(f"  execution: all stages on {'jax' if self.array_backend == 'jax' else 'CPU'} in {where}")
            lines.append(f"    stages: {' -> '.join(self.worker_stages)}")
            if self.stage_note:
                lines.append(f"    note: {self.stage_note}")
        if self.source is not None:
            lines.append(f"  source: {self.source}")
        if self.shm is not None:
            lines.append(f"  shared memory: {self.shm}" + (f"; to fit: {self.shm.advice()}" if self.shm.tight else ""))
        for line in self.video:
            lines.append(f"  {line}")
        if self.decode_split is not None:
            lines.append(f"  decode split: {self.decode_split}")
            for label, sel in (("cpu workers", self.cpu_decode_fast), ("cuda stream", self.gpu_decode_fast)):
                if sel is not None:
                    native = backend_label(sel.codec, "cpu" if label == "cpu workers" else "cuda")
                    lines.append(f"    {label}: {sel.summary()}" + (f" via {native}" if native else ""))
            if self.offload_share is not None:
                lines.append(f"    cpu share now: {self.offload_share:.0%}")
            if self.decoded is not None and self.decoded.total:
                lines.append(f"    decoded so far: {self.decoded}")
        elif self.decode_fast is not None:
            lines.append(f"  decode stage: {self.decode_fast.summary()}")
        if self.view_fast is not None:
            lines.append(f"  view stage: {self.view_fast.summary()}")
        if len(self.branch_view_fast) > 1:
            for b_name, b_sel in self.branch_view_fast:
                lines.append(f"  view stage[{b_name}]: {b_sel.summary()}")
        if self.transform_report is not None:
            for line in str(self.transform_report).splitlines():
                lines.append(f"  {line}")
        if self.fallbacks:
            lines.append(
                f"  fallbacks ({len(self.fallbacks)}): slower paths active in this process (PerformanceWarning)"
            )
            for key, message in self.fallbacks:
                lines.append(f"    - [{key}] {message.removeprefix('stable_datasets: ')}")
        if self.tip is not None:
            lines.append(f"  {self.tip}")
        if self.analyze is not None:
            a = self.analyze
            dct_part = f", dct_scale={a.effective_dct_scale}" if a.effective_dct_scale is not None else ""
            unit_label = "mcus" if self.backend == "jpeg-restart" else "units"
            lines.append(
                f"  analyze ({a.batches} batch(es), {a.samples} samples{dct_part}): "
                f"bytes_read={a.bytes_read:,}/{a.full_record_bytes:,} ({a.byte_ratio * 100:.1f}%), "
                f"read_calls={a.read_calls}, "
                f"{unit_label}={a.decoded_units}/{a.total_units} ({a.unit_ratio * 100:.1f}%)"
            )
            if isinstance(a.remote, CacheStats):
                lines.append(f"  cache ({a.batches} batch(es)): {a.remote}")
                if a.remote.upstream is not None:
                    lines.append(f"  upstream ({a.batches} batch(es)): {a.remote.upstream}")
            elif a.remote is not None:
                lines.append(f"  remote ({a.batches} batch(es)): {a.remote}")
            lines.append(
                f"  timings (ms): plan={a.plan_ms:.2f}, io={a.io_ms:.2f}, decode={a.decode_ms:.2f}, "
                f"transform={a.transform_ms:.2f}, collate={a.collate_ms:.2f}, total={a.total_ms:.2f} "
                f"({a.samples_per_sec:.1f} samples/s)"
            )
        return "\n".join(lines)


def _batch_rng(seed: int, epoch: int, b: int, *, use_epoch_in_seed: bool) -> np.random.Generator:
    if use_epoch_in_seed:
        return np.random.default_rng([seed, epoch, b])
    return np.random.default_rng([seed, b])


def _plan_for_batch(
    planner: Planner,
    batch_size: int,
    seed: int,
    b: int,
    *,
    epoch: int = 0,
    reference: bool = False,
    drop_last: bool = False,
    cursor: int = 0,
) -> tuple[Plan, int]:
    """Compute the ``Plan`` for batch ``b`` (respecting ``EpochSampler`` and ``reference``).

    Transform parameters are drawn per sample from a generator keyed on ``(seed, epoch, sample_pos)``; ``cursor`` is the
    number of epoch-permutation samples already consumed (``EpochSampler`` only), so batch ``b`` counts from there."""
    sampler = planner.sampler
    if isinstance(sampler, EpochSampler):
        if sampler.epoch != epoch:
            sampler.set_epoch(epoch)
        n = len(planner.index)
        rows = sampler.batch_rows(n, batch_size, b, drop_last=drop_last, cursor=cursor)
        positions = sampler.batch_positions(n, batch_size, b, drop_last=drop_last, cursor=cursor)
        plan = planner.plan(
            None, len(rows), rows=rows, full_decode=reference, draw_rngs=SampleRngs(seed, epoch, positions)
        )
        return plan, len(rows)
    rng = _batch_rng(seed, epoch, b, use_epoch_in_seed=False)
    positions = b * batch_size + np.arange(batch_size, dtype=np.int64)
    plan = planner.plan(rng, batch_size, full_decode=reference, draw_rngs=SampleRngs(seed, epoch, positions))
    return plan, len(plan)


def _codec_batch(result: Any, plan: Plan, b: int, key: str, chain: Any, *, to_array: Any) -> dict[str, Any]:
    """A codec-plan loader's batch: ``result`` (a dict, or the tensor under ``key``), the rows' ``sample_idx`` and the
    plan's ``label``, and the loader's batch number ``batch``. A ``MultiView`` chain's views (bare tensors, in a list or
    by name) become view dicts holding ``key`` plus those row columns, as for a dataset loader; with
    ``keep_unused=False`` the row columns stay at the top level."""
    mv = direct_multiview(chain)
    if mv is None:
        out = dict(result) if isinstance(result, Mapping) else {key: result}
    else:

        def view(v: Any) -> dict[str, Any]:
            return dict(v) if isinstance(v, Mapping) else {key: v}

        out = dict(result) if isinstance(result, Mapping) else {mv.target: result}
        if mv.is_named:
            out.update({n: view(out[n]) for n in mv.names})
        else:
            out[mv.target] = [view(v) for v in out[mv.target]]
    rows = {"sample_idx": to_array(plan.record.copy())}
    if plan.label is not None:
        rows["label"] = to_array(np.asarray(plan.label))
    carry_unused(out, rows, mv if mv is not None and mv.keep_unused else None)
    out["batch"] = b
    return out


def _collate_codec_outputs(
    xs: list[Any], plan: Plan, b: int, key: str, chain: Any, pad_value: float | int = 0
) -> dict[str, Any]:
    import torch

    if not xs:
        return {key: [], "sample_idx": torch.empty(0, dtype=torch.int64), "batch": b}
    mv = direct_multiview(chain)
    if mv is not None and not mv.is_named:
        xs = [x if isinstance(x, Mapping) else {mv.target: x} for x in xs]
    if mv is not None or isinstance(xs[0], Mapping):
        result = collate_samples(xs, pad_value=pad_value)
    else:
        result = collate_values(xs, pad_value=pad_value)
    return _codec_batch(result, plan, b, key, chain, to_array=torch.as_tensor)


def _finalize_batch_backend(
    batch: dict[str, Any],
    *,
    backend: str,
    layout: str,
    modality: str | None = None,
    transform: Any = None,
) -> dict[str, Any]:
    unflat = unflat_patch_target_keys(transform)
    if backend == "jax":
        from ..transforms.kernels.jax import convert_batch_to_jax_layout

        return convert_batch_to_jax_layout(batch, layout, modality=modality, unflat_patch_keys=unflat)
    return apply_torch_layout(batch, layout, modality, unflat)


def _block_jax(obj: Any) -> None:
    """Wait for any asynchronously dispatched ``jax.Array`` leaves (accurate ``explain(analyze=True)`` timings)."""
    from ..transforms.kernels.jax import is_jax_array

    if is_jax_array(obj):
        obj.block_until_ready()
    elif isinstance(obj, Mapping):
        for v in obj.values():
            _block_jax(v)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            _block_jax(v)


class _Probe:
    """Per-phase wall time of the batches ``explain(analyze=True)`` runs through the real pipeline.

    A phase is ``plan``, ``io``, ``decode``, ``transform`` or ``collate``; ``sync`` (a CUDA synchronize) closes each span
    so asynchronous work is charged to the phase that launched it. A loader passes :data:`_NO_PROBE` instead, whose
    spans are free."""

    def __init__(self, sync=None):
        self.seconds = dict.fromkeys(("plan", "io", "decode", "transform", "collate"), 0.0)
        self.dct_scales: set[int] = set()
        self.column_bytes = 0
        self._sync = sync

    @contextmanager
    def span(self, phase: str):
        t0 = time.perf_counter()
        try:
            yield
        finally:
            if self._sync is not None:
                self._sync()
            self.seconds[phase] += time.perf_counter() - t0

    def block(self, obj: Any) -> None:
        _block_jax(obj)

    def observe_dct_scales(self, scales: np.ndarray) -> None:
        self.dct_scales.update(int(d) for d in np.unique(scales))

    def observe_columns(self, columns: Mapping[str, Sequence[Any]]) -> None:
        self.column_bytes += _estimate_columns_bytes(columns)

    def ms(self, phase: str) -> float:
        return self.seconds[phase] * 1000.0


class _NoProbe:
    def span(self, phase: str):
        return nullcontext()

    def block(self, obj: Any) -> None:
        pass

    def observe_dct_scales(self, scales: np.ndarray) -> None:
        pass

    def observe_columns(self, columns: Mapping[str, Sequence[Any]]) -> None:
        pass


_NO_PROBE = _NoProbe()


def _wrap_codec_fast_output(
    fast_res: Any,
    plan: Plan,
    b: int,
    key: str,
    chain: Any,
    *,
    backend: str = "torch",
) -> dict[str, Any]:
    if backend == "jax":
        from ..transforms.kernels.jax import to_jax_array, to_jax_batch

        return _codec_batch(to_jax_batch(fast_res), plan, b, key, chain, to_array=to_jax_array)
    import torch

    return _codec_batch(fast_res, plan, b, key, chain, to_array=torch.as_tensor)


def fetch_batch_bytes(
    planner: Planner,
    source,
    batch_size: int,
    seed: int,
    b: int,
    *,
    epoch: int = 0,
    reference: bool = False,
    drop_last: bool = False,
    cursor: int = 0,
    plan: Plan | None = None,
    reuse: bool = False,
    mapped: bool = False,
    out: np.ndarray | None = None,
    probe: _Probe | _NoProbe = _NO_PROBE,
) -> tuple[Plan, np.ndarray | MappedBytes, np.ndarray]:
    """CPU stage of codec-plan mode: plan batch ``b`` (unless ``plan`` already is it) and read its compressed bytes
    (no decode). ``reuse`` reads into the thread's scratch buffer (see ``fetch``); ``mapped`` leaves the bytes in the
    source's memory maps when it can (see :func:`_map_volume_bytes`), and then ``buf`` is a ``MappedBytes``; ``out`` is
    the buffer to read into (see ``fetch``)."""
    if plan is None:
        with probe.span("plan"):
            plan, _ = _plan_for_batch(
                planner, batch_size, seed, b, epoch=epoch, reference=reference, drop_last=drop_last, cursor=cursor
            )
    with probe.span("io"):
        got = _map_volume_bytes(plan, planner, source) if mapped else None
        if got is not None:
            return plan, got[0], got[1]
        buf, piece_start = fetch(plan, source, reuse=reuse, out=out)
    return plan, buf, piece_start


def _map_volume_bytes(plan: Plan, planner: Planner, source) -> tuple[MappedBytes, np.ndarray] | None:
    """The batch's chunks left in memory maps of their files (no read, no copy) when the native gather can take them from
    there: raw chunks, or zstd chunks with libzstd available, from a source that maps its files."""
    from ..codecs.volume_gather import native, zstd_native

    if getattr(planner.codec, "name", None) != "volume-chunks" or planner.codec.gpu or len(plan) == 0:
        return None
    if native() is None:
        return None
    specs = planner.records.row(int(plan.record[0]))["arrays"]
    ok = {"none"} | ({"zstd"} if zstd_native() else set())
    if any(specs[a]["compression"] not in ok for a in range(len(planner.codec.arrays))):
        return None
    return fetch_mapped(plan, source)


def prefetch_plan(source, plan: Plan) -> int:
    """Ask ``source`` (if it can prefetch) to start reading ``plan``'s bytes; how many requests it started."""
    prefetch = getattr(source, "prefetch", None)
    if prefetch is None or len(plan.reads.size) == 0:
        return 0
    return int(prefetch(plan.reads.fid, plan.reads.offset, plan.reads.size))


def prepare_site2(plan: Plan, planner: Planner, prepared: Any, view_plan: Any) -> Any:
    """The CPU half of the CUDA views of a batch whose decode-stage CPU half is ``prepared`` (``None`` if not packable).

    Safe in a CPU worker: it needs the canvas geometry (not pixels) and the drawn parameters rescaled for the batch's
    DCT scales, exactly what :func:`decode_batch_bytes` derives from the decoded canvas."""
    from ..codecs.gpu_jpeg import CanvasPlan, DecodedCanvas
    from ..transforms.kernels.views import prepare_view_launches

    if view_plan is None or not isinstance(prepared, CanvasPlan):
        return None
    geometry = DecodedCanvas(
        canvas=None,
        origins=prepared.origins,
        boxes=prepared.boxes,
        channels=prepared.channels,
        dct_scales=prepared.scales,
        full_shapes=prepared.full_shapes,
    )
    params = rescale_params_for_dct(planner.chain, plan.params, prepared.scales, prepared.full_shapes, plan.base)
    return prepare_view_launches(geometry, view_plan, params, base_boxes=plan.base)


def decode_batch_bytes(
    planner: Planner,
    plan: Plan,
    buf: np.ndarray,
    piece_start: np.ndarray,
    b: int,
    key: str = "image",
    *,
    reference: bool = False,
    pad_value: float | int = 0,
    device: str = "cpu",
    decode_fast: FastSelection | None = None,
    view_plan: Any = None,
    backend: Literal["torch", "jax"] = "torch",
    layout: Literal["NCHW", "NHWC"] | None = None,
    prepared: Any = None,
    views: Any = None,
    fused_views: bool = True,
    probe: _Probe | _NoProbe = _NO_PROBE,
) -> dict:
    """Decode a fetched batch (decode-stage), run its views / chain (view-stage), and collate it.

    ``prepared`` is the CPU half of the decode and ``views`` the packed launch arrays of the views, when
    a worker already built them (see ``prepare_decode`` and ``prepare_site2``)."""
    eff_backend, eff_layout = resolve_backend_layout(backend, layout)
    if eff_backend == "jax":
        from ..transforms.kernels.jax import require_jax

        require_jax()

    sel = decode_fast if decode_fast is not None else _select_site1_decode(planner, device, reference)
    mod = _infer_loader_modality(planner, None, planner.chain)
    view_dev = "jax" if eff_backend == "jax" else device
    use_views = fused_views and not reference
    if view_plan is None and use_views and planner.chain is not None:
        view_plan = _select_site2_view(planner.chain, view_dev, reference, modality=mod)[2]

    def finish(fast_res: Any, *, wrap_backend: str = "torch", finalize_backend: str | None) -> dict:
        with probe.span("collate"):
            out = _wrap_codec_fast_output(fast_res, plan, b, key, planner.chain, backend=wrap_backend)
            if finalize_backend is not None:
                out = _finalize_batch_backend(
                    out, backend=finalize_backend, layout=eff_layout, modality=mod, transform=planner.chain
                )
            probe.block(out)
        return out

    if mod == "vol3d" and use_views and eff_backend == "torch" and device != "cpu" and _in_main_process():
        with probe.span("decode"):
            fast_res = _gather_kept(
                view_plan,
                plan.params,
                fused_batch_gpu(plan, planner, buf, piece_start, view_plan, plan.params, device),
            )
        if fast_res is not None:
            return finish(fast_res, finalize_backend="torch")
        # What the GPU gather does not take (a dtype, compression or pipeline it lacks) is built on the CPU; the caller
        # copies the result over.
        return decode_batch_bytes(
            planner,
            plan,
            buf,
            piece_start,
            b,
            key,
            reference=reference,
            pad_value=pad_value,
            backend=backend,
            layout=layout,
            fused_views=fused_views,
            probe=probe,
        )
    if mod == "vol3d" and use_views and device == "cpu" and eff_backend == "torch":
        with probe.span("decode"):
            fast_res = _gather_kept(
                view_plan, plan.params, fused_batch(plan, planner, buf, piece_start, view_plan, plan.params)
            )
        if fast_res is not None:
            return finish(fast_res, finalize_backend="torch")
    if isinstance(buf, MappedBytes):  # the fused pass did not take the batch: the other decoders need a buffer
        buf, piece_start = buf.materialize()

    with probe.span("decode"):
        canvas, decoded, eff_params, eff_origin, dct_scales = decode_plan_canvas(
            plan, planner, buf, piece_start, decode_fast=sel, device=device, prepared=prepared
        )
    if hasattr(planner.codec, "dct_scale") and len(dct_scales) > 0:
        probe.observe_dct_scales(dct_scales)

    if canvas is not None and use_views and view_plan is not None and view_plan.matched_all:
        with probe.span("transform"):
            fast_res = execute_view_fast_canvas(
                canvas,
                view_plan,
                eff_params,
                base_boxes=plan.spatial_base,
                device=view_dev,
                layout=eff_layout,
                reference=reference,
                launches=views,
            )
            probe.block(fast_res)
        if fast_res is not None:
            return finish(
                fast_res, wrap_backend=eff_backend, finalize_backend=None if eff_backend == "jax" else "torch"
            )

    if decoded is None:
        assert canvas is not None
        decoded = [canvas.slice_sample(i) for i in range(len(plan))]
    if mod == "vol3d" and not reference and view_plan is not None:
        with probe.span("transform"):
            fast_res = _gather_kept(view_plan, eff_params, execute_regions(decoded, view_plan, eff_params, eff_origin))
        if fast_res is not None:
            return finish(fast_res, finalize_backend=eff_backend)
    column = _side_output_column(planner.chain, key)
    with probe.span("transform"), custom_ops_reference(reference):
        xs = [
            _chain_apply(
                planner.chain,
                decoded[i] if column is None or isinstance(decoded[i], Mapping) else {column: decoded[i]},
                eff_params,
                i,
                eff_origin[i],
            )
            for i in range(len(plan))
        ]
    with probe.span("collate"):
        collated = _collate_codec_outputs(xs, plan, b, key, planner.chain, pad_value=pad_value)
        out = _finalize_batch_backend(
            collated, backend=eff_backend, layout=eff_layout, modality=mod, transform=planner.chain
        )
        probe.block(out)
    return out


def build_batch(
    planner: Planner,
    source,
    batch_size: int,
    seed: int,
    b: int,
    key: str = "image",
    *,
    epoch: int = 0,
    reference: bool = False,
    drop_last: bool = False,
    pad_value: float | int = 0,
    device: str = "cpu",
    decode_fast: FastSelection | None = None,
    view_plan: Any = None,
    backend: Literal["torch", "jax"] = "torch",
    layout: Literal["NCHW", "NHWC"] | None = None,
    fused_views: bool = True,
    cursor: int = 0,
    plan: Plan | None = None,
) -> dict:
    """Build batch ``b`` from a codec ``Planner`` and ``ByteSource``."""
    plan, buf, piece_start = fetch_batch_bytes(
        planner,
        source,
        batch_size,
        seed,
        b,
        epoch=epoch,
        reference=reference,
        drop_last=drop_last,
        cursor=cursor,
        plan=plan,
        reuse=getattr(planner.codec, "name", None) == "volume-chunks",
        mapped=not reference and fused_views and backend == "torch" and device == "cpu",
    )
    return decode_batch_bytes(
        planner,
        plan,
        buf,
        piece_start,
        b,
        key,
        reference=reference,
        pad_value=pad_value,
        device=device,
        decode_fast=decode_fast,
        view_plan=view_plan,
        backend=backend,
        layout=layout,
        fused_views=fused_views,
    )


def _in_main_process() -> bool:
    import torch

    return torch.utils.data.get_worker_info() is None


def _shapes_for_samples(transform: Any, samples: Sequence[Mapping[str, Any]]) -> dict[str, np.ndarray]:
    """Infer ``(B, ndim)`` spatial/temporal shapes for every external source key across decoded sample dicts."""
    if not samples:
        return {}
    return {
        k: np.concatenate([op._sample_shape(get_path(s, k), key=k) for s in samples], axis=0)
        for k, op in first_ops_by_key(node_of(transform), samples[0]).items()
    }


def _draw_batch_params(rng: Any, shapes: dict[str, np.ndarray], raw: Any, compiled: CompiledPipeline | None) -> Any:
    """The batch's transform parameters, drawn by the compiled pipeline when there is one, else by ``raw``."""
    draw = compiled.draw if compiled is not None else lambda r, sh: draw_root(raw, r, sh)
    return draw_params(rng, draw, shapes)


def _apply_dataset_transform(
    samples: list[dict[str, Any]],
    transform: Any,
    compiled: CompiledPipeline | None,
    rng: np.random.Generator,
    *,
    reference: bool,
) -> list[dict[str, Any]]:
    if transform is None or not samples:
        return samples
    if isinstance(transform, _V2_TRANSFORM_TYPES):
        raw = transform.transform if isinstance(transform, CompiledPipeline) else transform
        params = _draw_batch_params(rng, _shapes_for_samples(transform, samples), raw, None if reference else compiled)
        return _apply_dataset_transform_with_params(samples, transform, compiled, params, reference=reference)
    return [transform(s) for s in samples]


def _estimate_columns_bytes(columns: Mapping[str, Sequence[Any]]) -> int:
    """Estimate exact raw byte payload of a backend ``Columns`` batch."""
    total = 0
    for col_vals in columns.values():
        for v in col_vals:
            if isinstance(v, (bytes, bytearray, memoryview)):
                total += len(v)
            elif isinstance(v, np.ndarray):
                total += int(v.nbytes)
            elif isinstance(v, str):
                total += len(v.encode("utf-8"))
            elif isinstance(v, Mapping):
                for sv in v.values():
                    if isinstance(sv, (bytes, bytearray, memoryview)):
                        total += len(sv)
                    elif isinstance(sv, np.ndarray):
                        total += int(sv.nbytes)
                    elif isinstance(sv, str):
                        total += len(sv.encode("utf-8"))
                    else:
                        total += 8
            elif isinstance(v, list):
                for item in v:
                    if isinstance(item, (bytes, bytearray, memoryview)):
                        total += len(item)
                    else:
                        total += 8
            else:
                total += 8
    return total


@dataclass(frozen=True)
class _HybridStage:
    """Hybrid codec split: CPU workers decode and run ``prefix``; the CUDA stream runs the fused ``suffix`` view.

    Used when the codec has no GPU decoder, or a CPU-only op precedes GPU-capable ops. ``prefix`` is ``None`` when
    every op can run on the GPU; ``suffix`` is the chain the main-process stream executes as a view on a
    canvas the workers packed (``view_fast`` / ``branch_view_fast`` are its ``cuda`` selections).
    """

    prefix: Any
    suffix: Any
    view_plan: Any
    view_fast: FastSelection | None
    branch_view_fast: tuple[tuple[str, FastSelection], ...]
    modality: str = "img2d"


@dataclass(frozen=True)
class _CudaStage(_HybridStage):
    """How a dataset-backed pipeline splits between CPU workers and the main-process CUDA stream.

    ``prefix`` (per-sample ops that cannot run on a GPU) executes in the workers; ``suffix`` is executed as fused
    views on the CUDA stream with the parameters the worker drew. The compiled pipelines run the two halves.
    """

    prefix_compiled: CompiledPipeline | None = None
    suffix_compiled: CompiledPipeline | None = None


@dataclass(frozen=True)
class _DatasetBatchSpec:
    """Picklable specification for dataset-backed batch execution in ``PlanLoader`` and spawned workers.

    ``device`` is where workers execute (``"cpu"``). ``cuda`` is set when a main-process CUDA stage runs the pipeline's
    GPU suffix; without it a CUDA loader runs the whole pipeline in the workers and only copies the batch.
    """

    dataset: Any
    index: SamplingIndex
    sampler: Sampler
    transform: Any
    compiled: CompiledPipeline | None
    columns: tuple[str, ...] | None
    ragged_keys: tuple[str, ...]
    batch_size: int
    seed: int
    epoch: int
    reference: bool
    drop_last: bool
    pad_value: float | int | dict[str, float | int] = 0
    device: str = "cpu"
    view_plan: Any = None
    backend: str = "torch"
    layout: str = "NCHW"
    modality: str | None = None
    cuda: _CudaStage | None = None
    cursor: int = 0
    series: Any = None
    uint8_columns: tuple[str, ...] = ()


def _as_tensor(value: Any) -> Any:
    """``value`` as a CPU tensor if it is a tensor, array or (nested) numeric list, else ``None``."""
    import torch

    if isinstance(value, torch.Tensor):
        return value
    if isinstance(value, np.ndarray):
        return torch.from_numpy(np.ascontiguousarray(value)) if value.dtype != object else None
    if isinstance(value, (list, tuple)) and value:
        try:
            return torch.as_tensor(value)
        except (TypeError, ValueError, RuntimeError):
            return None
    return None


def _reads_canvas(view_plan: Any) -> bool:
    """Whether every branch of ``view_plan`` is an image view that can read a padded canvas, and (for a single stream)
    leaves its source in the batch under no other name."""
    branches = [bp for bp in view_plan.branches if bp is not None]
    if not branches or any(bp.whole_batch or bp.codec != "img2d" for bp in branches):
        return False
    return not (view_plan.kind == "single" and any(bp.targets[0] != bp.sources[0] for bp in branches))


def _uint8_columns(dataset: Any, transform: Any, view_plan: Any, *, reference: bool) -> tuple[str, ...]:
    """The ``Image`` columns the fused views of ``transform`` read, which the loader decodes to ``uint8``: a view crops and
    resamples straight from the decoded pixels, so a float32 copy of every whole image is wasted work."""
    from ..core.features.image import Image

    if (
        reference
        or not dataset._decode_images
        or transform is None
        or view_plan is None
        or not view_plan.matched_all
        or not _reads_canvas(view_plan)
    ):
        return ()
    raw = transform.transform if isinstance(transform, CompiledPipeline) else transform
    if getattr(raw, "record_params", False):
        return ()
    return tuple(s for s in raw.sources if isinstance(dataset.features.get(s), Image))


def _float_images(samples: list[dict[str, Any]], columns: tuple[str, ...]) -> list[dict[str, Any]]:
    """``samples`` with their ``uint8`` images of ``columns`` as the float32 ``[0, 1]`` tensors of ``format_type="torch"``,
    for a batch whose fused view did not run."""
    import torch

    for sample in samples:
        for col in columns:
            if sample[col].dtype == torch.uint8:
                sample[col] = sample[col].float().div_(255).contiguous()
    return samples


def _ragged_canvas(xs: list[Any], view_plan: Any) -> Any:
    """``(C, h_i, w_i)`` images of different sizes padded into one ``DecodedCanvas``, or ``None`` when a fused view cannot
    read them: not 3-D tensors of one dtype and channel count, a video or whole-batch branch, or a branch that leaves
    its source in the batch under another name (the canvas is not a batch column)."""
    import torch

    if not _reads_canvas(view_plan):
        return None
    n = len(xs)
    pin = torch.utils.data.get_worker_info() is None and torch.cuda.is_available()
    return _pack_canvas(xs, np.zeros((n, 2), np.int64), np.zeros((n, 4), np.int64), np.ones(n, np.int32), pin=pin)


def _prepare_site2(
    samples: list[dict[str, Any]],
    transform: Any,
    compiled: CompiledPipeline | None,
    view_plan: Any,
    rng: np.random.Generator,
    *,
    reference: bool,
    ragged: bool = False,
) -> tuple[dict[str, Any], Any, Any] | None:
    """Stack the batch's source tensors and draw view-stage parameters, on the CPU.

    Returns ``(src_batch, params, raw_transform)``, or ``None`` (before ``rng`` is touched) when the batch cannot use a
    fused view: a reference run, an unmatched pipeline, or source tensors that are not uniform across the batch.
    ``ragged`` lets images of different sizes (the usual raw JPEG / PNG rows) through: they are padded into one
    ``DecodedCanvas`` that the view kernels read with each sample's own bounds, as the codec-planned loaders do.
    """
    import torch

    if reference or not samples or view_plan is None or not view_plan.matched_all or transform is None:
        return None
    raw = transform.transform if isinstance(transform, CompiledPipeline) else transform
    if getattr(raw, "record_params", False):
        return None
    whole = all(bp.whole_batch and bp.signature != ("img2d.paired_spatial",) for bp in view_plan.branches if bp)
    if whole:
        sources = tuple(dict.fromkeys(s for bp in view_plan.branches if bp for s in bp.sources))
    else:
        sources = tuple(getattr(raw, "sources", ()))
    if not sources:
        return None

    stacked_src: dict[str, torch.Tensor] = {}
    sample_rates: dict[str, torch.Tensor] = {}
    mel_out = any(bp.signature == ("audio.waveform_to_mel",) for bp in view_plan.branches if bp)
    for src in sources:
        vals = [get_path(s, src) for s in samples]
        if whole:
            if all(_is_audio_mapping(v) for v in vals):
                if not mel_out:
                    sample_rates[f"{src}_sample_rate"] = torch.tensor([int(v["sample_rate"]) for v in vals])
                vals = [v["array"] for v in vals]
            vals = [_as_tensor(v) for v in vals]
            if any(v is None for v in vals):
                return None
        first = vals[0]
        if not whole and (not isinstance(first, torch.Tensor) or first.ndim not in (3, 4)):
            if not (
                isinstance(first, torch.Tensor)
                and first.ndim == 2
                and view_plan.signature == ("img2d.paired_spatial",)
            ):
                return None
        shape0 = first.shape
        dtype0 = first.dtype
        if not all(isinstance(v, torch.Tensor) and v.shape == shape0 and v.dtype == dtype0 for v in vals[1:]):
            canvas = _ragged_canvas(vals, view_plan) if ragged and not whole else None
            if canvas is None:
                return None
            stacked_src[src] = canvas
            continue
        stacked_src[src] = torch.stack(vals, dim=0)

    shapes = _shapes_for_samples(transform, samples)
    params = _draw_batch_params(rng, shapes, raw, compiled)

    from ..transforms._paths import set_path

    src_batch: dict[str, Any] = {}
    for src, tensor in {**stacked_src, **sample_rates}.items():
        src_batch = set_path(src_batch, src, tensor)
    return src_batch, params, raw


def _with_ragged_lengths(batch: dict[str, Any], ragged_keys: tuple[str, ...]) -> dict[str, Any]:
    """Add the ``<col>_lengths`` companion ``collate_samples`` emits for ragged columns a fused view rewrote."""
    import torch

    for k in ragged_keys:
        v = batch.get(k)
        if hasattr(v, "shape") and len(v.shape) >= 2 and f"{k}_lengths" not in batch:
            device = v.device if isinstance(v, torch.Tensor) else "cpu"
            batch[f"{k}_lengths"] = torch.full((int(v.shape[0]),), int(v.shape[1]), dtype=torch.int64, device=device)
    return batch


def _collate_site2_extras(
    samples: list[dict[str, Any]],
    raw: Any,
    exclude: Mapping[str, Any],
    ragged_keys: tuple[str, ...],
    pad_value: float | int | dict[str, float | int],
) -> dict[str, Any]:
    """Collate the columns a fused view does not consume (labels, metadata, ragged audio / series, ...)."""
    mv = direct_multiview(raw)
    consumed_roots = {s.split(".", 1)[0] for s in getattr(raw, "sources", ())} if mv is not None else set()
    extra_keys = [
        k
        for k in samples[0].keys()
        if k not in exclude and k != "_params" and k not in consumed_roots and (mv is None or mv.keep_unused)
    ]
    if not extra_keys:
        return {}
    extra_samples = [{k: s[k] for k in extra_keys} for s in samples]
    extra_ragged = tuple(k for k in ragged_keys if k in extra_keys)
    collated = collate_samples(extra_samples, ragged_keys=extra_ragged, pad_value=pad_value)
    return {k: v for k, v in collated.items() if k not in exclude}


def _try_dataset_site2_batch(
    samples: list[dict[str, Any]],
    spec: _DatasetBatchSpec,
    rng: np.random.Generator,
) -> tuple[dict[str, Any] | None, Any | None]:
    """Fast view-stage batch path for storage-backed datasets when all source tensors in the batch have uniform shapes.

    Returns ``(batch_or_none, drawn_params_or_none)`` so a fallback never double-consumes ``rng``.
    """
    prepared = _prepare_site2(
        samples,
        spec.transform,
        spec.compiled,
        spec.view_plan,
        rng,
        reference=spec.reference,
        ragged=spec.backend == "torch",
    )
    if prepared is None:
        return None, None
    src_batch, params, raw = prepared

    fast_out = execute_view_fast_dict(
        src_batch,
        spec.view_plan,
        params,
        device="jax" if spec.backend == "jax" else spec.device,
        layout=spec.layout,
        keep_unused=getattr(raw, "keep_unused", True),
    )
    if fast_out is None:
        return None, params

    extras = _collate_site2_extras(samples, raw, fast_out, spec.ragged_keys, spec.pad_value)
    if spec.backend == "jax":
        from ..transforms.kernels.jax import to_jax_batch

        extras = {k: v if _is_jax_value(v) else to_jax_batch(v) for k, v in extras.items()}
    carry_unused(fast_out, extras, direct_multiview(raw))
    _with_ragged_lengths(fast_out, spec.ragged_keys)
    if spec.backend != "jax":
        fast_out = _finalize_batch_backend(
            fast_out, backend="torch", layout=spec.layout, modality=spec.modality, transform=spec.transform
        )
    return fast_out, params


def _is_jax_value(v: Any) -> bool:
    from ..transforms.kernels.jax import is_jax_array

    if isinstance(v, Mapping):
        return all(_is_jax_value(x) for x in v.values())
    if isinstance(v, (list, tuple)):
        return all(_is_jax_value(x) for x in v)
    return is_jax_array(v)


def _apply_dataset_transform_with_params(
    samples: list[dict[str, Any]],
    transform: Any,
    compiled: CompiledPipeline | None,
    params: Any,
    *,
    reference: bool,
) -> list[dict[str, Any]]:
    if not reference and compiled is not None:
        return [compiled.execute_sample(samples[i], params, i) for i in range(len(samples))]
    raw = transform.transform if isinstance(transform, CompiledPipeline) else transform
    with custom_ops_reference(reference):
        if isinstance(raw, Op):
            return [raw.apply_sample(samples[i], params, i) for i in range(len(samples))]
        return [raw.apply(samples[i], params, i) for i in range(len(samples))]


def _dataset_rows_and_rngs(spec: _DatasetBatchSpec, b: int) -> tuple[np.ndarray, SampleRngs]:
    """Sampling-index rows of batch ``b`` and the per-sample generators keyed on ``(seed, epoch, sample_pos)``.

    ``sample_pos`` is the sample's position in the epoch permutation (``EpochSampler``; independent of ``batch_size``,
    ``world_size``, ``num_workers`` and resume point), or ``b * batch_size + i`` for samplers that draw with
    replacement per batch."""
    sampler = spec.sampler
    if isinstance(sampler, EpochSampler):
        if sampler.epoch != spec.epoch:
            sampler.set_epoch(spec.epoch)
        n = len(spec.index)
        rows = sampler.batch_rows(n, spec.batch_size, b, drop_last=spec.drop_last, cursor=spec.cursor)
        positions = sampler.batch_positions(n, spec.batch_size, b, drop_last=spec.drop_last, cursor=spec.cursor)
    else:
        rows = sampler.draw(_batch_rng(spec.seed, spec.epoch, b, use_epoch_in_seed=True), spec.index, spec.batch_size)
        positions = b * spec.batch_size + np.arange(len(rows), dtype=np.int64)
    return rows, SampleRngs(spec.seed, spec.epoch, positions)


def _read_dataset_samples(
    spec: _DatasetBatchSpec, b: int, probe: _Probe | _NoProbe = _NO_PROBE
) -> tuple[list[dict[str, Any]], SampleRngs]:
    """Draw batch ``b``'s rows, read them through ``Storage`` and format them into per-sample dicts."""
    ds = spec.dataset
    with probe.span("plan"):
        rows, rng = _dataset_rows_and_rngs(spec, b)
        records = np.asarray(spec.index.record, dtype=np.int64)[rows]
        logical_indices = records.tolist()
        physical = ds._indices[records] if ds._indices is not None else records
    with probe.span("io"):
        raw_cols = ds.storage.read_rows(ds, physical, spec.columns)
    probe.observe_columns(raw_cols)
    with probe.span("decode"):
        images = {
            col: [ds.features[col].format(v, format_type="uint8") for v in raw_cols.pop(col)]
            for col in spec.uint8_columns
        }
        samples = ds.storage.format_columns(ds, raw_cols, logical_indices, columns=spec.columns)
        for col, decoded in images.items():
            for sample, image in zip(samples, decoded):
                sample[col] = image
    return samples, rng


def build_dataset_batch(spec: _DatasetBatchSpec, b: int) -> dict[str, Any]:
    """Build batch ``b`` from a dataset via its ``Storage`` read layer, slot compiler, fused views, and collator."""
    if spec.series is not None:
        from .series import finish_series_cpu, read_series_batch

        return finish_series_cpu(spec, read_series_batch(spec, b))
    samples, rng = _read_dataset_samples(spec, b)
    return build_samples_batch(samples, spec, rng)


def build_samples_batch(
    samples: list[dict[str, Any]],
    spec: _DatasetBatchSpec,
    rng: np.random.Generator,
    probe: _Probe | _NoProbe = _NO_PROBE,
) -> dict[str, Any]:
    """Transform and collate formatted ``samples`` into one batch: the slot compiler, fused view (on
    ``spec.device``) and collator of a dataset loader. ``rng`` draws the transform parameters (a ``SampleRngs``)."""
    with probe.span("transform"):
        fast_batch, pre_params = _try_dataset_site2_batch(samples, spec, rng)
        probe.block(fast_batch)
        if fast_batch is None:
            samples = _float_images(samples, spec.uint8_columns)
            if pre_params is not None:
                samples = _apply_dataset_transform_with_params(
                    samples, spec.transform, spec.compiled, pre_params, reference=spec.reference
                )
            else:
                samples = _apply_dataset_transform(
                    samples, spec.transform, spec.compiled, rng, reference=spec.reference
                )
    if fast_batch is not None:
        return fast_batch
    with probe.span("collate"):
        collated = collate_samples(samples, ragged_keys=spec.ragged_keys, pad_value=spec.pad_value)
        out = _finalize_batch_backend(
            collated, backend=spec.backend, layout=spec.layout, modality=spec.modality, transform=spec.transform
        )
        probe.block(out)
    return out


def _stage_dataset_samples(samples: list[dict[str, Any]], spec: _DatasetBatchSpec, rng: np.random.Generator):
    """CPU stage of a split pipeline: run the CPU-only prefix per sample, then stack the GPU suffix's inputs.

    Returns a ``"view"`` :class:`StagedBatch` when the suffix can run as a fused view on the CUDA stream. When the
    batch's source tensors are not uniform, the suffix runs here on the CPU instead and a ``"ready"`` batch is returned.
    """
    cs = spec.cuda
    assert cs is not None
    if cs.prefix is not None:
        samples = _apply_dataset_transform(samples, cs.prefix, cs.prefix_compiled, rng, reference=False)
    prepared = _prepare_site2(samples, cs.suffix, cs.suffix_compiled, cs.view_plan, rng, reference=False, ragged=True)
    if prepared is None:
        warn_once(
            "cuda-stage:per-sample-views",
            "a batch of the CUDA loader ran its transforms per sample on the CPU because its images cannot be stacked "
            "or padded into one fused view (different channel counts or dtypes, or a view the batch does not allow)",
            fix="store the images with one channel count (e.g. convert grayscale to RGB) so the views run on the GPU",
        )
        samples = _float_images(samples, spec.uint8_columns)
        samples = _apply_dataset_transform(samples, cs.suffix, cs.suffix_compiled, rng, reference=False)
        collated = collate_samples(samples, ragged_keys=spec.ragged_keys, pad_value=spec.pad_value)
        batch = _finalize_batch_backend(
            collated, backend="torch", layout=spec.layout, modality=spec.modality, transform=spec.transform
        )
        return StagedBatch("ready", batch=batch)
    src_batch, params, raw = prepared
    extras = _collate_site2_extras(samples, raw, src_batch, spec.ragged_keys, spec.pad_value)
    return StagedBatch("view", src=src_batch, params=params, extras=extras)


def build_dataset_batch_staged(spec: _DatasetBatchSpec, b: int) -> StagedBatch:
    """CPU-worker stage of a CUDA dataset loader for batch ``b``: a :class:`StagedBatch` of CPU tensors.

    With a ``cuda`` split, the CPU-only prefix runs here and the GPU suffix is left for the main-process CUDA stream;
    otherwise the whole pipeline (including its CPU view-stage fast path) runs here and the stream only copies the batch.
    """
    if spec.series is not None:
        from .series import read_series_batch, stage_series

        return stage_series(spec, read_series_batch(spec, b), b)
    samples, rng = _read_dataset_samples(spec, b)
    return stage_samples_batch(samples, spec, rng, b)


def stage_samples_batch(
    samples: list[dict[str, Any]], spec: _DatasetBatchSpec, rng: np.random.Generator, b: int
) -> StagedBatch:
    """CPU stage of a CUDA loader for formatted ``samples`` (the tail of :func:`build_dataset_batch_staged`)."""
    if spec.cuda is None:
        staged = StagedBatch("ready", batch=torch_default_convert(build_samples_batch(samples, spec, rng)))
    else:
        staged = _stage_dataset_samples(samples, spec, rng)
        staged.batch = torch_default_convert(staged.batch)
    staged.index = b
    check_worker_stage_cpu(staged, stage="dataset batch")
    return staged


def torch_default_convert(batch: Any) -> Any:
    """``DataLoader``'s default conversion (NumPy leaves become tensors), applied to batches wrapped in a StagedBatch."""
    import torch

    return None if batch is None else torch.utils.data.default_convert(batch)


def finish_dataset_staged(staged: StagedBatch, spec: _DatasetBatchSpec, device: Any) -> dict[str, Any]:
    """CUDA stage of a dataset loader: copy to ``device`` and, for a ``"view"`` batch, run the fused views."""
    if staged.kind == "ready":
        return to_device(staged.batch, device)
    cs = spec.cuda
    assert cs is not None
    raw = cs.suffix.transform if isinstance(cs.suffix, CompiledPipeline) else cs.suffix
    out = execute_view_fast_dict(
        to_device(staged.src, device),
        cs.view_plan,
        staged.params,
        device=device,
        layout=spec.layout,
        keep_unused=getattr(raw, "keep_unused", True),
    )
    if out is None:
        raise RuntimeError("the CUDA view stage entry selected at loader construction is no longer available")
    carry_unused(out, to_device(staged.extras, device), direct_multiview(raw))
    _with_ragged_lengths(out, spec.ragged_keys)
    return _finalize_batch_backend(
        out, backend="torch", layout=spec.layout, modality=spec.modality, transform=spec.transform
    )


def _detect_ragged_keys(features, columns: Sequence[str] | None) -> tuple[str, ...]:
    from ..core.features.audio import Audio
    from ..core.features.series import Series
    from ..core.features.text import Tokens

    active = list(features.keys()) if columns is None else list(columns)
    return tuple(k for k in active if isinstance(features.get(k), (Series, Audio, Tokens)))


def _resolve_pad_value(
    features,
    columns: Sequence[str] | None,
    pad_value: float | int | Mapping[str, float | int] | None,
) -> float | int | dict[str, float | int]:
    from ..core.features.text import Tokens

    if pad_value is not None:
        return dict(pad_value) if isinstance(pad_value, Mapping) else pad_value
    active = list(features.keys()) if columns is None else list(columns)
    per_key = {
        k: feat.pad_token_id
        for k in active
        if isinstance((feat := features.get(k)), Tokens) and feat.pad_token_id is not None
    }
    return per_key if per_key else 0


def _canonical_device(device: Any, backend: str) -> str:
    """The loader's device string: ``"cpu"`` or a CUDA device (``"cuda"``, ``"cuda:1"``, ``torch.device("cuda")``).

    A CUDA device is accepted without a GPU so ``explain()`` can show the plan anywhere; iterating needs one."""
    text = "cpu" if device is None else str(device).strip().lower()
    norm = normalize_device(text)
    if norm not in ("cpu", "cuda"):
        raise ValueError(f"device must be 'cpu' or a CUDA device such as 'cuda' / 'cuda:0', got {device!r}")
    if norm == "cuda" and backend == "jax":
        raise ValueError("backend='jax' places arrays with JAX; leave device='cpu' (the default)")
    return text


def _selections_matched(top: FastSelection | None, branches: tuple[tuple[str, FastSelection], ...]) -> bool:
    if branches:
        return all(sel.matched for _, sel in branches)
    return top is not None and top.matched


def _split_for_cuda(
    raw: Any, prefix_ops: tuple[Any, ...], suffix_ops: tuple[Any, ...], *, device: str, modality: str | None
) -> tuple[Any, Any, Any, FastSelection | None, tuple[tuple[str, FastSelection], ...]] | None:
    """``(prefix, suffix, view_plan, view_fast, branch_view_fast)`` of ``raw`` cut into its CPU prefix and the suffix that
    runs as fused views on ``device``, or ``None`` when no ``cuda`` view entry matches the whole suffix."""
    if isinstance(raw, Compose):
        suffix = Compose(*suffix_ops, warn_fusion_breaks=False)
        prefix = Compose(*prefix_ops, warn_fusion_breaks=False) if prefix_ops else None
    else:
        suffix, prefix = raw, None
    view_fast, branch_view_fast, view_plan = _select_site2_view(suffix, device, False, modality=modality)
    if view_plan is None or not view_plan.matched_all or not _selections_matched(view_fast, branch_view_fast):
        return None
    return prefix, suffix, view_plan, view_fast, branch_view_fast


def _plan_cuda_stage(
    transform: Any,
    *,
    device: str,
    input_keys: Sequence[str],
    modality: str | None,
    workers: int,
) -> _CudaStage | None:
    """Split ``transform`` for a CUDA loader, or ``None`` when the whole pipeline must run in the CPU workers.

    The CPU-only prefix (up to the last plain Python / PIL / numpy callable) stays in the workers; the rest runs as fused
    views on the CUDA stream, provided a ``cuda`` view entry matches it.
    """
    if transform is None or not isinstance(transform, _V2_TRANSFORM_TYPES):
        return None
    raw = transform.transform if isinstance(transform, CompiledPipeline) else transform
    if isinstance(raw, Compose) and len(raw) == 0:
        return None
    prefix_ops, suffix_ops = split_cpu_prefix(raw)
    check_prefix_cuda_free(prefix_ops, workers)
    if not suffix_ops or getattr(raw, "record_params", False):
        return None
    candidates = [hoist_window_ops(prefix_ops, suffix_ops)]
    if len(candidates[0][0]) != len(prefix_ops):
        candidates.append((prefix_ops, suffix_ops))
    for pre, suf in candidates:
        if suf:
            stage = _cuda_stage_for(raw, pre, suf, device=device, input_keys=input_keys, modality=modality)
            if stage is not None:
                return stage
    return None


def _cuda_stage_for(
    raw: Any,
    prefix_ops: tuple[Any, ...],
    suffix_ops: tuple[Any, ...],
    *,
    device: str,
    input_keys: Sequence[str],
    modality: str | None,
) -> _CudaStage | None:
    split = _split_for_cuda(raw, prefix_ops, suffix_ops, device=device, modality=modality)
    if split is None:
        return None
    prefix, suffix, view_plan, view_fast, branch_view_fast = split
    prefix_compiled = (
        compile_pipeline(prefix, input_keys=list(input_keys), warn_fusion_breaks=False) if prefix is not None else None
    )
    suffix_keys = [*input_keys, *(prefix.targets if prefix is not None else ())]
    suffix_compiled = compile_pipeline(suffix, input_keys=suffix_keys, warn_fusion_breaks=False)
    return _CudaStage(
        prefix=prefix,
        prefix_compiled=prefix_compiled,
        suffix=suffix,
        suffix_compiled=suffix_compiled,
        view_plan=view_plan,
        view_fast=view_fast,
        branch_view_fast=branch_view_fast,
    )


def _op_name(op: Any) -> str:
    return repr(op) if isinstance(op, Op) else type(op).__name__


def _opaque_callable_note(transform: Any) -> str | None:
    """One line saying why a transform runs per sample: the opaque callables in it, or ``None`` when there are none."""
    opaque = [n for n in walk(node_of(transform)) if isinstance(n, _UnmarkedCallable)]
    if not opaque:
        return None
    names = ", ".join(repr(n.name) for n in opaque[:3]) + (" ..." if len(opaque) > 3 else "")
    return (
        f"runs per sample because {names} is not a stable_datasets op and no translator lowers it; "
        "use a native op or register_translator(...) to fuse it"
    )


def _plan_hybrid(
    planner: Planner, device: str, modality: str | None, workers: int, *, video: bool = False
) -> _HybridStage | None:
    """Split a codec-plan chain for hybrid execution, or ``None`` when the whole chain must run in the workers.

    Image chains hybrid by default; ``video`` also accepts a clip chain (``cpu_decode_offload``: the workers decode the clips
    on the CPU and the stream runs the fused video views on their canvas)."""
    chain = planner.chain
    raw = chain.transform if isinstance(chain, CompiledPipeline) else chain
    if modality not in (("img2d", "video") if video else ("img2d",)) or raw is None:
        return None
    if not isinstance(raw, _V2_TRANSFORM_TYPES):
        return None
    if getattr(raw, "record_params", False):
        return None
    if isinstance(raw, Compose):
        if len(raw) == 0:
            return None
        prefix_ops, suffix_ops = split_cpu_prefix(raw)
        check_prefix_cuda_free(prefix_ops, workers)
        if not suffix_ops:
            return None
        split = _split_for_cuda(raw, prefix_ops, suffix_ops, device=device, modality=modality)
    elif any(n.cpu_only for n in walk(raw)):
        return None
    else:
        split = _split_for_cuda(raw, (), (), device=device, modality=modality)
    if split is None:
        return None
    prefix, suffix, view_plan, view_fast, branch_view_fast = split
    if any(bp.whole_batch or bp.codec not in ("img2d", "video") for bp in view_plan.branches if bp):
        return None
    return _HybridStage(
        prefix=prefix,
        suffix=suffix,
        view_plan=view_plan,
        view_fast=view_fast,
        branch_view_fast=branch_view_fast,
        modality=modality,
    )


def _missing_view_stage(planner: Planner, modality: str | None) -> str:
    """Why :func:`_plan_hybrid` found no fused CUDA view stage, for the ``cpu_decode_offload`` refusal."""
    chain = planner.chain
    raw = chain.transform if isinstance(chain, CompiledPipeline) else chain
    if modality not in ("img2d", "video"):
        return f"the loader's modality is {modality or 'unknown'!r}; only image and video-clip pipelines have one"
    if raw is None or not isinstance(raw, _V2_TRANSFORM_TYPES):
        return "the pipeline is not a stable_datasets.transforms pipeline, so there is nothing to fuse"
    if getattr(raw, "record_params", False):
        return "record_params=True runs the pipeline per sample in the workers"
    if isinstance(raw, Compose):
        if len(raw) == 0:
            return "the pipeline is empty"
        prefix_ops, suffix_ops = split_cpu_prefix(raw)
        if not suffix_ops:
            return "every op is CPU-only, so the whole pipeline runs in the workers"
        ops = ", ".join(_op_name(op) for op in suffix_ops)
    else:
        ops = _op_name(raw)
    return f"no {modality} CUDA view kernel is registered for its GPU-capable ops ({ops})"


def _pack_canvas(xs: list[Any], origin: np.ndarray, base: np.ndarray, scales: np.ndarray, *, pin: bool = False):
    """Pad per-sample ``(C, h, w)`` tensors into one CPU ``DecodedCanvas`` (``None`` unless they share dtype and channels).

    ``pin`` allocates the canvas in pinned host memory, so the host-to-device copy needs no staging copy."""
    import torch

    from ..codecs.gpu_jpeg import DecodedCanvas

    if not xs or not all(isinstance(x, torch.Tensor) and x.ndim == 3 for x in xs):
        return None
    chans = {int(x.shape[0]) for x in xs}
    if len(chans) != 1 or len({x.dtype for x in xs}) != 1:
        return None
    n, c = len(xs), chans.pop()
    hs = np.array([x.shape[1] for x in xs], dtype=np.int64)
    ws = np.array([x.shape[2] for x in xs], dtype=np.int64)
    canvas = torch.zeros((n, int(hs.max()), int(ws.max()), c), dtype=xs[0].dtype, pin_memory=pin)
    for i, x in enumerate(xs):
        canvas[i, : hs[i], : ws[i]] = x.permute(1, 2, 0)
    base = np.asarray(base, dtype=np.int64)
    sc = np.asarray(scales, dtype=np.int64)[:, None]
    lo = np.where(sc == 1, base[:, :2], np.maximum(base[:, :2], 0) // sc) + np.asarray(origin, dtype=np.int64)
    boxes = np.concatenate([lo, lo + np.stack([hs, ws], axis=1)], axis=1)
    return DecodedCanvas(
        canvas=canvas,
        origins=lo.copy(),
        boxes=boxes,
        channels=np.full(n, c, dtype=np.int64),
        dct_scales=np.asarray(scales, dtype=np.int32),
        full_shapes=np.stack([hs, ws], axis=1) * sc,
    )


def stage_codec_hybrid(
    planner: Planner,
    source,
    hybrid: _HybridStage,
    batch_size: int,
    seed: int,
    b: int,
    key: str,
    *,
    epoch: int = 0,
    drop_last: bool = False,
    pad_value: float | int = 0,
    decode_fast: FastSelection | None = None,
    cursor: int = 0,
    plan: Plan | None = None,
    fetched: tuple[Any, Any] | None = None,
) -> StagedBatch:
    """CPU stage of hybrid codec mode: fetch, CPU-decode, run the CPU prefix per sample, pack a canvas for the stream.

    ``fetched`` is the batch's ``(buf, piece_start)`` when the caller already read it (``plan`` is then its plan).
    When the decoded samples cannot be packed (mixed channels or dtypes, non-image outputs) the suffix runs here on
    the CPU instead and a ``"ready"`` batch is returned.
    """
    if fetched is None:
        plan, buf, piece_start = fetch_batch_bytes(
            planner,
            source,
            batch_size,
            seed,
            b,
            epoch=epoch,
            reference=False,
            drop_last=drop_last,
            cursor=cursor,
            plan=plan,
        )
    else:
        assert plan is not None
        buf, piece_start = fetched
    canvas, decoded, eff_params, eff_origin, dct_scales = decode_plan_canvas(
        plan, planner, buf, piece_start, decode_fast=decode_fast, device="cpu"
    )
    n = len(plan)
    k = len(hybrid.prefix.ops) if hybrid.prefix is not None else 0
    split = isinstance(hybrid.suffix, Compose)
    p_prefix = eff_params[:k]
    p_suffix = eff_params[k:] if split else eff_params

    if canvas is not None and k == 0:
        packed, base, origin = canvas, plan.spatial_base, eff_origin
    else:
        if decoded is None:
            decoded = [canvas.slice_sample(i) for i in range(n)]
        if k:
            xs = [_chain_apply(hybrid.prefix, decoded[i], p_prefix, i, eff_origin[i]) for i in range(n)]
            base, origin, scales = np.zeros((n, 4), dtype=np.int64), np.zeros((n, 2), dtype=np.int64), None
        else:
            xs, base, origin, scales = decoded, plan.spatial_base, eff_origin, dct_scales
        packed = _pack_canvas(xs, origin, base, np.ones(n, dtype=np.int32) if scales is None else scales)

    if packed is None or len(set(packed.channels.tolist())) != 1:
        if canvas is not None and k == 0:
            xs = [canvas.slice_sample(i) for i in range(n)]
        outs = [_chain_apply(hybrid.suffix, xs[i], p_suffix, i, origin[i]) for i in range(n)]
        collated = _collate_codec_outputs(outs, plan, b, key, hybrid.suffix, pad_value=pad_value)
        batch = _finalize_batch_backend(
            collated, backend="torch", layout="NCHW", modality=hybrid.modality, transform=hybrid.suffix
        )
        staged = StagedBatch("ready", index=b, batch=torch_default_convert(batch))
        check_worker_stage_cpu(staged, stage="hybrid codec batch")
        return staged

    import torch

    raw = (
        packed.canvas
        if isinstance(packed.canvas, torch.Tensor)
        else torch.from_numpy(np.ascontiguousarray(packed.canvas))
    )
    meta = {
        "origins": packed.origins,
        "boxes": packed.boxes,
        "channels": packed.channels,
        "dct_scales": packed.dct_scales,
        "full_shapes": packed.full_shapes,
    }
    staged = StagedBatch(
        "hybrid",
        index=b,
        src={"canvas": raw},
        params={"meta": meta, "chain": p_suffix, "base": base},
        plan=plan,
    )
    check_worker_stage_cpu(staged, stage="hybrid codec batch")
    return staged


def finish_codec_hybrid(staged: StagedBatch, hybrid: _HybridStage, key: str, device: Any, layout: str):
    """CUDA stage of hybrid codec mode: copy the packed canvas to ``device`` and run the fused view."""
    from ..codecs.gpu_jpeg import DecodedCanvas

    meta = staged.params["meta"]
    canvas = DecodedCanvas(canvas=to_device(staged.src["canvas"], device), **meta)
    fast_res = execute_view_fast_canvas(
        canvas,
        hybrid.view_plan,
        staged.params["chain"],
        base_boxes=staged.params["base"],
        device=str(device),
        layout=layout,
    )
    if fast_res is None:
        raise RuntimeError("the CUDA view stage entry selected at loader construction is no longer available")
    wrapped = _wrap_codec_fast_output(fast_res, staged.plan, staged.index, key, hybrid.suffix, backend="torch")
    batch = _finalize_batch_backend(
        wrapped, backend="torch", layout=layout, modality=hybrid.modality, transform=hybrid.suffix
    )
    return to_device(batch, device)


@dataclass(frozen=True)
class _DatasetPipeline:
    """A transform bound to the columns a loader feeds it: what ``PlanLoader.from_dataset`` and the shard streams share."""

    columns: tuple[str, ...] | None
    transform: Any
    compiled: CompiledPipeline | None
    view_plan: Any
    ragged_keys: tuple[str, ...]
    pad_value: float | int | dict[str, float | int]
    modality: str | None
    cuda: _CudaStage | None


def _dataset_pipeline(
    view,
    transforms: Any,
    *,
    columns: Sequence[str] | None,
    optimization,
    device: str,
    backend: str,
    pad_value: float | int | Mapping[str, float | int] | None,
    workers: int,
    warn_fusion_breaks: bool,
    coerce_transforms: bool = True,
) -> _DatasetPipeline:
    """Resolve, fold and compile ``transforms`` against ``view.features`` and select its view and CUDA split.

    ``view`` is anything with ``features`` (a dataset, or the column description of a shard stream). Anything that is not
    already a native transform (a ``torchvision`` ``Compose``, a bare op, a lambda, an ``nn.Module``, a list or a
    ``{column: ops}`` mapping) goes through ``Compose``: recognized ops are lowered, the rest run per column value after a
    ``FusionBreakWarning``. ``coerce_transforms=False`` keeps a ``with_transform`` hook as it is: a plain callable on the
    whole sample dict."""
    reference = not optimization.fused_views
    col_tuple: tuple[str, ...] | None = None
    if columns is not None:
        col_list = list(columns)
        missing = [c for c in col_list if c not in view.features]
        if missing:
            raise KeyError(f"Unknown columns {missing!r}; available: {list(view.features.keys())}")
        col_tuple = tuple(col_list)

    active_transform = transforms
    if coerce_transforms and active_transform is not None and not isinstance(active_transform, _V2_TRANSFORM_TYPES):
        active_transform = Compose(active_transform)
    if isinstance(active_transform, _V2_TRANSFORM_TYPES) and not isinstance(active_transform, CompiledPipeline):
        active_transform = resolve_sources(
            fold_random_apply(active_transform), features=view.features, columns=col_tuple
        )
        active_transform = optimization.apply_to_chain(active_transform)

    input_keys = list(view.features.keys()) if col_tuple is None else list(col_tuple)
    compiled: CompiledPipeline | None = None
    if active_transform is not None and isinstance(active_transform, _V2_TRANSFORM_TYPES):
        raw_tf = active_transform.transform if isinstance(active_transform, CompiledPipeline) else active_transform
        missing_src = [s.split(".", 1)[0] for s in raw_tf.sources if s.split(".", 1)[0] not in input_keys]
        if missing_src:
            raise KeyError(
                f"Transform requires columns {missing_src!r} which are not in selected columns {input_keys!r}"
            )
        if not reference:
            if isinstance(active_transform, CompiledPipeline):
                compiled = active_transform
            else:
                compiled = compile_pipeline(raw_tf, input_keys=input_keys, warn_fusion_breaks=warn_fusion_breaks)

    ragged_keys = _detect_ragged_keys(view.features, col_tuple)
    modality = _infer_loader_modality(None, view, active_transform)
    _, _, view_plan = _select_site2_view(
        active_transform, "jax" if backend == "jax" else "cpu", bool(reference), modality=modality
    )
    resolved_pad_value = _resolve_pad_value(view.features, col_tuple, pad_value)

    cuda_stage = None
    if normalize_device(device) == "cuda" and not reference:
        cuda_stage = _plan_cuda_stage(
            active_transform, device=device, input_keys=input_keys, modality=modality, workers=int(workers)
        )
    return _DatasetPipeline(
        columns=col_tuple,
        transform=active_transform,
        compiled=compiled,
        view_plan=view_plan,
        ragged_keys=ragged_keys,
        pad_value=resolved_pad_value,
        modality=modality,
        cuda=cuda_stage,
    )


class PlanLoader:
    """Unified batch loader for both codec-indexed ``Planner``/``ByteSource`` stores and ``Storage``-backed datasets.

    Lossless optimizations (selective multi-box ``Regions`` decode, vectorized planner, slot compiler) are always on.
    Use ``reference=True`` for debugging / reference equivalence tests and ``explain(analyze=True)`` for real
    byte/read/unit/ms profiling.

    **Execution.** Batches come from a CPU-only ``torch.utils.data.DataLoader`` (PyTorch's worker management, signal
    cleanup, ``prefetch_factor``, ``persistent_workers`` and shared-memory IPC; ``multiprocessing_context="spawn"``).
    With ``device="cpu"`` (or ``backend="jax"``) the workers produce finished batches. With a CUDA ``device`` they run
    only what cannot run on a GPU (reads, CPU decode, plain Python / PIL / numpy callables) and pass compressed bytes or
    stacked tensors, pinned, to the main process, where a dedicated ``torch.cuda.Stream`` runs the non-blocking
    host-to-device copy, GPU decode and view-stage fused views one batch ahead of the consumer. Workers never create
    a CUDA context, so ``workers > 0`` is safe under Slurm / DDP without NVIDIA MPS.

    ``persistent_workers`` defaults to ``workers > 0`` and ``pin_memory`` to ``device`` being CUDA. Call
    :meth:`close` (or use the loader as a context manager) to stop persistent workers deterministically.

    **Preemption resume.** :meth:`state_dict` / :meth:`load_state_dict` resume an epoch exactly where the consumer
    stopped (yielded batches only, never the prefetched ones), bit-for-bit, across changes of ``workers``, ``batch_size``
    and ``world_size``: an ``EpochSampler`` jumps to the consumed position of its ``(seed, epoch)`` permutation without
    reading the skipped samples, and every sample's transform parameters come from a vectorized counter-based RNG keyed on
    ``(seed, epoch, sample_pos, ...)`` rather than on its batch. See ``docs/source/introduction/resume.rst``.

    **Dual CPU + GPU decoding.** ``cpu_decode_offload`` (CUDA loaders over JPEG and H.264 stores) has the CPU workers decode
    some batches (libjpeg-turbo, PyAV) and ship the decoded canvas, while the main-process CUDA stream decodes the rest
    (``gpu_jpeg``, ``gpu_h264``) and runs the fused views on both: ``0.0`` (default) is pure GPU decode, a share in
    ``(0, 1]`` routes that fixed fraction of the batches to the workers as a function of ``(seed, epoch, step)`` only,
    so batches and resume do not depend on ``workers``, and ``"auto"`` tunes that share from the consumer's own step
    time and how long it waits on the workers (adaptive, not reproducible run to run; see
    :mod:`stable_datasets.loading.decode_split`). H.264 pixels of the two decoders can
    differ by one level, so a changed ``cpu_decode_offload``, ``batch_size`` or ``world_size`` on resume can move a batch to
    the other decoder. :meth:`decode_stats` counts the batches each device decoded; see :meth:`explain`.
    """

    _plan = None  # the LoaderPlan of the ds.loader(...) call that built this loader (materialize, explain's tip)

    def __init__(
        self,
        planner: Planner | None,
        source,
        batch_size: int,
        *,
        seed: int = 0,
        epoch: int = 0,
        batches: int | None = None,
        start: int = 0,
        workers: int = 0,
        prefetch: int = 2,
        pin_memory: bool | None = None,
        persistent_workers: bool | None = None,
        key: str = "image",
        reference: bool = False,
        optimize: OptimizeMode | None = None,
        disable: Collection[str] | None = None,
        drop_last: bool = False,
        pad_value: float | int | Mapping[str, float | int] = 0,
        device: Any = "cpu",
        backend: Literal["torch", "jax"] = "torch",
        layout: Literal["NCHW", "NHWC"] | None = None,
        warn_fusion_breaks: bool = True,
        cpu_decode_offload: float | Literal["auto"] = 0.0,
        _dataset_spec: _DatasetBatchSpec | None = None,
    ):
        if int(batch_size) <= 0:
            raise ValueError(f"batch_size must be positive, got {batch_size}")
        if _dataset_spec is None and planner is None:
            raise ValueError("PlanLoader requires either a Planner or PlanLoader.from_dataset(...)")
        if _dataset_spec is not None:
            backend, layout = _dataset_spec.backend, _dataset_spec.layout  # type: ignore[assignment]
        self.array_backend, self.layout = resolve_backend_layout(backend, layout)
        if self.array_backend == "jax":
            from ..transforms.kernels.jax import require_jax

            require_jax()
        self.optimization = resolve_optimization(optimize, disable, reference)
        if planner is not None:
            planner = self.optimization.apply_to_planner(planner)
        self.planner = planner
        self.source = source
        self.batch_size = int(batch_size)
        self.seed = int(seed)
        self.epoch = int(epoch)
        self.start = int(start)
        self.key = key
        self.batches = None if batches is None else int(batches)
        self.workers = int(workers)
        self.prefetch = int(prefetch)
        self.reference = self.optimization.off or (_dataset_spec is not None and _dataset_spec.reference)
        self.fused_views = self.optimization.fused_views and not self.reference
        self.drop_last = bool(drop_last)
        self.pad_value = pad_value
        self.device = _canonical_device(device, self.array_backend)
        self.cuda = normalize_device(self.device) == "cuda"
        self.pin_memory = self.cuda if pin_memory is None else bool(pin_memory)
        if self.array_backend == "jax":
            self.pin_memory = False
        self.persistent_workers = self.workers > 0 if persistent_workers is None else bool(persistent_workers)
        if self.persistent_workers and self.workers <= 0:
            raise ValueError("persistent_workers=True needs workers > 0")
        self._dataset_spec = _dataset_spec
        self._data_loader: Any = None
        self._ctrl: Any = None
        self._batch_bytes: dict[str, int] = {}
        self._cuda_streams: dict[str, Any] = {}
        self._decoded = {"cpu": 0, "gpu": 0}
        self.cpu_decode_offload = check_cpu_decode_offload(cpu_decode_offload)
        self.decode_split: DecodeSplit | None = None
        self._pacer: OffloadPacer | None = None
        # Resume state: ``_cursor`` is the global epoch-permutation position every ``iter()`` starts from (0 unless a
        # state was loaded), ``_consumed`` the live yielded progress, ``_complete`` whether the epoch ran to its end.
        self._cursor = 0
        self._consumed = 0
        self._complete = False
        self._auto_advance = False
        self._resumed = False  # a loaded mid-epoch state: its cursor is absolute, so ``start`` must not apply again

        tf_for_view = (
            _dataset_spec.transform if _dataset_spec is not None else (None if planner is None else planner.chain)
        )
        self.warn_fusion_breaks = bool(warn_fusion_breaks)
        if self.warn_fusion_breaks and isinstance(tf_for_view, _V2_TRANSFORM_TYPES):
            emit_fusion_break_warnings(tf_for_view, stacklevel=3)
        if (
            isinstance(tf_for_view, _V2_TRANSFORM_TYPES)
            and not self.reference
            and (
                (planner is not None and not planner.full_decode)
                or (_dataset_spec is not None and _dataset_spec.series is not None)
            )
        ):
            _log_selective_decode(tf_for_view, key if planner is not None else None)
        mod_for_view = _infer_loader_modality(
            self.planner,
            None if _dataset_spec is None else _dataset_spec.dataset,
            tf_for_view,
        )

        # The device the decode and view stages run on: the CUDA stream's device only when the stages that run there
        # exist, otherwise the CPU workers (and the stream just copies their batches).
        self.codec_stage: Literal["all", "ready", "bytes", "hybrid"] = "all"
        self._cuda_decode: FastSelection | None = None
        self._hybrid: _HybridStage | None = None
        self._split_hybrid: _HybridStage | None = None
        self.exec_device = "jax" if self.array_backend == "jax" else "cpu"
        if self.cuda and planner is not None:
            cuda_decode = self._cuda_decode = _select_site1_decode(planner, self.device, self.reference)
            chain_cpu_only = any(n.cpu_only for n in walk(planner.chain)) if planner.chain is not None else False
            volume_gpu = (
                self.fused_views
                and not self.reference
                and self.array_backend == "torch"
                and not chain_cpu_only
                and gpu_gather_ok(planner, self.device, self.workers)
            )
            if volume_gpu or (
                cuda_decode is not None and cuda_decode.matched and self.fused_views and not chain_cpu_only
            ):
                self.codec_stage, self.exec_device = "bytes", self.device
            else:
                self._hybrid = (
                    _plan_hybrid(planner, self.device, mod_for_view, self.workers) if self.fused_views else None
                )
                self.codec_stage = "ready" if self._hybrid is None else "hybrid"
        elif self.cuda:
            self.exec_device = "cpu"
        self.decode_split = self._plan_decode_split(mod_for_view)
        if self.decode_split is not None and self.decode_split.adaptive:
            self._pacer = OffloadPacer()

        self.decode_fast: FastSelection | None = _select_site1_decode(self.planner, self.exec_device, self.reference)
        cs = None if _dataset_spec is None else _dataset_spec.cuda
        if cs is not None:
            self.view_fast, self.branch_view_fast, self._view_plan = cs.view_fast, cs.branch_view_fast, cs.view_plan
        elif self._hybrid is not None:
            hy = self._hybrid
            self.view_fast, self.branch_view_fast, self._view_plan = hy.view_fast, hy.branch_view_fast, hy.view_plan
        else:
            self.view_fast, self.branch_view_fast, self._view_plan = _select_site2_view(
                tf_for_view,
                "jax" if self.array_backend == "jax" else self.exec_device,
                not self.fused_views,
                modality=mod_for_view,
            )

    def _plan_decode_split(self, modality: str | None) -> DecodeSplit | None:
        """The CPU / GPU decode split ``cpu_decode_offload`` asks for (``None``: every batch decodes where it does by default).

        A fixed share or ``"auto"`` keeps the GPU decoder and adds the hybrid stage for the batches the CPU workers
        decode; ``cpu_decode_offload=1.0`` makes every batch hybrid. A loader that cannot split raises, naming why."""
        cpu_decode_offload = self.cpu_decode_offload
        if cpu_decode_offload == 0.0:
            return None

        def refuse(why: str):
            raise ValueError(f"cpu_decode_offload={cpu_decode_offload!r}: {why}")

        if self._dataset_spec is not None or self.planner is None:
            refuse(
                "it splits the decoding of a codec store (ResizedImageStorage, TileStorage and VideoStorage loaders); "
                "a row-storage loader has no GPU decoder to share the work with"
            )
        if not self.cuda:
            refuse("it splits decoding between CPU workers and the CUDA stream: pass device='cuda'")
        if self.reference or not self.fused_views:
            refuse(
                "optimize='off' (reference=True) decodes in the workers only, with no fused views on the CUDA stream"
            )
        share = None if cpu_decode_offload == "auto" else float(cpu_decode_offload)
        if share is None and self.workers <= 0:
            refuse(
                "'auto' balances CPU workers against the CUDA stream, so it needs workers > 0 (a fixed share also works with workers=0)"
            )
        hybrid = self._hybrid or _plan_hybrid(self.planner, self.device, modality, self.workers, video=True)
        if hybrid is None:
            refuse(
                "CPU-decoded batches run the pipeline's ops on the CUDA stream through a fused CUDA view stage, and "
                f"no fused CUDA view stage matches this pipeline: {_missing_view_stage(self.planner, modality)}"
            )
        cpu = _select_site1_decode(self.planner, "cpu", False)
        if cpu is None or not cpu.matched:
            refuse(f"no native CPU decoder for this codec ({None if cpu is None else cpu.fallback_reason})")
        if share != 1.0 and self.codec_stage != "bytes":
            chain_cpu_only = (
                any(n.cpu_only for n in walk(self.planner.chain)) if self.planner.chain is not None else False
            )
            why = (
                "the pipeline has a CPU-only op"
                if chain_cpu_only
                else f"no GPU decoder matches: {None if self._cuda_decode is None else self._cuda_decode.fallback_reason}"
            )
            refuse(f"{why}, so the workers already decode every batch (cpu_decode_offload=1.0)")
        if share == 1.0:
            self._hybrid, self.codec_stage, self.exec_device = hybrid, "hybrid", "cpu"
        else:
            self._split_hybrid = hybrid
        sampler = self.sampler
        return DecodeSplit(
            share,
            self.batch_size,
            world_size=sampler.world_size if isinstance(sampler, EpochSampler) else 1,
            seed=self.seed,
        )

    @classmethod
    def from_dataset(
        cls,
        dataset,
        batch_size: int,
        *,
        transforms: Any = None,
        sampler: Sampler | str | None = None,
        shuffle: bool | str = False,
        seed: int = 0,
        epoch: int = 0,
        batches: int | None = None,
        start: int = 0,
        workers: int = 0,
        prefetch: int = 2,
        pin_memory: bool | None = None,
        persistent_workers: bool | None = None,
        device: Any = "cpu",
        rank: int | None = None,
        world_size: int | None = None,
        drop_last: bool = False,
        shuffle_options: Mapping[str, Any] | None = None,
        columns: Sequence[str] | None = None,
        reference: bool = False,
        optimize: OptimizeMode | None = None,
        disable: Collection[str] | None = None,
        pad_value: float | int | Mapping[str, float | int] | None = None,
        index: SamplingIndex | None = None,
        backend: Literal["torch", "jax"] = "torch",
        layout: Literal["NCHW", "NHWC"] | None = None,
        warn_fusion_breaks: bool = True,
        cpu_decode_offload: float | Literal["auto"] = 0.0,
    ) -> PlanLoader:
        """Create a unified ``PlanLoader`` over any :class:`StableDataset` through its ``Storage``.

        ``cpu_decode_offload`` splits the decoding of a codec store between CPU workers and the CUDA stream; a dataset loader
        decodes in its storage's formatter and has no GPU decoder to share with, so anything but ``0.0`` raises.

        ``backend="jax"`` yields ``jax.Array`` batches (``layout`` defaults to ``"NHWC"``); ``"torch"`` yields
        ``torch.Tensor`` batches (``layout`` defaults to ``"NCHW"``). ``jax`` is optional: requesting it without
        ``jax`` installed raises a clear ``ImportError``.

        ``device="cuda"`` (or ``"cuda:N"`` / ``torch.device``) yields CUDA batches. CPU ``workers`` read, format and run
        any op that cannot run on a GPU; a dedicated CUDA stream in this process copies each batch (pinned,
        non-blocking) and runs the view-stage fused views one batch ahead of your training step. See :meth:`explain`.
        ``pin_memory`` defaults to ``True`` for CUDA (the DataLoader's pin thread, or for batches of 16 MB or more
        a pool of threads, :func:`~stable_datasets.loading.stages.pin_ahead`), and ``persistent_workers`` to
        ``workers > 0``; ``prefetch`` is the DataLoader's ``prefetch_factor``.

        ``shuffle`` is ``False`` (sequential), ``True`` / ``"uniform"`` (a uniform permutation per epoch),
        ``"windowed"`` (locality-aware: the shuffle stays inside windows of Lance fragments, so each node reads about
        ``1 / nodes`` of them) or ``"auto"``; ``shuffle_options``: ``num_streams``, ``window``, ``ranks_per_node``,
        ``shard_rows`` (rows per shard when the dataset has no fragments). See :mod:`stable_datasets.loading.locality`.

        ``optimize`` (``"exact"`` default, ``"approx"``, ``"off"``) and ``disable`` select the optimization level; see
        :mod:`stable_datasets.loading.optimize`. ``reference=True`` is ``optimize="off"``. A dataset loader has no
        decode to approximate, so only the pivot rule and ``fused_views`` apply here.

        Plain callables in ``transforms`` that no translator lowers into a native op break fusion and emit one
        ``FusionBreakWarning`` per pipeline; pass ``warn_fusion_breaks=False`` to silence it.
        """
        if check_cpu_decode_offload(cpu_decode_offload) != 0.0:
            raise ValueError(
                f"cpu_decode_offload={cpu_decode_offload!r}: it splits the decoding of a codec store (ResizedImageStorage, TileStorage "
                "and VideoStorage loaders); this dataset's loader decodes in its storage and has no GPU decoder to "
                "share the work with"
            )
        optimization = resolve_optimization(optimize, disable, reference)
        reference = not optimization.fused_views
        eff_backend, eff_layout = resolve_backend_layout(backend, layout)
        if eff_backend == "jax":
            from ..transforms.kernels.jax import require_jax

            require_jax()
        dev = _canonical_device(device, eff_backend)
        active_transform = dataset._transform if transforms is None else transforms
        # Prepare a torch-formatted view with transform detached so PlanLoader runs transforms once via slot compiler.
        base_ds = dataset._derive(_format_type="torch", _transform=None)

        pipe = _dataset_pipeline(
            base_ds,
            active_transform,
            columns=columns,
            optimization=optimization,
            device=dev,
            backend=eff_backend,
            pad_value=pad_value,
            workers=int(workers),
            warn_fusion_breaks=warn_fusion_breaks,
            coerce_transforms=transforms is not None,
        )
        col_tuple, active_transform, compiled = pipe.columns, pipe.transform, pipe.compiled

        sampling_index = index if index is not None else SamplingIndex.whole(len(base_ds))
        shuffle_args = dict(shuffle_options or {})
        shard_rows = shuffle_args.pop("shard_rows", None)
        resolved_sampler = coerce_sampler(
            sampler,
            num_samples=len(sampling_index),
            shuffle=shuffle,
            seed=seed,
            epoch=epoch,
            rank=rank,
            world_size=world_size,
            drop_last=drop_last,
            shards=lambda: _dataset_shards(base_ds, sampling_index, shard_rows),
            source=PathSource([base_ds._cache_dir]) if getattr(base_ds, "_cache_dir", None) else None,
            dataset_bytes=lambda: directory_bytes(base_ds._cache_dir),
            **shuffle_args,
        )
        if isinstance(resolved_sampler, EpochSampler):
            resolved_sampler.set_epoch(epoch)
        from .series import plan_series_site1

        series = plan_series_site1(
            base_ds,
            active_transform,
            compiled,
            columns=col_tuple,
            device=dev,
            backend=eff_backend,
            reference=bool(reference),
            modality=pipe.modality,
        )
        cuda_stage = pipe.cuda if series is None else (series.stage if normalize_device(dev) == "cuda" else None)
        uint8_columns: tuple[str, ...] = ()
        if eff_backend == "torch" and cuda_stage is None:
            uint8_columns = _uint8_columns(base_ds, active_transform, pipe.view_plan, reference=bool(reference))
        elif eff_backend == "torch" and cuda_stage.prefix is None:
            uint8_columns = _uint8_columns(base_ds, cuda_stage.suffix, cuda_stage.view_plan, reference=False)
        spec = _DatasetBatchSpec(
            dataset=base_ds,
            index=sampling_index,
            sampler=resolved_sampler,
            transform=active_transform,
            compiled=compiled,
            columns=col_tuple,
            ragged_keys=pipe.ragged_keys,
            batch_size=int(batch_size),
            seed=int(seed),
            epoch=int(epoch),
            reference=bool(reference),
            drop_last=bool(drop_last),
            pad_value=pipe.pad_value,
            device="cpu",
            view_plan=pipe.view_plan,
            backend=eff_backend,
            layout=eff_layout,
            modality=pipe.modality,
            cuda=cuda_stage,
            series=series,
            uint8_columns=uint8_columns,
        )
        return cls(
            None,
            None,
            batch_size,
            seed=seed,
            epoch=epoch,
            batches=batches,
            start=start,
            workers=workers,
            prefetch=prefetch,
            pin_memory=pin_memory,
            persistent_workers=persistent_workers,
            optimize=optimization.mode,
            disable=optimization.disable,
            drop_last=drop_last,
            pad_value=pipe.pad_value,
            device=dev,
            warn_fusion_breaks=warn_fusion_breaks,
            _dataset_spec=spec,
        )

    @property
    def sampler(self) -> Sampler:
        if self._dataset_spec is not None:
            return self._dataset_spec.sampler
        assert self.planner is not None
        return self.planner.sampler

    @property
    def compiled_pipeline(self) -> CompiledPipeline | None:
        if self._dataset_spec is not None:
            return self._dataset_spec.compiled
        if self.planner is not None and isinstance(self.planner.chain, CompiledPipeline):
            return self.planner.chain
        return None

    def set_epoch(self, epoch: int) -> None:
        """Set the epoch for deterministic ``(seed, epoch)`` shuffling without retaining past epochs.

        Takes effect on the next ``iter()`` even with persistent workers (the epoch reaches them through shared memory).

        Idempotent for the current epoch: after :meth:`load_state_dict` restored a mid-epoch state for epoch ``e``,
        ``set_epoch(e)`` keeps its ``samples_consumed``. Switching to a different epoch starts it from the beginning.
        """
        epoch = int(epoch)
        if epoch != self.epoch:
            self._cursor = self._consumed = 0
            self._complete = self._auto_advance = self._resumed = False
        self._apply_epoch(epoch)

    def _apply_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)
        if self._dataset_spec is not None:
            if isinstance(self._dataset_spec.sampler, EpochSampler):
                self._dataset_spec.sampler.set_epoch(self.epoch)
            self._dataset_spec = replace(self._dataset_spec, epoch=self.epoch)
        elif self.planner is not None and isinstance(self.planner.sampler, EpochSampler):
            self.planner.sampler.set_epoch(self.epoch)

    @property
    def _num_samples(self) -> int:
        return len(self._dataset_spec.index) if self._dataset_spec is not None else len(self.planner.index)  # type: ignore[union-attr]

    @property
    def _epoch_sampler(self) -> EpochSampler | None:
        sampler = self.sampler
        return sampler if isinstance(sampler, EpochSampler) else None

    def state_dict(self) -> dict[str, Any]:
        """A plain, JSON / pickle-safe snapshot to resume this loader exactly where its consumer stopped.

        ``samples_consumed`` counts samples **yielded to the caller** in the current epoch: batches prefetched by workers
        or by the CUDA stream and not yet returned by the iterator are never counted. For an ``EpochSampler`` it is the
        global position in the epoch permutation (all ranks together), valid for any ``world_size``, ``batch_size`` and
        ``workers`` on resume; ranks advance in lockstep, so every rank reports the same value. For samplers that draw
        with replacement it is ``batches yielded * batch_size``. Compatible with Lightning's
        ``DataModule.state_dict()``.
        """
        sampler = self._epoch_sampler
        return {
            "version": _STATE_VERSION,
            "epoch": int(self.epoch),
            "samples_consumed": int(self._consumed),
            "seed": int(self.seed),
            "world_size": 1 if sampler is None else int(sampler.world_size),
            "rank": 0 if sampler is None else int(sampler.rank),
            "batch_size": int(self.batch_size),
            "num_samples": int(self._num_samples),
            "shuffle": None if sampler is None else bool(sampler.shuffle),
            "order": None if sampler is None else sampler.order_key,
            "sampler_seed": None if sampler is None else int(sampler.seed),
            "drop_last": bool(self.drop_last),
            "workers": int(self.workers),
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        """Resume from :meth:`state_dict`: the next ``iter()`` continues the epoch at ``samples_consumed``.

        ``world_size``, ``rank``, ``batch_size`` and ``workers`` may differ from the run that saved the state; the
        remaining samples of the epoch permutation are dealt to the current ranks, so together they cover each exactly
        once, and every sample sees the augmentation draw it would have had uninterrupted. ``seed``, the sampler's seed, ``num_samples``
        and ``shuffle`` must match. Once the resumed epoch has run to its end the next ``iter()`` starts epoch ``epoch + 1``
        from zero; ``set_epoch`` with the restored epoch is a no-op, any other epoch starts from the beginning.
        """
        if not isinstance(state, Mapping):
            raise TypeError(f"state must be a mapping from state_dict(), got {type(state).__name__}")
        version = state.get("version")
        if version != _STATE_VERSION:
            raise ValueError(f"unsupported PlanLoader state version {version!r}; this loader reads {_STATE_VERSION}")
        for key in ("epoch", "samples_consumed"):
            if key not in state:
                raise ValueError(f"PlanLoader state is missing {key!r}")
        epoch, consumed = int(state["epoch"]), int(state["samples_consumed"])
        if epoch < 0 or consumed < 0:
            raise ValueError(f"epoch and samples_consumed must be >= 0, got {epoch} and {consumed}")
        if "seed" in state and int(state["seed"]) != self.seed:
            raise ValueError(f"state was saved with seed={state['seed']}, this loader has seed={self.seed}")
        n = self._num_samples
        if state.get("num_samples") is not None and int(state["num_samples"]) != n:
            raise ValueError(f"state was saved over {state['num_samples']} samples, this loader has {n}")
        sampler = self._epoch_sampler
        if sampler is not None and state.get("shuffle") is not None and bool(state["shuffle"]) != sampler.shuffle:
            raise ValueError(f"state was saved with shuffle={state['shuffle']}, this loader has {sampler.shuffle}")
        if sampler is not None and state.get("order") is not None and state["order"] != sampler.order_key:
            raise ValueError(
                f"state was saved with the epoch order {state['order']!r}, this loader's is {sampler.order_key!r}: "
                "samples_consumed is a position in that order (same shuffle mode, shards, num_streams and window)"
            )
        if (
            sampler is not None
            and state.get("sampler_seed") is not None
            and int(state["sampler_seed"]) != sampler.seed
        ):
            raise ValueError(
                f"state was saved with sampler seed={state['sampler_seed']}, this loader's sampler has {sampler.seed}"
            )
        complete = False
        if sampler is not None:
            complete = consumed >= n
        elif consumed % self.batch_size:
            raise ValueError(
                f"samples_consumed={consumed} is not a multiple of batch_size={self.batch_size}; a sampler that "
                "draws per batch can only resume at a batch boundary"
            )
        self._apply_epoch(epoch)
        self._complete = complete
        self._cursor = 0 if complete else consumed
        self._consumed = n if complete else consumed
        self._auto_advance = True
        self._resumed = not complete

    def _begin_iteration(self) -> None:
        """Move to the epoch an ``iter()`` is about to play: the next one after a resumed epoch ended, else the same."""
        if self._complete:
            if self._auto_advance:
                self._cursor = 0
                self._apply_epoch(self.epoch + 1)
            self._complete = self._resumed = False
        self._consumed = self._progress(self._start_batch)

    @property
    def _start_batch(self) -> int:
        """Batches an ``iter()`` skips at the start of its window: ``start`` on a fresh epoch, none when resuming (the
        loaded cursor is the absolute position, ``start`` included)."""
        return 0 if self._resumed else self.start

    def _progress(self, batches: int) -> int:
        """Global ``samples_consumed`` once ``batches`` batches (counted from ``_cursor``) reached the caller."""
        cursor = self._cursor
        sampler = self._epoch_sampler
        if sampler is None:
            return cursor + batches * self.batch_size
        if batches == 0:
            return cursor
        n = self._num_samples
        shard = sampler.shard_size(n, cursor)
        local = min(batches * self.batch_size, shard)
        if local >= shard and not sampler.drop_last:
            return n
        return min(cursor + local * sampler.world_size, n)

    def _window(self) -> tuple[int, int | None, int]:
        """``(start, stop, cursor)`` batch window and sample cursor for the next ``iter()``."""
        sampler = self._epoch_sampler
        if sampler is None:
            start = self._start_batch + self._cursor // self.batch_size
            return start, (None if self.batches is None else self.start + self.batches), 0
        n_batches = self._effective_batches()
        first = self._start_batch
        return first, (None if n_batches is None else first + n_batches), self._cursor

    def _epoch_batches_left(self) -> int | None:
        """Batches left in the epoch from ``_cursor`` after ``start`` (``None`` without an ``EpochSampler``)."""
        sampler = self._epoch_sampler
        if sampler is None:
            return None
        cursor = 0 if self._complete and self._auto_advance else self._cursor
        total = sampler.num_batches(self._num_samples, self.batch_size, drop_last=self.drop_last, cursor=cursor)
        return max(0, total - self._start_batch)

    def _effective_batches(self) -> int | None:
        """How many batches one ``iter()`` yields: ``batches`` (if set) capped at what is left of the epoch.

        An epoch sampler has a fixed number of batches; asking for more used to make the workers plan past its end,
        which yields empty batches, so the cap ends the iteration at the epoch boundary instead."""
        left = self._epoch_batches_left()
        if left is not None:
            return left if self.batches is None else min(self.batches, left)
        if self.batches is None:
            return None
        return max(0, self.start + self.batches - self._start_batch - self._cursor // self.batch_size)

    def __len__(self) -> int:
        n = self._effective_batches()
        if n is None:
            raise TypeError("an endless PlanLoader has no length")
        return n

    def _worker_stage(self) -> str:
        if self._dataset_spec is not None:
            return "cuda" if self.cuda else "all"
        if self._split_hybrid is not None:
            return "dual"
        return self.codec_stage if self.cuda else "all"

    def _batch_data(self, ctrl, stage: str | None = None):
        from ._batches import DatasetPlanBatches, PlanBatches

        stage = stage or self._worker_stage()
        if self._dataset_spec is not None:
            return DatasetPlanBatches(self._dataset_spec, ctrl, stage)
        return PlanBatches(
            self.planner,
            self.source,
            self.batch_size,
            self.seed,
            ctrl,
            self.key,
            self.reference,
            self.drop_last,
            self.pad_value,
            self.array_backend,
            self.layout,
            stage,
            self._split_hybrid or self._hybrid,
            self.fused_views,
            self.decode_split if stage == "dual" else None,
        )

    def _probe_batch_bytes(self, stage: str | None = None) -> int | None:
        """Bytes of the first batch a worker would hand over (as ``stage``, default the loader's), measured once in this
        process (``None`` if it cannot be)."""
        from ._batches import make_control

        stage = stage or self._worker_stage()
        if stage not in self._batch_bytes:
            ctrl = make_control(self.epoch, self._start_batch, None, shared=False, cursor=self._cursor)
            batches = iter(self._batch_data(ctrl, stage))
            try:
                self._batch_bytes[stage] = batch_nbytes(next(batches, None))
            except Exception:  # the workers will raise it with their traceback
                return None
            finally:
                batches.close()
        return self._batch_bytes[stage]

    def shm_estimate(self) -> ShmEstimate | None:
        """The projected peak ``/dev/shm`` use of this loader's workers on this node (``None`` without workers or where
        ``/dev/shm`` is not a shared-memory mount). Measures one batch the first time; see
        :mod:`stable_datasets.loading.scaling`."""
        if self.workers <= 0 or shm_free() is None:
            return None
        if self._worker_stage() == "dual":
            split = self.decode_split
            assert split is not None
            compressed, decoded = self._probe_batch_bytes("bytes"), self._probe_batch_bytes("hybrid")
            if compressed is None or decoded is None:
                return None
            # An adaptive split can send every batch either way, so budget for the larger.
            share = 1.0 if split.adaptive else float(split.share)
            return estimate_shm(self.workers, self.prefetch, compressed, cpu_batch_bytes=decoded, cpu_share=share)
        nbytes = self._probe_batch_bytes()
        return None if nbytes is None else estimate_shm(self.workers, self.prefetch, nbytes)

    def _build_data_loader(self):
        import torch

        from ._batches import make_control, worker_init

        check_shm(self.shm_estimate(), stacklevel=3)
        self._ctrl = make_control(self.epoch, self._start_batch, None, shared=self.workers > 0, cursor=self._cursor)
        data = self._batch_data(self._ctrl)
        kw: dict[str, Any] = {}
        if self.workers > 0:
            kw = {
                "multiprocessing_context": "spawn",
                "prefetch_factor": self.prefetch,
                "persistent_workers": self.persistent_workers,
                "worker_init_fn": worker_init,
            }
        if self.cuda:
            pin = self.pin_memory and not self._pin_ahead() and torch.cuda.is_available()
        else:
            pin = self.pin_memory
        return torch.utils.data.DataLoader(data, batch_size=None, num_workers=self.workers, pin_memory=pin, **kw)

    def _shipped_batch_bytes(self) -> int:
        """Bytes of the tensors one batch hands from the workers to the CUDA stage, from what is known without reading a
        batch; ``0`` when that is not known (compressed image and video bytes, volumes, any other pipeline), which stays
        below :data:`PIN_AHEAD_MIN_BYTES`. A series window crosses as its kept patches only when the chain ends in a
        ``PatchMask`` (:func:`stable_datasets.transforms.kernels.timeseries.gather_kept`)."""
        spec = self._dataset_spec
        s = None if spec is None else spec.series
        if s is None:
            return 0
        from ..transforms.kernels.timeseries import gathers_kept

        steps = int(s.crop.length)
        if s.stage is not None and spec.cuda is not None and gathers_kept(s.stage.suffix.ops):
            mask = s.stage.suffix.ops[-1]
            patch = int(mask._patch_shape()[0])
            steps = mask._keep_count(steps // patch) * patch
        return self.batch_size * steps * int(np.prod(s.pack.trailing, dtype=np.int64)) * s.pack.dtype.itemsize

    def _pin_ahead(self) -> bool:
        """Whether this CUDA loader page-locks its batches with :func:`pin_ahead` (threads, in the main process) instead of
        ``DataLoader(pin_memory=True)``: only for batches of at least :data:`PIN_AHEAD_MIN_BYTES`, where the DataLoader's
        single pin thread is the bottleneck."""
        return self.cuda and self.pin_memory and self._shipped_batch_bytes() >= PIN_AHEAD_MIN_BYTES

    def offload_share(self) -> float | None:
        """The share of batches decoding on the CPU workers: ``cpu_decode_offload`` for a fixed share, what the pacer asks
        for now under ``"auto"``, ``None`` when decoding is not split."""
        split = self.decode_split
        if split is None:
            return None
        return self._pacer.share if self._pacer is not None else float(split.share)

    def decode_stats(self) -> DecodeCounts:
        """How many batches this loader has decoded so far on the CPU workers and on the CUDA stream (all epochs, since
        construction). With ``cpu_decode_offload`` set it is the split actually taken; otherwise one side stays 0."""
        return DecodeCounts(cpu=self._decoded["cpu"], gpu=self._decoded["gpu"])

    def _finish_staged(self, staged: StagedBatch, device: Any) -> Any:
        staged = unpack_staged(staged)
        if self.planner is not None:
            self._decoded["gpu" if staged.kind == "codec" else "cpu"] += 1
        if staged.kind == "codec":
            assert self.planner is not None
            batch = decode_batch_bytes(
                self.planner,
                staged.plan,
                staged.buf.numpy(),
                staged.piece_start.numpy(),
                staged.index,
                self.key,
                reference=self.reference,
                pad_value=self.pad_value,
                device=str(device),
                decode_fast=self.decode_fast,
                view_plan=self._view_plan,
                backend=self.array_backend,
                layout=self.layout,
                prepared=staged.canvas,
                views=staged.views,
                fused_views=self.fused_views,
            )
            return to_device(batch, device)
        if staged.kind == "hybrid":
            hybrid = self._hybrid or self._split_hybrid
            assert hybrid is not None
            return finish_codec_hybrid(staged, hybrid, self.key, device, self.layout)
        if self._dataset_spec is not None:
            return finish_dataset_staged(staged, self._dataset_spec, device)
        return to_device(staged.batch, device)

    def __iter__(self):
        self._begin_iteration()
        yielded = 0
        for batch in self._iter_batches():
            yielded += 1
            self._consumed = self._progress(self._start_batch + yielded)
            yield batch
        left = self._epoch_batches_left()
        if left is not None and yielded >= left:
            self._complete = True
            self._consumed = self._num_samples

    def _iter_batches(self):
        import torch

        from ._batches import set_share, write_control

        if self.cuda and not cuda_available():
            raise RuntimeError(f"device={self.device!r} was requested but CUDA is not available")
        start, stop, cursor = self._window()
        if self._data_loader is None:
            self._data_loader = self._build_data_loader()
        pacer = self._pacer
        write_control(self._ctrl, self.epoch, start, stop, cursor, 0.0 if pacer is None else pacer.share)
        loader = self._data_loader

        if not self.cuda:
            if self.array_backend == "jax" and self.workers > 0:
                # Workers cross IPC as NumPy/torch (never pickling jax.Arrays); re-wrap as jax.Array here.
                from ..transforms.kernels.jax import to_jax_batch

                for batch in loader:
                    yield to_jax_batch(batch)
                return
            yield from loader
            return

        device = torch.device(self.device)
        if device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        with torch.cuda.device(device):
            batches = iter(loader)
        if self._pin_ahead() and torch.cuda.is_available():
            batches = pin_ahead(batches, device)

        def check_deferred() -> None:
            from ..codecs.video_decode import finish_deferred_h264

            finish_deferred_h264(device)

        if pacer is not None:
            pacer.begin()
            batches = pacer.timed(batches)
        for batch in prefetch_cuda(
            batches,
            lambda staged: self._finish_staged(staged, device),
            device,
            streams=self._cuda_streams,
            on_done=check_deferred,
        ):
            if pacer is None:
                yield batch
                continue
            pacer.handed()
            yield batch
            set_share(self._ctrl, pacer.returned())

    def materialize(
        self, mode: Literal["separate", "in_place"], *, into=None, storage=None, **overrides
    ) -> PlanLoader:
        """This loader over the layout its pipeline wants (see :mod:`stable_datasets.core.auto`), written once.

        ``mode="separate"`` writes another dataset (``ds.materialize``: a repeat call finds it and writes nothing) and
        leaves ``ds`` as it is; ``mode="in_place"`` replaces the store of ``ds``, which then reads the new one. There is
        no default: neither is a safe guess. ``into`` is the destination of a separate dataset; ``storage`` replaces the
        inferred layout and ``overrides`` (``short_edge=256``, ``chunk=32``, ...) change only the fields they name on
        it. Returns a new loader (this one is closed) over the same ``ds.loader(...)`` arguments, or this one when the
        dataset already has the layout. Call it before iterating: the new loader starts from the first batch.
        """
        from ..core.auto import plan_of

        plan = plan_of(self)
        made = plan.materialize(mode, into=into, storage=storage, **overrides)
        if made is plan:
            return self
        self.close()
        return made.build()

    def close(self) -> None:
        """Stop the DataLoader workers now (persistent workers otherwise live until the loader is collected)."""
        for stream in self._cuda_streams.values():
            stream.synchronize()
        loader, self._data_loader = self._data_loader, None
        iterator = None if loader is None else getattr(loader, "_iterator", None)
        if iterator is not None and hasattr(iterator, "_shutdown_workers"):
            iterator._shutdown_workers()
        nvdec = sys.modules.get("stable_datasets.codecs.nvdec")
        if nvdec is not None and getattr(getattr(self, "decode_fast", None), "name", None) == "video.mp4_nvdec_pool":
            nvdec.close_pools()

    def __enter__(self) -> PlanLoader:
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def _stage_summary(self) -> tuple[tuple[str, ...], tuple[str, ...], str | None]:
        """``(cpu_worker_stages, cuda_stream_stages, note)`` describing where each stage of a batch runs."""

        def _view_label(top: FastSelection | None, branches: tuple[tuple[str, FastSelection], ...]) -> str:
            sels = [sel for _, sel in branches] if branches else ([top] if top is not None else [])
            names = sorted({sel.name for sel in sels if sel.matched and sel.name})
            return "FAST[" + ", ".join(names) + "]" if names else "reference"

        def _view_stage(view_plan: Any, view: str) -> str:
            trailing = [
                bp.ops[j].name
                for bp in view_plan.branches
                if bp is not None
                for j in bp.trailing_indices
                if hasattr(bp.ops[j], "fn")
            ]
            return f"view stage {view}" + (" + trailing " + ", ".join(trailing) if trailing else "")

        h2d = "h2d (non-blocking, pinned)" if self.pin_memory else "h2d (non-blocking)"
        note: str | None = None
        main: list[str] = []
        if self._dataset_spec is not None:
            spec = self._dataset_spec
            worker = list(
                getattr(spec.dataset, "stream_stages", None)
                or ("sample rows", "read rows (storage)", "format columns")
            )
            cs = spec.cuda
            if spec.series is not None:
                worker = ["sample rows", "plan byte ranges (regions)", "read series ranges (pread)"]
                if spec.series.others:
                    worker += ["read other columns (storage)", "format columns"]
            if cs is not None:
                if cs.prefix is not None and spec.series is None:
                    worker += [f"cpu-only op {_op_name(op)}" for op in cs.prefix.ops]
                worker += ["stack view stage inputs", "collate extras"]
                main = [h2d, _view_stage(cs.view_plan, _view_label(cs.view_fast, cs.branch_view_fast))]
            else:
                if spec.transform is not None:
                    view = _view_label(self.view_fast, self.branch_view_fast)
                    worker.append(
                        "transform (view stage " + view + ")" if view != "reference" else "transform (per sample)"
                    )
                    if view == "reference" and not self.reference:
                        note = _opaque_callable_note(spec.transform)
                worker.append("collate")
                if self.cuda:
                    main = [h2d]
                    if spec.transform is not None:
                        note = (
                            "no CUDA view stage matches this pipeline (or reference=True), so it runs entirely in "
                            "the CPU workers and only the copy runs on the stream" + (f"; it {note}" if note else "")
                        )
        else:
            assert self.planner is not None
            matched = self.decode_fast is not None and self.decode_fast.matched
            dec = f"FAST[{self.decode_fast.name}]" if matched else "reference"
            view = _view_label(self.view_fast, self.branch_view_fast)
            if self.codec_stage == "bytes" and getattr(self.planner.codec, "name", None) == "volume-chunks":
                comps = sorted({a["compression"] for a in self.planner.records.row(0)["arrays"]})
                sig = "vol3d.chunk_crop_norm"
                if (
                    self._view_plan is not None
                    and self._view_plan.branches
                    and self._view_plan.branches[0] is not None
                ):
                    sig = self._view_plan.branches[0].signature[0]
                into = "shared memory" if self.workers > 0 else "pinned memory"
                worker = ["plan", f"fetch chunk bytes straight into {into} (no decompression, no gather)"]
                decode = (
                    "none (raw chunks)" if comps == ["none"] else f"nvcomp {'/'.join(comps)} into one device arena"
                )
                main = [h2d, f"decode stage {decode}", f"view stage FAST[{sig}.triton] (Triton chunk-table gather)"]
                note = (
                    "the CPU workers only read chunk bytes; the stream decompresses, crops, flips, normalizes"
                    + (" and patchifies" if sig == "vol3d.sparse_patches" else "")
                    + " in one Triton launch per array. A batch the kernel cannot take is built on the CPU instead."
                )
            elif self.codec_stage == "bytes":
                worker = ["plan", "fetch compressed bytes", "pack into contiguous uint8 tensor"]
                if self.decode_fast is not None and self.decode_fast.entry is not None:
                    if self.decode_fast.entry.prepare is not None:
                        worker.insert(2, "prepare decode (canvas geometry, per-MCU offsets)")
                main = [
                    h2d,
                    f"decode stage {dec}",
                    f"view stage {view}" if view != "reference" else "apply chain (cuda)",
                ]
                if self._split_hybrid is not None:
                    hy = self._split_hybrid
                    cpu_sel = _select_site1_decode(self.planner, "cpu", False)
                    cpu_dec = f"FAST[{cpu_sel.name}]" if cpu_sel is not None and cpu_sel.matched else "reference"
                    worker = [
                        "plan",
                        "fetch compressed bytes",
                        "cuda-routed batches: pack into contiguous uint8 tensor (decoded on the stream)",
                        f"cpu-routed batches: decode stage {cpu_dec} (cpu)"
                        + "".join(f" -> cpu-only op {_op_name(op)}" for op in (hy.prefix.ops if hy.prefix else ()))
                        + " -> pack decoded canvas (pinned)",
                    ]
                    main = [
                        h2d,
                        f"cuda-routed batches: decode stage {dec} -> view stage {view}",
                        f"cpu-routed batches: {_view_stage(hy.view_plan, _view_label(hy.view_fast, hy.branch_view_fast))}",
                    ]
                    note = "cpu_decode_offload: each batch takes one of the two routes; workers never touch CUDA"
            elif self.codec_stage == "hybrid":
                hy = self._hybrid
                assert hy is not None
                worker = ["plan", "fetch compressed bytes", f"decode stage {dec} (cpu)"]
                if hy.prefix is not None:
                    worker += [f"cpu-only op {_op_name(op)}" for op in hy.prefix.ops]
                worker.append("pack decoded canvas (pinned)")
                main = [h2d, _view_stage(hy.view_plan, view)]
                if hy.prefix is not None:
                    note = "a CPU-only op precedes GPU-capable ops, so workers decode and run it; the stream runs the rest"
                elif self.decode_split is not None:
                    note = "cpu_decode_offload=1.0: workers decode every batch; the stream runs the views"
                else:
                    why = None if self._cuda_decode is None else self._cuda_decode.fallback_reason
                    note = f"no CUDA decode stage matches this codec ({why}), so workers decode and the stream runs the views"
            else:
                worker = ["plan", "fetch compressed bytes", f"decode stage {dec} (cpu)"]
                worker.append(f"view stage {view} (cpu)" if view != "reference" else "apply chain (cpu)")
                worker.append("collate")
                if self.cuda:
                    main = [h2d]
                    chain_cpu = self.planner.chain is not None and any(n.cpu_only for n in walk(self.planner.chain))
                    why = None if self._cuda_decode is None else self._cuda_decode.fallback_reason
                    note = (
                        "the chain has a CPU-only op, so decode and the chain run in the CPU workers"
                        if chain_cpu
                        else f"no CUDA decode stage matches this codec ({why}), so decode runs in the CPU workers"
                    )
        return tuple(worker), tuple(main), note

    def explain(
        self,
        *,
        analyze: bool = False,
        batches: int = 1,
        emit_warnings: bool = False,
    ) -> LoaderExplainReport:
        """Explain this loader's execution plan; pass ``analyze=True`` for live byte, read, unit, and ms stats."""
        if self._dataset_spec is not None:
            mode = "storage"
            backend = repr(self._dataset_spec.dataset.storage)
            tf = self._dataset_spec.transform
            dct_scale = None
        else:
            assert self.planner is not None
            mode = "codec-plan"
            backend = getattr(self.planner.codec, "name", type(self.planner.codec).__name__)
            tf = self.planner.chain
            dct_scale = None if self.decode_fast is None else self.decode_fast.effective_dct_scale

        tf_report: ExplainReport | None = None
        if tf is not None and isinstance(tf, _V2_TRANSFORM_TYPES):
            raw_tf = tf.transform if isinstance(tf, CompiledPipeline) else tf
            if not (isinstance(raw_tf, Compose) and len(raw_tf) == 0):
                tf_report = explain_transform(raw_tf, emit_warnings=emit_warnings)

        stats: AnalyzeStats | None = None
        if analyze:
            stats = self._run_analyze(max(1, int(batches)))
            if stats.effective_dct_scale is not None:
                dct_scale = stats.effective_dct_scale

        worker_stages, main_stages, stage_note = self._stage_summary()
        return LoaderExplainReport(
            mode=mode,
            backend=backend,
            sampler=repr(self.sampler),
            batch_size=self.batch_size,
            workers=self.workers,
            reference=self.reference,
            transform_report=tf_report,
            analyze=stats,
            device=self.device,
            decode_fast=self.decode_fast,
            dct_scale=dct_scale,
            view_fast=self.view_fast,
            branch_view_fast=self.branch_view_fast,
            array_backend=self.array_backend,
            layout=self.layout,
            worker_stages=worker_stages,
            main_stages=main_stages,
            pin_memory=self.pin_memory,
            persistent_workers=self.persistent_workers,
            prefetch=self.prefetch,
            stage_note=stage_note,
            shm=self.shm_estimate(),
            source=_describe_source(self.source) if self._dataset_spec is None else None,
            video=self.video_report(),
            fallbacks=tuple(active_fallbacks().items()),
            tip=hint(self) if self._plan is not None else None,
            decode_split=None if self.decode_split is None else self.decode_split.describe(),
            cpu_decode_fast=None if self.decode_split is None else _select_site1_decode(self.planner, "cpu", False),
            gpu_decode_fast=None if self.decode_split is None else self._cuda_decode,
            offload_share=self.offload_share(),
            decoded=None if self.decode_split is None else self.decode_stats(),
        )

    def video_decoder(self) -> str:
        """The decoder a video loader uses: ``"gpu_h264"`` (Triton), ``"nvdec_pool"``, ``"cpu_pyav"``, or
        ``"reference"`` (the codec's own decode, e.g. ``reference=True`` or a JPEG store)."""
        used = self.decode_fast
        if self.codec_stage == "bytes" and self._cuda_decode is not None and self._cuda_decode.matched:
            used = self._cuda_decode
        names = {
            "video.h264_gpu_triton": "gpu_h264",
            "video.mp4_nvdec_pool": "nvdec_pool",
            "video.h264_cpu_av": "cpu_pyav",
            "video.mp4_cpu_av": "cpu_pyav",
        }
        return "reference" if used is None or used.entry is None else names.get(used.entry.name, used.entry.name)

    def video_report(self) -> tuple[str, ...]:
        """For a video store: ``video store`` (preset, profile, keyframe interval, crf), ``video decoder`` (``gpu_h264``
        Triton, ``nvdec_pool`` or ``cpu_pyav``), the reason and fix when the loader is on the CPU instead of the GPU
        decoder the store calls for, and a hint when clip starts are off the keyframes (each clip then decodes up to
        ``keyint - 1`` leading frames it drops)."""
        from ..codecs.nvdec import MAX_THREADS

        planner = self.planner
        if planner is None or not getattr(planner.codec, "lead_dims", 0):
            return ()
        name = planner.codec.name
        info = planner.records.static.get("video")
        lines = []
        if info is not None:
            lines.append(
                f"video store: preset={info['preset']!r}, profile={info['profile']} "
                f"({'CAVLC, no B-frames, slice index' if info['slice_index'] else 'CABAC, B-frames, no slice index'}), "
                f"keyint={info['keyint']}, crf={info['crf']}"
            )
        elif name == "video-jpeg":
            lines.append("video store: restart-coded JPEG frames")
        where = f"{self.workers} CPU worker(s)" if self.workers > 0 else "the main process"
        detail = {
            "gpu_h264": "gpu_h264 (Triton kernels on the GPU's SMs)",
            "nvdec_pool": f"nvdec_pool (up to {MAX_THREADS} threads, a CUDA stream and NVDEC decoder each)",
            "cpu_pyav": f"cpu_pyav (PyAV in {where})",
        }
        decoder = self.video_decoder()
        lines.append("video decoder: " + detail.get(decoder, "reference (the codec's own decode)"))
        wanted = self._cuda_decode
        if self.cuda and wanted is not None and not wanted.matched and wanted.fallback_reason:
            entry = lookup_fast(wanted.stage, wanted.codec, wanted.signature, wanted.device)
            fix = "" if entry is None else f"; fix: {unavailable_reason(entry)[1]}"
            lines.append(f"video decoder fallback: {wanted.fallback_reason}{fix}")
        windows = getattr(planner, "windows", None)
        keyint = int(planner.records.meta["keyint"][0]) if "keyint" in planner.records.meta else 1
        if windows is not None and keyint >= 16 and windows.grid % keyint:
            lines.append(
                f"video hint: clips start on any frame but the store has a keyframe every {keyint}, so each decodes up "
                f"to {keyint - 1} leading frames it drops; ClipWindows(..., align='keyframe') starts them on keyframes"
            )
        return tuple(lines)

    def _run_analyze(self, num_batches: int) -> AnalyzeStats:
        """Run ``num_batches`` batches through the real pipeline, timing each phase with a :class:`_Probe`."""
        eff = self._effective_batches()
        if eff is not None:
            num_batches = min(num_batches, eff)
        sync = None
        if normalize_device(self.device) == "cuda":
            import torch

            sync = torch.cuda.synchronize if torch.cuda.is_available() else None
        probe = _Probe(sync)
        tally = Counter()
        source_stats = getattr(self.source, "stats", None)
        remote_before = source_stats() if self._dataset_spec is None and callable(source_stats) else None

        t_all0 = time.perf_counter()
        for step in range(num_batches):
            b = self._start_batch + step
            if self._dataset_spec is not None:
                self._analyze_dataset_batch(replace(self._dataset_spec, cursor=self._cursor), b, probe, tally)
            else:
                self._analyze_codec_batch(b, probe, tally)
        total_s = time.perf_counter() - t_all0

        if self._dataset_spec is not None and self._dataset_spec.series is None:
            tally.update(
                bytes_read=probe.column_bytes,
                full_record_bytes=probe.column_bytes,
                read_calls=num_batches,
                decoded_units=tally["samples"],
                total_units=tally["samples"],
            )
        return AnalyzeStats(
            batches=num_batches,
            samples=tally["samples"],
            bytes_read=tally["bytes_read"],
            full_record_bytes=tally["full_record_bytes"],
            read_calls=tally["read_calls"],
            decoded_units=tally["decoded_units"],
            total_units=tally["total_units"],
            plan_ms=probe.ms("plan"),
            io_ms=probe.ms("io"),
            decode_ms=probe.ms("decode"),
            transform_ms=probe.ms("transform"),
            collate_ms=probe.ms("collate"),
            total_ms=total_s * 1000.0,
            effective_dct_scale=_format_dct_scales(probe.dct_scales),
            fast_decode_name=None if self.decode_fast is None else self.decode_fast.name,
            fast_view_name=None if self.view_fast is None else self.view_fast.name,
            cpu_batches=tally["cpu_batches"],
            gpu_batches=tally["gpu_batches"],
            remote=None if remote_before is None else self.source.stats() - remote_before,
        )

    def _analyze_dataset_batch(self, spec: _DatasetBatchSpec, b: int, probe: _Probe, tally: Counter) -> None:
        if spec.series is not None:
            from .series import finish_series_cpu, read_series_batch, stage_series

            sb = read_series_batch(spec, b)
            with probe.span("transform"):
                if spec.cuda is not None:
                    import torch

                    finish_dataset_staged(stage_series(spec, sb, b), spec, torch.device(self.device))
                else:
                    finish_series_cpu(spec, sb)
            n = len(sb.rows)
            tally.update(
                samples=n,
                decoded_units=n,
                total_units=n,
                bytes_read=sb.stats.bytes_read + sb.other_bytes,
                full_record_bytes=sb.stats.row_bytes + sb.other_bytes,
                read_calls=sb.stats.reads + bool(spec.series.others),
            )
            for phase, seconds in (("plan", sb.plan_s), ("io", sb.io_s), ("decode", sb.format_s)):
                probe.seconds[phase] += seconds
            return
        samples, rng = _read_dataset_samples(spec, b, probe)
        tally["samples"] += len(samples)
        if spec.cuda is None:
            build_samples_batch(samples, spec, rng, probe)
            return
        import torch

        with probe.span("transform"):
            staged = _stage_dataset_samples(samples, spec, rng)
        with probe.span("collate"):
            finish_dataset_staged(staged, spec, torch.device(self.device))

    def _analyze_codec_batch(self, b: int, probe: _Probe, tally: Counter) -> None:
        planner = self.planner
        assert planner is not None
        plan, buf, piece_start = fetch_batch_bytes(
            planner,
            self.source,
            self.batch_size,
            self.seed,
            b,
            epoch=self.epoch,
            reference=self.reference,
            drop_last=self.drop_last,
            cursor=self._cursor,
            reuse=getattr(planner.codec, "name", None) == "volume-chunks",
            mapped=not self.reference
            and self.fused_views
            and self.array_backend == "torch"
            and self.exec_device == "cpu",
            probe=probe,
        )
        rec = planner.records
        h_sizes = planner.codec.header_size(rec.meta, plan.record)
        for r_idx, h_sz in zip(plan.record.tolist(), h_sizes.tolist()):
            u0, u1 = int(rec.ragged_off[r_idx]), int(rec.ragged_off[r_idx + 1])
            tally["total_units"] += u1 - u0
            tally["full_record_bytes"] += int(h_sz) + int(rec.ragged[u0:u1].sum())
        tally.update(
            samples=len(plan),
            bytes_read=int(plan.reads.size.sum()) if len(plan.reads.size) else 0,
            read_calls=len(plan.reads.size),
            decoded_units=len(plan.units.ids),
        )
        split = self.decode_split
        on_cpu = split is not None and split.cpu(b, epoch=self.epoch, cursor=self._cursor)
        if split is not None:
            tally["cpu_batches" if on_cpu else "gpu_batches"] += 1
        if on_cpu and self._split_hybrid is not None:
            import torch

            hybrid = self._split_hybrid
            with probe.span("decode"):
                staged = stage_codec_hybrid(
                    planner,
                    self.source,
                    hybrid,
                    self.batch_size,
                    self.seed,
                    b,
                    self.key,
                    epoch=self.epoch,
                    cursor=self._cursor,
                    drop_last=self.drop_last,
                    pad_value=self.pad_value,
                    decode_fast=_select_site1_decode(planner, "cpu", False),
                    plan=plan,
                    fetched=(buf, piece_start),
                )
            with probe.span("transform"):
                self._finish_staged(staged, torch.device(self.device))
            return
        decode_batch_bytes(
            planner,
            plan,
            buf,
            piece_start,
            b,
            self.key,
            reference=self.reference,
            pad_value=self.pad_value,
            device=self.exec_device,
            decode_fast=self.decode_fast,
            view_plan=self._view_plan,
            backend=self.array_backend,
            layout=self.layout,
            fused_views=self.fused_views,
            probe=probe,
        )
