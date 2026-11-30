"""Unified plan loader: batches of decoded, transformed multi-column samples with deterministic worker invariance.

Supports two execution surfaces through one ``PlanLoader`` class:

1. **Codec-plan mode** (``PlanLoader(planner, source, batch_size, ...)``): plans multi-box ``Regions``,
   deduplicates codec units (MCUs / chunks), coalesces byte ranges, fetches via any ``ByteSource``, decodes
   only the covered units, and applies transforms.
2. **Dataset / storage mode** (``PlanLoader.from_dataset(dataset, batch_size, ...)``, returned by
   ``ds.loader(...)`` and ``Storage.loader(...)``): reads multi-column batches through ``Storage``, compiles
   v2 dict transforms into integer slots, and collates uniform tensors, nested ``MultiView`` outputs, metadata,
   and ragged 1D sequences (with right-padding and ``<col>_lengths``).

Lossless speedups (partial multi-box decode, vectorized planner, slot compiler) are always active. Pass
``reference=True`` for debugging / equivalence checks (forces full-record decode and uncompiled reference
``apply``), and call ``loader.explain(analyze=True)`` for real byte/read/unit/ms profiling.
"""

from __future__ import annotations

import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from ..transforms import Compose, MultiView, Op, RandomApply, RandomChoice
from ..transforms._paths import get_path, has_path, spatial_shape_of
from ..transforms.compiler import CompiledPipeline, compile_pipeline
from ..transforms.explain import ExplainReport
from ..transforms.explain import explain as explain_transform
from .collate import collate_samples, collate_values
from .plan import Plan, Planner, _chain_apply, decode_sample, fetch, fetch_and_decode
from .sampling import EpochSampler, Sampler, SamplingIndex, coerce_sampler


_V2_TRANSFORM_TYPES = (Op, Compose, MultiView, RandomApply, RandomChoice, CompiledPipeline)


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

    def __str__(self) -> str:
        lines = [
            f"PlanLoader(mode={self.mode!r}, backend={self.backend!r}, batch_size={self.batch_size}, "
            f"workers={self.workers}, reference={self.reference})",
            f"  sampler: {self.sampler}",
        ]
        if self.transform_report is not None:
            for line in str(self.transform_report).splitlines():
                lines.append(f"  {line}")
        if self.analyze is not None:
            a = self.analyze
            lines.append(
                f"  analyze ({a.batches} batch(es), {a.samples} samples): "
                f"bytes_read={a.bytes_read:,}/{a.full_record_bytes:,} ({a.byte_ratio * 100:.1f}%), "
                f"reads={a.read_calls}, "
                f"units={a.decoded_units}/{a.total_units} ({a.unit_ratio * 100:.1f}%)"
            )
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
) -> tuple[Plan, int]:
    """Compute the ``Plan`` for batch ``b`` (respecting ``EpochSampler`` and ``reference``)."""
    sampler = planner.sampler
    if isinstance(sampler, EpochSampler):
        if sampler.epoch != epoch:
            sampler.set_epoch(epoch)
        rows = sampler.batch_rows(len(planner.index), batch_size, b, drop_last=drop_last)
        rng = _batch_rng(seed, epoch, b, use_epoch_in_seed=True)
        plan = planner.plan(rng, len(rows), rows=rows, full_decode=reference)
        return plan, len(rows)
    rng = _batch_rng(seed, epoch, b, use_epoch_in_seed=False)
    plan = planner.plan(rng, batch_size, full_decode=reference)
    return plan, len(plan)


def _collate_codec_outputs(xs: list[Any], plan: Plan, b: int, key: str, pad_value: float | int = 0) -> dict[str, Any]:
    import torch

    if not xs:
        out: dict[str, Any] = {key: [], "record": torch.empty(0, dtype=torch.int64), "batch": b}
    elif isinstance(xs[0], Mapping):
        out = collate_samples(xs, pad_value=pad_value)
        out["record"] = torch.from_numpy(plan.record.copy())
        out["batch"] = b
    else:
        out = {
            key: collate_values(xs, pad_value=pad_value),
            "record": torch.from_numpy(plan.record.copy()),
            "batch": b,
        }
    if plan.label is not None and "label" not in out:
        out["label"] = torch.as_tensor(np.asarray(plan.label))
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
) -> dict:
    """Build batch ``b`` from a codec ``Planner`` and ``ByteSource``."""
    plan, _ = _plan_for_batch(
        planner,
        batch_size,
        seed,
        b,
        epoch=epoch,
        reference=reference,
        drop_last=drop_last,
    )
    xs = fetch_and_decode(plan, planner, source)
    return _collate_codec_outputs(xs, plan, b, key, pad_value=pad_value)


def _shapes_for_samples(transform: Any, samples: Sequence[Mapping[str, Any]]) -> dict[str, np.ndarray]:
    """Infer ``(B, ndim)`` spatial shapes for every external source key across decoded sample dicts."""
    raw = transform.transform if isinstance(transform, CompiledPipeline) else transform
    ndim_by_key: dict[str, int] = {}

    def _visit(node: Any) -> None:
        if isinstance(node, Compose):
            for sub in node.ops:
                _visit(sub)
        elif isinstance(node, MultiView):
            for br in node.branches:
                _visit(br)
        elif isinstance(node, RandomApply):
            _visit(node.op)
        elif isinstance(node, RandomChoice):
            for sub in node.ops:
                _visit(sub)
        elif isinstance(node, Op):
            for src in node.sources:
                if src not in ndim_by_key and samples and has_path(samples[0], src):
                    ndim_by_key[src] = node._spatial_ndim(get_path(samples[0], src))

    _visit(raw)
    out: dict[str, np.ndarray] = {}
    for k, nd in ndim_by_key.items():
        out[k] = np.concatenate([spatial_shape_of(get_path(s, k), nd) for s in samples], axis=0)
    return out


def _draw_v2_params(transform: Any, rng: np.random.Generator, shapes: dict[str, np.ndarray]) -> Any:
    if isinstance(transform, CompiledPipeline):
        return transform.draw(rng, shapes)
    if isinstance(transform, Op):
        arr = shapes[transform.sources[0]] if transform.sources[0] in shapes else next(iter(shapes.values()))
        p = transform.draw(rng, arr)
        if isinstance(p, dict) and "_in" not in p:
            p["_in"] = arr
        return p
    return transform.draw(rng, shapes)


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
        shapes = _shapes_for_samples(transform, samples)
        if not reference and compiled is not None:
            params = compiled.draw(rng, shapes)
            return [compiled.execute_sample(samples[i], params, i) for i in range(len(samples))]
        raw = transform.transform if isinstance(transform, CompiledPipeline) else transform
        params = _draw_v2_params(raw, rng, shapes)
        if isinstance(raw, Op):
            return [raw.apply_sample(samples[i], params, i) for i in range(len(samples))]
        return [raw.apply(samples[i], params, i) for i in range(len(samples))]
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
class _DatasetBatchSpec:
    """Picklable specification for dataset-backed batch execution in ``PlanLoader`` and spawned workers."""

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
    pad_value: float | int = 0


def build_dataset_batch(spec: _DatasetBatchSpec, b: int) -> dict[str, Any]:
    """Build batch ``b`` from a dataset via its ``Storage`` read layer, slot compiler, and ragged collator."""
    ds = spec.dataset
    sampler = spec.sampler
    if isinstance(sampler, EpochSampler):
        if sampler.epoch != spec.epoch:
            sampler.set_epoch(spec.epoch)
        rows = sampler.batch_rows(len(spec.index), spec.batch_size, b, drop_last=spec.drop_last)
        rng = _batch_rng(spec.seed, spec.epoch, b, use_epoch_in_seed=True)
    else:
        rng = _batch_rng(spec.seed, spec.epoch, b, use_epoch_in_seed=True)
        rows = sampler.draw(rng, spec.index, spec.batch_size)

    records = np.asarray(spec.index.record, dtype=np.int64)[rows]
    logical_indices = records.tolist()
    physical = ds._indices[records] if ds._indices is not None else records

    raw_cols = ds.storage.read_rows(ds, physical)
    samples = ds.storage.format_columns(ds, raw_cols, logical_indices, columns=spec.columns)
    samples = _apply_dataset_transform(samples, spec.transform, spec.compiled, rng, reference=spec.reference)
    return collate_samples(samples, ragged_keys=spec.ragged_keys, pad_value=spec.pad_value)


def _detect_ragged_keys(features, columns: Sequence[str] | None) -> tuple[str, ...]:
    from ..features.audio import Audio
    from ..features.series import Series

    active = list(features.keys()) if columns is None else list(columns)
    return tuple(k for k in active if isinstance(features.get(k), (Series, Audio)))


class PlanLoader:
    """Unified batch loader for both codec-indexed ``Planner``/``ByteSource`` stores and ``Storage``-backed datasets.

    Lossless optimizations (selective multi-box ``Regions`` decode, vectorized planner, slot compiler) are always on.
    Use ``reference=True`` for debugging / reference equivalence tests and ``explain(analyze=True)`` for real
    byte/read/unit/ms profiling.
    """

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
        pin_memory: bool = False,
        key: str = "image",
        reference: bool = False,
        drop_last: bool = False,
        pad_value: float | int = 0,
        _dataset_spec: _DatasetBatchSpec | None = None,
    ):
        if int(batch_size) <= 0:
            raise ValueError(f"batch_size must be positive, got {batch_size}")
        if _dataset_spec is None and planner is None:
            raise ValueError("PlanLoader requires either a Planner or PlanLoader.from_dataset(...)")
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
        self.pin_memory = bool(pin_memory)
        self.reference = bool(reference)
        self.drop_last = bool(drop_last)
        self.pad_value = pad_value
        self._dataset_spec = _dataset_spec

    @classmethod
    def from_dataset(
        cls,
        dataset,
        batch_size: int,
        *,
        transforms: Any = None,
        sampler: Sampler | str | None = None,
        shuffle: bool = False,
        seed: int = 0,
        epoch: int = 0,
        batches: int | None = None,
        start: int = 0,
        workers: int = 0,
        prefetch: int = 2,
        pin_memory: bool = False,
        rank: int | None = None,
        world_size: int | None = None,
        drop_last: bool = False,
        columns: Sequence[str] | None = None,
        reference: bool = False,
        pad_value: float | int = 0,
        index: SamplingIndex | None = None,
    ) -> PlanLoader:
        """Create a unified ``PlanLoader`` over any :class:`StableDataset` through its ``Storage``."""
        active_transform = dataset._transform if transforms is None else transforms
        # Prepare a torch-formatted view with transform detached so PlanLoader runs transforms once via slot compiler.
        base_ds = dataset._shallow_copy(_format_type="torch", _transform=None)

        col_tuple: tuple[str, ...] | None = None
        if columns is not None:
            col_list = list(columns)
            missing = [c for c in col_list if c not in base_ds.features]
            if missing:
                raise KeyError(f"Unknown columns {missing!r}; available: {list(base_ds.features.keys())}")
            col_tuple = tuple(col_list)

        input_keys = list(base_ds.features.keys()) if col_tuple is None else list(col_tuple)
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
                    compiled = compile_pipeline(raw_tf, input_keys=input_keys, warn_fusion_breaks=False)

        sampling_index = index if index is not None else SamplingIndex.whole(len(base_ds))
        resolved_sampler = coerce_sampler(
            sampler,
            num_samples=len(sampling_index),
            shuffle=shuffle,
            seed=seed,
            epoch=epoch,
            rank=rank,
            world_size=world_size,
            drop_last=drop_last,
        )
        if isinstance(resolved_sampler, EpochSampler):
            resolved_sampler.set_epoch(epoch)
        ragged_keys = _detect_ragged_keys(base_ds.features, col_tuple)

        spec = _DatasetBatchSpec(
            dataset=base_ds,
            index=sampling_index,
            sampler=resolved_sampler,
            transform=active_transform,
            compiled=compiled,
            columns=col_tuple,
            ragged_keys=ragged_keys,
            batch_size=int(batch_size),
            seed=int(seed),
            epoch=int(epoch),
            reference=bool(reference),
            drop_last=bool(drop_last),
            pad_value=pad_value,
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
            reference=reference,
            drop_last=drop_last,
            pad_value=pad_value,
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
        """Set the epoch for deterministic ``(seed, epoch)`` shuffling without retaining past epochs."""
        self.epoch = int(epoch)
        if self._dataset_spec is not None:
            if isinstance(self._dataset_spec.sampler, EpochSampler):
                self._dataset_spec.sampler.set_epoch(self.epoch)
            self._dataset_spec = _DatasetBatchSpec(
                dataset=self._dataset_spec.dataset,
                index=self._dataset_spec.index,
                sampler=self._dataset_spec.sampler,
                transform=self._dataset_spec.transform,
                compiled=self._dataset_spec.compiled,
                columns=self._dataset_spec.columns,
                ragged_keys=self._dataset_spec.ragged_keys,
                batch_size=self._dataset_spec.batch_size,
                seed=self._dataset_spec.seed,
                epoch=self.epoch,
                reference=self._dataset_spec.reference,
                drop_last=self._dataset_spec.drop_last,
                pad_value=self._dataset_spec.pad_value,
            )
        elif self.planner is not None and isinstance(self.planner.sampler, EpochSampler):
            self.planner.sampler.set_epoch(self.epoch)

    def _effective_batches(self) -> int | None:
        if self.batches is not None:
            return self.batches
        sampler = self.sampler
        if isinstance(sampler, EpochSampler):
            n = len(self._dataset_spec.index) if self._dataset_spec is not None else len(self.planner.index)  # type: ignore[union-attr]
            total = sampler.num_batches(n, self.batch_size, drop_last=self.drop_last)
            return max(0, total - self.start)
        return None

    def __len__(self) -> int:
        n = self._effective_batches()
        if n is None:
            raise TypeError("an endless PlanLoader has no length")
        return n

    def __iter__(self):
        import torch

        n_batches = self._effective_batches()
        stop = None if n_batches is None else self.start + n_batches
        from ._batches import DatasetPlanBatches, PlanBatches

        if self._dataset_spec is not None:
            data = DatasetPlanBatches(self._dataset_spec, self.start, stop)
        else:
            data = PlanBatches(
                self.planner,
                self.source,
                self.batch_size,
                self.seed,
                self.epoch,
                self.start,
                stop,
                self.key,
                self.reference,
                self.drop_last,
                self.pad_value,
            )
        kw: dict[str, Any] = {}
        if self.workers > 0:
            kw = {"multiprocessing_context": "spawn", "prefetch_factor": self.prefetch, "persistent_workers": False}
        loader = torch.utils.data.DataLoader(
            data, batch_size=None, num_workers=self.workers, pin_memory=self.pin_memory, **kw
        )
        yield from loader

    def explain(
        self,
        *,
        analyze: bool = False,
        batches: int = 1,
        input_shape: Sequence[int] | None = None,
        emit_warnings: bool = False,
    ) -> LoaderExplainReport:
        """Explain this loader's execution plan; pass ``analyze=True`` for live byte, read, unit, and ms stats."""
        if self._dataset_spec is not None:
            mode = "storage"
            backend = repr(self._dataset_spec.dataset.storage)
            tf = self._dataset_spec.transform
        else:
            assert self.planner is not None
            mode = "codec-plan"
            backend = getattr(self.planner.codec, "name", type(self.planner.codec).__name__)
            tf = self.planner.chain

        tf_report: ExplainReport | None = None
        if tf is not None and isinstance(tf, _V2_TRANSFORM_TYPES):
            raw_tf = tf.transform if isinstance(tf, CompiledPipeline) else tf
            if not (isinstance(raw_tf, Compose) and len(raw_tf) == 0):
                tf_report = explain_transform(raw_tf, input_shape=input_shape, emit_warnings=emit_warnings)

        stats: AnalyzeStats | None = None
        if analyze:
            stats = self._run_analyze(max(1, int(batches)))

        return LoaderExplainReport(
            mode=mode,
            backend=backend,
            sampler=repr(self.sampler),
            batch_size=self.batch_size,
            workers=self.workers,
            reference=self.reference,
            transform_report=tf_report,
            analyze=stats,
        )

    def _run_analyze(self, num_batches: int) -> AnalyzeStats:
        eff = self._effective_batches()
        if eff is not None:
            num_batches = min(num_batches, eff)

        total_samples = 0
        bytes_read = 0
        full_record_bytes = 0
        read_calls = 0
        decoded_units = 0
        total_units = 0
        plan_s = io_s = decode_s = tf_s = collate_s = 0.0

        t_all0 = time.perf_counter()
        if self._dataset_spec is not None:
            spec = self._dataset_spec
            ds = spec.dataset
            for step in range(num_batches):
                b = self.start + step
                t0 = time.perf_counter()
                sampler = spec.sampler
                if isinstance(sampler, EpochSampler):
                    if sampler.epoch != spec.epoch:
                        sampler.set_epoch(spec.epoch)
                    rows = sampler.batch_rows(len(spec.index), spec.batch_size, b, drop_last=spec.drop_last)
                    rng = _batch_rng(spec.seed, spec.epoch, b, use_epoch_in_seed=True)
                else:
                    rng = _batch_rng(spec.seed, spec.epoch, b, use_epoch_in_seed=True)
                    rows = sampler.draw(rng, spec.index, spec.batch_size)
                records = np.asarray(spec.index.record, dtype=np.int64)[rows]
                logical_indices = records.tolist()
                physical = ds._indices[records] if ds._indices is not None else records
                t1 = time.perf_counter()

                raw_cols = ds.storage.read_rows(ds, physical)
                t2 = time.perf_counter()

                col_bytes = _estimate_columns_bytes(raw_cols)
                bytes_read += col_bytes
                full_record_bytes += col_bytes
                read_calls += 1
                decoded_units += len(logical_indices)
                total_units += len(logical_indices)

                samples = ds.storage.format_columns(ds, raw_cols, logical_indices, columns=spec.columns)
                t3 = time.perf_counter()

                samples = _apply_dataset_transform(
                    samples, spec.transform, spec.compiled, rng, reference=spec.reference
                )
                t4 = time.perf_counter()

                collate_samples(samples, ragged_keys=spec.ragged_keys, pad_value=spec.pad_value)
                t5 = time.perf_counter()

                total_samples += len(samples)
                plan_s += t1 - t0
                io_s += t2 - t1
                decode_s += t3 - t2
                tf_s += t4 - t3
                collate_s += t5 - t4
        else:
            assert self.planner is not None
            planner = self.planner
            rec = planner.records
            codec = planner.codec
            for step in range(num_batches):
                b = self.start + step
                t0 = time.perf_counter()
                plan, _ = _plan_for_batch(
                    planner,
                    self.batch_size,
                    self.seed,
                    b,
                    epoch=self.epoch,
                    reference=self.reference,
                    drop_last=self.drop_last,
                )
                t1 = time.perf_counter()

                buf, piece_start = fetch(plan, self.source)
                t2 = time.perf_counter()

                bytes_read += int(plan.reads.size.sum()) if len(plan.reads.size) else 0
                read_calls += int(len(plan.reads.size))
                decoded_units += int(len(plan.units.ids))

                h_sizes = codec.header_size(rec.meta, plan.record)
                for r_idx, h_sz in zip(plan.record.tolist(), h_sizes.tolist()):
                    u0 = int(rec.ragged_off[r_idx])
                    u1 = int(rec.ragged_off[r_idx + 1])
                    total_units += u1 - u0
                    full_record_bytes += int(h_sz) + int(rec.ragged[u0:u1].sum())

                decoded = [decode_sample(plan, planner, buf, piece_start, i) for i in range(len(plan))]
                t3 = time.perf_counter()

                origin = plan.origin
                xs = [_chain_apply(planner.chain, decoded[i], plan.params, i, origin[i]) for i in range(len(plan))]
                t4 = time.perf_counter()

                _collate_codec_outputs(xs, plan, b, self.key, pad_value=self.pad_value)
                t5 = time.perf_counter()

                total_samples += len(plan)
                plan_s += t1 - t0
                io_s += t2 - t1
                decode_s += t3 - t2
                tf_s += t4 - t3
                collate_s += t5 - t4

        total_s = time.perf_counter() - t_all0
        return AnalyzeStats(
            batches=num_batches,
            samples=total_samples,
            bytes_read=bytes_read,
            full_record_bytes=full_record_bytes,
            read_calls=read_calls,
            decoded_units=decoded_units,
            total_units=total_units,
            plan_ms=plan_s * 1000.0,
            io_ms=io_s * 1000.0,
            decode_ms=decode_s * 1000.0,
            transform_ms=tf_s * 1000.0,
            collate_ms=collate_s * 1000.0,
            total_ms=total_s * 1000.0,
        )
