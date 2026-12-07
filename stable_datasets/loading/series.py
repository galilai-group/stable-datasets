"""The decode stage of a dataset loader over a ``Series`` column: read only the steps the transforms use.

A chain that starts with ``RandomCrop1D`` over a ``Series`` column needs ``length`` of a row's ``T`` steps, and a
``PatchMask1D`` after pointwise ops needs only its kept patches. The loader draws the whole chain's parameters first,
propagates the required ``Regions`` backward as the codec planner does, and reads those byte ranges from the column's
flat pack (:mod:`stable_datasets.storage.series_pack`) straight into the batch tensor. The crop has then been applied,
so the view-stage fused view runs on the rest of the chain, on the CPU workers or on the CUDA stream.

Rows are not read from Lance at all unless the loader selects other columns, and then only those columns.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from ..core.fallbacks import warn_once
from ..storage.series_pack import ReadStats, SeriesPack, series_pack
from ..transforms import Compose
from ..transforms.compiler import CompiledPipeline
from ..transforms.kernels.registry import normalize_device
from ..transforms.kernels.views import execute_view_fast_dict
from ..transforms.multiview import carry_unused, direct_multiview
from ..transforms.node import walk
from ..transforms.timeseries import RandomCrop1D
from ._rng import draw_params
from .stages import StagedBatch, check_worker_stage_cpu


@dataclass(frozen=True)
class SeriesSite1:
    """The Series column a loader reads by byte range: its pack, the leading ``RandomCrop1D`` the read applies, the
    rest of the chain as a view (``stage``; ``None`` when the crop is the whole chain) and the other columns
    the loader reads through ``Storage``."""

    column: str
    pack: SeriesPack
    crop: RandomCrop1D
    stage: Any
    others: tuple[str, ...]


@dataclass
class SeriesBatch:
    """One batch read at the decode stage: the window tensor, the view-stage parameters of the rest of the chain, the formatted
    other columns, and what the read cost."""

    rows: np.ndarray
    window: Any
    params: Any
    samples: list[dict[str, Any]]
    stats: ReadStats
    other_bytes: int
    plan_s: float
    io_s: float
    format_s: float


def plan_series_site1(
    dataset,
    transform: Any,
    compiled: CompiledPipeline | None,
    *,
    columns: tuple[str, ...] | None,
    device: str,
    backend: str,
    reference: bool,
    modality: str | None,
) -> SeriesSite1 | None:
    """The decode-stage range reader of ``transform`` over ``dataset``, or ``None`` when the loader reads rows through
    ``Storage`` as usual (not a leading ``RandomCrop1D`` over a ``Series`` column of a local Lance store, a chain
    with another source or a reference run, or a rest of the chain that no fused view matches)."""
    from ..core.features.series import Series
    from .engine import _cuda_stage_for

    if reference or backend != "torch" or compiled is None or transform is None:
        return None
    raw = transform.transform if isinstance(transform, CompiledPipeline) else transform
    if not isinstance(raw, Compose) or not len(raw) or getattr(raw, "record_params", False):
        return None
    crop = raw.ops[0]
    if not isinstance(crop, RandomCrop1D) or len(crop.sources) != 1 or crop.targets != crop.sources:
        return None
    column = crop.sources[0]
    if not isinstance(dataset.features.get(column), Series) or (columns is not None and column not in columns):
        return None
    if crop._time_axis_for(column) != 0 or any(n.cpu_only or tuple(n.sources) != (column,) for n in walk(raw)):
        return None
    if dataset._cache_dir is None or getattr(dataset._backend, "_dataset", None) is None:
        return None

    try:
        pack = series_pack(dataset, column)
    except (ValueError, OSError) as e:
        warn_once(
            f"series-pack:{column}",
            f"column {column!r} is read through Lance rows, not by byte range: {e}",
            fix="store every row of the column with one dtype and trailing shape, in a writable dataset directory",
        )
        return None
    if crop.pad_mode != "constant" and len(pack) and int(pack.index.columns["t"].min()) < crop.length:
        return None

    stage = None
    if len(raw) > 1:
        input_keys = list(dataset.features.keys()) if columns is None else list(columns)
        view_device = "cuda" if normalize_device(device) == "cuda" else "cpu"
        stage = _cuda_stage_for(
            raw, (crop,), tuple(raw.ops[1:]), device=view_device, input_keys=input_keys, modality=modality
        )
        if stage is None:
            return None
    others = tuple(k for k in (dataset.features if columns is None else columns) if k != column)
    return SeriesSite1(column, pack, crop, stage, others)


def _in_main_process_with_cuda() -> bool:
    return torch.utils.data.get_worker_info() is None and torch.cuda.is_available()


def read_series_batch(spec, b: int) -> SeriesBatch:
    """Batch ``b`` of a dataset loader with a :class:`SeriesSite1`: rows, parameters, byte ranges, window."""
    from ..transforms.kernels.timeseries import gathers_kept
    from .engine import _dataset_rows_and_rngs, _estimate_columns_bytes

    s: SeriesSite1 = spec.series
    ds = spec.dataset
    t0 = time.perf_counter()
    rows, rng = _dataset_rows_and_rngs(spec, b)
    records = np.asarray(spec.index.record, dtype=np.int64)[rows]
    physical = ds._indices[records] if ds._indices is not None else records
    shapes = {s.column: s.pack.lengths(physical)[:, None]}
    params = draw_params(rng, spec.compiled.draw, shapes)
    raw = spec.compiled.transform
    regions = raw.regions(params, shapes=shapes[s.column])
    boxes = None
    if regions.ndim == 1 and regions.kind == "sparse_patches":
        boxes = (regions.sample_ids(), regions.boxes[:, 0], regions.boxes[:, 1])
    t1 = time.perf_counter()

    # stage_series hands over only the kept patches of a masked chain: the window is a worker-local transient, so it
    # must not take shared or page-locked memory a quarter of whose bytes is all that crosses the process boundary
    transient = spec.cuda is not None and s.stage is not None and gathers_kept(s.stage.suffix.ops)
    window, stats = s.pack.read(
        physical,
        params[0]["start"],
        s.crop.length,
        boxes=boxes,
        pad_value=s.crop._pad_value_for(s.column),
        pin=spec.cuda is not None and _in_main_process_with_cuda() and not transient,
        share=spec.cuda is not None and boxes is None and not transient,
    )
    other_bytes = 0
    samples: list[dict[str, Any]] = [{} for _ in rows]
    t2 = time.perf_counter()
    if s.others:
        raw_cols = ds.storage.read_rows(ds, physical, s.others)
        t2 = time.perf_counter()
        other_bytes = _estimate_columns_bytes(raw_cols)
        samples = ds.storage.format_columns(ds, raw_cols, records.tolist(), columns=s.others)
    t3 = time.perf_counter()
    return SeriesBatch(rows, window, params[1:], samples, stats, other_bytes, t1 - t0, t2 - t1, t3 - t2)


def finish_series_cpu(spec, sb: SeriesBatch) -> dict[str, Any]:
    """The finished batch: the view of the rest of the chain on the window (CPU), the other columns collated."""
    from .engine import _collate_site2_extras, _finalize_batch_backend, _with_ragged_lengths

    s: SeriesSite1 = spec.series
    raw = spec.compiled.transform
    out: dict[str, Any] = {s.column: sb.window}
    if s.stage is not None:
        out = execute_view_fast_dict(
            out,
            s.stage.view_plan,
            sb.params,
            device="cpu",
            layout=spec.layout,
            keep_unused=getattr(s.stage.suffix, "keep_unused", True),
        )
        if out is None:
            raise RuntimeError("the view stage entry selected at loader construction is no longer available")
    carry_unused(
        out, _collate_site2_extras(sb.samples, raw, out, spec.ragged_keys, spec.pad_value), direct_multiview(raw)
    )
    _with_ragged_lengths(out, spec.ragged_keys)
    return _finalize_batch_backend(
        out, backend="torch", layout=spec.layout, modality=spec.modality, transform=spec.transform
    )


def stage_series(spec, sb: SeriesBatch, b: int) -> StagedBatch:
    """CPU-worker stage of a CUDA loader: the window and view-stage parameters for the main-process CUDA stream (or, for
    a chain that is only the crop, the finished batch). A chain that ends in a ``PatchMask`` sends only the kept
    patches (:func:`stable_datasets.transforms.kernels.timeseries.gather_kept`): the window's statistics are computed here, where the
    whole window already is, so a quarter of the bytes are handed over and copied to the device."""
    from ..transforms.kernels.timeseries import gather_kept
    from .engine import _collate_site2_extras, torch_default_convert

    s: SeriesSite1 = spec.series
    if s.stage is None:
        staged = StagedBatch("ready", batch=torch_default_convert(finish_series_cpu(spec, sb)))
    else:
        src, params = {s.column: sb.window}, sb.params
        extras = _collate_site2_extras(sb.samples, s.stage.suffix, src, spec.ragged_keys, spec.pad_value)
        kept = gather_kept(sb.window, s.stage.suffix.ops, params, pin=_in_main_process_with_cuda())
        if kept is not None:
            src[s.column], params = kept
        staged = StagedBatch("view", src=src, params=params, extras=extras)
    staged.index = b
    check_worker_stage_cpu(staged, stage="dataset batch")
    return staged
