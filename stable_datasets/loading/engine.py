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
from typing import Any, Literal

import numpy as np

from ..fast.jax._core import resolve_backend_layout
from ..fast.registry import FastSelection, decode_signature, normalize_device, select_fast
from ..fast.views import execute_view_fast_canvas, execute_view_fast_dict, select_view_fast
from ..transforms import Compose, MultiView, Op, RandomApply, RandomChoice
from ..transforms._custom_ops import custom_ops_reference
from ..transforms._paths import get_path, has_path, spatial_shape_of
from ..transforms.compiler import CompiledPipeline, compile_pipeline
from ..transforms.explain import ExplainReport, emit_fusion_break_warnings
from ..transforms.explain import explain as explain_transform
from .collate import collate_samples, collate_values
from .plan import Plan, Planner, _chain_apply, decode_plan_canvas, fetch
from .sampling import EpochSampler, Sampler, SamplingIndex, coerce_sampler


_V2_TRANSFORM_TYPES = (Op, Compose, MultiView, RandomApply, RandomChoice, CompiledPipeline)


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
        cname = str(getattr(planner.codec, "name", "")).lower()
        if "jpeg" in cname or "image" in cname or "png" in cname:
            return "img2d"
        if "mp4" in cname or "video" in cname or "h264" in cname or "hevc" in cname:
            return "video"
        return None
    if dataset is not None and transform is not None and hasattr(dataset, "features"):
        from ..features.image import Image
        from ..features.video import Video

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

    @property
    def byte_ratio(self) -> float:
        return self.bytes_read / self.full_record_bytes if self.full_record_bytes > 0 else 1.0

    @property
    def unit_ratio(self) -> float:
        return self.decoded_units / self.total_units if self.total_units > 0 else 1.0

    @property
    def pread_calls(self) -> int:
        return self.read_calls

    @property
    def decoded_mcus(self) -> int:
        return self.decoded_units

    @property
    def total_mcus(self) -> int:
        return self.total_units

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

    def __str__(self) -> str:
        lines = [
            f"PlanLoader(mode={self.mode!r}, backend={self.backend!r}, array_backend={self.array_backend!r}, "
            f"layout={self.layout!r}, device={self.device!r}, "
            f"batch_size={self.batch_size}, workers={self.workers}, reference={self.reference})",
            f"  sampler: {self.sampler}",
        ]
        if self.decode_fast is not None:
            lines.append(f"  site-1 decode: {self.decode_fast.summary()}")
        if self.view_fast is not None:
            lines.append(f"  site-2 view: {self.view_fast.summary()}")
        if len(self.branch_view_fast) > 1:
            for b_name, b_sel in self.branch_view_fast:
                lines.append(f"  site-2 view[{b_name}]: {b_sel.summary()}")
        if self.transform_report is not None:
            for line in str(self.transform_report).splitlines():
                lines.append(f"  {line}")
        if self.analyze is not None:
            a = self.analyze
            dct_part = f", dct_scale={a.effective_dct_scale}" if a.effective_dct_scale is not None else ""
            unit_label = "mcus" if self.backend == "jpeg-restart" else "units"
            lines.append(
                f"  analyze ({a.batches} batch(es), {a.samples} samples{dct_part}): "
                f"bytes_read={a.bytes_read:,}/{a.full_record_bytes:,} ({a.byte_ratio * 100:.1f}%), "
                f"pread_calls={a.pread_calls}, "
                f"{unit_label}={a.decoded_units}/{a.total_units} ({a.unit_ratio * 100:.1f}%)"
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


def _unflat_patch_keys_for_transform(transform: Any) -> set[str]:
    from ..transforms.ops import PatchMask

    if transform is None:
        return set()
    raw = transform.transform if isinstance(transform, CompiledPipeline) else transform
    out: set[str] = set()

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
        elif isinstance(node, PatchMask) and not node.flatten:
            out.update(node.targets)

    _visit(raw)
    return out


def _finalize_batch_backend(
    batch: dict[str, Any],
    *,
    backend: str,
    layout: str,
    modality: str | None = None,
    transform: Any = None,
) -> dict[str, Any]:
    unflat = _unflat_patch_keys_for_transform(transform)
    if backend == "jax":
        from ..fast.jax import convert_batch_to_jax_layout

        return convert_batch_to_jax_layout(batch, layout, modality=modality, unflat_patch_keys=unflat)
    if layout == "NCHW" or modality in ("audio", "ts1d", "text"):
        return batch
    import torch

    def _tx(node: Any, key_name: str | None = None) -> Any:
        if isinstance(node, Mapping):
            return {k: (v if k == "_params" else _tx(v, k)) for k, v in node.items()}
        if isinstance(node, list):
            return [_tx(item, key_name) for item in node]
        if isinstance(node, torch.Tensor):
            if key_name in unflat:
                if node.ndim == 5:
                    return node.permute(0, 1, 3, 4, 2)
                if node.ndim == 6:
                    return node.permute(0, 1, 2, 4, 5, 3)
            elif modality == "vol3d" and node.ndim == 5:
                return node.permute(0, 2, 3, 4, 1)
            elif modality == "video" and node.ndim == 5:
                return node.permute(0, 1, 3, 4, 2)
            elif node.ndim == 4:
                return node.permute(0, 2, 3, 1)
        return node

    return _tx(batch)


def _block_jax(obj: Any) -> None:
    """Wait for any asynchronously dispatched ``jax.Array`` leaves (accurate ``explain(analyze=True)`` timings)."""
    from ..fast.jax import is_jax_array

    if is_jax_array(obj):
        obj.block_until_ready()
    elif isinstance(obj, Mapping):
        for v in obj.values():
            _block_jax(v)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            _block_jax(v)


def _wrap_codec_fast_output(
    fast_res: Any,
    plan: Plan,
    b: int,
    key: str,
    *,
    backend: str = "torch",
) -> dict[str, Any]:
    if backend == "jax":
        from ..fast.jax import to_jax_array, to_jax_batch

        if isinstance(fast_res, Mapping):
            out: dict[str, Any] = to_jax_batch(dict(fast_res))
        else:
            out = {key: to_jax_batch(fast_res)}
        out["record"] = to_jax_array(plan.record.copy())
        out["batch"] = b
        if plan.label is not None and "label" not in out:
            out["label"] = to_jax_array(np.asarray(plan.label))
        return out

    import torch

    if isinstance(fast_res, Mapping):
        out = dict(fast_res)
    else:
        out = {key: fast_res}
    out["record"] = torch.from_numpy(plan.record.copy())
    out["batch"] = b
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
    device: str = "cpu",
    decode_fast: FastSelection | None = None,
    view_fast: FastSelection | None = None,
    view_plan: Any = None,
    backend: Literal["torch", "jax"] = "torch",
    layout: Literal["NCHW", "NHWC"] | None = None,
) -> dict:
    """Build batch ``b`` from a codec ``Planner`` and ``ByteSource``."""
    eff_backend, eff_layout = resolve_backend_layout(backend, layout)
    if eff_backend == "jax":
        from ..fast.jax import require_jax

        require_jax()

    plan, _ = _plan_for_batch(
        planner,
        batch_size,
        seed,
        b,
        epoch=epoch,
        reference=reference,
        drop_last=drop_last,
    )
    sel = decode_fast if decode_fast is not None else _select_site1_decode(planner, device, reference)
    mod = _infer_loader_modality(planner, None, planner.chain)
    view_dev = "jax" if eff_backend == "jax" else device
    if view_plan is None and not reference and planner.chain is not None:
        view_fast, _, view_plan = _select_site2_view(planner.chain, view_dev, reference, modality=mod)

    buf, piece_start = fetch(plan, source)
    canvas, decoded, eff_params, eff_origin, _ = decode_plan_canvas(
        plan, planner, buf, piece_start, decode_fast=sel, device=device
    )

    if canvas is not None and not reference and view_plan is not None and view_plan.matched_all:
        if eff_backend == "jax":
            from ..fast.jax import execute_view_fast_jax_canvas

            fast_res = execute_view_fast_jax_canvas(
                canvas,
                view_plan,
                eff_params,
                base_boxes=plan.base,
                layout=eff_layout,
                reference=reference,
            )
            if fast_res is not None:
                return _wrap_codec_fast_output(fast_res, plan, b, key, backend="jax")
        else:
            fast_res = execute_view_fast_canvas(
                canvas,
                view_plan,
                eff_params,
                base_boxes=plan.base,
                device=device,
                reference=reference,
            )
            if fast_res is not None:
                wrapped = _wrap_codec_fast_output(fast_res, plan, b, key, backend="torch")
                return _finalize_batch_backend(
                    wrapped, backend="torch", layout=eff_layout, modality=mod, transform=planner.chain
                )

    if decoded is None:
        assert canvas is not None
        decoded = [canvas.slice_sample(i) for i in range(len(plan))]
    with custom_ops_reference(reference):
        xs = [_chain_apply(planner.chain, decoded[i], eff_params, i, eff_origin[i]) for i in range(len(plan))]
    collated = _collate_codec_outputs(xs, plan, b, key, pad_value=pad_value)
    return _finalize_batch_backend(
        collated, backend=eff_backend, layout=eff_layout, modality=mod, transform=planner.chain
    )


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
        with custom_ops_reference(reference):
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
    device: str = "cpu"
    view_plan: Any = None
    backend: str = "torch"
    layout: str = "NCHW"
    modality: str | None = None


def _try_dataset_site2_batch(
    samples: list[dict[str, Any]],
    spec: _DatasetBatchSpec,
    rng: np.random.Generator,
) -> tuple[dict[str, Any] | None, Any | None]:
    """Fast Site-2 batch path for storage-backed datasets when all source tensors in the batch have uniform shapes.

    Returns ``(batch_or_none, drawn_params_or_none)`` so a fallback never double-consumes ``rng``.
    """
    import torch

    if (
        spec.reference
        or not samples
        or spec.view_plan is None
        or not spec.view_plan.matched_all
        or spec.transform is None
    ):
        return None, None
    raw = spec.transform.transform if isinstance(spec.transform, CompiledPipeline) else spec.transform
    if getattr(raw, "record_params", False):
        return None, None
    sources = tuple(getattr(raw, "sources", ()))
    if not sources:
        return None, None

    # Verify all source values across the batch are uniform-shape torch Tensors
    stacked_src: dict[str, torch.Tensor] = {}
    for src in sources:
        vals = [get_path(s, src) for s in samples]
        first = vals[0]
        if not isinstance(first, torch.Tensor) or first.ndim not in (3, 4):
            if not (
                isinstance(first, torch.Tensor)
                and first.ndim == 2
                and spec.view_plan.signature == ("img2d.paired_spatial",)
            ):
                return None, None
        shape0 = first.shape
        dtype0 = first.dtype
        if not all(isinstance(v, torch.Tensor) and v.shape == shape0 and v.dtype == dtype0 for v in vals[1:]):
            return None, None
        stacked_src[src] = torch.stack(vals, dim=0)

    shapes = _shapes_for_samples(spec.transform, samples)
    params = spec.compiled.draw(rng, shapes) if spec.compiled is not None else _draw_v2_params(raw, rng, shapes)

    from ..transforms._paths import set_path

    src_batch: dict[str, Any] = {}
    for src, tensor in stacked_src.items():
        src_batch = set_path(src_batch, src, tensor)

    if spec.backend == "jax":
        from ..fast.jax import execute_view_fast_jax_dict

        fast_out = execute_view_fast_jax_dict(
            src_batch,
            spec.view_plan,
            params,
            layout=spec.layout,
            reference=False,
            keep_unused=getattr(raw, "keep_unused", True),
        )
    else:
        fast_out = execute_view_fast_dict(
            src_batch,
            spec.view_plan,
            params,
            device=spec.device,
            reference=False,
            keep_unused=getattr(raw, "keep_unused", True),
        )
    if fast_out is None:
        return None, params

    # Collate non-consumed passthrough columns (labels, metadata, ragged audio/series, etc.)
    keep_unused = getattr(raw, "keep_unused", True)
    consumed_roots = {s.split(".", 1)[0] for s in sources}
    is_mv = isinstance(raw, MultiView) or (
        isinstance(raw, Compose) and any(isinstance(sub, MultiView) for sub in raw.ops)
    )
    extra_keys = [
        k
        for k in samples[0].keys()
        if k not in fast_out and k != "_params" and not (is_mv and k in consumed_roots) and keep_unused
    ]
    if extra_keys:
        extra_samples = [{k: s[k] for k in extra_keys} for s in samples]
        extra_ragged = tuple(k for k in spec.ragged_keys if k in extra_keys)
        extra_collated = collate_samples(extra_samples, ragged_keys=extra_ragged, pad_value=spec.pad_value)
        for k, v in extra_collated.items():
            if k not in fast_out:
                fast_out[k] = v
    if spec.backend == "jax":
        extras_only = {k: v for k, v in fast_out.items() if not _is_jax_value(v)}
        if extras_only:
            from ..fast.jax import to_jax_batch

            for k, v in extras_only.items():
                fast_out[k] = to_jax_batch(v)
    else:
        fast_out = _finalize_batch_backend(
            fast_out, backend="torch", layout=spec.layout, modality=spec.modality, transform=spec.transform
        )
    return fast_out, params


def _is_jax_value(v: Any) -> bool:
    from ..fast.jax import is_jax_array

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


def build_dataset_batch(spec: _DatasetBatchSpec, b: int) -> dict[str, Any]:
    """Build batch ``b`` from a dataset via its ``Storage`` read layer, slot compiler, Site-2 FAST, and collator."""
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
    fast_batch, pre_params = _try_dataset_site2_batch(samples, spec, rng)
    if fast_batch is not None:
        return fast_batch
    if pre_params is not None:
        samples = _apply_dataset_transform_with_params(
            samples, spec.transform, spec.compiled, pre_params, reference=spec.reference
        )
    else:
        samples = _apply_dataset_transform(samples, spec.transform, spec.compiled, rng, reference=spec.reference)
    collated = collate_samples(samples, ragged_keys=spec.ragged_keys, pad_value=spec.pad_value)
    return _finalize_batch_backend(
        collated, backend=spec.backend, layout=spec.layout, modality=spec.modality, transform=spec.transform
    )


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
        device: str = "cpu",
        backend: Literal["torch", "jax"] = "torch",
        layout: Literal["NCHW", "NHWC"] | None = None,
        warn_fusion_breaks: bool = True,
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
            from ..fast.jax import require_jax

            require_jax()
            pin_memory = False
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
        self.device = str(device)
        self._dataset_spec = _dataset_spec
        self.decode_fast: FastSelection | None = _select_site1_decode(self.planner, self.device, self.reference)
        tf_for_view = (
            _dataset_spec.transform if _dataset_spec is not None else (None if planner is None else planner.chain)
        )
        self.warn_fusion_breaks = bool(warn_fusion_breaks)
        if self.warn_fusion_breaks and isinstance(tf_for_view, _V2_TRANSFORM_TYPES):
            emit_fusion_break_warnings(tf_for_view, stacklevel=3)
        mod_for_view = _infer_loader_modality(
            self.planner,
            None if _dataset_spec is None else _dataset_spec.dataset,
            tf_for_view,
        )
        self.view_fast: FastSelection | None
        self.branch_view_fast: tuple[tuple[str, FastSelection], ...]
        view_device = "jax" if self.array_backend == "jax" else self.device
        self.view_fast, self.branch_view_fast, self._view_plan = _select_site2_view(
            tf_for_view, view_device, self.reference, modality=mod_for_view
        )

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
        backend: Literal["torch", "jax"] = "torch",
        layout: Literal["NCHW", "NHWC"] | None = None,
        warn_fusion_breaks: bool = True,
    ) -> PlanLoader:
        """Create a unified ``PlanLoader`` over any :class:`StableDataset` through its ``Storage``.

        ``backend="jax"`` yields ``jax.Array`` batches (``layout`` defaults to ``"NHWC"``); ``"torch"`` yields
        ``torch.Tensor`` batches (``layout`` defaults to ``"NCHW"``). ``jax`` is optional: requesting it without
        ``jax`` installed raises a clear ``ImportError``.

        Plain callables in ``transforms`` that no translator lowers into a native op break fusion and emit one
        ``FusionBreakWarning`` per pipeline; pass ``warn_fusion_breaks=False`` to silence it.
        """
        eff_backend, eff_layout = resolve_backend_layout(backend, layout)
        if eff_backend == "jax":
            from ..fast.jax import require_jax

            require_jax()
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
                    compiled = compile_pipeline(raw_tf, input_keys=input_keys, warn_fusion_breaks=warn_fusion_breaks)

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
        mod_for_view = _infer_loader_modality(None, base_ds, active_transform)
        _, _, view_plan = _select_site2_view(
            active_transform, "jax" if eff_backend == "jax" else "cpu", bool(reference), modality=mod_for_view
        )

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
            device="cpu",
            view_plan=view_plan,
            backend=eff_backend,
            layout=eff_layout,
            modality=mod_for_view,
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
                device=self._dataset_spec.device,
                view_plan=self._dataset_spec.view_plan,
                backend=self._dataset_spec.backend,
                layout=self._dataset_spec.layout,
                modality=self._dataset_spec.modality,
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
                self.device,
                self.array_backend,
                self.layout,
            )
        kw: dict[str, Any] = {}
        if self.workers > 0:
            kw = {"multiprocessing_context": "spawn", "prefetch_factor": self.prefetch, "persistent_workers": False}
        loader = torch.utils.data.DataLoader(
            data, batch_size=None, num_workers=self.workers, pin_memory=self.pin_memory, **kw
        )
        if self.array_backend == "jax" and self.workers > 0:
            # Workers cross IPC as NumPy/torch (never pickling jax.Arrays); re-wrap as jax.Array here.
            from ..fast.jax import to_jax_batch

            for batch in loader:
                yield to_jax_batch(batch)
            return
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
                tf_report = explain_transform(raw_tf, input_shape=input_shape, emit_warnings=emit_warnings)

        stats: AnalyzeStats | None = None
        if analyze:
            stats = self._run_analyze(max(1, int(batches)))
            if stats.effective_dct_scale is not None:
                dct_scale = stats.effective_dct_scale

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
        observed_dct_scales: set[int] = set()
        use_cuda_sync = normalize_device(self.device) == "cuda"
        if use_cuda_sync:
            import torch

            use_cuda_sync = bool(torch.cuda.is_available())

        def _sync() -> None:
            if use_cuda_sync:
                import torch

                torch.cuda.synchronize()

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

                fast_batch, pre_params = _try_dataset_site2_batch(samples, spec, rng)
                if fast_batch is not None:
                    _block_jax(fast_batch)
                    t4 = time.perf_counter()
                    t5 = t4
                else:
                    if pre_params is not None:
                        samples = _apply_dataset_transform_with_params(
                            samples, spec.transform, spec.compiled, pre_params, reference=spec.reference
                        )
                    else:
                        samples = _apply_dataset_transform(
                            samples, spec.transform, spec.compiled, rng, reference=spec.reference
                        )
                    t4 = time.perf_counter()

                    collated = collate_samples(samples, ragged_keys=spec.ragged_keys, pad_value=spec.pad_value)
                    _block_jax(
                        _finalize_batch_backend(
                            collated,
                            backend=spec.backend,
                            layout=spec.layout,
                            modality=spec.modality,
                            transform=spec.transform,
                        )
                    )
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
            has_dct = hasattr(codec, "dct_scale")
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

                canvas, decoded, eff_params, eff_origin, dct_scales = decode_plan_canvas(
                    plan, planner, buf, piece_start, decode_fast=self.decode_fast, device=self.device
                )
                _sync()
                t3 = time.perf_counter()
                if has_dct and len(dct_scales) > 0:
                    observed_dct_scales.update(int(d) for d in np.unique(dct_scales))

                fast_res = None
                if (
                    canvas is not None
                    and not self.reference
                    and self._view_plan is not None
                    and self._view_plan.matched_all
                ):
                    if self.array_backend == "jax":
                        from ..fast.jax import execute_view_fast_jax_canvas

                        fast_res = execute_view_fast_jax_canvas(
                            canvas,
                            self._view_plan,
                            eff_params,
                            base_boxes=plan.base,
                            layout=self.layout,
                            reference=self.reference,
                        )
                    else:
                        fast_res = execute_view_fast_canvas(
                            canvas,
                            self._view_plan,
                            eff_params,
                            base_boxes=plan.base,
                            device=self.device,
                            reference=self.reference,
                        )
                if fast_res is not None:
                    _sync()
                    _block_jax(fast_res)
                    t4 = time.perf_counter()
                    _wrap_codec_fast_output(fast_res, plan, b, self.key, backend=self.array_backend)
                    _sync()
                    t5 = time.perf_counter()
                else:
                    if decoded is None:
                        assert canvas is not None
                        decoded = [canvas.slice_sample(i) for i in range(len(plan))]
                    xs = [
                        _chain_apply(planner.chain, decoded[i], eff_params, i, eff_origin[i]) for i in range(len(plan))
                    ]
                    _sync()
                    t4 = time.perf_counter()

                    collated_c = _collate_codec_outputs(xs, plan, b, self.key, pad_value=self.pad_value)
                    _block_jax(
                        _finalize_batch_backend(
                            collated_c,
                            backend=self.array_backend,
                            layout=self.layout,
                            modality=_infer_loader_modality(planner, None, planner.chain),
                            transform=planner.chain,
                        )
                    )
                    _sync()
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
            effective_dct_scale=_format_dct_scales(observed_dct_scales),
            fast_decode_name=None if self.decode_fast is None else self.decode_fast.name,
            fast_view_name=None if self.view_fast is None else self.view_fast.name,
        )
