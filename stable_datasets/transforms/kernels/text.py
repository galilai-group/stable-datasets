"""Compiled / vectorized CPU & GPU fast path for 1D token pipelines (``text.tokens_window_mask``).

Fuses batched 1D token windowing (with aligned shared keys and optional ``attention_mask``)
and BERT MLM (``TokenMask``) or T5/UL2 contiguous span masking (``SpanMask``) into single-pass vectorized
PyTorch kernels on CPU or CUDA with optional ``torch.compile`` fusion and bitwise-exact reference equivalence.

Registered into the two-site ``FAST`` registry (``stage="view"``, ``codec="text"``) and dispatched statically by
``CompiledPipeline.apply_batch`` / ``PlanLoader``.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from .._paths import get_path, set_path
from ..ops import Op
from ..text import (
    SpanMask,
    TokenMask,
    TokenWindow,
    _make_attention_mask_batch,
    _span_mask_core,
    _token_mask_core,
)
from ..timeseries import _resolve_time_axis
from ._compile import maybe_compile
from .timeseries import fast_window
from .trailing import apply_staged


def _batch_token_mask_kernel(
    xs,
    seeds_t,
    mask_ratio: float,
    mask_token_id: int,
    vocab_size: int | None,
    replace_probs: tuple[float, float, float],
    ignore_index: int,
    special_ids: tuple[int, ...],
):
    return _token_mask_core(
        xs,
        seeds_t,
        mask_ratio=mask_ratio,
        mask_token_id=mask_token_id,
        vocab_size=vocab_size,
        replace_probs=replace_probs,
        ignore_index=ignore_index,
        special_ids=special_ids,
    )


def _batch_span_mask_kernel(
    xs,
    seeds_t,
    p_start: float,
    q_geom: float,
    max_span_length: int | None,
    mask_ratio: float,
    mask_token_id: int,
    vocab_size: int | None,
    replace_probs: tuple[float, float, float],
    ignore_index: int,
    special_ids: tuple[int, ...],
    seq_axis: int,
):
    return _span_mask_core(
        xs,
        seeds_t,
        p_start=p_start,
        q_geom=q_geom,
        max_span_length=max_span_length,
        mask_ratio=mask_ratio,
        mask_token_id=mask_token_id,
        vocab_size=vocab_size,
        replace_probs=replace_probs,
        ignore_index=ignore_index,
        special_ids=special_ids,
        seq_axis=seq_axis,
    )


def _run_op_fast(
    op: Op,
    xs,
    p: dict[str, Any],
    *,
    key: str | None = None,
    use_compile: bool = False,
) -> tuple[Any, tuple[Any, ...]]:
    """Run one text/token op on a batched tensor, returning ``(out_tensor, extra_outputs)`` in one pass."""
    import torch

    device = xs.device
    dev_tag = device.type

    if isinstance(op, TokenWindow):
        out = fast_window(op, xs, p, key=key, use_compile=use_compile)
        extras: tuple[Any, ...] = ()
        if op.attention_mask_target is not None and (key is None or key == op.sources[0]):
            batch_t_ax = _resolve_time_axis(xs.ndim, op._time_axis_for(key), batched=True)
            valid_lens = np.full(xs.shape[0], min(int(xs.shape[batch_t_ax]), op.length), dtype=np.int64)
            lead_mid = tuple(xs.shape[1:batch_t_ax])
            extras = (
                _make_attention_mask_batch(valid_lens, op.length, op.pad_side, lead_mid=lead_mid, device=device),
            )
        return out, extras

    if isinstance(op, TokenMask):
        seeds_t = torch.as_tensor(p["seed"], dtype=torch.int64, device=device)
        fn = maybe_compile(
            _batch_token_mask_kernel,
            ("token_mask", dev_tag, xs.ndim, op._replace_probs, op._all_special_ids),
            use_compile=use_compile,
        )
        masked, labels, selected = fn(
            xs,
            seeds_t,
            op.mask_ratio,
            op.mask_token_id,
            op.vocab_size,
            op._replace_probs,
            op.ignore_index,
            op._all_special_ids,
        )
        extra_list = []
        if op.labels_target is not None:
            extra_list.append(labels)
        if op.mask_target is not None:
            extra_list.append(selected)
        return masked, tuple(extra_list)

    if isinstance(op, SpanMask):
        seq_ax = _resolve_time_axis(xs.ndim, op.time_axis, batched=True)
        seeds_t = torch.as_tensor(p["seed"], dtype=torch.int64, device=device)
        fn = maybe_compile(
            _batch_span_mask_kernel,
            ("span_mask", dev_tag, xs.ndim, seq_ax, op._replace_probs, op._all_special_ids, op.max_span_length),
            use_compile=use_compile,
        )
        masked, labels, selected = fn(
            xs,
            seeds_t,
            op._p_start,
            op._q_geom,
            op.max_span_length,
            op.mask_ratio,
            op.mask_token_id,
            op.vocab_size,
            op._replace_probs,
            op.ignore_index,
            op._all_special_ids,
            seq_ax,
        )
        extra_list = []
        if op.labels_target is not None:
            extra_list.append(labels)
        if op.mask_target is not None:
            extra_list.append(selected)
        return masked, tuple(extra_list)

    return apply_staged(op, xs, p, key=key), ()


def tokens_window_mask(
    batch: Mapping[str, Any],
    ops: tuple[Op, ...],
    params: Any,
    *,
    is_single_op: bool = False,
    compile: bool = False,
    **_kwargs,
) -> dict[str, Any]:
    """``text.tokens_window_mask`` on a batched tensor dict (CPU or CUDA).

    Handles 1D token windowing (with aligned shared keys and optional ``attention_mask``)
    fused with single-pass ``TokenMask`` / ``SpanMask`` masking, matching reference ``Compose.apply``
    bitwise-identically for identical drawn ``params``.
    """
    p_list = [params] if is_single_op else params
    out = dict(batch)
    for op, p in zip(ops, p_list):
        collected_extras: tuple[Any, ...] = ()
        for idx, (src, tgt) in enumerate(zip(op.sources, op.targets)):
            res, extras = _run_op_fast(op, get_path(out, src), p, key=src, use_compile=compile)
            out = set_path(out, tgt, res)
            if idx == 0 and extras:
                collected_extras = extras
        if op.extra_targets and collected_extras:
            for ek, ev in zip(op.extra_targets, collected_extras):
                out = set_path(out, ek, ev)
    return out


def register_text_fast_paths() -> None:
    from .registry import register_view_torch

    register_view_torch(
        "text",
        ("text.tokens_window_mask",),
        "text.tokens_window_mask",
        tokens_window_mask,
    )
