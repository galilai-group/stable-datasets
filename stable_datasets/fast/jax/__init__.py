"""First-class JAX backend (``backend="jax"``) lowering all Site-2 fast paths into pure ``jax.jit`` + ``jax.vmap``.

``jax`` is strictly optional: importing this package never imports ``jax``. All JAX imports happen lazily when
``backend="jax"`` is requested or a JAX kernel is invoked, with a clear ``ImportError`` when ``jax`` is absent.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from ._core import (
    BackendType,
    LayoutType,
    convert_nchw_to_layout,
    is_jax_array,
    jax_available,
    require_jax,
    resolve_backend_layout,
    stateless_randn_jax,
    stateless_uniform_jax,
    to_jax_array,
    to_jax_batch,
    to_numpy,
    to_numpy_batch,
)
from .audio_ts1d import (
    build_mel_filterbank_np,
    fast_jax_audio_or_ts1d,
    jax_channel_mask,
    jax_freq_mask,
    jax_gaussian_noise,
    jax_instance_norm_1d,
    jax_log_mel_spectrogram,
    jax_nan_fill,
    jax_pad_1d,
    jax_percentile_scaler,
    jax_percentile_scaler_inverse,
    jax_polarity_invert,
    jax_random_crop_1d,
    jax_random_gain,
    jax_random_scale,
    jax_time_mask,
    jax_zscore_scaler,
    jax_zscore_scaler_inverse,
    match_audio_or_ts1d_ops,
)
from .img2d import (
    draw_views_jax,
    fast_jax_img2d_dense_ssl,
    fast_jax_img2d_paired_spatial,
    fast_jax_img2d_sparse_patches,
    fast_jax_video_dense_clips,
    fast_jax_video_sparse_patches,
    get_jax_trace_counts,
    jax_gaussian_blur,
    jax_view_frames,
    jax_view_patches,
    reset_jax_trace_counts,
    run_trailing_ops_jax,
)
from .text import (
    fast_jax_text_tokens_window_mask,
    jax_make_attention_mask,
    jax_span_mask,
    jax_token_mask,
    jax_token_window,
    jax_tokens_window_mask,
    jax_truncate_pad_1d,
    match_text_ops,
    solve_span_params,
)
from .vol3d import (
    fast_jax_vol3d_chunk_crop_norm,
    get_vol3d_trace_count,
    jax_vol3d_chunk_crop_norm,
    match_vol3d_branch,
    reset_vol3d_trace_cache,
)


def _match_extended_branch(name: str, ops: tuple[Any, ...], *, is_single_op: bool):
    """Match non-2D/video modalities (``vol3d``, ``audio``, ``ts1d``, ``text``) for JAX Site-2 lowering."""
    from ..views import BranchViewPlan

    if not ops:
        return None

    # 1. 3D volumes (vol3d.chunk_crop_norm)
    v3 = match_vol3d_branch(ops)
    if v3 is not None:
        srcs, tgts, extras = _collect_io_keys(ops)
        return BranchViewPlan(
            name=name,
            codec="vol3d",
            signature=("vol3d.chunk_crop_norm",),
            ops=ops,
            sources=srcs,
            targets=tgts,
            extra_targets=extras,
            is_single_op=is_single_op,
        )

    # 2. Audio / 1D time series (audio.waveform_to_mel, audio.raw_waveform, ts1d.window_norm_aug)
    m_1d = match_audio_or_ts1d_ops(ops)
    if m_1d is not None:
        codec, sig = m_1d
        srcs, tgts, extras = _collect_io_keys(ops)
        return BranchViewPlan(
            name=name,
            codec=codec,
            signature=sig,
            ops=ops,
            sources=srcs,
            targets=tgts,
            extra_targets=extras,
            is_single_op=is_single_op,
        )

    # 3. Text / token pipelines (text.tokens_window_mask)
    m_txt = match_text_ops(ops)
    if m_txt is not None:
        codec, sig = m_txt
        srcs, tgts, extras = _collect_io_keys(ops)
        return BranchViewPlan(
            name=name,
            codec=codec,
            signature=sig,
            ops=ops,
            sources=srcs,
            targets=tgts,
            extra_targets=extras,
            is_single_op=is_single_op,
        )

    return None


def _collect_io_keys(ops: tuple[Any, ...]) -> tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]:
    written: set[str] = set()
    srcs: list[str] = []
    tgts: list[str] = []
    extras: list[str] = []
    for op in ops:
        for s in getattr(op, "sources", ()):
            if s not in written and s not in srcs:
                srcs.append(s)
        for t in getattr(op, "targets", ()):
            written.add(t)
            if t not in tgts:
                tgts.append(t)
        for et in getattr(op, "extra_targets", ()):
            written.add(et)
            if et not in extras:
                extras.append(et)
    return tuple(srcs), tuple(tgts), tuple(extras)


def match_jax_view_plan(transform: Any, *, modality: str | None = None):
    """Match ``transform`` against all JAX Site-2 ``FAST`` signatures (``img2d``, ``video``, ``vol3d``, ``audio``, ``ts1d``, ``text``)."""
    from ...transforms.combinators import Compose, MultiView
    from ...transforms.compiler import CompiledPipeline
    from ...transforms.ops import Op
    from ..views import PipelineViewPlan, match_view_plan

    raw = transform.transform if isinstance(transform, CompiledPipeline) else transform
    base_plan = match_view_plan(raw, modality=modality)
    if base_plan.matched_all:
        return base_plan

    # Check extended modalities (vol3d, audio, ts1d, text) on unmatched branches
    if isinstance(raw, MultiView):
        new_branches = []
        new_reasons = []
        for b_name, br, bp, reason in zip(
            base_plan.branch_names, raw.branches, base_plan.branches, base_plan.fallback_reasons
        ):
            if bp is not None:
                new_branches.append(bp)
                new_reasons.append(None)
            else:
                ext = _match_extended_branch(b_name, br.ops, is_single_op=False)
                new_branches.append(ext)
                new_reasons.append(None if ext is not None else reason)
        matched_sigs = {(b.codec, b.signature) for b in new_branches if b is not None}
        if len(matched_sigs) == 1 and all(b is not None for b in new_branches):
            u_codec, u_sig = next(iter(matched_sigs))
        else:
            u_codec, u_sig = base_plan.codec, None
        return PipelineViewPlan(
            kind="multiview",
            codec=u_codec,
            signature=u_sig,
            branches=tuple(new_branches),
            branch_names=base_plan.branch_names,
            fallback_reasons=tuple(new_reasons),
            is_named_multiview=base_plan.is_named_multiview,
            multiview_target=base_plan.multiview_target,
        )

    if isinstance(raw, Compose):
        ext = _match_extended_branch("main", raw.ops, is_single_op=False)
        if ext is not None:
            return PipelineViewPlan(
                kind="single",
                codec=ext.codec,
                signature=ext.signature,
                branches=(ext,),
                branch_names=("main",),
                fallback_reasons=(None,),
            )
    elif isinstance(raw, Op):
        ext = _match_extended_branch("main", (raw,), is_single_op=True)
        if ext is not None:
            return PipelineViewPlan(
                kind="single",
                codec=ext.codec,
                signature=ext.signature,
                branches=(ext,),
                branch_names=("main",),
                fallback_reasons=(None,),
            )

    return base_plan


def execute_view_fast_jax_canvas(
    canvas: Any,
    view_plan: Any,
    params: Any,
    *,
    base_boxes: np.ndarray | None = None,
    layout: LayoutType = "NHWC",
    reference: bool = False,
) -> Any | None:
    """Execute matched Site-2 JAX ``FAST`` entries directly on a Site-1 ``DecodedCanvas``."""
    from ..registry import select_fast

    if reference or view_plan is None or not view_plan.matched_all:
        return None
    require_jax()

    if view_plan.kind == "single":
        bp = view_plan.branches[0]
        assert bp is not None
        sel = select_fast("view", bp.codec, bp.signature, "jax", reference=reference)
        if not sel.matched or sel.entry is None:
            return None
        return sel.entry.fn(
            canvas,
            bp,
            params,
            base_boxes=base_boxes,
            layout=layout,
        )

    branch_params = params["branches"]
    results: list[Any] = []
    for bp, b_param in zip(view_plan.branches, branch_params):
        assert bp is not None
        sel = select_fast("view", bp.codec, bp.signature, "jax", reference=reference)
        if not sel.matched or sel.entry is None:
            return None
        res = sel.entry.fn(
            canvas,
            bp,
            b_param,
            base_boxes=base_boxes,
            layout=layout,
        )
        if res is None:
            return None
        results.append(res)

    if view_plan.is_named_multiview:
        return dict(zip(view_plan.branch_names, results))
    return results


def _is_dict_entry(signature: tuple[Any, ...]) -> bool:
    return signature in (
        ("img2d.paired_spatial",),
        ("vol3d.chunk_crop_norm",),
        ("audio.waveform_to_mel",),
        ("audio.raw_waveform",),
        ("ts1d.window_norm_aug",),
        ("text.tokens_window_mask",),
    )


def execute_view_fast_jax_dict(
    batch: Mapping[str, Any],
    view_plan: Any,
    params: Any,
    *,
    layout: LayoutType = "NHWC",
    reference: bool = False,
    keep_unused: bool = True,
) -> dict[str, Any] | None:
    """Execute matched Site-2 JAX ``FAST`` entries on a batched dict, returning pure ``jax.Array`` outputs."""
    from ...transforms._paths import get_path, set_path
    from ..registry import select_fast

    if reference or view_plan is None or not view_plan.matched_all:
        return None
    require_jax()

    def _run_branch_dict(bp: Any, b_param: Any) -> dict[str, Any] | None:
        sel = select_fast("view", bp.codec, bp.signature, "jax", reference=reference)
        if not sel.matched or sel.entry is None:
            return None
        if bp.signature == ("img2d.paired_spatial",):
            res_d = sel.entry.fn(batch, bp, b_param, layout=layout)
            return to_jax_batch(res_d)
        if bp.signature in (
            ("vol3d.chunk_crop_norm",),
            ("audio.waveform_to_mel",),
            ("audio.raw_waveform",),
            ("ts1d.window_norm_aug",),
            ("text.tokens_window_mask",),
        ):
            res_d = sel.entry.fn(batch, bp.ops, b_param, is_single_op=bp.is_single_op, layout=layout)
            return to_jax_batch(res_d)

        src_val = get_path(batch, bp.sources[0])
        res = sel.entry.fn(src_val, bp, b_param, layout=layout)
        if res is None:
            return None
        out_b: dict[str, Any] = {}
        out_b = set_path(out_b, bp.targets[0], res)
        if bp.patch_mask_idx is not None and bp.extra_targets:
            p_list = [b_param] if bp.is_single_op else b_param
            pm_op = bp.ops[bp.patch_mask_idx]
            extras = pm_op.extra_outputs_batch(p_list[bp.patch_mask_idx], np.empty(0))
            for ek, ev in zip(bp.extra_targets, extras):
                out_b = set_path(out_b, ek, to_jax_array(ev))
        return out_b

    if view_plan.kind == "single":
        bp = view_plan.branches[0]
        assert bp is not None
        branch_out = _run_branch_dict(bp, params)
        if branch_out is None:
            return None
        if _is_dict_entry(bp.signature):
            return branch_out
        out = to_jax_batch(dict(batch))
        for k, v in branch_out.items():
            out[k] = v
        return out

    branch_params = params["branches"]
    branch_dicts: list[dict[str, Any]] = []
    consumed_roots: set[str] = set()
    for bp, b_param in zip(view_plan.branches, branch_params):
        assert bp is not None
        for s in bp.sources:
            consumed_roots.add(s.split(".", 1)[0])
        bd = _run_branch_dict(bp, b_param)
        if bd is None:
            return None
        branch_dicts.append(bd)

    out_mv: dict[str, Any] = {}
    if keep_unused:
        for k, v in batch.items():
            if k not in consumed_roots and k != "_params":
                out_mv[k] = to_jax_batch(v)
    if view_plan.is_named_multiview:
        for name, bd in zip(view_plan.branch_names, branch_dicts):
            out_mv[name] = bd
    else:
        out_mv[view_plan.multiview_target] = branch_dicts
    return out_mv


def convert_batch_to_jax_layout(
    batch: Any,
    layout: LayoutType,
    *,
    modality: str | None = None,
    spatial_keys: set[str] | None = None,
    unflat_patch_keys: set[str] | None = None,
) -> Any:
    """Convert a collated/reference batch to ``jax.Array``s and apply ``layout`` transposition where appropriate."""
    jax_batch = to_jax_batch(batch)
    if layout == "NCHW" or modality in ("audio", "ts1d", "text"):
        return jax_batch

    unflat = unflat_patch_keys or set()
    kind = modality if modality in ("img2d", "video", "vol3d") else "img2d"

    def _transform_node(node: Any, key_name: str | None = None) -> Any:
        if isinstance(node, Mapping):
            out: dict[str, Any] = {}
            for k, v in node.items():
                if k == "_params":
                    out[k] = v
                else:
                    out[k] = _transform_node(v, k)
            return out
        if isinstance(node, list):
            return [_transform_node(item, key_name) for item in node]
        if is_jax_array(node):
            if spatial_keys is not None and key_name is not None and key_name not in spatial_keys:
                return node
            if key_name in unflat:
                return convert_nchw_to_layout(node, layout, kind="patches_unflat")
            if kind == "vol3d":
                return convert_nchw_to_layout(node, layout, kind="vol3d")
            if kind == "video":
                return convert_nchw_to_layout(node, layout, kind="video")
            if node.ndim == 4:
                return convert_nchw_to_layout(node, layout, kind="img2d")
            if node.ndim == 5:
                return convert_nchw_to_layout(node, layout, kind="video")
        return node

    return _transform_node(jax_batch)


def register_jax_fast_paths() -> None:
    """Register all JAX Site-2 (``"view"``) entries into ``FAST`` under ``device="jax"`` (no eager JAX import)."""
    from ..registry import register_fast

    specs = [
        (
            "img2d",
            ("img2d.dense_ssl",),
            "img2d.dense_ssl.jax",
            fast_jax_img2d_dense_ssl,
            False,
            {"max_abs_diff": 1e-3},
            "Pure jax.jit + jax.vmap 2D SSL view kernel (NHWC/NCHW)",
        ),
        (
            "img2d",
            ("img2d.sparse_patches", "image"),
            "img2d.sparse_patches.jax",
            fast_jax_img2d_sparse_patches,
            False,
            {"max_abs_diff": 1e-3},
            "Pure jax.jit + jax.vmap 2D sparse patch token view (exact full-image contrast pivot)",
        ),
        (
            "img2d",
            ("img2d.sparse_patches", "view"),
            "img2d.sparse_patches_c2.jax",
            fast_jax_img2d_sparse_patches,
            True,
            {"contrast_pivot": "view", "max_abs_diff": 1e-3},
            "Pure jax.jit + jax.vmap 2D sparse patch token view (C2 visible-patches contrast pivot)",
        ),
        (
            "img2d",
            ("img2d.paired_spatial",),
            "img2d.paired_spatial.jax",
            fast_jax_img2d_paired_spatial,
            False,
            {"mask_exact": True, "max_abs_diff": 1e-3},
            "Pure jax.jit + jax.vmap paired spatial view (bilinear image + nearest integer mask)",
        ),
        (
            "video",
            ("video.dense_clips",),
            "video.dense_clips.jax",
            fast_jax_video_dense_clips,
            False,
            {"max_abs_diff": 1e-3},
            "Pure jax.jit + jax.vmap video clip view kernel (view_frames)",
        ),
        (
            "video",
            ("video.sparse_patches", "image"),
            "video.sparse_patches.jax",
            fast_jax_video_sparse_patches,
            False,
            {"max_abs_diff": 1e-3},
            "Pure jax.jit + jax.vmap video sparse patch token view (exact full-frame contrast pivot)",
        ),
        (
            "video",
            ("video.sparse_patches", "view"),
            "video.sparse_patches_c2.jax",
            fast_jax_video_sparse_patches,
            True,
            {"contrast_pivot": "view", "max_abs_diff": 1e-3},
            "Pure jax.jit + jax.vmap video sparse patch token view (C2 visible-patches contrast pivot)",
        ),
        (
            "vol3d",
            ("vol3d.chunk_crop_norm",),
            "vol3d.chunk_crop_norm.jax",
            fast_jax_vol3d_chunk_crop_norm,
            False,
            {"max_abs_diff": 1e-5},
            "Pure jax.jit + jax.vmap 3D volume crop + flip + normalize/z-score",
        ),
        (
            "audio",
            ("audio.waveform_to_mel",),
            "audio.waveform_to_mel.jax",
            fast_jax_audio_or_ts1d,
            False,
            {"max_abs_diff": 1e-3},
            "Pure jax.jit + jax.vmap audio waveform -> log-mel spectrogram + SpecAugment",
        ),
        (
            "audio",
            ("audio.raw_waveform",),
            "audio.raw_waveform.jax",
            fast_jax_audio_or_ts1d,
            False,
            {"max_abs_diff": 1e-4},
            "Pure jax.jit + jax.vmap raw audio waveform windowing + augmentations",
        ),
        (
            "ts1d",
            ("ts1d.window_norm_aug",),
            "ts1d.window_norm_aug.jax",
            fast_jax_audio_or_ts1d,
            False,
            {"max_abs_diff": 1e-4},
            "Pure jax.jit + jax.vmap 1D time-series windowing + NanFill + norm/scaler + augs",
        ),
        (
            "text",
            ("text.tokens_window_mask",),
            "text.tokens_window_mask.jax",
            fast_jax_text_tokens_window_mask,
            False,
            {"exact": True},
            "Pure jax.jit + jax.vmap 1D token window + attention mask + MLM/span masking",
        ),
    ]

    for codec, sig, name, fn, approx, tol, desc in specs:
        register_fast(
            "view",
            codec,
            sig,
            "jax",
            name=name,
            fn=fn,
            approximate=approx,
            tolerance=tol,
            description=desc,
            available=jax_available,
            overwrite=True,
        )


__all__ = [
    "BackendType",
    "LayoutType",
    "build_mel_filterbank_np",
    "convert_batch_to_jax_layout",
    "convert_nchw_to_layout",
    "draw_views_jax",
    "execute_view_fast_jax_canvas",
    "execute_view_fast_jax_dict",
    "fast_jax_audio_or_ts1d",
    "fast_jax_img2d_dense_ssl",
    "fast_jax_img2d_paired_spatial",
    "fast_jax_img2d_sparse_patches",
    "fast_jax_text_tokens_window_mask",
    "fast_jax_video_dense_clips",
    "fast_jax_video_sparse_patches",
    "fast_jax_vol3d_chunk_crop_norm",
    "get_jax_trace_counts",
    "get_vol3d_trace_count",
    "is_jax_array",
    "jax_available",
    "jax_channel_mask",
    "jax_freq_mask",
    "jax_gaussian_blur",
    "jax_gaussian_noise",
    "jax_instance_norm_1d",
    "jax_log_mel_spectrogram",
    "jax_make_attention_mask",
    "jax_nan_fill",
    "jax_pad_1d",
    "jax_percentile_scaler",
    "jax_percentile_scaler_inverse",
    "jax_polarity_invert",
    "jax_random_crop_1d",
    "jax_random_gain",
    "jax_random_scale",
    "jax_span_mask",
    "jax_time_mask",
    "jax_token_mask",
    "jax_token_window",
    "jax_tokens_window_mask",
    "jax_truncate_pad_1d",
    "jax_view_frames",
    "jax_view_patches",
    "jax_vol3d_chunk_crop_norm",
    "jax_zscore_scaler",
    "jax_zscore_scaler_inverse",
    "match_audio_or_ts1d_ops",
    "match_jax_view_plan",
    "match_text_ops",
    "match_vol3d_branch",
    "register_jax_fast_paths",
    "require_jax",
    "reset_jax_trace_counts",
    "reset_vol3d_trace_cache",
    "resolve_backend_layout",
    "run_trailing_ops_jax",
    "solve_span_params",
    "stateless_randn_jax",
    "stateless_uniform_jax",
    "to_jax_array",
    "to_jax_batch",
    "to_numpy",
    "to_numpy_batch",
]

register_jax_fast_paths()
