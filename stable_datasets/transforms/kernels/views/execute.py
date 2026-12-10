"""Executing matched view-stage plans on canvases / batch dicts and registering the built-in ``FAST`` entries."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import torch

from ..registry import normalize_device
from ..trailing import run_trailing_whole_batch
from .launch import PackedViews, pack_launches
from .plan import BranchViewPlan, PipelineViewPlan, branch_runs_on
from .runners import (
    canvas_branch_supported,
    fast_img2d_dense_ssl,
    fast_img2d_paired_spatial,
    fast_img2d_sparse_patches,
    fast_video_dense_clips,
    fast_video_sparse_patches,
    make_view_launch_parts,
)


# ===============================================================================================================
# 5. High-level execution helpers for PlanLoader (DecodedCanvas) & CompiledPipeline (dict batches)
# ===============================================================================================================
def _entry_kwargs(device: Any, layout: str | None, reference: bool) -> dict[str, Any]:
    """Keyword arguments every view-stage entry takes: JAX entries emit ``layout``, torch entries honour ``reference``."""
    return {"layout": layout or "NHWC"} if normalize_device(device) == "jax" else {"reference": reference}


def _select_branch(bp: BranchViewPlan, device: Any, reference: bool):
    from ..registry import select_fast

    if not branch_runs_on(bp, device):
        return None
    sel = select_fast("view", bp.codec, bp.signature, device, reference=reference)
    return sel.entry if sel.matched else None


def branch_result(bp: BranchViewPlan, b_param: Any, res: Any, *, jax_out: bool = False) -> Any:
    """``res``, the output of a branch's fused entry, with the extras of its ``PatchMask``: the kept indices of an
    overwriting mask (``res`` holds the tokens), or, for a mask that keeps its source, the tokens it gathers from the
    dense ``res`` (written under its target, next to the source) and its indices. A bare tensor when there are none."""
    from ..._paths import get_path, set_path

    p_list = [b_param] if bp.is_single_op else b_param
    if bp.gather is not None:
        pm, p = bp.gather, p_list[bp.gather_idx]
        out = res if isinstance(res, Mapping) else set_path({}, bp.targets[0], res)
        dense = get_path(out, pm.sources[0])
        out = set_path(out, pm.targets[0], pm.apply_batch_tensor(dense, p))
        extras = pm.extra_outputs_batch(p, dense)
    elif bp.patch_mask_idx is not None and bp.extra_targets:
        pm = bp.ops[bp.patch_mask_idx]
        out = set_path({}, bp.targets[0], res)
        extras = pm.extra_outputs_batch(p_list[bp.patch_mask_idx], np.empty(0) if jax_out else res)
    else:
        return res
    if jax_out:
        from ..jax._core import to_jax_array

        extras = tuple(to_jax_array(e) for e in extras)
    for key, value in zip(pm.extra_targets, extras):
        out = set_path(out, key, value)
    return out


def _on_cuda(pixels: Any) -> bool:
    return bool(getattr(pixels, "is_cuda", False))


def execute_view_fast_canvas(
    canvas: Any,
    view_plan: PipelineViewPlan,
    params: Any,
    *,
    base_boxes: np.ndarray | None = None,
    device: Any = "cpu",
    layout: str | None = None,
    reference: bool = False,
    launches: PackedViews | None = None,
) -> Any | None:
    """Execute matched view-stage ``FAST`` entries directly on a decode-stage ``DecodedCanvas`` (raw-tensor / codec-plan mode).

    Runs on ``device`` (``"cpu"``, ``"cuda"``, or ``"jax"`` with an output ``layout``). Returns ``None`` if any branch
    cannot run as a fused view (caller falls back cleanly to per-sample apply). ``launches`` are the CUDA launch inputs of
    every branch when a CPU worker already packed them (:func:`prepare_view_launches`); they are copied to the canvas's
    device in one transfer and replace the per-branch parameter extraction.
    """
    if reference or not view_plan.matched_all:
        return None
    kw = _entry_kwargs(device, layout, reference)
    pixels = getattr(canvas, "canvas", None)
    if normalize_device(device) == "jax" or not isinstance(pixels, torch.Tensor):
        launches = None
    else:
        if launches is None and _on_cuda(pixels):
            launches = prepare_view_launches(canvas, view_plan, params, base_boxes=base_boxes)
        if launches is not None:
            launches = launches.to(pixels.device)

    entries = []
    for bp in view_plan.branches:
        assert bp is not None
        entry = _select_branch(bp, device, reference)
        if entry is None:
            return None
        entries.append(entry)

    jax_out = normalize_device(device) == "jax"
    if view_plan.kind == "single":
        bp = view_plan.branches[0]
        extra = {} if launches is None else {"launch": launches.launch(0)}
        res = entries[0].fn(canvas, bp, params, base_boxes=base_boxes, **kw, **extra)
        return res if res is None else branch_result(bp, params, res, jax_out=jax_out)

    results: list[Any] = []
    for i, (entry, bp, b_param) in enumerate(zip(entries, view_plan.branches, params["branches"])):
        extra = {} if launches is None else {"launch": launches.launch(i)}
        res = entry.fn(canvas, bp, b_param, base_boxes=base_boxes, **kw, **extra)
        if res is None:
            return None
        results.append(branch_result(bp, b_param, res, jax_out=jax_out))
    return dict(zip(view_plan.branch_names, results)) if view_plan.is_named_multiview else results


def prepare_view_launches(
    geometry: Any,
    view_plan: PipelineViewPlan,
    params: Any,
    *,
    base_boxes: np.ndarray | None = None,
) -> PackedViews | None:
    """The CUDA view-stage launch inputs of every branch, packed on the CPU (``None`` when a branch cannot be packed).

    ``geometry`` is a ``DecodedCanvas`` (pixels may be absent) or anything with its ``boxes`` / ``origins`` /
    ``channels`` fields, ``params`` the drawn parameters after DCT-scale rescaling. A CPU ``DataLoader`` worker calls
    this so the main process only copies one buffer and launches kernels; pass the result to
    :func:`execute_view_fast_canvas` as ``launches``.
    """
    if not view_plan.matched_all:
        return None
    if view_plan.kind == "single":
        branch_params = [params]
    else:
        branch_params = list(params["branches"])
    parts = []
    for bp, b_param in zip(view_plan.branches, branch_params):
        if bp is None or bp.whole_batch or not canvas_branch_supported(geometry.channels, bp):
            return None
        parts.append(make_view_launch_parts(bp, b_param, geometry, base_boxes))
    return pack_launches(parts)


def execute_view_fast_dict(
    batch: Mapping[str, Any],
    view_plan: PipelineViewPlan,
    params: Any,
    *,
    device: Any = "cpu",
    layout: str | None = None,
    reference: bool = False,
    keep_unused: bool = True,
) -> dict[str, Any] | None:
    """Execute matched view-stage ``FAST`` entries on a batched dict of tensors (``CompiledPipeline.apply_batch`` /
    ``PlanLoader.from_dataset``). ``device="jax"`` returns ``jax.Array`` outputs in ``layout``. Returns ``None`` to
    signal fallback when not all branches match."""
    from ..._paths import get_path, set_path

    if reference or not view_plan.matched_all:
        return None
    jax_out = normalize_device(device) == "jax"
    if jax_out:
        from ..jax._core import require_jax, to_jax_array, to_jax_batch

        require_jax()
    else:

        def to_jax_array(x):
            return x

        to_jax_batch = to_jax_array
    kw = _entry_kwargs(device, layout, reference)

    def _run_whole_batch(bp: BranchViewPlan, b_param: Any, entry: Any) -> dict[str, Any]:
        if bp.signature == ("img2d.paired_spatial",):
            return to_jax_batch(entry.fn(batch, bp, b_param, **kw))
        if bp.gather is not None:
            b_param = b_param[: len(bp.ops)]
        n_trailing = len(bp.trailing_indices)
        if not n_trailing:
            return to_jax_batch(entry.fn(batch, bp.ops, b_param, is_single_op=bp.is_single_op, **kw))
        n_native = len(bp.ops) - n_trailing
        native = entry.fn(batch, bp.ops[:n_native], b_param[:n_native], is_single_op=False, **kw)
        return run_trailing_whole_batch(
            to_jax_batch(native), bp.ops[n_native:], b_param[n_native:], jax_out=jax_out, reference=reference
        )

    def _run_branch_dict(bp: BranchViewPlan, b_param: Any) -> dict[str, Any] | None:
        entry = _select_branch(bp, device, reference)
        if entry is None:
            return None
        if bp.whole_batch:
            out_b = _run_whole_batch(bp, b_param, entry)
            return out_b if bp.gather is None else branch_result(bp, b_param, out_b, jax_out=jax_out)
        res = entry.fn(get_path(batch, bp.sources[0]), bp, b_param, **kw)
        if res is None:
            return None
        out_b = branch_result(bp, b_param, res, jax_out=jax_out)
        return out_b if isinstance(out_b, dict) else set_path({}, bp.targets[0], out_b)

    if view_plan.kind == "single":
        bp = view_plan.branches[0]
        assert bp is not None
        branch_out = _run_branch_dict(bp, params)
        if branch_out is None:
            return None
        if bp.whole_batch:
            return branch_out
        out = to_jax_batch(dict(batch))
        out.update(branch_out)
        return out

    branch_dicts: list[dict[str, Any]] = []
    consumed_roots: set[str] = set()
    for bp, b_param in zip(view_plan.branches, params["branches"]):
        assert bp is not None
        consumed_roots.update(s.split(".", 1)[0] for s in bp.sources)
        bd = _run_branch_dict(bp, b_param)
        if bd is None:
            return None
        branch_dicts.append(bd)

    unused = (
        {k: to_jax_batch(v) for k, v in batch.items() if k not in consumed_roots and k != "_params"}
        if keep_unused
        else {}
    )
    branch_dicts = [{**unused, **bd} for bd in branch_dicts]
    if view_plan.is_named_multiview:
        return dict(zip(view_plan.branch_names, branch_dicts))
    return {view_plan.multiview_target: branch_dicts}


# ===============================================================================================================
# 6. view-stage FAST Registry Registration
# ===============================================================================================================
def register_view_fast_paths() -> None:
    """Register all built-in view-stage (``"view"``) entries into ``stable_datasets.transforms.kernels.registry.FAST``."""
    from ..registry import cuda_triton_available, register_view_torch

    specs = [
        # 1. img2d.dense_ssl: DecodedCanvas -> dense SSL views (RRC, Flip, ColorJitter, Grayscale, Solarize, Normalize)
        (
            "img2d",
            ("img2d.dense_ssl",),
            "img2d.dense_ssl",
            fast_img2d_dense_ssl,
            False,
        ),
        # 2. img2d.sparse_patches (exact full-image contrast pivot)
        (
            "img2d",
            ("img2d.sparse_patches", "image"),
            "img2d.sparse_patches",
            fast_img2d_sparse_patches,
            False,
        ),
        # 3. img2d.sparse_patches (sparse view-level contrast pivot)
        (
            "img2d",
            ("img2d.sparse_patches", "view"),
            "img2d.sparse_patches_c2",
            fast_img2d_sparse_patches,
            True,
        ),
        # 4. img2d.paired_spatial (bilinear image + nearest-neighbor integer mask)
        (
            "img2d",
            ("img2d.paired_spatial",),
            "img2d.paired_spatial",
            fast_img2d_paired_spatial,
            False,
        ),
        # 5. video.dense_clips (fused view_frames Triton kernel + CPU path)
        (
            "video",
            ("video.dense_clips",),
            "video.dense_clips",
            fast_video_dense_clips,
            False,
        ),
        # 6. video.sparse_patches (exact full-frame contrast pivot)
        (
            "video",
            ("video.sparse_patches", "image"),
            "video.sparse_patches",
            fast_video_sparse_patches,
            False,
        ),
        # 7. video.sparse_patches (view-level contrast pivot)
        (
            "video",
            ("video.sparse_patches", "view"),
            "video.sparse_patches_c2",
            fast_video_sparse_patches,
            True,
        ),
    ]

    for codec, sig, name, fn, approx in specs:
        register_view_torch(codec, sig, name, fn, approximate=approx, cuda_ok=cuda_triton_available)
