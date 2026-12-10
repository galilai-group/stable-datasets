"""Static view matching: ``BranchViewPlan`` / ``PipelineViewPlan`` and ``select_view_fast`` (no data is touched)."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

from ..registry import normalize_device


# ===============================================================================================================
# 3. Static view-stage View Matcher (BranchViewPlan / PipelineViewPlan)
# ===============================================================================================================
WHOLE_BATCH_SIGNATURES = frozenset(
    {
        ("img2d.paired_spatial",),
        ("vol3d.chunk_crop_norm",),
        ("vol3d.sparse_patches",),
        ("audio.waveform_to_mel",),
        ("audio.raw_waveform",),
        ("ts1d.window_norm_aug",),
        ("text.tokens_window_mask",),
    }
)


@dataclass(frozen=True)
class BranchViewPlan:
    """Static view-stage fast-path match for one linear branch (computed once at loader/pipeline construction)."""

    name: str
    codec: str  # "img2d" | "video"
    signature: tuple[Any, ...]
    ops: tuple[Any, ...]
    sources: tuple[str, ...]
    targets: tuple[str, ...]
    extra_targets: tuple[str, ...] = ()
    is_single_op: bool = False
    rrc_idx: int = -1
    pre_flip_idx: int | None = None
    post_flip_indices: tuple[int, ...] = ()
    cj_idx: int | None = None
    gray_idx: int | None = None
    solarize_idx: int | None = None
    norm_idx: int | None = None
    patch_mask_idx: int | None = None
    trailing_indices: tuple[int, ...] = ()
    contrast_pivot: str = "image"
    # A final PatchMask that keeps its source: ``ops`` stop before it, and it gathers from the branch's result.
    gather: Any = None
    gather_idx: int | None = None
    # The leading UniformTemporalSubsample: it picks frames before the fused kernel (a no-op once decode kept them)
    temporal_idx: int | None = None
    # Paired spatial metadata (for img2d.paired_spatial)
    paired_image_sources: tuple[str, ...] = ()
    paired_mask_sources: tuple[str, ...] = ()
    paired_spatial_indices: tuple[int, ...] = ()
    paired_post_indices: tuple[int, ...] = ()

    @property
    def whole_batch(self) -> bool:
        """True when the entry consumes the whole batch dict instead of one source tensor."""
        return self.signature in WHOLE_BATCH_SIGNATURES


@dataclass(frozen=True)
class PipelineViewPlan:
    """Static view-stage match for a ``Compose``, ``MultiView``, or single ``Op``."""

    kind: str  # "single" | "multiview"
    codec: str
    signature: tuple[Any, ...] | None  # unified signature if single or homogeneous MultiView, else None
    branches: tuple[BranchViewPlan | None, ...]
    branch_names: tuple[str, ...]
    fallback_reasons: tuple[str | None, ...]
    is_named_multiview: bool = False
    multiview_target: str = "views"

    @property
    def matched_all(self) -> bool:
        return bool(self.branches) and all(b is not None for b in self.branches)


def branch_runs_on(bp: BranchViewPlan, device: Any) -> bool:
    """Whether ``bp``'s fused entries run on ``device``: a mask that keeps its source gathers torch tensors."""
    return bp.gather is None or normalize_device(device) != "jax"


def _infer_modality(transform: Any, modality: str | None = None) -> str:
    if modality is not None:
        return str(modality)
    srcs = getattr(transform, "sources", ())
    if any(s in ("video", "frames", "clip") for s in srcs):
        return "video"
    return "img2d"


def _match_paired_branch(name: str, ops: tuple[Any, ...], *, is_single_op: bool) -> BranchViewPlan | None:
    """Match paired spatial ops (e.g. ``source=['image', 'mask']`` with bilinear image + nearest mask)."""
    from ...ops import CenterCrop, Flip, Op, RandomCrop, RandomResizedCrop, Resize

    if not ops:
        return None
    # Find leading multi-source spatial ops sharing the same source tuple.
    shared_sources: tuple[str, ...] | None = None
    spatial_indices: list[int] = []
    rrc_idx = -1
    pre_flip_idx: int | None = None
    post_flip_indices: list[int] = []
    interp_by_src: dict[str, str] = {}

    idx = 0
    while idx < len(ops):
        op = ops[idx]
        if not isinstance(op, Op):
            break
        if len(op.sources) > 1 and isinstance(op, (Flip, RandomResizedCrop, Resize, RandomCrop, CenterCrop)):
            if shared_sources is None:
                shared_sources = op.sources
            elif op.sources != shared_sources:
                return None
            if op.targets != op.sources:
                return None
            if isinstance(op, Flip):
                if op.axis not in (-1, 1):
                    return None
                if rrc_idx == -1:
                    if pre_flip_idx is not None:
                        return None
                    pre_flip_idx = idx
                else:
                    post_flip_indices.append(idx)
            elif isinstance(op, RandomResizedCrop):
                if rrc_idx != -1:
                    return None
                rrc_idx = idx
                for s_i, s in enumerate(op.sources):
                    interp_by_src[s] = op.interpolation_for(s, s_i)
            else:
                # Resize / RandomCrop / CenterCrop paired spatial: supported via vectorized paired path
                if rrc_idx != -1:
                    return None
                rrc_idx = idx
                for s_i, s in enumerate(op.sources):
                    interp_by_src[s] = op.interpolation_for(s, s_i) or "nearest"
            spatial_indices.append(idx)
            idx += 1
        else:
            break

    if shared_sources is None or rrc_idx == -1:
        return None
    # Require at least one bilinear field and one nearest field (or explicit paired spatial op).
    img_srcs = tuple(s for s in shared_sources if interp_by_src.get(s, "bilinear") != "nearest")
    mask_srcs = tuple(s for s in shared_sources if interp_by_src.get(s, "bilinear") == "nearest")
    if not mask_srcs or not img_srcs:
        return None

    post_indices = tuple(range(idx, len(ops)))
    # Verify remaining ops only act on single keys (e.g. photometry on image) and are recognized Ops.
    for pi in post_indices:
        if not isinstance(ops[pi], Op):
            return None

    all_targets: list[str] = []
    all_extras: list[str] = []
    for op in ops:
        for t in op.targets:
            if t not in all_targets:
                all_targets.append(t)
        for et in getattr(op, "extra_targets", ()):
            if et not in all_extras:
                all_extras.append(et)

    return BranchViewPlan(
        name=name,
        codec="img2d",
        signature=("img2d.paired_spatial",),
        ops=ops,
        sources=shared_sources,
        targets=tuple(all_targets),
        extra_targets=tuple(all_extras),
        is_single_op=is_single_op,
        rrc_idx=rrc_idx,
        pre_flip_idx=pre_flip_idx,
        post_flip_indices=tuple(post_flip_indices),
        paired_image_sources=img_srcs,
        paired_mask_sources=mask_srcs,
        paired_spatial_indices=tuple(spatial_indices),
        paired_post_indices=post_indices,
    )


def _match_single_stream_branch(
    name: str,
    ops: tuple[Any, ...],
    *,
    modality: str,
    is_single_op: bool,
) -> tuple[BranchViewPlan | None, str | None]:
    """Match a single-stream branch against ``img2d.dense_ssl``, ``img2d.sparse_patches``,
    ``video.dense_clips``, or ``video.sparse_patches``."""
    from ...ops import (
        ColorJitter,
        Flip,
        Grayscale,
        Normalize,
        Op,
        PatchMask,
        RandomResizedCrop,
        Solarize,
        ToImage,
        UniformTemporalSubsample,
    )

    if not ops:
        return None, "empty pipeline"
    if any(isinstance(op, PatchMask) and not op.overwrites for op in ops):
        return None, "a PatchMask that keeps its source fuses only as the last op"

    # Check paired spatial first when any leading op has multiple sources.
    if isinstance(ops[0], Op) and len(ops[0].sources) > 1:
        paired = _match_paired_branch(name, ops, is_single_op=is_single_op)
        if paired is not None:
            return paired, None
        return None, f"unsupported multi-source spatial sequence starting with {type(ops[0]).__name__}"

    # Single-stream SSL / video / sparse-patch pattern:
    #   [Flip(axis=-1)?] -> RandomResizedCrop(bilinear) ->
    #   [Flip(axis=-1), ColorJitter, Grayscale, Solarize, Normalize] (in canonical order; Flip commutes; a ToImage is skipped) ->
    #   [PatchMask?] -> [trailing ops...]
    # with an optional leading UniformTemporalSubsample, which the loader pushes into decode and which otherwise
    # gathers its frames from the batch before the kernel.
    idx = 0
    temporal_idx: int | None = None
    stream_src: str | None = None
    first_key: str | None = None
    lead_op = ops[0]
    if isinstance(lead_op, UniformTemporalSubsample) and len(ops) > 1:
        if len(lead_op.sources) != 1 or not lead_op.is_frame_axis:
            return (
                None,
                f"UniformTemporalSubsample(temporal_dim={lead_op.temporal_dim}) cannot fuse into the view stage",
            )
        if modality != "video":
            return None, "UniformTemporalSubsample needs a video source"
        temporal_idx, idx = 0, 1
        stream_src, first_key = lead_op.sources[0], lead_op.targets[0]
        if not isinstance(ops[1], Op) or len(ops[1].sources) != 1 or ops[1].sources[0] != first_key:
            return None, "disconnected source/target stream after UniformTemporalSubsample"
    pre_flip_idx: int | None = None
    if idx < len(ops) and isinstance(ops[idx], Flip):
        fl = ops[idx]
        if len(fl.sources) != 1 or fl.axis not in (-1, 1):
            return None, "non-horizontal Flip cannot fuse into the view stage"
        pre_flip_idx = idx
        idx += 1

    if idx >= len(ops) or not isinstance(ops[idx], RandomResizedCrop):
        first_name = type(ops[idx]).__name__ if idx < len(ops) else type(ops[0]).__name__
        return None, f"leading op {first_name} has no fused view stage kernel"

    rrc = ops[idx]
    if len(rrc.sources) != 1 or rrc.interpolation_for(rrc.sources[0], 0) != "bilinear":
        return None, "the fused dense/sparse view requires single-source bilinear RandomResizedCrop"
    rrc_idx = idx
    stream_src = ops[0].sources[0] if stream_src is None else stream_src
    cur_key = rrc.targets[0]
    if pre_flip_idx is not None and ops[pre_flip_idx].targets[0] != rrc.sources[0]:
        return None, "disconnected source/target stream before RandomResizedCrop"
    idx += 1

    # Stage order inside fused kernel: 0=after RRC, 1=after ColorJitter, 2=after Grayscale, 3=after Solarize, 4=after Normalize.
    # Flip commutes with all of stages 0..4!
    stage = 0
    post_flip_indices: list[int] = []
    cj_idx: int | None = None
    gray_idx: int | None = None
    solarize_idx: int | None = None
    norm_idx: int | None = None
    patch_mask_idx: int | None = None
    contrast_pivot = "image"

    while idx < len(ops):
        op = ops[idx]
        if not isinstance(op, Op) or len(op.sources) != 1 or op.sources[0] != cur_key:
            break
        if isinstance(op, Flip):
            if op.axis not in (-1, 1):
                break
            post_flip_indices.append(idx)
            cur_key = op.targets[0]
            idx += 1
            continue
        if isinstance(op, ToImage):
            # The view kernel already yields float32 in [0, 1], so a conversion after the crop changes nothing.
            cur_key = op.targets[0]
            idx += 1
            continue
        if isinstance(op, ColorJitter) and stage < 1:
            cj_idx = idx
            contrast_pivot = op.contrast_pivot if op.contrast > 0.0 else "image"
            stage = 1
            cur_key = op.targets[0]
            idx += 1
            continue
        if isinstance(op, Grayscale) and stage < 2:
            gray_idx = idx
            stage = 2
            cur_key = op.targets[0]
            idx += 1
            continue
        if isinstance(op, Solarize) and stage < 3:
            solarize_idx = idx
            stage = 3
            cur_key = op.targets[0]
            idx += 1
            continue
        if isinstance(op, Normalize) and stage < 4:
            if op.channel_axis not in (-3, 0, 1) or len(op.mean) not in (1, 3):
                break
            norm_idx = idx
            stage = 4
            cur_key = op.targets[0]
            idx += 1
            continue
        if isinstance(op, PatchMask):
            patch_mask_idx = idx
            cur_key = op.targets[0]
            idx += 1
            break
        # Any remaining op (e.g. GaussianBlur(23), trailing Normalize, a custom callable) becomes a trailing op!
        break

    trailing_indices = tuple(range(idx, len(ops)))
    # Ensure trailing ops remain on the same single stream (no cross-branch surprises).
    for ti in trailing_indices:
        top = ops[ti]
        if not isinstance(top, Op) or len(top.sources) != 1 or top.sources[0] != cur_key:
            return None, f"trailing op {type(top).__name__} breaks single-stream view stage composition"
        cur_key = top.targets[0]

    extra_targets: tuple[str, ...] = ()
    if patch_mask_idx is not None:
        pm = ops[patch_mask_idx]
        if pm.is_tubelet and modality != "video":
            return None, "tubelet PatchMask needs a video source"
        if pm.is_tubelet and contrast_pivot == "view":
            return None, "tubelet PatchMask supports only ColorJitter(contrast_pivot='image')"
        extra_targets = pm.extra_targets
        sig = (f"{modality}.sparse_patches", contrast_pivot)
    else:
        sig = ("video.dense_clips",) if modality == "video" else ("img2d.dense_ssl",)

    return (
        BranchViewPlan(
            name=name,
            codec=modality,
            signature=sig,
            ops=ops,
            sources=(stream_src,),
            targets=(cur_key,),
            extra_targets=extra_targets,
            is_single_op=is_single_op,
            rrc_idx=rrc_idx,
            pre_flip_idx=pre_flip_idx,
            post_flip_indices=tuple(post_flip_indices),
            cj_idx=cj_idx,
            gray_idx=gray_idx,
            solarize_idx=solarize_idx,
            norm_idx=norm_idx,
            patch_mask_idx=patch_mask_idx,
            trailing_indices=trailing_indices,
            contrast_pivot=contrast_pivot,
            temporal_idx=temporal_idx,
        ),
        None,
    )


def _collect_io_keys(ops: tuple[Any, ...]) -> tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]:
    written: set[str] = set()
    srcs: list[str] = []
    tgts: list[str] = []
    extras: list[str] = []
    for op in ops:
        for s in op.sources:
            if s not in written and s not in srcs:
                srcs.append(s)
        for t in op.targets:
            written.add(t)
            if t not in tgts:
                tgts.append(t)
        for et in op.extra_targets:
            written.add(et)
            if et not in extras:
                extras.append(et)
    return tuple(srcs), tuple(tgts), tuple(extras)


def _match_keep_source_mask(
    name: str, ops: tuple[Any, ...], *, modality: str
) -> tuple[BranchViewPlan | None, str | None]:
    """A branch that ends in a ``PatchMask`` keeping its source: the ops before it match as usual and the mask gathers its
    tokens from their result, so the item is decoded and fused once, in full, and the mask does not narrow the decode."""
    pm, body = ops[-1], ops[:-1]
    if not body:
        return None, "a PatchMask that keeps its source has no fused view stage of its own"
    plan, reason = _match_branch(name, body, modality=modality, is_single_op=False)
    if plan is None:
        return None, reason
    if plan.patch_mask_idx is not None or plan.signature == ("img2d.paired_spatial",):
        return None, "a PatchMask that keeps its source cannot follow another mask or a paired spatial view"
    if plan.contrast_pivot == "view":
        return None, "ColorJitter(contrast_pivot='view') needs the PatchMask to overwrite its source"
    if pm.is_tubelet and plan.codec != "video":
        return None, "tubelet PatchMask needs a video source"
    if pm.sources[0] not in plan.targets:
        return None, "the PatchMask does not read what the preceding ops write"
    return replace(plan, gather=pm, gather_idx=len(body)), None


def _match_branch(
    name: str, ops: tuple[Any, ...], *, modality: str, is_single_op: bool
) -> tuple[BranchViewPlan | None, str | None]:
    """Image/video view signatures first, then the ``vol3d`` / ``audio`` / ``ts1d`` / ``text`` op-type signatures."""
    from ...ops import PatchMask
    from ...signatures import match_ops_signature, split_trailing_callables

    if ops and isinstance(ops[-1], PatchMask) and not ops[-1].overwrites:
        return _match_keep_source_mask(name, ops, modality=modality)

    plan, reason = _match_single_stream_branch(name, ops, modality=modality, is_single_op=is_single_op)
    if plan is not None:
        return plan, None
    matched = match_ops_signature(ops)
    if matched is None:
        return None, reason
    codec, signature = matched
    srcs, tgts, extras = _collect_io_keys(ops)
    n_trailing = len(split_trailing_callables(ops)[1])
    return (
        BranchViewPlan(
            name=name,
            codec=codec,
            signature=signature,
            ops=ops,
            sources=srcs,
            targets=tgts,
            extra_targets=extras,
            is_single_op=is_single_op,
            trailing_indices=tuple(range(len(ops) - n_trailing, len(ops))),
        ),
        None,
    )


def match_view_plan(transform: Any, *, modality: str | None = None) -> PipelineViewPlan:
    """Statically match a transform tree against view-stage ``FAST`` view signatures."""
    from ...compose import Compose
    from ...multiview import MultiView
    from ...node import node_of
    from ...ops import Op

    raw = node_of(transform)
    mod = _infer_modality(raw, modality)

    if isinstance(raw, MultiView):
        b_plans: list[BranchViewPlan | None] = []
        b_reasons: list[str | None] = []
        for b_name, br in zip(raw.names, raw.branches):
            bp, reason = _match_branch(b_name, br.ops, modality=mod, is_single_op=False)
            b_plans.append(bp)
            b_reasons.append(reason)
        matched_sigs = {(bp.codec, bp.signature) for bp in b_plans if bp is not None}
        if len(matched_sigs) == 1 and all(bp is not None for bp in b_plans):
            u_codec, u_sig = next(iter(matched_sigs))
        else:
            u_codec, u_sig = mod, None
        return PipelineViewPlan(
            kind="multiview",
            codec=u_codec,
            signature=u_sig,
            branches=tuple(b_plans),
            branch_names=tuple(raw.names),
            fallback_reasons=tuple(b_reasons),
            is_named_multiview=raw.is_named,
            multiview_target=raw.target,
        )

    if isinstance(raw, Compose):
        bp, reason = _match_branch("main", raw.ops, modality=mod, is_single_op=False)
        return PipelineViewPlan(
            kind="single",
            codec=bp.codec if bp is not None else mod,
            signature=bp.signature if bp is not None else None,
            branches=(bp,),
            branch_names=("main",),
            fallback_reasons=(reason,),
        )

    if isinstance(raw, Op):
        bp, reason = _match_branch("main", (raw,), modality=mod, is_single_op=True)
        return PipelineViewPlan(
            kind="single",
            codec=bp.codec if bp is not None else mod,
            signature=bp.signature if bp is not None else None,
            branches=(bp,),
            branch_names=("main",),
            fallback_reasons=(reason,),
        )

    return PipelineViewPlan(
        kind="single",
        codec=mod,
        signature=None,
        branches=(None,),
        branch_names=("main",),
        fallback_reasons=(f"combinator {type(raw).__name__} uses reference execution",),
    )


def select_view_fast(
    transform: Any,
    device: Any = "cpu",
    *,
    modality: str | None = None,
    reference: bool = False,
) -> tuple[Any | None, tuple[tuple[str, Any], ...], PipelineViewPlan | None]:
    """Statically select view-stage ``FAST`` entry/entries for ``transform`` at construction time.

    Returns ``(top_selection, branch_selections, view_plan)`` where ``top_selection`` is a
    :class:`FastSelection` (or ``None`` when ``transform`` is empty/None) and ``branch_selections`` lists
    per-branch ``(branch_name, FastSelection)`` pairs for ``MultiView`` pipelines.
    """
    from ..registry import FastSelection, select_fast

    if transform is None:
        return None, (), None
    from ...compose import Compose
    from ...node import node_of

    raw = node_of(transform)
    if isinstance(raw, Compose) and len(raw.ops) == 0:
        return None, (), None

    norm_dev = normalize_device(device)
    plan = match_view_plan(raw, modality=modality)

    branch_sels: list[tuple[str, FastSelection]] = []
    for b_name, bp, reason in zip(plan.branch_names, plan.branches, plan.fallback_reasons):
        if bp is None:
            fb = "reference=True" if reference else (reason or "no matching view stage signature")
            sel = FastSelection(
                stage="view",
                codec=plan.codec,
                signature=("unmatched",),
                device=norm_dev,
                entry=None,
                fallback_reason=fb,
            )
        elif not branch_runs_on(bp, norm_dev):
            sel = FastSelection(
                stage="view",
                codec=plan.codec,
                signature=("unmatched",),
                device=norm_dev,
                entry=None,
                fallback_reason="a PatchMask that keeps its source gathers torch tensors; JAX runs it as the reference",
            )
        else:
            sel = select_fast("view", bp.codec, bp.signature, norm_dev, reference=reference)
        branch_sels.append((b_name, sel))

    if plan.kind == "single":
        return branch_sels[0][1], (), plan

    # MultiView: if all branches resolved to the same FAST entry, surface it directly as top_selection too.
    if plan.signature is not None:
        top_sel = select_fast("view", plan.codec, plan.signature, norm_dev, reference=reference)
    else:
        matched_names = [s.name for _, s in branch_sels if s.matched]
        if reference:
            fb_reason = "reference=True"
        elif matched_names:
            fb_reason = f"mixed MultiView branches ({len(matched_names)}/{len(branch_sels)} matched)"
        else:
            fb_reason = branch_sels[0][1].fallback_reason if branch_sels else "no matching view stage signature"
        top_sel = FastSelection(
            stage="view",
            codec=plan.codec,
            signature=("multiview",),
            device=norm_dev,
            entry=None,
            fallback_reason=fb_reason,
        )
    return top_sel, tuple(branch_sels), plan
