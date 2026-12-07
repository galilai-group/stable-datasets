"""Static pipeline analyzer (``explain()``) and ``FusionBreakWarning``.

Inspects a transform tree without decoding any data, reporting:

- decode-stage ``decode`` pushdown (partial crop, commuted ``Flip -> Crop/RRC``, sparse ``PatchMask`` footprints,
  or full-frame decode and why)
- view-stage ``view`` fusion eligibility (``view_patches``, ``view_frames``, ``paired_spatial``, or ``reference``)
- Multi-view union decode sharing
- External callables (``torchvision`` / ``torchaudio`` ...) that a translator lowered into native fused ops
  (``torchvision.transforms.v2.Resize -> Resize``, zero fusion break)
- Any fusion / partial-decode breaks, emitting ``FusionBreakWarning`` for unrecognized callables and ops unless
  silenced with ``warn_fusion_breaks=False``.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Any

from ..core.fallbacks import PerformanceWarning
from .audio import FreqMask, LogMelSpectrogram, PolarityInvert, RandomGain, TimeMask
from .compose import Compose
from .multiview import MultiView
from .node import Combinator, walk
from .ops import (
    CenterCrop,
    ColorJitter,
    FittedOp,
    Flip,
    GaussianBlur,
    Grayscale,
    Normalize,
    Op,
    PatchMask,
    RandomCrop,
    RandomResizedCrop,
    Resize,
    Solarize,
    ToImage,
    UniformTemporalSubsample,
    _UnmarkedCallable,
)
from .ops.temporal import pushdown_site
from .random import RandomApply, RandomChoice
from .signatures import match_ops_signature
from .text import PackSequences, SpanMask, Tokenize, TokenMask, TokenWindow
from .timeseries import (
    ChannelMask,
    GaussianNoise,
    InstanceNorm1D,
    NanFill,
    Pad1D,
    RandomCrop1D,
    RandomScale,
)


class FusionBreakWarning(UserWarning):
    """Emitted when an unrecognized callable or op breaks partial decode or GPU view fusion.

    Silence with ``warn_fusion_breaks=False`` on ``Compose``, ``PlanLoader`` / ``PlanLoader.from_dataset`` or
    ``ds.loader(...)``.
    """


class CompileFallbackWarning(PerformanceWarning, RuntimeWarning):
    """Emitted when ``Compose(..., compile_custom_ops=True)`` cannot compile a callable and runs it eagerly (a
    ``PerformanceWarning``, once per reason)."""


_VIEW_FUSABLE_TYPES = (Flip, ColorJitter, Grayscale, Solarize, Normalize, ToImage)
_AUDIO_TS_FUSABLE_TYPES = (
    NanFill,
    InstanceNorm1D,
    RandomGain,
    GaussianNoise,
    PolarityInvert,
    RandomScale,
    ChannelMask,
    TimeMask,
    FreqMask,
)


def _is_series_mask(op: Any) -> bool:
    return isinstance(op, PatchMask) and op.ndim == 1 and not op.is_tubelet and op.overwrites


@dataclass(frozen=True)
class FusionBreak:
    """One fusion or partial-decode break inside a branch."""

    branch: str
    op_index: int
    op_name: str
    reason: str
    silenced: bool = False


@dataclass(frozen=True)
class OpExplain:
    """Static classification of one op inside a branch."""

    index: int
    name: str
    sources: tuple[str, ...]
    targets: tuple[str, ...]
    role: str
    partial_decode: bool
    fusable: bool
    translated_from: str | None = None


@dataclass(frozen=True)
class BranchExplain:
    """Static explanation of one linear branch (or the single branch of a ``Compose`` / ``Op``)."""

    name: str
    ops: tuple[OpExplain, ...]
    decode_site: str
    view_site: str
    partial_decode: bool
    sparse_patches: bool
    fusion_breaks: tuple[FusionBreak, ...]
    fast_view_signature: tuple[Any, ...] | None = None
    contrast_pivot: str | None = None
    temporal_decode: str | None = None
    temporal_pushdown: bool = False


@dataclass(frozen=True)
class ExplainReport:
    """Static explanation of a transform pipeline."""

    branches: tuple[BranchExplain, ...]
    union_decode: bool
    slot_count: int
    warnings_emitted: tuple[str, ...]

    @property
    def has_fusion_breaks(self) -> bool:
        return any(b.fusion_breaks for b in self.branches)

    @property
    def partial_decode(self) -> bool:
        return any(b.partial_decode for b in self.branches)

    @property
    def sparse_patches(self) -> bool:
        return any(b.sparse_patches for b in self.branches)

    @property
    def temporal_pushdown(self) -> bool:
        """Whether a ``UniformTemporalSubsample`` is pushed into video decode (only its ``num_frames`` are decoded)."""
        return any(b.temporal_pushdown for b in self.branches)

    def __str__(self) -> str:
        lines = [
            f"Transform Plan ({len(self.branches)} branch{'es' if len(self.branches) != 1 else ''}, "
            f"{self.slot_count} compiled slots, union_decode={self.union_decode}):"
        ]
        for br in self.branches:
            lines.append(
                f"  [{br.name}] decode={br.decode_site} | view={br.view_site} "
                f"| partial_decode={br.partial_decode} | sparse_patches={br.sparse_patches}"
            )
            if br.temporal_decode is not None:
                lines.append(f"    temporal: {br.temporal_decode}")
            for op_e in br.ops:
                src = ", ".join(op_e.sources)
                tgt = ", ".join(op_e.targets)
                arrow = f"{src} -> {tgt}" if src != tgt else src
                lines.append(f"    {op_e.index}: {op_e.name} ({arrow}) [{op_e.role}]{_translation_note(op_e)}")
            for fb in br.fusion_breaks:
                tag = "silenced (warn_fusion_breaks=False)" if fb.silenced else "WARNING"
                lines.append(f"    ! fusion break @ {fb.op_index} ({fb.op_name}) [{tag}]: {fb.reason}")
        return "\n".join(lines)


def _translation_note(op_e: OpExplain) -> str:
    if op_e.translated_from is None:
        return ""
    return f"  <- {op_e.translated_from} (translated to native fused op, zero fusion break)"


def _op_name(op: Any) -> str:
    if isinstance(op, _UnmarkedCallable):
        return op.name
    return type(op).__name__


def _unrecognized_reason(op: Any) -> str:
    base = f"Unrecognized callable {_op_name(op)!r} breaks partial decode / GPU fusion"
    if isinstance(op, _UnmarkedCallable):
        if op.external is not None:
            why = op.untranslated_reason or "translator declined"
            base = (
                f"External {op.external} was not lowered to a native op ({why}); "
                f"it runs as a plain callable and breaks partial decode / GPU fusion"
            )
        if op.compile_custom_ops:
            base += " (compile_custom_ops=True wraps it with torch.compile / jax.jit)"
        hint = "register_translator(...) lowers it into a native op" if op.external is None else "use a native op"
        return f"{base}; {hint}, or pass warn_fusion_breaks=False to silence this warning"
    return f"Unrecognized op {_op_name(op)!r} breaks partial decode / GPU fusion; pass warn_fusion_breaks=False to silence this warning"


def _classify_op(op: Any) -> tuple[str, bool, bool, str | None, bool]:
    """Return ``(role, preserves_or_crops_decode, view_fusable, break_reason, break_silenced)``."""
    if isinstance(op, (RandomResizedCrop, RandomCrop, CenterCrop, RandomCrop1D, TokenWindow)):
        return (
            "decode_crop",
            True,
            isinstance(op, (RandomResizedCrop, RandomCrop1D, TokenWindow)),
            None,
            False,
        )
    if isinstance(op, Pad1D):
        return ("pad_1d", False, True, None, False)
    if isinstance(op, LogMelSpectrogram):
        return ("spectral_1d", False, True, None, False)
    if isinstance(op, GaussianNoise) and not op.fusable_1d:
        return ("trailing_eager", False, False, None, False)
    if isinstance(op, _AUDIO_TS_FUSABLE_TYPES) or _is_series_mask(op):
        return ("view_1d_fused", getattr(op, "pointwise", False), True, None, False)
    if isinstance(op, (TokenMask, SpanMask)):
        return ("view_text_fused", getattr(op, "pointwise", False), True, None, False)
    if isinstance(op, PackSequences):
        return ("pack_1d", False, False, None, False)
    if isinstance(op, Tokenize):
        return ("tokenize", False, False, None, False)
    if isinstance(op, Flip):
        return ("spatial_commutable", True, True, None, False)
    if isinstance(op, UniformTemporalSubsample):
        return ("temporal_subsample", True, True, None, False)
    if isinstance(op, Resize):
        return ("spatial_full", False, False, None, False)
    if isinstance(op, PatchMask):
        return ("sparse_mask" if op.overwrites else "keep_source_mask", True, True, None, False)
    if isinstance(op, _VIEW_FUSABLE_TYPES):
        return ("view_fused", True, True, None, False)
    if isinstance(op, GaussianBlur):
        return ("trailing_stencil", False, False, None, False)
    if isinstance(op, FittedOp):
        return ("fitted_pointwise", True, True, None, False)
    if isinstance(op, RandomApply):
        inner_role, inner_dec, inner_fus, brk, sil = _classify_node(op.op)
        return (f"conditional({inner_role})", inner_dec, inner_fus, brk, sil)
    if isinstance(op, RandomChoice):
        sub_info = [_classify_node(sub) for sub in op.ops]
        brk = next((x[3] for x in sub_info if x[3] is not None), None)
        sil = all(x[4] for x in sub_info if x[3] is not None) if brk is not None else False
        return ("choice", all(x[1] for x in sub_info), all(x[2] for x in sub_info), brk, sil)
    if isinstance(op, _UnmarkedCallable) or (isinstance(op, Op) and not op.is_recognized):
        return ("unrecognized_break", False, False, _unrecognized_reason(op), False)
    return ("trailing_eager", False, False, None, False)


def _classify_node(node: Any) -> tuple[str, bool, bool, str | None, bool]:
    if isinstance(node, Compose):
        if not node.ops:
            return ("empty", True, True, None, False)
        infos = [_classify_op(op) for op in node.ops]
        brk = next((x[3] for x in infos if x[3] is not None), None)
        sil = all(x[4] for x in infos if x[3] is not None) if brk is not None else False
        return ("compose", all(x[1] for x in infos), all(x[2] for x in infos), brk, sil)
    return _classify_op(node)


def _analyze_branch(name: str, branch: Compose, *, silence: bool = False) -> BranchExplain:
    op_explains: list[OpExplain] = []
    breaks: list[FusionBreak] = []
    enabled = fusion_warnings_enabled(branch)

    has_crop = False
    crop_idx: int | None = None
    crop_name = ""
    commuted_flip = False
    blocked_before_crop: str | None = None
    has_patch_mask = False
    has_tubelet = False
    has_paired = False
    has_rrc = False
    has_view_ops = False
    has_trailing_after_rrc = False

    for idx, op in enumerate(branch.ops):
        role, dec_ok, fusable, brk_reason, brk_silenced = _classify_op(op)
        srcs = op.sources if hasattr(op, "sources") else ("image",)
        tgts = op.targets if hasattr(op, "targets") else srcs
        op_explains.append(
            OpExplain(idx, _op_name(op), srcs, tgts, role, dec_ok, fusable, getattr(op, "translated_from", None))
        )

        if len(srcs) > 1 and isinstance(op, (RandomResizedCrop, Resize, RandomCrop, CenterCrop, Flip)):
            has_paired = True

        if brk_reason is not None:
            breaks.append(
                FusionBreak(name, idx, _op_name(op), brk_reason, silenced=brk_silenced or silence or not enabled)
            )

        if isinstance(op, PatchMask) and op.overwrites:
            has_patch_mask = True
            has_tubelet = has_tubelet or op.is_tubelet

        if not has_crop:
            if isinstance(op, (RandomResizedCrop, RandomCrop, CenterCrop, RandomCrop1D, TokenWindow)):
                if blocked_before_crop is None:
                    has_crop = True
                    crop_idx = idx
                    crop_name = _op_name(op)
                    if isinstance(op, RandomResizedCrop):
                        has_rrc = True
            elif isinstance(op, Flip):
                commuted_flip = True
            elif not (getattr(op, "pointwise", False) or getattr(op, "preserves_origin", False)):
                if blocked_before_crop is None:
                    blocked_before_crop = _op_name(op)
        else:
            if isinstance(op, _VIEW_FUSABLE_TYPES):
                has_view_ops = True
            elif not isinstance(op, PatchMask):
                has_trailing_after_rrc = True

    # Determine decode pushdown classification.
    contrast_pivot: str | None = None
    for op in branch.ops:
        if isinstance(op, ColorJitter) and op.contrast > 0.0:
            contrast_pivot = op.contrast_pivot
            break

    sparse_decode_patches = False
    mask_1d_idx = next((i for i, op in enumerate(branch.ops) if _is_series_mask(op)), None)
    if (
        has_crop
        and crop_idx is not None
        and mask_1d_idx is not None
        and isinstance(branch.ops[crop_idx], RandomCrop1D)
        and all(getattr(op, "pointwise", False) for op in branch.ops[crop_idx + 1 : mask_1d_idx])
    ):
        decode_site = "sparse_patches (RandomCrop1D <- PatchMask)"
        partial_decode = True
        sparse_decode_patches = True
    elif has_crop and crop_idx is not None:
        if (
            has_patch_mask
            and not has_tubelet
            and isinstance(branch.ops[crop_idx], (RandomResizedCrop, RandomCrop, CenterCrop))
        ):
            # Verify no non-sparse-preserving blocker sits between crop and PatchMask.
            # ColorJitter(contrast > 0, contrast_pivot="image") requires the full crop for exact contrast mean.
            sparse_blocked = False
            for op in branch.ops[crop_idx + 1 :]:
                if isinstance(op, PatchMask):
                    break
                if isinstance(op, ColorJitter) and op.contrast > 0.0 and op.contrast_pivot != "view":
                    sparse_blocked = True
                    break
                if not isinstance(op, (Flip, ColorJitter, Grayscale, Solarize, Normalize, FittedOp, ToImage)):
                    sparse_blocked = True
                    break
            if not sparse_blocked:
                prefix = "Flip -> " if commuted_flip else ""
                decode_site = f"sparse_patches ({prefix}{crop_name} <- PatchMask)"
                partial_decode = True
                sparse_decode_patches = True
            else:
                prefix = "Flip -> " if commuted_flip else ""
                decode_site = f"partial_crop ({prefix}{crop_name})"
                partial_decode = True
                sparse_decode_patches = False
        elif commuted_flip:
            decode_site = f"partial_crop_commuted (Flip -> {crop_name})"
            partial_decode = True
        else:
            decode_site = f"partial_crop ({crop_name})"
            partial_decode = True
    elif has_patch_mask and not has_tubelet and blocked_before_crop is None:
        decode_site = "sparse_patches (PatchMask)"
        partial_decode = True
        sparse_decode_patches = True
    else:
        reason = blocked_before_crop or ("no crop op" if branch.ops else "empty")
        decode_site = f"full_frame ({reason})"
        partial_decode = False

    temporal_decode: str | None = None
    temporal_pushdown = False
    site, why_not = pushdown_site(branch.ops)
    if site is not None:
        uts = branch.ops[site]
        temporal_pushdown = True
        temporal_decode = (
            f"UniformTemporalSubsample(num_frames={uts.num_frames}) @ {site} pushed into video decode: only "
            f"{uts.num_frames} frames of each clip window are decoded (all of them when the window is shorter)"
        )
        if partial_decode:
            decode_site += " + temporal_pushdown (UniformTemporalSubsample)"
        else:
            decode_site = "temporal_pushdown (UniformTemporalSubsample)"
        partial_decode = True
    elif why_not is not None:
        temporal_decode = f"UniformTemporalSubsample runs after a full decode of every frame: {why_not}"
        at = next(i for i, op in enumerate(branch.ops) if isinstance(op, UniformTemporalSubsample))
        breaks.append(
            FusionBreak(
                name,
                at,
                "UniformTemporalSubsample",
                f"UniformTemporalSubsample is not pushed into video decode ({why_not}); every frame of the clip is "
                f"decoded before it keeps num_frames of them; pass warn_fusion_breaks=False to silence this warning",
                silenced=silence or not enabled,
            )
        )

    # Determine view fusion classification (both high-level label and static FAST signature).
    is_video = any(s in ("video", "frames", "clip") for s in branch.sources) or any(
        isinstance(op, UniformTemporalSubsample) for op in branch.ops
    )
    mod_prefix = "video" if is_video else "img2d"
    fast_view_sig: tuple[Any, ...] | None = None
    gathers = bool(branch.ops) and isinstance(branch.ops[-1], PatchMask) and not branch.ops[-1].overwrites
    ops_sig = match_ops_signature(branch.ops[:-1] if gathers else branch.ops)
    if ops_sig is not None:
        view_site = ops_sig[1][0]
        fast_view_sig = ops_sig[1]
    elif has_rrc and has_patch_mask:
        view_site = "view_patches" if not has_trailing_after_rrc else "view_patches + trailing"
        if has_tubelet:
            view_site = view_site.replace("view_patches", "view_tubelets", 1)
        piv = "view" if contrast_pivot == "view" else "image"
        fast_view_sig = (f"{mod_prefix}.sparse_patches", piv)
    elif has_paired and has_crop:
        view_site = "paired_spatial"
        fast_view_sig = ("img2d.paired_spatial",)
    elif has_rrc and (has_view_ops or not has_trailing_after_rrc):
        view_site = "view_frames" if not has_trailing_after_rrc else "view_frames + trailing"
        fast_view_sig = ("video.dense_clips",) if is_video else ("img2d.dense_ssl",)
    else:
        view_site = "reference"
    if gathers and view_site != "reference":
        view_site += " + gather"

    return BranchExplain(
        name=name,
        ops=tuple(op_explains),
        decode_site=decode_site,
        view_site=view_site,
        partial_decode=partial_decode,
        sparse_patches=sparse_decode_patches,
        fusion_breaks=tuple(breaks),
        fast_view_signature=fast_view_sig,
        contrast_pivot=contrast_pivot,
        temporal_decode=temporal_decode,
        temporal_pushdown=temporal_pushdown,
    )


def _count_slots(transform: Any) -> int:
    from .compiler import compile_pipeline

    compiled = compile_pipeline(transform, warn_fusion_breaks=False)
    return compiled.num_slots


def fusion_warnings_enabled(node: Any) -> bool:
    """Whether ``FusionBreakWarning`` is enabled for ``node`` (``Compose(..., warn_fusion_breaks=False)`` silences)."""
    if isinstance(node, Compose):
        return node.warn_fusion_breaks
    if isinstance(node, Combinator):
        return any(fusion_warnings_enabled(child) for child in node.children())
    return True


def explain(
    transform: Any,
    *,
    emit_warnings: bool = True,
) -> ExplainReport:
    """Statically analyze a transform pipeline and emit ``FusionBreakWarning`` for unrecognized breaks."""
    branches: list[BranchExplain] = []
    union_decode = False
    silence = not fusion_warnings_enabled(transform)

    if isinstance(transform, MultiView):
        union_decode = len(transform.branches) > 1
        for name, br in zip(transform.names, transform.branches):
            branches.append(_analyze_branch(name, br, silence=silence))
    elif isinstance(transform, Compose):
        # If Compose contains a MultiView, explain its branches too.
        mv_indices = [i for i, op in enumerate(transform.ops) if isinstance(op, MultiView)]
        if mv_indices:
            union_decode = True
            for i, op in enumerate(transform.ops):
                if isinstance(op, MultiView):
                    for name, br in zip(op.names, op.branches):
                        branches.append(_analyze_branch(name, br, silence=silence))
            # Also analyze any non-MultiView prefix/suffix ops.
            other = Compose(
                *[op for op in transform.ops if not isinstance(op, MultiView)],
                warn_fusion_breaks=transform.warn_fusion_breaks,
            )
            if other.ops:
                branches.append(_analyze_branch("post", other, silence=silence))
        else:
            branches.append(_analyze_branch("main", transform, silence=silence))
    else:
        branches.append(_analyze_branch("main", Compose(transform), silence=silence))

    emitted: list[str] = []
    seen = _warned_set(transform)
    for br in branches:
        for fb in br.fusion_breaks:
            if not fb.silenced:
                msg = f"[{fb.branch}#{fb.op_index}] {fb.reason}"
                emitted.append(msg)
                if emit_warnings:
                    seen.add(msg)
                    warnings.warn(msg, FusionBreakWarning, stacklevel=2)

    slot_count = _count_slots(transform)
    return ExplainReport(
        branches=tuple(branches),
        union_decode=union_decode,
        slot_count=slot_count,
        warnings_emitted=tuple(emitted),
    )


def _warned_set(node: Any) -> set[str]:
    """Messages already reported for ``node`` (stored on the node so each pipeline warns once, not per batch)."""
    seen = getattr(node, "_fusion_warned", None)
    if seen is None:
        seen = set()
        try:
            object.__setattr__(node, "_fusion_warned", seen)
        except (AttributeError, TypeError):
            pass
    return seen


def emit_fusion_break_warnings(transform: Any, *, stacklevel: int = 3) -> tuple[str, ...]:
    """Emit a ``FusionBreakWarning`` for each fusion break of ``transform`` not yet reported for this object.

    Used by ``compile()``, ``PlanLoader`` and the first eager call of a pipeline so every break is reported once per
    pipeline (not once per batch). ``explain()`` always reports every break it finds. Returns the new messages.
    """
    from .compiler import CompiledPipeline

    node = transform.transform if isinstance(transform, CompiledPipeline) else transform
    if node is None or not fusion_warnings_enabled(node):
        return ()
    report = explain(node, emit_warnings=False)
    seen = _warned_set(node)
    fresh = [m for m in report.warnings_emitted if m not in seen]
    for msg in fresh:
        seen.add(msg)
        warnings.warn(msg, FusionBreakWarning, stacklevel=stacklevel)
    return tuple(fresh)


def check_fusion_breaks_once(node: Any) -> None:
    """Warn about fusion breaks on the first eager call of ``node`` (and mark its descendants as checked)."""
    if getattr(node, "_fusion_checked", False):
        return
    for sub in walk(node):
        try:
            object.__setattr__(sub, "_fusion_checked", True)
        except (AttributeError, TypeError):
            pass
    emit_fusion_break_warnings(node, stacklevel=5)
