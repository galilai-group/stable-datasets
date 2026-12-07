"""View-stage fused view fast paths: dense 2D SSL, sparse patch tokens, paired image+mask spatial views, and video clips.

Every view's crop/resample, flip, color jitter (Rec.601 luma contrast + optional hue), grayscale, solarize,
and normalize run fused in one GPU Triton pass (two when contrast jitter is active) directly from a decode-stage
padded ``DecodedCanvas`` ``(B, H_max, W_max, C)`` or decoded video clip ``(B, T, H, W, 3)`` / ``(B, T, 3, H, W)``.

Registered view-stage ``FAST`` entries (looked up statically by ``(stage="view", codec, signature, device)``):

- ``video.dense_clips``: fused ``view_frames`` Triton kernel (+ CPU vectorized path)
- ``img2d.dense_ssl``: fused Triton view kernel reading directly from decode-stage padded ``DecodedCanvas``
- ``img2d.sparse_patches`` & ``video.sparse_patches``: fused ``view_patches`` supporting both exact
  ``contrast_pivot="image"`` and the approximate view-level ``contrast_pivot="view"``
- ``img2d.paired_spatial``: fused/vectorized bilinear image + nearest-neighbor mask (preserving integer dtype)
"""

from __future__ import annotations

from .execute import (
    branch_result,
    execute_view_fast_canvas,
    execute_view_fast_dict,
    prepare_view_launches,
    register_view_fast_paths,
)
from .kernels import MEAN, PATCH, STD, Views, view_frames, view_patches
from .launch import PackedViews, ViewLaunch
from .plan import (
    WHOLE_BATCH_SIGNATURES,
    BranchViewPlan,
    PipelineViewPlan,
    match_view_plan,
    select_view_fast,
)
from .runners import (
    fast_img2d_dense_ssl,
    fast_img2d_paired_spatial,
    fast_img2d_sparse_patches,
    fast_video_dense_clips,
    fast_video_sparse_patches,
)


register_view_fast_paths()

__all__ = [
    "MEAN",
    "PATCH",
    "STD",
    "WHOLE_BATCH_SIGNATURES",
    "BranchViewPlan",
    "PackedViews",
    "PipelineViewPlan",
    "ViewLaunch",
    "Views",
    "branch_result",
    "execute_view_fast_canvas",
    "execute_view_fast_dict",
    "fast_img2d_dense_ssl",
    "fast_img2d_paired_spatial",
    "fast_img2d_sparse_patches",
    "fast_video_dense_clips",
    "fast_video_sparse_patches",
    "match_view_plan",
    "prepare_view_launches",
    "register_view_fast_paths",
    "select_view_fast",
    "view_frames",
    "view_patches",
]
