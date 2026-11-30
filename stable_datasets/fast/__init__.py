"""Fast GPU/Triton decode, fused view kernels, and two-site ``FAST`` registry."""

from . import gpu_jpeg as _gpu_jpeg  # noqa: F401  (registers built-in Site-1 JPEG fast paths)
from .gpu_jpeg import DecodedCanvas, decode_canvas, decode_canvas_np, pixels_scaled_into, pixels_scaled_np
from .registry import (
    FAST,
    SITES,
    FastEntry,
    FastKey,
    FastSelection,
    FastStage,
    cuda_triton_available,
    decode_signature,
    ensure_builtin_fast_paths,
    list_fast,
    lookup_fast,
    normalize_device,
    register_fast,
    select_fast,
    unregister_fast,
)
from .views import MEAN, STD, Views, draw_views, view_frames, view_patches


__all__ = [
    "FAST",
    "MEAN",
    "SITES",
    "STD",
    "DecodedCanvas",
    "FastEntry",
    "FastKey",
    "FastSelection",
    "FastStage",
    "Views",
    "cuda_triton_available",
    "decode_canvas",
    "decode_canvas_np",
    "decode_signature",
    "draw_views",
    "ensure_builtin_fast_paths",
    "list_fast",
    "lookup_fast",
    "normalize_device",
    "pixels_scaled_into",
    "pixels_scaled_np",
    "register_fast",
    "select_fast",
    "unregister_fast",
    "view_frames",
    "view_patches",
]
