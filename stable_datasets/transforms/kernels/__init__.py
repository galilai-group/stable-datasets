"""Fused view kernels (2D/video, 3D volume, audio, 1D, text), the JAX backend, and the ``FAST`` registry that selects them.

``FAST`` maps a static key ``(stage, codec, signature, device)`` to a fast path, chosen once when a loader or pipeline
is built. There are two stages: ``"decode"`` turns the planned bytes into a padded canvas (for example the GPU JPEG
decode), and ``"view"`` applies the fused view ops (crop, flip, color jitter, normalize, ...) to that canvas or to a
batch of tensors. When nothing matches, the reference ``Op.apply`` path runs instead.
"""

from ...codecs import gpu_jpeg as _gpu_jpeg  # noqa: F401  (registers built-in decode stage JPEG fast paths)
from ...codecs.gpu_jpeg import DecodedCanvas, decode_canvas, decode_canvas_np, pixels_scaled_into, pixels_scaled_np
from . import jax as _jax_fast  # noqa: F401  (lazy JAX backend; zero eager import of jax)
from . import views as _views  # noqa: F401  (registers built-in view stage fast paths)
from .jax import (
    convert_batch_to_jax_layout,
    convert_nchw_to_layout,
    is_jax_array,
    jax_available,
    register_jax_fast_paths,
    require_jax,
    resolve_backend_layout,
    to_jax_array,
    to_jax_batch,
)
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
    view_signature,
)
from .trailing import TrailingCompiled, compile_trailing_op, run_trailing_ops
from .views import (
    MEAN,
    STD,
    BranchViewPlan,
    PipelineViewPlan,
    Views,
    execute_view_fast_canvas,
    execute_view_fast_dict,
    match_view_plan,
    select_view_fast,
    view_frames,
    view_patches,
)


__all__ = [
    "FAST",
    "MEAN",
    "SITES",
    "STD",
    "BranchViewPlan",
    "DecodedCanvas",
    "FastEntry",
    "FastKey",
    "FastSelection",
    "FastStage",
    "PipelineViewPlan",
    "TrailingCompiled",
    "Views",
    "compile_trailing_op",
    "convert_batch_to_jax_layout",
    "convert_nchw_to_layout",
    "cuda_triton_available",
    "decode_canvas",
    "decode_canvas_np",
    "decode_signature",
    "ensure_builtin_fast_paths",
    "execute_view_fast_canvas",
    "execute_view_fast_dict",
    "is_jax_array",
    "jax_available",
    "list_fast",
    "lookup_fast",
    "match_view_plan",
    "normalize_device",
    "pixels_scaled_into",
    "pixels_scaled_np",
    "register_fast",
    "register_jax_fast_paths",
    "require_jax",
    "resolve_backend_layout",
    "run_trailing_ops",
    "select_fast",
    "select_view_fast",
    "to_jax_array",
    "to_jax_batch",
    "unregister_fast",
    "view_frames",
    "view_patches",
    "view_signature",
]
