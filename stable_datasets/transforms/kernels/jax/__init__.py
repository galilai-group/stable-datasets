"""First-class JAX backend (``backend="jax"``) lowering all view-stage fast paths into pure ``jax.jit`` + ``jax.vmap``.

``jax`` is strictly optional: importing this package never imports ``jax``. All JAX imports happen lazily when
``backend="jax"`` is requested or a JAX kernel is invoked, with a clear ``ImportError`` when ``jax`` is absent.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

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
    jax_random_gain,
    jax_random_scale,
    jax_time_mask,
    jax_window_1d,
    jax_zscore_scaler,
    jax_zscore_scaler_inverse,
)
from .img2d import (
    fast_jax_img2d_dense_ssl,
    fast_jax_img2d_paired_spatial,
    fast_jax_img2d_sparse_patches,
    fast_jax_video_dense_clips,
    fast_jax_video_sparse_patches,
    get_jax_trace_counts,
    jax_gaussian_blur,
    reset_jax_trace_counts,
    run_trailing_ops_jax,
)
from .text import (
    fast_jax_text_tokens_window_mask,
    jax_make_attention_mask,
    jax_span_mask,
    jax_token_mask,
    solve_span_params,
)
from .vol3d import (
    fast_jax_vol3d_chunk_crop_norm,
    get_vol3d_trace_count,
    jax_vol3d_chunk_crop_norm,
    reset_vol3d_trace_cache,
)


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
    """Register all JAX view-stage (``"view"``) entries into ``FAST`` under ``device="jax"`` (no eager JAX import)."""
    from ..registry import register_fast

    specs = [
        (
            "img2d",
            ("img2d.dense_ssl",),
            "img2d.dense_ssl.jax",
            fast_jax_img2d_dense_ssl,
            False,
        ),
        (
            "img2d",
            ("img2d.sparse_patches", "image"),
            "img2d.sparse_patches.jax",
            fast_jax_img2d_sparse_patches,
            False,
        ),
        (
            "img2d",
            ("img2d.sparse_patches", "view"),
            "img2d.sparse_patches_c2.jax",
            fast_jax_img2d_sparse_patches,
            True,
        ),
        (
            "img2d",
            ("img2d.paired_spatial",),
            "img2d.paired_spatial.jax",
            fast_jax_img2d_paired_spatial,
            False,
        ),
        (
            "video",
            ("video.dense_clips",),
            "video.dense_clips.jax",
            fast_jax_video_dense_clips,
            False,
        ),
        (
            "video",
            ("video.sparse_patches", "image"),
            "video.sparse_patches.jax",
            fast_jax_video_sparse_patches,
            False,
        ),
        (
            "video",
            ("video.sparse_patches", "view"),
            "video.sparse_patches_c2.jax",
            fast_jax_video_sparse_patches,
            True,
        ),
        (
            "vol3d",
            ("vol3d.chunk_crop_norm",),
            "vol3d.chunk_crop_norm.jax",
            fast_jax_vol3d_chunk_crop_norm,
            False,
        ),
        (
            "audio",
            ("audio.waveform_to_mel",),
            "audio.waveform_to_mel.jax",
            fast_jax_audio_or_ts1d,
            False,
        ),
        (
            "audio",
            ("audio.raw_waveform",),
            "audio.raw_waveform.jax",
            fast_jax_audio_or_ts1d,
            False,
        ),
        (
            "ts1d",
            ("ts1d.window_norm_aug",),
            "ts1d.window_norm_aug.jax",
            fast_jax_audio_or_ts1d,
            False,
        ),
        (
            "text",
            ("text.tokens_window_mask",),
            "text.tokens_window_mask.jax",
            fast_jax_text_tokens_window_mask,
            False,
        ),
    ]

    for codec, sig, name, fn, approx in specs:
        register_fast(
            "view",
            codec,
            sig,
            "jax",
            name=name,
            fn=fn,
            approximate=approx,
            available=jax_available,
            overwrite=True,
        )


__all__ = [
    "BackendType",
    "LayoutType",
    "build_mel_filterbank_np",
    "convert_batch_to_jax_layout",
    "convert_nchw_to_layout",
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
    "jax_window_1d",
    "jax_random_gain",
    "jax_random_scale",
    "jax_span_mask",
    "jax_time_mask",
    "jax_token_mask",
    "jax_vol3d_chunk_crop_norm",
    "jax_zscore_scaler",
    "jax_zscore_scaler_inverse",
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
