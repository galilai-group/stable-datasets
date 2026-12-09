"""View-stage runners: vectorized torch / Triton kernels and the ``FAST`` entry functions built on them."""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping
from typing import Any

import numpy as np
import torch

from ....core.fallbacks import warn_once
from ..._optional import require_roi_align
from ..trailing import apply_staged, run_trailing_ops, trailing_arrays
from . import cpu, cpu_roi, kernels
from .kernels import PATCH, Views, view_frames, view_patches
from .launch import ViewLaunch, launch_arrays, launch_meta, pack_launches, trailing_key
from .plan import BranchViewPlan


try:
    import triton
except ImportError:  # CPU fast paths still import cleanly
    triton = None


# ===============================================================================================================
# 4. Unified CPU + GPU view-stage View Kernels & Runners
# ===============================================================================================================
def _next_pow2(n: int) -> int:
    p = 1
    while p < n:
        p <<= 1
    return p


def extract_branch_arrays(
    plan: BranchViewPlan,
    branch_params: Any,
    origins: np.ndarray | None,
) -> dict[str, Any]:
    """Extract normalized numpy parameter arrays for one matched single-stream branch."""
    p_list = [branch_params] if plan.is_single_op else branch_params
    rrc = plan.ops[plan.rrc_idx]
    p_rrc = p_list[plan.rrc_idx]
    out_h, out_w = rrc._out_hw()
    in_shapes = np.asarray(p_rrc["_in"], dtype=np.int64)
    b = len(in_shapes)

    boxes = np.asarray(p_rrc["box"], dtype=np.float32).copy()  # (B, 4) [y0, x0, y1, x1]
    pre_flip = (
        np.asarray(p_list[plan.pre_flip_idx]["flip"], dtype=bool)
        if plan.pre_flip_idx is not None
        else np.zeros(b, dtype=bool)
    )
    post_flip = np.zeros(b, dtype=bool)
    for fi in plan.post_flip_indices:
        post_flip ^= np.asarray(p_list[fi]["flip"], dtype=bool)

    # Commute pre-RRC horizontal Flip into mirrored box coordinates + XOR'd post-flip!
    if np.any(pre_flip):
        w_full = in_shapes[:, 1].astype(np.float32)
        new_x0 = w_full - boxes[:, 3]
        new_x1 = w_full - boxes[:, 1]
        boxes[:, 1] = np.where(pre_flip, new_x0, boxes[:, 1])
        boxes[:, 3] = np.where(pre_flip, new_x1, boxes[:, 3])
    total_flip = pre_flip ^ post_flip

    if origins is not None:
        orig = np.asarray(origins, dtype=np.float32)
        boxes[:, 0] -= orig[:, 0]
        boxes[:, 2] -= orig[:, 0]
        boxes[:, 1] -= orig[:, 1]
        boxes[:, 3] -= orig[:, 1]

    sr = rrc.sampling_ratios(in_shapes)

    jitter = None
    hue = None
    has_contrast = False
    if plan.cj_idx is not None:
        p_cj = p_list[plan.cj_idx]
        jitter = np.asarray(p_cj["jitter"], dtype=np.float32).copy()
        if "hue" in p_cj:
            hue = np.asarray(p_cj["hue"], dtype=np.float32)
        has_contrast = bool(np.any(jitter[:, 1] != 1.0))

    if plan.gray_idx is not None:
        gray_arr = np.asarray(p_list[plan.gray_idx]["gray"], dtype=bool)
        if jitter is None:
            jitter = np.ones((b, 4), dtype=np.float32)
            jitter[:, 3] = gray_arr.astype(np.float32)
        else:
            jitter[:, 3] = np.where((jitter[:, 3] != 0.0) | gray_arr, 1.0, 0.0)

    solarize = None
    sol_thresh = 0.5
    if plan.solarize_idx is not None:
        sol_op = plan.ops[plan.solarize_idx]
        solarize = np.asarray(p_list[plan.solarize_idx]["solarize"], dtype=bool)
        sol_thresh = float(sol_op.threshold)

    apply_norm = plan.norm_idx is not None
    norm_scalar = False
    if apply_norm:
        norm_op = plan.ops[plan.norm_idx]
        norm_scalar = len(norm_op.mean) == 1
        mean = norm_op.mean if len(norm_op.mean) == 3 else (norm_op.mean[0],) * 3
        std = norm_op.std if len(norm_op.std) == 3 else (norm_op.std[0],) * 3
    else:
        mean, std = (0.0, 0.0, 0.0), (1.0, 1.0, 1.0)

    patch_idx = None
    patch_hw = (PATCH, PATCH)
    patch_flatten = True
    if plan.patch_mask_idx is not None:
        pm_op = plan.ops[plan.patch_mask_idx]
        if not pm_op.is_tubelet:
            patch_idx = np.asarray(p_list[plan.patch_mask_idx]["patch_idx"], dtype=np.int64)
        patch_hw = pm_op._patch_hw()
        patch_flatten = bool(pm_op.flatten)

    trailing_ops = tuple(plan.ops[ti] for ti in plan.trailing_indices)
    trailing_params = [p_list[ti] for ti in plan.trailing_indices]

    return {
        "B": b,
        "out_h": out_h,
        "out_w": out_w,
        "boxes": boxes,
        "flip": total_flip,
        "sr": sr,
        "jitter": jitter,
        "hue": hue,
        "has_contrast": has_contrast,
        "solarize": solarize,
        "sol_thresh": sol_thresh,
        "apply_norm": apply_norm,
        "norm_scalar": norm_scalar,
        "mean": mean,
        "std": std,
        "patch_idx": patch_idx,
        "patch_hw": patch_hw,
        "patch_flatten": patch_flatten,
        "trailing_ops": trailing_ops,
        "trailing_params": trailing_params,
        "contrast_pivot": plan.contrast_pivot,
        "in_shapes": in_shapes,
    }


def _apply_photometry_torch(
    x: torch.Tensor,
    info: dict[str, Any],
    *,
    is_sparse_tokens: bool = False,
    mu_override: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact vectorized PyTorch photometry matching ``ColorJitter -> Grayscale -> Solarize -> Normalize``.

    Supports dense ``(B, [T,] 3, H, W)`` and sparse ``(B, [T,] S, 3, ph, pw)`` tensors.
    """
    from ...ops import _adjust_hue_torch
    from ...ops.photometric import _channel_constants

    b = info["B"]
    jit = info["jitter"]
    hue = info["hue"]
    sol = info["solarize"]
    dev = x.device
    dtype = x.dtype

    def _bcast(arr: np.ndarray, dt=None) -> torch.Tensor:
        return torch.as_tensor(arr, device=dev, dtype=dt or dtype).view(b, *([1] * (x.ndim - 1)))

    def _lum(y: torch.Tensor) -> torch.Tensor:
        return 0.299 * y[..., 0:1, :, :] + 0.587 * y[..., 1:2, :, :] + 0.114 * y[..., 2:3, :, :]

    if jit is not None:
        b_fac = jit[:, 0]
        if np.any(b_fac != 1.0):
            bf = _bcast(b_fac)
            x = torch.where(bf != 1.0, (x * bf).clamp(0.0, 1.0), x)

        c_fac = jit[:, 1]
        if np.any(c_fac != 1.0):
            cf = _bcast(c_fac)
            if mu_override is not None:
                mu = mu_override
            elif is_sparse_tokens or info["contrast_pivot"] == "view":
                # view-level contrast pivot across all kept tokens/frames in the view
                reduce_dims = tuple(range(1, x.ndim))
                mu = _lum(x).mean(dim=reduce_dims, keepdim=True)
            else:
                # Exact per-image / per-frame contrast pivot
                mu = _lum(x).mean(dim=(-2, -1), keepdim=True)
            x = torch.where(cf != 1.0, ((x - mu) * cf + mu).clamp(0.0, 1.0), x)

        s_fac = jit[:, 2]
        if np.any(s_fac != 1.0):
            sf = _bcast(s_fac)
            lu = _lum(x)
            x = torch.where(sf != 1.0, ((x - lu) * sf + lu).clamp(0.0, 1.0), x)

        if hue is not None and np.any(hue != 0.0) and x.shape[-3] == 3:
            hf = torch.as_tensor(hue, device=dev, dtype=dtype).view(b, *([1] * (x.ndim - 2)))
            nz = _bcast(hue != 0.0, dt=torch.bool)
            x = torch.where(nz, _adjust_hue_torch(x, hf), x)

        g_fac = jit[:, 3]
        if np.any(g_fac != 0.0):
            gm = _bcast(g_fac != 0.0, dt=torch.bool)
            x = torch.where(gm, _lum(x).expand_as(x), x)

    if sol is not None and np.any(sol):
        sm = _bcast(sol, dt=torch.bool)
        x = torch.where(sm & (x >= info["sol_thresh"]), 1.0 - x, x)

    if info["apply_norm"]:
        m, s = _channel_constants(tuple(info["mean"]), tuple(info["std"]), dtype, dev)
        if info.get("norm_scalar"):
            x = (x - m[0]) / s[0]  # a length-1 Normalize is a scalar for any channel count, as in the reference
        else:
            x = (x - m.view(3, 1, 1)) / s.view(3, 1, 1)

    return x


def canvas_geometry(canvas: Any, base_boxes: np.ndarray | None):
    """``(ly0, lx0, vh, vw, origins)`` of a ``DecodedCanvas``: each view's offset inside its canvas slot, its size, and
    its origin relative to ``base_boxes``. Reads only the geometry fields, so it also works before pixels exist."""
    ly0 = (canvas.boxes[:, 0] - canvas.origins[:, 0]).astype(np.int32)
    lx0 = (canvas.boxes[:, 1] - canvas.origins[:, 1]).astype(np.int32)
    vh = (canvas.boxes[:, 2] - canvas.boxes[:, 0]).astype(np.int32)
    vw = (canvas.boxes[:, 3] - canvas.boxes[:, 1]).astype(np.int32)
    origins = canvas.scaled_origin_in_base(base_boxes) if base_boxes is not None else None
    return ly0, lx0, vh, vw, origins


def canvas_branch_supported(channels: np.ndarray, plan: BranchViewPlan) -> bool:
    """Whether a fused view of ``plan`` can read a canvas whose samples have ``channels`` channels."""
    ch_set = set(channels.tolist())
    if len(ch_set) != 1:
        return False
    ch = next(iter(ch_set))
    if ch != 3 and (plan.cj_idx is not None or plan.gray_idx is not None):
        return False
    return not (ch != 3 and plan.norm_idx is not None and len(plan.ops[plan.norm_idx].mean) != 1)


def branch_trailing_arrays(plan: BranchViewPlan, branch_params: Any) -> dict[str, np.ndarray]:
    """The device arrays of a branch's trailing ops, keyed for packing next to its launch arrays."""
    ops = tuple(plan.ops[ti] for ti in plan.trailing_indices)
    if not ops:
        return {}
    p_list = [branch_params] if plan.is_single_op else branch_params
    named = trailing_arrays(ops, [p_list[ti] for ti in plan.trailing_indices])
    return {trailing_key(j, name): a for j, arrays in named.items() for name, a in arrays.items()}


def make_view_launch_parts(plan: BranchViewPlan, branch_params: Any, geometry: Any, base_boxes: np.ndarray | None):
    """``(meta, arrays)`` of one branch's fused launch (see :mod:`.launch`) from its drawn params and canvas geometry.

    ``arrays`` also carries the branch's trailing-op parameters, so one copy stages the whole branch."""
    ly0, lx0, vh, vw, origins = canvas_geometry(geometry, base_boxes)
    info = extract_branch_arrays(plan, branch_params, origins)
    meta = launch_meta(info, vh, vw, ly0, lx0)
    return meta, {**launch_arrays(info, meta, ly0, lx0, vh, vw), **branch_trailing_arrays(plan, branch_params)}


def subsample_frames(source: Any, plan: BranchViewPlan) -> Any:
    """``source`` with the frames of the plan's leading ``UniformTemporalSubsample`` picked from axis 1.

    A no-op when the plan has none, or when the loader's decode already kept exactly those frames."""
    if plan.temporal_idx is None:
        return source
    from ....codecs.gpu_jpeg import DecodedCanvas

    op = plan.ops[plan.temporal_idx]
    pixels = source.canvas if isinstance(source, DecodedCanvas) else source
    if getattr(pixels, "ndim", None) != 5:
        raise ValueError(f"UniformTemporalSubsample needs a (B, T, ...) clip batch, got {tuple(np.shape(pixels))}")
    picked = op.apply_batch_tensor(pixels, {})
    return dataclasses.replace(source, canvas=picked) if isinstance(source, DecodedCanvas) else picked


def _unpack_source_for_canvas(source: Any, base_boxes: np.ndarray | None = None, *, geometry: bool = True):
    """Normalize ``DecodedCanvas`` or 4D/5D tensor into ``(tensor, ly0, lx0, vh, vw, T, is_video, origins)``."""
    from ....codecs.gpu_jpeg import DecodedCanvas

    if isinstance(source, DecodedCanvas):
        raw = source.canvas
        t = torch.from_numpy(raw) if isinstance(raw, np.ndarray) else raw
        ly0, lx0, vh, vw, origins = canvas_geometry(source, base_boxes) if geometry else (None,) * 5
        if t.ndim == 5:
            return t, ly0, lx0, vh, vw, int(t.shape[1]), True, origins, True
        return t, ly0, lx0, vh, vw, 1, False, origins, True

    t = source if isinstance(source, torch.Tensor) else torch.as_tensor(source)
    if t.ndim == 5:
        # Support both (B, T, C, H, W) and (B, T, H, W, 3)
        if t.shape[-1] == 3 and t.shape[2] != 3:
            b, frames_t, h, w, _ = t.shape
            ch_last = True
        else:
            b, frames_t, _, h, w = t.shape
            ch_last = False
        ly0 = np.zeros(b, dtype=np.int32)
        lx0 = np.zeros(b, dtype=np.int32)
        vh = np.full(b, h, dtype=np.int32)
        vw = np.full(b, w, dtype=np.int32)
        return t, ly0, lx0, vh, vw, frames_t, True, None, ch_last

    if t.ndim == 4:
        # Support (B, C, H, W) and (B, H, W, 3)
        if t.shape[-1] == 3 and t.shape[1] != 3:
            b, h, w, _ = t.shape
            ch_last = True
        else:
            b, _, h, w = t.shape
            ch_last = False
        ly0 = np.zeros(b, dtype=np.int32)
        lx0 = np.zeros(b, dtype=np.int32)
        vh = np.full(b, h, dtype=np.int32)
        vw = np.full(b, w, dtype=np.int32)
        return t, ly0, lx0, vh, vw, 1, False, None, ch_last

    raise ValueError(f"Unsupported input shape {tuple(t.shape)} for view stage kernel")


def _pack_single_launch(
    info: dict[str, Any], ly0, lx0, vh, vw, src_t: torch.Tensor, trailing: dict[str, np.ndarray] | None = None
) -> ViewLaunch:
    """One branch's launch inputs (and its trailing ops' parameters) packed and copied to ``src_t``'s device at once."""
    meta = launch_meta(info, vh, vw, ly0, lx0)
    packed = pack_launches([(meta, {**launch_arrays(info, meta, ly0, lx0, vh, vw), **(trailing or {})})])
    return packed.to(src_t.device).launch(0)


def use_tensor_core_video(m: dict[str, Any], src_t: torch.Tensor, frames_t: int, ch_last: bool, sparse: bool) -> bool:
    """Whether a video launch can take the tensor-core ``view_frames`` / ``view_patches`` kernels instead of the generic
    canvas kernel.

    Those kernels read every sample as the whole ``(T, H, W, 3)`` canvas: they ignore each sample's own offset
    (``ly0`` / ``lx0``, nonzero for a JPEG crop that starts mid-MCU) and valid size (``vh`` / ``vw``, smaller than the
    canvas when clips of different sizes are padded together), and the dense kernel pivots contrast per frame only. Any
    of those makes the generic kernel, which honours them, the only correct one."""
    if not (
        frames_t >= 1
        and src_t.ndim == 5
        and ch_last
        and src_t.is_contiguous()
        and src_t.dtype == torch.uint8
        and m["out_h"] == m["out_w"]
        and m["out_h"] % PATCH == 0
        and (not sparse or tuple(m["patch_hw"]) == (PATCH, PATCH))
        and not m["has_hue"]
        and not m["has_sol"]
        and m["apply_norm"]
        and m["uniform_sr"]
    ):
        return False
    pivot_frame = m["contrast_pivot"] != "view"
    if m["has_contrast"] and (pivot_frame == sparse):
        return False  # sparse tokens pivot per view only; dense frames per frame only
    if not (m["zero_offsets"] and m["uniform_hw"] and (m["vh0"], m["vw0"]) == tuple(src_t.shape[2:4])):
        return False
    return 16 * m["max_side"] / m["out_h"] + 4 <= 64 and 64 <= min(m["vh0"], m["vw0"])


def _launch_canvas_triton(
    src_t: torch.Tensor,
    frames_t: int,
    ch_last: bool,
    launch: ViewLaunch,
    *,
    sparse: bool,
) -> torch.Tensor:
    """Launch fused Triton ``_canvas_view_kernel`` (+ pass 2 when contrast jitter is active) on CUDA.

    ``launch`` carries the branch's host scalars (``meta``) and its per-sample arrays as device views of one packed
    buffer (``fields``), so this function issues no host-to-device copy of its own.
    """
    dev = src_t.device
    m, f = launch.meta, launch.fields
    b = m["B"]
    out_h, out_w = m["out_h"], m["out_w"]
    ph, pw = m["patch_hw"]
    gh, gw = out_h // ph, out_w // pw

    if src_t.ndim == 5:
        if ch_last:
            sb, st, sy, sx, sc = src_t.stride(0), src_t.stride(1), src_t.stride(2), src_t.stride(3), src_t.stride(4)
        else:
            sb, st, sc, sy, sx = src_t.stride(0), src_t.stride(1), src_t.stride(2), src_t.stride(3), src_t.stride(4)
    else:
        st = 0
        if ch_last:
            sb, sy, sx, sc = src_t.stride(0), src_t.stride(1), src_t.stride(2), src_t.stride(3)
        else:
            sb, sc, sy, sx = src_t.stride(0), src_t.stride(1), src_t.stride(2), src_t.stride(3)

    sample_idx_t, ly0_t, lx0_t, vh_t, vw_t = f["sample_idx"], f["ly0"], f["lx0"], f["vh"], f["vw"]
    box_t, flip_t, sr_t = f["boxes"], f["flip"], f["sr"]

    has_jitter = m["has_jitter"]
    need_pass2 = bool(m["has_contrast"])
    jit_t = f["jitter"] if has_jitter else box_t
    has_hue = m["has_hue"]
    hue_t = f["hue"] if has_hue else box_t
    has_sol = m["has_sol"]
    sol_t = f["solarize"] if has_sol else flip_t

    is_uint8 = src_t.dtype == torch.uint8
    apply_norm = bool(m["apply_norm"])
    pivot_frame = m["contrast_pivot"] != "view"
    mean = m["mean"]
    std = m["std"]

    # Fast dispatch to tensor-core video _view_kernel when uniform clip meets all tensor-core preconditions.
    if use_tensor_core_video(m, src_t, frames_t, ch_last, sparse):
        box_xyxy = box_t[:, [1, 0, 3, 2]].contiguous()
        views_p = Views(
            box=box_xyxy,
            flip=flip_t.bool(),
            jitter=jit_t if has_jitter else None,
            size=out_h,
            sampling_ratio=m["sr0"],
            B=b,
            max_side=m["max_side"],
        )
        if not sparse:
            return view_frames(src_t, views_p, mean=mean, std=std)
        sp_idx = f["patch_idx"].to(torch.int64)  # (B, S_sp)
        t_off = torch.arange(frames_t, dtype=torch.int64, device=dev) * (gh * gw)
        st_idx = (t_off[None, :, None] + sp_idx[:, None, :]).reshape(b, frames_t * sp_idx.shape[1])
        piv = "view" if not pivot_frame else "frame"
        toks = view_patches(src_t, views_p, st_idx, pivot=piv, mean=mean, std=std)
        s_sp = sp_idx.shape[1]
        if m["patch_flatten"]:
            return toks.view(b, frames_t, s_sp, 3 * PATCH * PATCH)
        return toks.view(b, frames_t, s_sp, 3, PATCH, PATCH)

    # General Triton _canvas_view_kernel path (handles DecodedCanvas, heterogeneous bounds, hue, solarize, any size/patch)
    if sparse:
        sp_idx = f["patch_idx"]  # (B, S_sp) int32
        s_sp = m["s_sp"]
        if frames_t > 1:
            t_off = torch.arange(frames_t, dtype=torch.int32, device=dev) * (gh * gw)
            idx_t = (t_off[None, :, None] + sp_idx[:, None, :]).reshape(b, frames_t * s_sp).contiguous()
            total_s = frames_t * s_sp
        else:
            idx_t = sp_idx.contiguous()
            total_s = s_sp
        bh_p = max(4, _next_pow2(ph))
        bw_p = max(4, _next_pow2(pw))
    else:
        idx_t = sr_t
        total_s = 0
        bh_p = bw_p = 16

    # Case A: Sparse + exact full-image contrast pivot ("image") -> pass 1 dense into temp buffer, pass 2 gathers S patches!
    gather_from_dense = sparse and need_pass2 and pivot_frame
    run_pass1_dense = (not sparse) or gather_from_dense

    if run_pass1_dense:
        bh1, bw1 = 16, 16
        nty = (out_h + bh1 - 1) // bh1
        ntx = (out_w + bw1 - 1) // bw1
        buf1 = torch.empty((b, frames_t, 3, out_h, out_w), dtype=torch.float32, device=dev)
        grid1 = (b * frames_t * nty * ntx,)
    else:
        bh1, bw1 = bh_p, bw_p
        nty = ntx = 1
        buf1 = torch.empty((b, total_s, 3, ph, pw), dtype=torch.float32, device=dev)
        grid1 = (b * total_s,)

    gsum = (
        torch.zeros((b * frames_t if pivot_frame else b, 2), dtype=torch.float32, device=dev) if need_pass2 else buf1
    )

    kernels._canvas_view_kernel[grid1](
        src_t,
        sb,
        st,
        sy,
        sx,
        sc,
        sample_idx_t,
        ly0_t,
        lx0_t,
        vh_t,
        vw_t,
        box_t,
        flip_t,
        sr_t,
        jit_t,
        hue_t,
        sol_t,
        idx_t,
        gsum,
        buf1,
        out_h,
        out_w,
        frames_t,
        total_s,
        ph,
        pw,
        gw,
        ntx,
        nty,
        float(m["sol_thresh"]),
        float(mean[0]),
        float(mean[1]),
        float(mean[2]),
        float(std[0]),
        float(std[1]),
        float(std[2]),
        BH=bh1,
        BW=bw1,
        DENSE=run_pass1_dense,
        IS_UINT8=is_uint8,
        NEED_PASS2=need_pass2,
        HAS_JITTER=has_jitter,
        HAS_HUE=has_hue,
        HAS_SOLARIZE=has_sol,
        APPLY_NORM=apply_norm,
        PIVOT_FRAME=pivot_frame,
        num_warps=4,
    )

    if need_pass2:
        if sparse:
            out_t = (
                torch.empty((b, total_s, 3, ph, pw), dtype=torch.float32, device=dev) if gather_from_dense else buf1
            )
            grid2 = (b * total_s,)
            bh2, bw2 = bh_p, bw_p
        else:
            out_t = buf1
            grid2 = grid1
            bh2, bw2 = bh1, bw1
        kernels._canvas_jitter_kernel[grid2](
            buf1,
            out_t,
            idx_t,
            jit_t,
            hue_t,
            sol_t,
            gsum,
            out_h,
            out_w,
            frames_t,
            total_s,
            ph,
            pw,
            gw,
            ntx,
            nty,
            float(m["sol_thresh"]),
            float(mean[0]),
            float(mean[1]),
            float(mean[2]),
            float(std[0]),
            float(std[1]),
            float(std[2]),
            BH=bh2,
            BW=bw2,
            DENSE=not sparse,
            GATHER_FROM_DENSE=gather_from_dense,
            HAS_HUE=has_hue,
            HAS_SOLARIZE=has_sol,
            APPLY_NORM=apply_norm,
            PIVOT_FRAME=pivot_frame,
            num_warps=4,
        )
    else:
        out_t = buf1

    if sparse:
        s_sp = m["s_sp"]
        if frames_t > 1:
            if m["patch_flatten"]:
                return out_t.reshape(b, frames_t, s_sp, 3 * ph * pw)
            return out_t.reshape(b, frames_t, s_sp, 3, ph, pw)
        if m["patch_flatten"]:
            return out_t.reshape(b, s_sp, 3 * ph * pw)
        return out_t.reshape(b, s_sp, 3, ph, pw)

    return out_t if frames_t > 1 else out_t.squeeze(1)


def _dense_crops_u8(src_t, ly0, lx0, vh, vw, frames_t, is_video, info) -> torch.Tensor:
    """The dense view's crops of uint8 channels-last frames, each sample's valid region and box as in
    ``_run_dense_cpu_or_torch``, without converting the canvas to float: (B, [T,] 3, out_h, out_w) in [0, 1]."""
    b, T = info["B"], frames_t if is_video else 1
    frames = np.ascontiguousarray(src_t.numpy()).reshape(b * T, *src_t.shape[-3:])
    geo = np.stack([np.repeat(a, T) for a in (ly0, lx0, vh, vw)], 1).astype(np.int64)
    crops = cpu_roi.roi_align_u8(
        frames, geo, np.repeat(info["boxes"], T, axis=0), np.repeat(info["sr"], T), (info["out_h"], info["out_w"])
    )
    crops = torch.from_numpy(crops)
    return crops.view(b, T, *crops.shape[-3:]) if is_video else crops


def _run_dense_cpu_or_torch(
    src_t: torch.Tensor,
    ly0: np.ndarray,
    lx0: np.ndarray,
    vh: np.ndarray,
    vw: np.ndarray,
    frames_t: int,
    is_video: bool,
    ch_last: bool,
    info: dict[str, Any],
) -> torch.Tensor:
    """Vectorized PyTorch dense view path (CPU or CUDA fallback) reading directly from ``DecodedCanvas`` or tensor."""
    roi_align = require_roi_align()

    fast = (cpu.dense_clips if is_video else cpu.dense_views)(src_t, (ly0, lx0, vh, vw), ch_last, info)
    if fast is not None:
        return fast

    b = info["B"]
    out_h, out_w = info["out_h"], info["out_w"]
    boxes = info["boxes"]
    sr_arr = info["sr"]
    dev = src_t.device

    uniform_bounds = (
        len(set(ly0.tolist())) == 1
        and len(set(lx0.tolist())) == 1
        and len(set(vh.tolist())) == 1
        and len(set(vw.tolist())) == 1
        and int(ly0[0]) == 0
        and int(lx0[0]) == 0
        and int(vh[0]) == (src_t.shape[-3] if ch_last else src_t.shape[-2])
        and int(vw[0]) == (src_t.shape[-2] if ch_last else src_t.shape[-1])
        and len(set(sr_arr.tolist())) == 1
    )

    if ch_last and dev.type == "cpu" and src_t.dtype == torch.uint8 and src_t.shape[-1] == 3 and cpu_roi.available():
        crops = _dense_crops_u8(src_t, ly0, lx0, vh, vw, frames_t, is_video, info)
    elif uniform_bounds:
        if is_video:
            frames = src_t.permute(0, 1, 4, 2, 3) if ch_last else src_t
            frames = frames.reshape(b * frames_t, *frames.shape[-3:])
        else:
            frames = src_t.permute(0, 3, 1, 2) if ch_last else src_t
        frames_f = frames.float() if frames.is_floating_point() else frames.float().div(255.0)
        box_xyxy = torch.as_tensor(boxes[:, [1, 0, 3, 2]], dtype=torch.float32, device=dev)
        if frames_t > 1:
            box_xyxy = box_xyxy.repeat_interleave(frames_t, dim=0)
        b_ids = torch.arange(b * frames_t, dtype=torch.float32, device=dev).unsqueeze(1)
        rois = torch.cat([b_ids, box_xyxy], dim=1)
        crops = roi_align(frames_f, rois, (out_h, out_w), 1.0, int(sr_arr[0]), aligned=True)
        if is_video:
            crops = crops.view(b, frames_t, *crops.shape[-3:])
    else:
        # Heterogeneous DecodedCanvas slices: extract each sample's valid sub-region once, then roi_align.
        per_sample = []
        for i in range(b):
            y0_c, x0_c = int(ly0[i]), int(lx0[i])
            y1_c, x1_c = y0_c + int(vh[i]), x0_c + int(vw[i])
            if is_video:
                sl = (
                    src_t[i, :, y0_c:y1_c, x0_c:x1_c, :].permute(0, 3, 1, 2)
                    if ch_last
                    else src_t[i, :, :, y0_c:y1_c, x0_c:x1_c]
                )
                f_i = sl.float() if sl.is_floating_point() else sl.float().div(255.0)
                by0, bx0, by1, bx1 = (float(v) for v in boxes[i])
                rois = torch.tensor(
                    [[k, bx0, by0, bx1, by1] for k in range(frames_t)], dtype=torch.float32, device=dev
                )
                per_sample.append(roi_align(f_i, rois, (out_h, out_w), 1.0, int(sr_arr[i]), aligned=True))
            else:
                sl = (
                    src_t[i, y0_c:y1_c, x0_c:x1_c, :].permute(2, 0, 1)
                    if ch_last
                    else src_t[i, :, y0_c:y1_c, x0_c:x1_c]
                )
                f_i = (sl.float() if sl.is_floating_point() else sl.float().div(255.0)).unsqueeze(0)
                by0, bx0, by1, bx1 = (float(v) for v in boxes[i])
                rois = torch.tensor([[0.0, bx0, by0, bx1, by1]], dtype=torch.float32, device=dev)
                per_sample.append(roi_align(f_i, rois, (out_h, out_w), 1.0, int(sr_arr[i]), aligned=True).squeeze(0))
        crops = torch.stack(per_sample, dim=0)

    flips = info["flip"]
    if np.any(flips):
        if np.all(flips):
            crops = crops.flip(-1)
        else:
            fm = torch.as_tensor(flips, dtype=torch.bool, device=dev).view(b, *([1] * (crops.ndim - 1)))
            crops = torch.where(fm, crops.flip(-1), crops)

    return _apply_photometry_torch(crops, info, is_sparse_tokens=False)


def _run_sparse_cpu_or_torch(
    src_t: torch.Tensor,
    ly0: np.ndarray,
    lx0: np.ndarray,
    vh: np.ndarray,
    vw: np.ndarray,
    frames_t: int,
    is_video: bool,
    ch_last: bool,
    info: dict[str, Any],
) -> torch.Tensor:
    """Sparse patch view path (CPU or CUDA fallback) driven directly by ``PatchMask`` ``token_footprints``.

    When ``contrast_pivot == 'view'`` or contrast is inactive, NEVER materializes or reads unkept pixels:
    samples only the ``S`` kept patch footprints via batched ``roi_align(..., output_size=(ph, pw))``.
    When ``contrast_pivot == 'image'`` and contrast is active, computes the exact full-frame contrast pivot
    first and gathers the ``S`` kept patches.
    """
    roi_align = require_roi_align()

    b = info["B"]
    out_h, out_w = info["out_h"], info["out_w"]
    ph, pw = info["patch_hw"]
    gh, gw = out_h // ph, out_w // pw
    patch_idx = info["patch_idx"]  # (B, S)
    s = patch_idx.shape[1]
    dev = src_t.device

    # Exact full-image contrast pivot with active contrast needs full frame luma mean
    if info["has_contrast"] and info["contrast_pivot"] != "view":
        dense = _run_dense_cpu_or_torch(src_t, ly0, lx0, vh, vw, frames_t, is_video, ch_last, info)
        c = dense.shape[-3]
        lead = dense.shape[:-3]
        patches = (
            dense.reshape(*lead, c, gh, ph, gw, pw).movedim((-4, -2), (-5, -4)).reshape(*lead, gh * gw, c * ph * pw)
        )
        idx_t = torch.as_tensor(patch_idx, dtype=torch.long, device=dev)
        view_shape = (b, *([1] * (len(lead) - 1)), s, 1)
        kept = torch.gather(patches, dim=len(lead), index=idx_t.view(*view_shape).expand(*lead, s, c * ph * pw))
        return kept if info["patch_flatten"] else kept.reshape(*lead, s, c, ph, pw)

    fast = (cpu.sparse_clips if is_video else cpu.sparse_views)(src_t, (ly0, lx0, vh, vw), ch_last, info)
    if fast is not None:
        if not info["patch_flatten"]:
            return fast
        return fast.reshape(b, frames_t, s, -1) if is_video else fast.reshape(b, s, -1)

    # True sparse path: compute ONLY the S kept patch footprints (never touches unkept pixels!)
    boxes = info["boxes"]
    flips = info["flip"]
    sr_arr = info["sr"]
    prow = patch_idx // gw  # (B, S)
    pcol = patch_idx % gw
    scol = np.where(flips[:, None], gw - 1 - pcol, pcol)

    by0 = boxes[:, 0:1]
    bx0 = boxes[:, 1:2]
    bh = (boxes[:, 2:3] - by0) * (ph / float(out_h))
    bw = (boxes[:, 3:4] - bx0) * (pw / float(out_w))
    py0 = by0 + prow * bh
    px0 = bx0 + scol * bw
    py1 = py0 + bh
    px1 = px0 + bw
    # (B, S, 4) in [x0, y0, x1, y1] order for torchvision roi_align
    patch_boxes = np.stack([px0, py0, px1, py1], axis=-1).astype(np.float32)

    uniform_bounds = (
        len(set(ly0.tolist())) == 1
        and len(set(lx0.tolist())) == 1
        and len(set(vh.tolist())) == 1
        and len(set(vw.tolist())) == 1
        and int(ly0[0]) == 0
        and int(lx0[0]) == 0
        and int(vh[0]) == (src_t.shape[-3] if ch_last else src_t.shape[-2])
        and int(vw[0]) == (src_t.shape[-2] if ch_last else src_t.shape[-1])
        and len(set(sr_arr.tolist())) == 1
    )

    if uniform_bounds:
        if is_video:
            frames = src_t.permute(0, 1, 4, 2, 3) if ch_last else src_t
            frames = frames.reshape(b * frames_t, *frames.shape[-3:])
        else:
            frames = src_t.permute(0, 3, 1, 2) if ch_last else src_t
        frames_f = frames.float() if frames.is_floating_point() else frames.float().div(255.0)
        pb_t = torch.as_tensor(patch_boxes, dtype=torch.float32, device=dev)  # (B, S, 4)
        if is_video:
            pb_t = pb_t[:, None, :, :].expand(b, frames_t, s, 4).reshape(b * frames_t * s, 4)
            f_ids = torch.arange(b * frames_t, dtype=torch.float32, device=dev).repeat_interleave(s).unsqueeze(1)
        else:
            pb_t = pb_t.reshape(b * s, 4)
            f_ids = torch.arange(b, dtype=torch.float32, device=dev).repeat_interleave(s).unsqueeze(1)
        rois = torch.cat([f_ids, pb_t], dim=1)
        toks = roi_align(frames_f, rois, (ph, pw), 1.0, int(sr_arr[0]), aligned=True)
        c = toks.shape[1]
        toks = toks.view(b, frames_t, s, c, ph, pw) if is_video else toks.view(b, s, c, ph, pw)
    else:
        per_sample = []
        for i in range(b):
            y0_c, x0_c = int(ly0[i]), int(lx0[i])
            y1_c, x1_c = y0_c + int(vh[i]), x0_c + int(vw[i])
            pb_i = torch.as_tensor(patch_boxes[i], dtype=torch.float32, device=dev)  # (S, 4)
            if is_video:
                sl = (
                    src_t[i, :, y0_c:y1_c, x0_c:x1_c, :].permute(0, 3, 1, 2)
                    if ch_last
                    else src_t[i, :, :, y0_c:y1_c, x0_c:x1_c]
                )
                f_i = sl.float() if sl.is_floating_point() else sl.float().div(255.0)
                f_ids = torch.arange(frames_t, dtype=torch.float32, device=dev).repeat_interleave(s).unsqueeze(1)
                rois = torch.cat([f_ids, pb_i.unsqueeze(0).expand(frames_t, s, 4).reshape(frames_t * s, 4)], dim=1)
                tk = roi_align(f_i, rois, (ph, pw), 1.0, int(sr_arr[i]), aligned=True)
                per_sample.append(tk.view(frames_t, s, tk.shape[1], ph, pw))
            else:
                sl = (
                    src_t[i, y0_c:y1_c, x0_c:x1_c, :].permute(2, 0, 1)
                    if ch_last
                    else src_t[i, :, y0_c:y1_c, x0_c:x1_c]
                )
                f_i = (sl.float() if sl.is_floating_point() else sl.float().div(255.0)).unsqueeze(0)
                rois = torch.cat([torch.zeros((s, 1), dtype=torch.float32, device=dev), pb_i], dim=1)
                per_sample.append(roi_align(f_i, rois, (ph, pw), 1.0, int(sr_arr[i]), aligned=True))
        toks = torch.stack(per_sample, dim=0)

    if np.any(flips):
        if np.all(flips):
            toks = toks.flip(-1)
        else:
            fm = torch.as_tensor(flips, dtype=torch.bool, device=dev).view(b, *([1] * (toks.ndim - 1)))
            toks = torch.where(fm, toks.flip(-1), toks)

    toks = _apply_photometry_torch(toks, info, is_sparse_tokens=True)
    if info["patch_flatten"]:
        return toks.reshape(*toks.shape[:-3], toks.shape[-3] * ph * pw)
    return toks


def _triton_on(t: torch.Tensor) -> bool:
    """True for a CUDA tensor with Triton installed; a CUDA tensor without Triton runs the PyTorch path (warns once)."""
    if triton is None and t.is_cuda:
        warn_once(
            "triton:missing",
            "CUDA view kernels run as plain PyTorch ops because Triton is not installed",
            fix="pip install triton (it ships with CUDA builds of PyTorch)",
            stacklevel=3,
        )
    return triton is not None and t.is_cuda


def _can_use_triton_canvas(src_t: torch.Tensor, channels_ok: bool) -> bool:
    return _triton_on(src_t) and channels_ok and src_t.dtype in (torch.uint8, torch.float32)


def _execute_single_stream_branch(
    source: Any,
    plan: BranchViewPlan,
    branch_params: Any,
    *,
    base_boxes: np.ndarray | None = None,
    sparse: bool = False,
    reference: bool = False,
    launch: ViewLaunch | None = None,
) -> torch.Tensor | None:
    """Execute one matched single-stream view-stage branch on a ``DecodedCanvas`` or batched tensor.

    Returns ``None`` if the runtime tensor has incompatible channels (e.g. mixed 1-ch and 3-ch images in
    one batch) so the caller falls back cleanly to per-sample execution. ``launch`` is the branch's packed CUDA
    launch inputs when a worker already built them (:func:`prepare_view_launches`); without it the launch inputs
    are extracted and packed here, in one host-to-device copy.
    """
    from ....codecs.gpu_jpeg import DecodedCanvas

    source = subsample_frames(source, plan)
    if isinstance(source, DecodedCanvas):
        if launch is None and not canvas_branch_supported(source.channels, plan):
            return None
        ch = int(source.channels[0]) if len(source.channels) else 3
    else:
        t_chk = source if isinstance(source, torch.Tensor) else torch.as_tensor(source)
        ch = (
            t_chk.shape[-1]
            if (t_chk.ndim in (4, 5) and t_chk.shape[-1] == 3 and t_chk.shape[-3] != 3)
            else t_chk.shape[-3]
        )

    prepacked = launch is not None and isinstance(source, DecodedCanvas)
    src_t, ly0, lx0, vh, vw, frames_t, is_video, origins, ch_last = _unpack_source_for_canvas(
        source, base_boxes=base_boxes, geometry=not prepacked
    )
    tubelet_mask = plan.ops[plan.patch_mask_idx] if plan.patch_mask_idx is not None else None
    if tubelet_mask is not None and not tubelet_mask.is_tubelet:
        tubelet_mask = None
    if tubelet_mask is not None:
        sparse = False

    tubelet_done = False
    if _can_use_triton_canvas(src_t, channels_ok=(ch == 3)):
        if launch is None:
            launch = _pack_single_launch(
                extract_branch_arrays(plan, branch_params, origins),
                ly0, lx0, vh, vw, src_t,
                branch_trailing_arrays(plan, branch_params),
            )  # fmt: skip
        out = _launch_canvas_triton(src_t, frames_t, ch_last, launch, sparse=sparse)
    else:
        info = extract_branch_arrays(plan, branch_params, origins)
        out = None
        if tubelet_mask is not None and is_video:
            p_list = [branch_params] if plan.is_single_op else branch_params
            out = cpu.tubelet_tokens(
                src_t, (ly0, lx0, vh, vw), ch_last, info,
                tubelet_mask.tubelet_indices(p_list[plan.patch_mask_idx], frames_t), tubelet_mask.tubelet_size,
            )  # fmt: skip
            tubelet_done = out is not None
            if tubelet_done and tubelet_mask.flatten:
                out = out.flatten(2)
        if tubelet_done:
            pass
        elif sparse:
            out = _run_sparse_cpu_or_torch(src_t, ly0, lx0, vh, vw, frames_t, is_video, ch_last, info)
        else:
            out = _run_dense_cpu_or_torch(src_t, ly0, lx0, vh, vw, frames_t, is_video, ch_last, info)

    if tubelet_mask is not None and not tubelet_done:
        p_list = [branch_params] if plan.is_single_op else branch_params
        out = tubelet_mask.apply_batch_tensor(out, p_list[plan.patch_mask_idx])

    trailing_ops = tuple(plan.ops[ti] for ti in plan.trailing_indices)
    if trailing_ops:
        p_list = [branch_params] if plan.is_single_op else branch_params
        out = run_trailing_ops(
            trailing_ops,
            [p_list[ti] for ti in plan.trailing_indices],
            out,
            reference=reference,
            staged=None if launch is None else launch.trailing,
        )
    return out


def _paired_nearest_crop_flip(
    mask: torch.Tensor,
    boxes: np.ndarray,
    pre_flip: np.ndarray,
    post_flip: np.ndarray,
    out_h: int,
    out_w: int,
) -> torch.Tensor:
    """Nearest-neighbor crop + pre/post horizontal flip preserving exact integer/bool mask dtype."""
    b = mask.shape[0]
    vh, vw = mask.shape[-2], mask.shape[-1]
    dev = mask.device

    if _triton_on(mask) and mask.ndim in (3, 4):
        squeeze_c = mask.ndim == 3
        m4 = mask.unsqueeze(1) if squeeze_c else mask
        c = m4.shape[1]
        out = torch.empty((b, c, out_h, out_w), dtype=mask.dtype, device=dev)
        bh, bw = 16, 16
        nty = (out_h + bh - 1) // bh
        ntx = (out_w + bw - 1) // bw
        box_t = torch.as_tensor(boxes, dtype=torch.float32, device=dev).contiguous()
        pre_t = torch.as_tensor(pre_flip.astype(np.uint8), dtype=torch.uint8, device=dev)
        post_t = torch.as_tensor(post_flip.astype(np.uint8), dtype=torch.uint8, device=dev)
        kernels._paired_nearest_kernel[(b * c * nty * ntx,)](
            m4,
            out,
            m4.stride(0),
            m4.stride(1),
            m4.stride(2),
            m4.stride(3),
            box_t,
            pre_t,
            post_t,
            vh,
            vw,
            c,
            out_h,
            out_w,
            ntx,
            nty,
            BH=bh,
            BW=bw,
            num_warps=4,
        )
        return out.squeeze(1) if squeeze_c else out

    # Vectorized PyTorch exact nearest-neighbor gather (CPU or arbitrary leading dims)
    box_t = torch.as_tensor(boxes, dtype=torch.float32, device=dev)
    y0, x0, y1, x1 = box_t[:, 0:1], box_t[:, 1:2], box_t[:, 2:3], box_t[:, 3:4]
    bin_h = (y1 - y0) / out_h
    bin_w = (x1 - x0) / out_w
    ry = torch.arange(out_h, device=dev, dtype=torch.float32).unsqueeze(0) + 0.5
    rx = torch.arange(out_w, device=dev, dtype=torch.float32).unsqueeze(0) + 0.5
    ys = torch.floor(y0 + ry * bin_h).long().clamp(0, vh - 1)  # (B, out_h)
    xs = torch.floor(x0 + rx * bin_w).long().clamp(0, vw - 1)  # (B, out_w)

    if np.any(post_flip):
        pf_t = torch.as_tensor(post_flip, dtype=torch.bool, device=dev).unsqueeze(1)
        xs = torch.where(pf_t, xs.flip(-1), xs)
    if np.any(pre_flip):
        pr_t = torch.as_tensor(pre_flip, dtype=torch.bool, device=dev).unsqueeze(1)
        xs = torch.where(pr_t, (vw - 1) - xs, xs)

    b_idx = torch.arange(b, device=dev, dtype=torch.long)
    if mask.ndim == 3:
        return mask[b_idx[:, None, None], ys[:, :, None], xs[:, None, :]]
    lead_mid = mask.shape[1:-2]
    flat = mask.reshape(b, -1, vh, vw)
    out = flat[
        b_idx[:, None, None, None],
        torch.arange(flat.shape[1], device=dev)[None, :, None, None],
        ys[:, None, :, None],
        xs[:, None, None, :],
    ]
    return out.reshape(b, *lead_mid, out_h, out_w)


def fast_img2d_dense_ssl(
    source: Any,
    plan: BranchViewPlan,
    branch_params: Any,
    *,
    base_boxes: np.ndarray | None = None,
    reference: bool = False,
    launch: ViewLaunch | None = None,
) -> torch.Tensor | None:
    """View-stage ``FAST`` entry for ``img2d.dense_ssl``."""
    return _execute_single_stream_branch(
        source,
        plan,
        branch_params,
        base_boxes=base_boxes,
        sparse=False,
        reference=reference,
        launch=launch,
    )


def fast_img2d_sparse_patches(
    source: Any,
    plan: BranchViewPlan,
    branch_params: Any,
    *,
    base_boxes: np.ndarray | None = None,
    reference: bool = False,
    launch: ViewLaunch | None = None,
) -> torch.Tensor | None:
    """View-stage ``FAST`` entry for ``img2d.sparse_patches`` (exact ``image`` and approximate ``view`` contrast pivots)."""
    return _execute_single_stream_branch(
        source,
        plan,
        branch_params,
        base_boxes=base_boxes,
        sparse=True,
        reference=reference,
        launch=launch,
    )


def fast_video_dense_clips(
    source: Any,
    plan: BranchViewPlan,
    branch_params: Any,
    *,
    base_boxes: np.ndarray | None = None,
    reference: bool = False,
    launch: ViewLaunch | None = None,
) -> torch.Tensor | None:
    """View-stage ``FAST`` entry for ``video.dense_clips`` (fused ``view_frames`` Triton kernel + CPU path)."""
    return _execute_single_stream_branch(
        source,
        plan,
        branch_params,
        base_boxes=base_boxes,
        sparse=False,
        reference=reference,
        launch=launch,
    )


def fast_video_sparse_patches(
    source: Any,
    plan: BranchViewPlan,
    branch_params: Any,
    *,
    base_boxes: np.ndarray | None = None,
    reference: bool = False,
    launch: ViewLaunch | None = None,
) -> torch.Tensor | None:
    """View-stage ``FAST`` entry for ``video.sparse_patches`` (fused ``view_patches`` with the exact or the view-level pivot)."""
    return _execute_single_stream_branch(
        source,
        plan,
        branch_params,
        base_boxes=base_boxes,
        sparse=True,
        reference=reference,
        launch=launch,
    )


def fast_img2d_paired_spatial(
    batch: Mapping[str, Any],
    plan: BranchViewPlan,
    branch_params: Any,
    *,
    reference: bool = False,
) -> dict[str, Any]:
    """View-stage ``FAST`` entry for ``img2d.paired_spatial``: bilinear images + nearest integer masks under shared
    ``Flip`` / ``RandomResizedCrop`` (or ``Resize`` / ``RandomCrop`` / ``CenterCrop``) params, plus fused
    photometry on image fields only."""
    from ..._paths import get_path, set_path
    from ...ops import Op, RandomResizedCrop

    p_list = [branch_params] if plan.is_single_op else branch_params
    spatial_op = plan.ops[plan.rrc_idx]
    p_sp = p_list[plan.rrc_idx]
    out = dict(batch)

    if isinstance(spatial_op, RandomResizedCrop):
        out_h, out_w = spatial_op._out_hw()
        boxes = np.asarray(p_sp["box"], dtype=np.float32)
        b = len(boxes)
        pre_flip = (
            np.asarray(p_list[plan.pre_flip_idx]["flip"], dtype=bool)
            if plan.pre_flip_idx is not None
            else np.zeros(b, dtype=bool)
        )
        post_flip = np.zeros(b, dtype=bool)
        for fi in plan.post_flip_indices:
            post_flip ^= np.asarray(p_list[fi]["flip"], dtype=bool)

        # Bilinear image fields: build a mini single-stream plan if post-ops fuse, or run fused spatial + post ops.
        # First check which post-ops apply to each image field in order.
        for img_src in plan.paired_image_sources:
            img_t = get_path(out, img_src)
            # Build fused bilinear + flip via single-stream RRC+Flip runner
            in_shapes = np.asarray(p_sp["_in"], dtype=np.int64)
            img_boxes = boxes.copy()
            if np.any(pre_flip):
                w_full = in_shapes[:, 1].astype(np.float32)
                img_boxes[:, 1] = np.where(pre_flip, w_full - boxes[:, 3], img_boxes[:, 1])
                img_boxes[:, 3] = np.where(pre_flip, w_full - boxes[:, 1], img_boxes[:, 3])
            total_flip = pre_flip ^ post_flip
            sr = spatial_op.sampling_ratios(in_shapes)
            src_t, ly0, lx0, vh, vw, frames_t, is_video, _, ch_last = _unpack_source_for_canvas(img_t)
            ch = src_t.shape[-1] if ch_last else src_t.shape[-3]
            info = {
                "B": b,
                "out_h": out_h,
                "out_w": out_w,
                "boxes": img_boxes,
                "flip": total_flip,
                "sr": sr,
                "jitter": None,
                "hue": None,
                "has_contrast": False,
                "solarize": None,
                "sol_thresh": 0.5,
                "apply_norm": False,
                "mean": (0.0, 0.0, 0.0),
                "std": (1.0, 1.0, 1.0),
                "patch_idx": None,
                "patch_hw": (PATCH, PATCH),
                "patch_flatten": True,
                "trailing_ops": (),
                "trailing_params": [],
                "contrast_pivot": "image",
                "in_shapes": in_shapes,
            }
            if _can_use_triton_canvas(src_t, channels_ok=(ch == 3)):
                launch = _pack_single_launch(info, ly0, lx0, vh, vw, src_t)
                res = _launch_canvas_triton(src_t, frames_t, ch_last, launch, sparse=False)
            else:
                res = _run_dense_cpu_or_torch(src_t, ly0, lx0, vh, vw, frames_t, is_video, ch_last, info)
            out = set_path(out, img_src, res)

        # Nearest-neighbor mask fields: preserve exact integer/bool dtype!
        for mask_src in plan.paired_mask_sources:
            mask_t = get_path(out, mask_src)
            res_m = _paired_nearest_crop_flip(mask_t, boxes, pre_flip, post_flip, out_h, out_w)
            out = set_path(out, mask_src, res_m)
    else:
        # Resize / RandomCrop / CenterCrop paired spatial: run vectorized spatial ops in order
        for si in plan.paired_spatial_indices:
            op = plan.ops[si]
            p = p_list[si]
            for k_idx, (src, tgt) in enumerate(zip(op.sources, op.targets)):
                interp = op.interpolation_for(src, k_idx)
                val = get_path(out, src)
                out = set_path(out, tgt, apply_staged(op, val, p, key=src, interpolation=interp))

    # Execute trailing single-field photometric / blur / normalize ops cleanly (e.g. ColorJitter + GaussianBlur + Normalize on image only)
    for pi in plan.paired_post_indices:
        op = plan.ops[pi]
        p = p_list[pi]
        if isinstance(op, Op):
            first_val = None
            for k_idx, (src, tgt) in enumerate(zip(op.sources, op.targets)):
                val = get_path(out, src)
                if first_val is None:
                    first_val = val
                res = run_trailing_ops((op,), (p,), val, reference=reference)
                out = set_path(out, tgt, res)
            if op.extra_targets:
                for ek, ev in zip(op.extra_targets, op.extra_outputs_batch(p, first_val)):
                    out = set_path(out, ek, ev)

    return out
