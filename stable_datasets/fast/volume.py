"""Batched 3D crop + flip + normalization (``vol3d.chunk_crop_norm``) on CPU or CUDA, with optional ``torch.compile``.

One gather per spatial axis cuts every sample's crop out of a batch of volumes (or of the padded regions a
:class:`~stable_datasets.loading.PlanLoader` decoded from only the chunks the crops touch), folding in the flips and
the zero padding of a crop that runs past the volume; ``Normalize`` and the fitted scalers then run on the batch. The
result equals the reference chain applied sample by sample.

    entry = select_fast("view", "vol3d", ("vol3d.chunk_crop_norm",), "cpu").entry
    out = entry.fn({"image": volumes, "mask": masks}, tuple(pipe.ops), params)

Registered into the two-site ``FAST`` registry (``stage="view"``, ``codec="vol3d"``); the JAX lowering is
:mod:`stable_datasets.fast.jax.vol3d`. ``execute_regions`` is the loader's entry: it packs decoded regions and passes
where each starts (``origins``) and how large it is (``lengths``) so only the touched chunks were ever decoded.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from ..transforms._paths import get_path, set_path
from ..transforms.ops import CenterCrop, Flip, RandomCrop
from ._compile import maybe_compile
from .trailing import apply_staged


def _crop_kernel(x, i0, i1, i2, valid):
    """``x[b, ..., i0[b, :, None, None], i1[b, None, :, None], i2[b, None, None, :]]``, zero where ``valid`` is False."""
    import torch

    lead = x.ndim - 4
    for axis, idx in ((x.ndim - 3, i0), (x.ndim - 2, i1), (x.ndim - 1, i2)):
        shape = [x.shape[0]] + [1] * (x.ndim - 1)
        shape[axis] = idx.shape[1]
        expand = list(x.shape)
        expand[axis] = idx.shape[1]
        x = torch.gather(x, axis, idx.view(shape).expand(expand))
    if valid is not None:
        x = x.masked_fill(~valid.view(valid.shape[0], *([1] * lead), *valid.shape[1:]), 0)
    return x


def _axis_index(starts, flips_pre, flips_post, size: int, extent, origin, length):
    """Source index (relative to each sample's decoded region) of every output voxel along one axis, and its validity.

    starts, extent: the crop's start and the base size it was drawn in; origin, length: where the decoded region starts
    inside the base and its size; flips_pre / flips_post: per sample, the parity of flips before / after the crop."""
    j = np.arange(size, dtype=np.int64)[None, :]
    j = np.where(flips_post[:, None], size - 1 - j, j)
    c = starts[:, None] + j
    c = np.where(flips_pre[:, None], extent[:, None] - 1 - c, c)
    r = c - origin[:, None]
    return np.clip(r, 0, None), (r >= 0) & (r < length[:, None])


def chunk_crop_norm(
    batch: Mapping[str, Any],
    ops: tuple[Any, ...],
    params: Any,
    *,
    is_single_op: bool = False,
    compile: bool = False,
    origins: np.ndarray | None = None,
    lengths: np.ndarray | None = None,
    **_kwargs,
) -> dict[str, Any]:
    """``vol3d.chunk_crop_norm`` on a batched dict of ``(B, [C,] D, H, W)`` tensors (CPU or CUDA).

    Ops are any ``Flip`` s, one 3D ``RandomCrop`` / ``CenterCrop``, more ``Flip`` s, then ``Normalize`` and fitted
    scalers. ``origins`` / ``lengths`` ``(B, 3)``: each sample is a region of its base volume starting at
    ``origins`` of size ``lengths`` (the volume itself when omitted)."""
    import torch

    p_list = [params] if is_single_op else params
    out = dict(batch)
    crop_idx = next(i for i, op in enumerate(ops) if isinstance(op, (RandomCrop, CenterCrop)) and op.ndim == 3)
    crop_op, crop_p = ops[crop_idx], p_list[crop_idx]
    size = tuple(int(s) for s in crop_op._size(3))
    starts = np.asarray(crop_p["start"], np.int64)
    extent = np.asarray(crop_p["_in"], np.int64)
    n = len(starts)

    pre: dict[str, np.ndarray] = {}
    post: dict[str, np.ndarray] = {}
    for idx, (op, p) in enumerate(zip(ops, p_list)):
        if isinstance(op, Flip):
            flip = np.asarray(p["flip"], bool)
            axis = op.axis % 3
            for s in op.sources:
                parity = (pre if idx < crop_idx else post).setdefault(s, np.zeros((n, 3), bool))
                parity[:, axis] ^= flip

    new_targets = []
    for src, tgt in zip(crop_op.sources, crop_op.targets):
        x = get_path(out, src)
        if x.ndim < 4:
            raise ValueError(f"vol3d crop needs batched volumes (B, [C,] D, H, W); {src!r} has shape {tuple(x.shape)}")
        spatial = np.asarray(x.shape[-3:], np.int64)
        org = np.zeros((n, 3), np.int64) if origins is None else np.asarray(origins, np.int64)
        ln = np.broadcast_to(spatial, (n, 3)) if lengths is None else np.asarray(lengths, np.int64)
        pre_s, post_s = pre.get(src, np.zeros((n, 3), bool)), post.get(src, np.zeros((n, 3), bool))
        idx, ok = zip(
            *(
                _axis_index(starts[:, a], pre_s[:, a], post_s[:, a], size[a], extent[:, a], org[:, a], ln[:, a])
                for a in range(3)
            )
        )
        valid = ok[0][:, :, None, None] & ok[1][:, None, :, None] & ok[2][:, None, None, :]
        dev = x.device
        valid_t = None if valid.all() else torch.from_numpy(valid).to(dev)
        fn = maybe_compile(_crop_kernel, ("vol3d.crop", dev.type, x.ndim, valid_t is None), use_compile=compile)
        res = fn(x, *(torch.from_numpy(i).to(dev) for i in idx), valid_t)
        out = set_path(out, tgt, res)
        new_targets.append(tgt)

    for idx, (op, p) in enumerate(zip(ops, p_list)):
        if idx <= crop_idx or isinstance(op, Flip):
            continue
        for src, tgt in zip(op.sources, op.targets):
            out = set_path(out, tgt, apply_staged(op, get_path(out, src), p, key=src))
    return out


def execute_regions(decoded: Sequence[Mapping[str, Any]], view_plan, params, origins: np.ndarray) -> dict | None:
    """The fused view of per-sample decoded regions (each ``{name: (C, d, h, w) tensor}``), or ``None`` when the
    pipeline, the arrays or the dtypes are not one the fused kernel takes (the caller then runs the reference chain).

    The regions are zero-padded into one batch and cut by :func:`chunk_crop_norm` with each region's origin and size."""
    import torch

    from .registry import select_fast
    from .trailing import run_trailing_whole_batch

    if view_plan is None or view_plan.kind != "single" or not view_plan.matched_all or not decoded:
        return None
    bp = view_plan.branches[0]
    if bp.codec != "vol3d":
        return None
    sel = select_fast("view", "vol3d", bp.signature, "cpu")
    if sel.entry is None:
        return None
    sources = tuple(bp.sources)
    if any(s not in d for d in decoded for s in sources):
        return None
    batch: dict[str, Any] = {}
    lengths = np.array([tuple(d[sources[0]].shape[-3:]) for d in decoded], np.int64)
    for s in sources:
        xs = [d[s] for d in decoded]
        if len({(x.dtype, x.ndim, x.shape[0]) for x in xs}) != 1:
            return None
        top = np.max([tuple(x.shape[-3:]) for x in xs], axis=0)
        canvas = torch.zeros((len(xs), xs[0].shape[0], *top), dtype=xs[0].dtype)
        for i, x in enumerate(xs):
            canvas[(i, slice(None), *(slice(0, k) for k in x.shape[-3:]))] = x
        batch[s] = canvas
    n_trailing = len(bp.trailing_indices)
    n_native = len(bp.ops) - n_trailing
    p_list = [params] if bp.is_single_op else params
    out = sel.entry.fn(
        batch, bp.ops[:n_native], p_list[:n_native], is_single_op=False, origins=origins, lengths=lengths
    )
    if n_trailing:
        out = run_trailing_whole_batch(out, bp.ops[n_native:], p_list[n_native:], reference=False)
    return out


def register_volume_fast_paths() -> None:
    from .registry import register_view_torch

    register_view_torch(
        "vol3d",
        ("vol3d.chunk_crop_norm",),
        "vol3d.chunk_crop_norm",
        chunk_crop_norm,
        tolerance={"max_abs_diff": 1e-5},
        description="batched 3D crop + flip + normalize on whole volumes or the regions decoded from touched chunks",
    )
