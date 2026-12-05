"""Batched 3D crop + flip + normalization (``vol3d.chunk_crop_norm``) and sparse cubelet patchify
(``vol3d.sparse_patches``) on CPU or CUDA, with optional ``torch.compile``.

One gather per spatial axis cuts every sample's crop out of a batch of volumes (or of the padded regions a
:class:`~stable_datasets.loading.PlanLoader` decoded from only the chunks the crops touch), folding in the flips and
the zero padding of a crop that runs past the volume; ``Normalize`` and the fitted scalers then run on the batch. The
result equals the reference chain applied sample by sample.

    entry = select_fast("view", "vol3d", ("vol3d.chunk_crop_norm",), "cpu").entry
    out = entry.fn({"image": volumes, "mask": masks}, tuple(pipe.ops), params)

``vol3d.sparse_patches`` is the same chain ending in a 3D :class:`~stable_datasets.transforms.PatchMask`: instead of
cutting the whole crop it gathers only the kept cubelets (flips and the crop's offset folded into their voxel
indices), runs the scalers on those voxels and writes ``(B, S, C * pd * ph * pw)`` tokens, so dropped patches are never
materialized. It equals the reference (crop, scale, patchify, keep) exactly.

Registered into the two-site ``FAST`` registry (``stage="view"``, ``codec="vol3d"``); the JAX lowering is
:mod:`stable_datasets.transforms.kernels.jax.vol3d`. ``execute_regions`` is the loader's entry: it packs decoded regions and passes
where each starts (``origins``) and how large it is (``lengths``) so only the touched chunks were ever decoded.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from .._paths import get_path, set_path
from ..ops import CenterCrop, Flip, RandomCrop
from ..ops.base import upload_param
from ._compile import maybe_compile
from .trailing import apply_staged


def _crop_kernel(x, i0, i1, i2, valid):
    """``x[b, ..., i0[b, :, None, None], i1[b, None, :, None], i2[b, None, None, :]]``, zero where ``valid`` is False."""
    import torch

    lead = x.ndim - 4
    if 0 in x.shape[-3:]:
        return x.new_zeros((*x.shape[:-3], i0.shape[1], i1.shape[1], i2.shape[1]))
    for axis, idx in ((x.ndim - 3, i0), (x.ndim - 2, i1), (x.ndim - 1, i2)):
        idx = idx.clamp(0, x.shape[axis] - 1)  # a crop running past the volume gathers a safe voxel, masked to 0 below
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
    return _axis_index_at(
        np.broadcast_to(np.arange(size, dtype=np.int64)[None, :], (len(starts), size)),
        starts,
        flips_pre,
        flips_post,
        size,
        extent,
        origin,
        length,
    )


def _axis_index_at(j, starts, flips_pre, flips_post, size: int, extent, origin, length):
    """:func:`_axis_index` for the crop-output coordinates ``j`` ``(B, ...)`` instead of every one of ``size``."""

    def per_sample(v):
        return np.asarray(v).reshape(-1, *([1] * (j.ndim - 1)))

    j = np.where(per_sample(flips_post), size - 1 - j, j)
    c = per_sample(starts) + j
    c = np.where(per_sample(flips_pre), per_sample(extent) - 1 - c, c)
    r = c - per_sample(origin)
    return np.clip(r, 0, None), (r >= 0) & (r < per_sample(length))


def _flip_parity(ops, p_list, crop_idx: int, n: int) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Per stream, ``(n, 3)`` parity of the flips before and after the crop along each axis."""
    pre: dict[str, np.ndarray] = {}
    post: dict[str, np.ndarray] = {}
    for idx, (op, p) in enumerate(zip(ops, p_list)):
        if isinstance(op, Flip):
            flip = np.asarray(p["flip"], bool)
            axis = op.axis % 3
            for s in op.sources:
                parity = (pre if idx < crop_idx else post).setdefault(s, np.zeros((n, 3), bool))
                parity[:, axis] ^= flip
    return pre, post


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
    p_list = [params] if is_single_op else params
    out = dict(batch)
    crop_idx = next(i for i, op in enumerate(ops) if isinstance(op, (RandomCrop, CenterCrop)) and op.ndim == 3)
    crop_op, crop_p = ops[crop_idx], p_list[crop_idx]
    size = tuple(int(s) for s in crop_op._size(3))
    starts = np.asarray(crop_p["start"], np.int64)
    extent = np.asarray(crop_p["_in"], np.int64)
    n = len(starts)

    pre, post = _flip_parity(ops, p_list, crop_idx, n)

    for src, tgt in zip(crop_op.sources, crop_op.targets):
        x = get_path(out, src)
        if x.ndim < 4:
            raise ValueError(f"vol3d crop needs batched volumes (B, [C,] D, H, W); {src!r} has shape {tuple(x.shape)}")
        res = _dense_crop(x, src, size, starts, extent, pre, post, origins, lengths, compile)
        out = set_path(out, tgt, res)

    for idx, (op, p) in enumerate(zip(ops, p_list)):
        if idx <= crop_idx or isinstance(op, Flip):
            continue
        for src, tgt in zip(op.sources, op.targets):
            out = set_path(out, tgt, apply_staged(op, get_path(out, src), p, key=src))
    return out


def _cubelet_gather(x, lin, valid, lead_shape):
    """``x`` ``(B, *lead, D, H, W)`` voxels at the flat spatial indices ``lin`` ``(B, K)``, zero where ``valid`` is False."""
    import torch

    b = x.shape[0]
    flat = x.reshape(b, -1, int(np.prod(x.shape[-3:])))
    idx = lin.view(b, 1, -1).expand(b, flat.shape[1], lin.shape[1])
    out = torch.gather(flat, 2, idx)
    if valid is not None:
        out = out.masked_fill(~valid.view(b, 1, -1), 0)
    return out.reshape(b, *lead_shape, lin.shape[1])


def _sparse_index_device(dev, spatial, starts, extent, org, ln, pre_s, post_s, patch, grid, patch_idx, size, s_keep):
    """Flat source indices and validity ``(n, S * P)`` of every kept cubelet voxel, built on the device from the small
    per-sample tables (one packed upload): the host never forms the ``(n, S, P)`` index."""
    import torch

    n = len(starts)
    st, ex, og, lg, pr, po, pidx = _upload(dev, starts, extent, org, ln, pre_s, post_s, patch_idx)
    lin, valid = None, None
    for a in range(3):
        coord = (pidx // int(np.prod(grid[a + 1 :]))) % int(grid[a])
        j = (coord[:, :, None] * int(patch[a]) + torch.arange(int(patch[a]), device=dev)).reshape(n, s_keep, -1)
        shape = [n, s_keep, 1, 1, 1]
        shape[2 + a] = int(patch[a])
        ra, oka = _axis_index_t(
            j.reshape(shape), st[:, a], pr[:, a] != 0, po[:, a] != 0, size[a], ex[:, a], og[:, a], lg[:, a]
        )
        ra = ra.clamp_max(int(spatial[a]) - 1)
        lin = ra if lin is None else lin * int(spatial[a]) + ra
        valid = oka if valid is None else valid & oka
    return lin.expand(n, s_keep, *(int(q) for q in patch)).reshape(n, -1), valid.expand(
        n, s_keep, *(int(q) for q in patch)
    ).reshape(n, -1)


def sparse_patches(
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
    """``vol3d.sparse_patches`` on a batched dict of ``(B, C, D, H, W)`` tensors (CPU or CUDA).

    Ops are those of :func:`chunk_crop_norm` followed by a 3D ``PatchMask``. The streams the mask patchifies are
    never cropped whole: each sample gathers only its kept cubelets from the region (or volume) at the crop's offset,
    through the flips, and the scalers see those voxels as one ``(B, C, S * pd, ph, pw)`` volume, which they treat
    like any batch of volumes because they work per channel."""

    from ..ops import device_param

    p_list = [params] if is_single_op else params
    out = dict(batch)
    pm_idx = len(ops) - 1
    pm_op, pm_p = ops[pm_idx], p_list[pm_idx]
    crop_idx = next(i for i, op in enumerate(ops) if isinstance(op, (RandomCrop, CenterCrop)) and op.ndim == 3)
    crop_op, crop_p = ops[crop_idx], p_list[crop_idx]
    size = tuple(int(s) for s in crop_op._size(3))
    patch = np.asarray(pm_op._patch_shape(), np.int64)
    starts = np.asarray(crop_p["start"], np.int64)
    extent = np.asarray(crop_p["_in"], np.int64)
    n = len(starts)
    if any(sz % q for sz, q in zip(size, patch)):
        raise ValueError(f"crop {size} must be divisible by patch_size {tuple(patch.tolist())}")
    grid = np.asarray(size, np.int64) // patch
    patch_idx = np.asarray(pm_p["patch_idx"], np.int64)
    s_keep = patch_idx.shape[1]

    pre, post = _flip_parity(ops, p_list, crop_idx, n)

    per_axis = []
    for a in range(3):
        coord = (patch_idx // int(np.prod(grid[a + 1 :]))) % int(grid[a])
        per_axis.append(coord[:, :, None] * int(patch[a]) + np.arange(int(patch[a]), dtype=np.int64))

    sparse_keys = set(pm_op.sources)
    for src, tgt in zip(crop_op.sources, crop_op.targets):
        x = get_path(out, src)
        if x.ndim < 4:
            raise ValueError(f"vol3d crop needs batched volumes (B, [C,] D, H, W); {src!r} has shape {tuple(x.shape)}")
        if src not in sparse_keys and not _feeds(ops[crop_idx + 1 : pm_idx], p_list, tgt, sparse_keys):
            res = _dense_crop(x, src, size, starts, extent, pre, post, origins, lengths, compile)
            out = set_path(out, tgt, res)
            continue
        if x.ndim == 4:
            x = x.unsqueeze(1)
        spatial = np.asarray(x.shape[-3:], np.int64)
        org = np.zeros((n, 3), np.int64) if origins is None else np.asarray(origins, np.int64)
        ln = np.broadcast_to(spatial, (n, 3)) if lengths is None else np.asarray(lengths, np.int64)
        pre_s, post_s = pre.get(src, np.zeros((n, 3), bool)), post.get(src, np.zeros((n, 3), bool))
        dev = x.device
        if _device_index(dev):
            lin_t, valid_t = _sparse_index_device(
                dev, spatial, starts, extent, org, ln, pre_s, post_s, patch, grid, patch_idx, size, s_keep
            )
        else:
            r, ok = [], []
            for a in range(3):
                shape = [n, s_keep, 1, 1, 1]
                shape[2 + a] = int(patch[a])
                ra, oka = _axis_index_at(
                    per_axis[a].reshape(shape),
                    starts[:, a],
                    pre_s[:, a],
                    post_s[:, a],
                    size[a],
                    extent[:, a],
                    org[:, a],
                    ln[:, a],
                )
                r.append(np.minimum(ra, spatial[a] - 1))
                ok.append(oka)
            lin = (r[0] * spatial[1] + r[1]) * spatial[2] + r[2]
            valid = ok[0] & ok[1] & ok[2]
            valid_t = None if valid.all() else upload_param(valid.reshape(n, -1), dev)
            lin_t = upload_param(np.ascontiguousarray(lin.reshape(n, -1)), dev)
        got = _cubelet_gather(x, lin_t, valid_t, (x.shape[1],))  # (B, C, S * P)
        got = got.reshape(n, x.shape[1], s_keep * int(patch[0]), int(patch[1]), int(patch[2]))
        out = set_path(out, tgt, got)

    for idx, (op, p) in enumerate(zip(ops, p_list)):
        if idx <= crop_idx or idx == pm_idx or isinstance(op, Flip):
            continue
        for src, tgt in zip(op.sources, op.targets):
            out = set_path(out, tgt, apply_staged(op, get_path(out, src), p, key=src))

    ref = None
    for src, tgt in zip(pm_op.sources, pm_op.targets):
        v = get_path(out, src)
        c = v.shape[1]
        tok = v.reshape(n, c, s_keep, *(int(q) for q in patch)).movedim(1, 2)
        tok = tok.reshape(n, s_keep, -1) if pm_op.flatten else tok.contiguous()
        out = set_path(out, tgt, tok)
        ref = v if ref is None else ref
    if pm_op.mask_target is not None:
        out = set_path(out, pm_op.mask_target, device_param("patch_idx", patch_idx, device=ref.device))
    return out


def _feeds(ops: Sequence[Any], p_list: Sequence[Any], key: str, sparse_keys: set[str]) -> bool:
    """Whether stream ``key`` reaches a key the mask patchifies through ``ops`` (the scalers between crop and mask)."""
    tracked = {key}
    for op in ops:
        tracked |= {t for s, t in zip(op.sources, op.targets) if s in tracked}
    return bool(tracked & sparse_keys)


def _device_index(dev) -> bool:
    """Whether the crop indices are built on ``dev`` (a CUDA device) instead of on the host."""
    return dev.type == "cuda"


def _upload(dev, *arrays):
    """The int64 ``arrays`` on ``dev`` through one pinned, non-blocking copy (views of one tensor), so a CUDA kernel
    launch needs no pageable copy and no synchronisation."""
    import torch

    flat = torch.from_numpy(np.concatenate([np.asarray(a, np.int64).ravel() for a in arrays]))
    if dev.type == "cuda":
        flat = flat.pin_memory()
    flat = flat.to(dev, non_blocking=True)
    out, at = [], 0
    for a in arrays:
        k = int(np.asarray(a).size)
        out.append(flat[at : at + k].view(*np.asarray(a).shape))
        at += k
    return out


def _axis_index_t(j, starts, pre, post, size: int, extent, origin, length):
    """:func:`_axis_index_at` on device tensors (no host round trip)."""
    import torch

    def per_sample(v):
        return v.reshape(-1, *([1] * (j.ndim - 1)))

    j = torch.where(per_sample(post), size - 1 - j, j)
    c = per_sample(starts) + j
    c = torch.where(per_sample(pre), per_sample(extent) - 1 - c, c)
    r = c - per_sample(origin)
    return r.clamp_min(0), (r >= 0) & (r < per_sample(length))


def _dense_crop(x, src, size, starts, extent, pre, post, origins, lengths, compile):
    import torch

    n = len(starts)
    spatial = np.asarray(x.shape[-3:], np.int64)
    org = np.zeros((n, 3), np.int64) if origins is None else np.asarray(origins, np.int64)
    ln = np.broadcast_to(spatial, (n, 3)) if lengths is None else np.asarray(lengths, np.int64)
    pre_s, post_s = pre.get(src, np.zeros((n, 3), bool)), post.get(src, np.zeros((n, 3), bool))
    dev = x.device
    if _device_index(dev):
        st, ex, og, lg, pr, po = _upload(dev, starts, extent, org, ln, pre_s, post_s)
        idx, ok = zip(
            *(
                _axis_index_t(
                    torch.arange(size[a], device=dev).expand(n, size[a]),
                    st[:, a], pr[:, a] != 0, po[:, a] != 0, size[a], ex[:, a], og[:, a], lg[:, a],
                )
                for a in range(3)
            )
        )  # fmt: skip
        valid_t = ok[0][:, :, None, None] & ok[1][:, None, :, None] & ok[2][:, None, None, :]
        fn = maybe_compile(_crop_kernel, ("vol3d.crop", dev.type, x.ndim, False), use_compile=compile)
        return fn(x, *idx, valid_t)
    idx, ok = zip(
        *(
            _axis_index(starts[:, a], pre_s[:, a], post_s[:, a], size[a], extent[:, a], org[:, a], ln[:, a])
            for a in range(3)
        )
    )
    valid = ok[0][:, :, None, None] & ok[1][:, None, :, None] & ok[2][:, None, None, :]
    valid_t = None if valid.all() else upload_param(valid, dev)
    fn = maybe_compile(_crop_kernel, ("vol3d.crop", dev.type, x.ndim, valid_t is None), use_compile=compile)
    return fn(x, *(upload_param(i, dev) for i in idx), valid_t)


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


_TORCH_DTYPES = {"float32": "float32", "float16": "float16", "uint8": "uint8", "int8": "int8", "int16": "int16",
                 "int32": "int32", "int64": "int64", "uint16": "uint16", "float64": "float64", "bool": "bool"}  # fmt: skip
_LUT_SOURCES = {"float16": 2, "int16": 2, "uint8": 1, "int8": 1}


def _empty_batch(shape, dtype):
    """An uninitialised tensor, allocated directly in shared memory inside a ``DataLoader`` worker: the batch then crosses to
    the main process by file descriptor instead of being copied into shared memory when it is queued."""
    import torch

    if torch.utils.data.get_worker_info() is None:
        return torch.empty(shape, dtype=dtype)
    numel = int(np.prod(shape))
    storage = torch.UntypedStorage._new_shared(numel * torch.empty(0, dtype=dtype).element_size())
    return torch.empty(0, dtype=dtype).set_(storage, 0, tuple(shape))


def _fused_norm(ops, p_list, crop_idx: int, stop: int, key: str):
    """``(index, op)`` of the scalar ``Normalize`` that is the first op after the crop to touch stream ``key`` and writes
    it in place, else None."""
    from ..ops import Normalize

    for idx in range(crop_idx + 1, stop):
        op = ops[idx]
        if isinstance(op, Flip):
            continue
        if key not in op.sources:
            continue
        j = op.sources.index(key)
        if type(op) is Normalize and len(op.mean) == 1 and op.targets[j] == key:
            return idx, op
        return None
    return None


def _norm_lut(op, dtype_name: str) -> tuple[np.ndarray, str]:
    """The reference ``Normalize`` applied to every value of a 1- or 2-byte dtype: ``(table of its bit patterns, out dtype)``.

    The table is the reference op itself, so fused results are bit-identical to ``Normalize.apply``."""
    import torch

    key = (dtype_name, op.mean, op.std)
    hit = _LUTS.get(key)
    if hit is None:
        item = _LUT_SOURCES[dtype_name]
        raw = np.arange(1 << (8 * item), dtype=f"u{item}").view(np.dtype(dtype_name))
        y = op.apply(torch.from_numpy(raw.copy()), None, 0)
        out = str(y.dtype).removeprefix("torch.")
        hit = _LUTS[key] = (np.ascontiguousarray(y.numpy()).view(f"u{y.element_size()}"), out)
    return hit


_LUTS: dict = {}


class _Fused:
    """What both fused executors (the native CPU pass and the GPU gather) share: the validated pipeline, the crop's
    geometry, the kept cubelets and, per source array, the stream it fills."""

    def __init__(self, plan, planner, view_plan, params, *, dtypes):
        self.ok = False
        if view_plan is None or view_plan.kind != "single" or not view_plan.matched_all or len(plan) == 0:
            return
        bp = view_plan.branches[0]
        sparse = bp.signature == ("vol3d.sparse_patches",)
        if bp.codec != "vol3d" or not (sparse or bp.signature == ("vol3d.chunk_crop_norm",)):
            return
        if getattr(planner.codec, "name", None) != "volume-chunks":
            return
        self.bp, self.sparse = bp, sparse
        n_trailing = len(bp.trailing_indices)
        self.n_native = len(bp.ops) - n_trailing
        self.ops = bp.ops[: self.n_native]
        self.all_params = [params] if bp.is_single_op else list(params)
        self.p_list = self.all_params[: self.n_native]
        ops, p_list = self.ops, self.p_list
        self.crop_idx = crop_idx = next(
            i for i, op in enumerate(ops) if isinstance(op, (RandomCrop, CenterCrop)) and op.ndim == 3
        )
        crop_op, crop_p = ops[crop_idx], p_list[crop_idx]
        self.crop_op = crop_op
        self.n = n = len(plan)
        self.size = size = tuple(int(s) for s in crop_op._size(3))
        self.starts = np.asarray(crop_p["start"], np.int64)
        self.extent = np.asarray(crop_p["_in"], np.int64)
        if (self.starts < 0).any() or (self.starts + np.asarray(size) > self.extent).any():
            return  # a crop that runs past its box is padded (or refused) by the reference chain
        self.pre, self.post = _flip_parity(ops, p_list, crop_idx, n)
        self.base_lo = np.asarray(plan.base, np.int64)[:, :3]
        self.pm_idx = len(ops) - 1 if sparse else None
        self.s_keep, self.patch, self.cube, self.patch_idx, self.pm_op = 0, None, None, None, None
        sparse_keys: set[str] = set()
        if sparse:
            self.pm_op, pm_p = ops[self.pm_idx], p_list[self.pm_idx]
            self.patch = patch = np.asarray(self.pm_op._patch_shape(), np.int64)
            if any(sz % q for sz, q in zip(size, patch)):
                raise ValueError(f"crop {size} must be divisible by patch_size {tuple(patch.tolist())}")
            grid = np.asarray(size, np.int64) // patch
            self.patch_idx = np.asarray(pm_p["patch_idx"], np.int64)
            self.s_keep = self.patch_idx.shape[1]
            self.cube = np.stack(
                [(self.patch_idx // int(np.prod(grid[a + 1 :]))) % int(grid[a]) * int(patch[a]) for a in range(3)],
                axis=-1,
            )  # (n, S, 3): each kept cubelet's first voxel in the crop
            sparse_keys = set(self.pm_op.sources)

        self.codec = codec = planner.codec
        self.rows = [planner.records.row(int(r)) for r in plan.record]
        specs = self.rows[0]["arrays"]
        self.streams = []
        for src, tgt in zip(crop_op.sources, crop_op.targets):
            if src not in codec.arrays:
                return
            a = codec.arrays.index(src)
            spec = specs[a]
            dtype_name = np.dtype(spec["dtype"]).name
            if dtype_name not in dtypes or any(
                r["arrays"][a]["compression"] != spec["compression"] for r in self.rows
            ):
                return
            self.streams.append(
                _Stream(
                    src=src,
                    tgt=tgt,
                    array=a,
                    channels=int(spec["channels"]) if "channels" in spec else 1,
                    dtype=dtype_name,
                    item=np.dtype(spec["dtype"]).itemsize,
                    compression=spec["compression"],
                    as_tokens=sparse
                    and (src in sparse_keys or _feeds(ops[crop_idx + 1 : self.pm_idx], p_list, tgt, sparse_keys)),
                    norm=_fused_norm(ops, p_list, crop_idx, len(ops), tgt),
                )
            )
        self.ok = True

    def shape_out(self, st) -> tuple[int, ...]:
        if st.as_tokens:
            return (self.n, st.channels, self.s_keep * int(self.patch[0]), int(self.patch[1]), int(self.patch[2]))
        return (self.n, st.channels, *self.size)

    def geometry(self, st) -> tuple[np.ndarray, np.ndarray]:
        """``(A, S)`` ``(n, 3)``: output coordinate ``j`` reads source voxel ``A + S * j`` (flips and offset folded)."""
        n = self.n
        pre = self.pre.get(st.src, np.zeros((n, 3), bool))
        post = self.post.get(st.src, np.zeros((n, 3), bool))
        sp = np.where(post, -1, 1)
        a1 = self.starts + np.where(post, np.asarray(self.size) - 1, 0)
        return np.where(pre, self.extent - 1 - a1, a1) + self.base_lo, np.where(pre, -sp, sp)

    def boxes(self, st):
        """``(box dims, per-sample box origins (n, K, 3))``."""
        if st.as_tokens:
            return tuple(int(q) for q in self.patch), self.cube
        return self.size, np.zeros((self.n, 1, 3), np.int64)

    def cells(self, plan, piece_start, i: int, a: int):
        """Sample ``i``'s array ``a`` chunk table: ``(grid cells, start of each in the fetched bytes (-1: absent), size)``."""
        row = self.rows[i]
        vshape = tuple(int(v) for v in row["shape"])
        chunk = tuple(int(v) for v in row["chunk"])
        cells = int(np.prod(-(-np.asarray(vshape) // np.asarray(chunk))))
        lo, hi = int(plan.units.offsets[i]), int(plan.units.offsets[i + 1])
        ids = plan.units.ids[lo:hi]
        mine = (ids >= a * cells) & (ids < (a + 1) * cells)
        cell = ids[mine] - a * cells
        piece = self.n + lo + np.flatnonzero(mine)  # unit pieces follow the n header pieces
        off = np.full(cells, -1, np.int64)
        length = np.zeros(cells, np.int64)
        off[cell] = piece_start[piece]
        length[cell] = plan.size[piece]
        return vshape, chunk, off, length

    def finish(self, out: dict, fused: set[tuple[int, str]]) -> dict:
        """Everything after the gather: the ops it did not fold in, the patchify tail and the trailing whole-batch ops."""
        n = self.n
        for idx, (op, p) in enumerate(zip(self.ops, self.p_list)):
            if idx <= self.crop_idx or isinstance(op, Flip) or idx == self.pm_idx:
                continue
            for src, tgt in zip(op.sources, op.targets):
                if (idx, src) in fused:
                    continue
                out = set_path(out, tgt, apply_staged(op, get_path(out, src), p, key=src))
        if self.sparse:
            from ..ops import device_param

            pm_op, patch = self.pm_op, self.patch
            ref = None
            for src, tgt in zip(pm_op.sources, pm_op.targets):
                v = get_path(out, src)
                tok = v.reshape(n, v.shape[1], self.s_keep, *(int(q) for q in patch)).movedim(1, 2)
                tok = tok.reshape(n, self.s_keep, -1) if pm_op.flatten else tok.contiguous()
                out = set_path(out, tgt, tok)
                ref = v if ref is None else ref
            if pm_op.mask_target is not None:
                out = set_path(out, pm_op.mask_target, device_param("patch_idx", self.patch_idx, device=ref.device))
        if len(self.bp.ops) > self.n_native:
            from .trailing import run_trailing_whole_batch

            out = run_trailing_whole_batch(
                out, self.bp.ops[self.n_native :], self.all_params[self.n_native :], reference=False
            )
        return out


@dataclass
class _Stream:
    src: str
    tgt: str
    array: int
    channels: int
    dtype: str
    item: int
    compression: str
    as_tokens: bool
    norm: tuple[int, Any] | None


def fused_batch(plan, planner, buf: np.ndarray, piece_start: np.ndarray, view_plan, params) -> dict | None:
    """A whole batch from its fetched bytes in one native pass per sample: chunks are decompressed once, and the crop,
    flips, cast, scalar ``Normalize`` and (for ``vol3d.sparse_patches``) the kept-cubelet gather are written straight into
    the output tensors, with no decoded canvas in between. ``None`` when the pipeline, arrays or dtypes are not ones the
    kernel takes (the caller then decodes the regions and runs the torch kernels)."""
    import torch

    from ...codecs.volume_gather import MODE_COPY, MODE_F32_NORM, MODE_LUT, GatherSpec, gather, native, zstd_native
    from ...loading.plan import MappedBytes
    from .registry import select_fast

    lib = native()
    if lib is None or getattr(planner.codec, "gpu", False):
        return None
    ctx = _Fused(plan, planner, view_plan, params, dtypes=_TORCH_DTYPES)
    if not ctx.ok or select_fast("view", "vol3d", ctx.bp.signature, "cpu").entry is None:
        return None

    mapped = isinstance(buf, MappedBytes)
    if mapped and any(
        st.compression != "none" and not (st.compression == "zstd" and zstd_native()) for st in ctx.streams
    ):
        return None  # only raw and native-zstd chunks can be read in place

    n = ctx.n
    out: dict[str, Any] = {}
    fused: set[tuple[int, str]] = set()
    for st in ctx.streams:
        mode, lut, out_name, mean_std = MODE_COPY, None, st.dtype, (0.0, 1.0)
        if st.norm is not None:
            n_idx, n_op = st.norm
            if st.dtype == "float32":
                mode, mean_std = MODE_F32_NORM, (n_op.mean[0], n_op.std[0])
            elif st.dtype in _LUT_SOURCES:
                lut, out_name = _norm_lut(n_op, st.dtype)
                mode = MODE_LUT
            if mode != MODE_COPY:
                fused.add((n_idx, st.tgt))
        res = _empty_batch(ctx.shape_out(st), getattr(torch, out_name))
        cstride = int(np.prod(res.shape[2:]))
        A, S = ctx.geometry(st)
        box_dim, box_org = ctx.boxes(st)
        box_dst = np.arange(box_org.shape[1], dtype=np.int64) * int(np.prod(box_dim))
        for i in range(n):
            vshape, chunk, off, length = ctx.cells(plan, piece_start, i, st.array)
            blob, use_zstd = (0 if mapped else buf), False
            if st.compression == "zstd" and zstd_native():
                use_zstd = True
            elif st.compression != "none":
                blob, off, length = _python_decompress(
                    st.compression, buf, off, length, vshape, chunk, st.channels, st.item
                )
            gspec = GatherSpec(vshape, chunk, st.channels, st.item, np.dtype(out_name).itemsize, box_dim,
                               tuple(int(v) for v in A[i]), tuple(int(v) for v in S[i]), cstride, mode, use_zstd)  # fmt: skip
            gather(lib, res[i], blob, off, length, gspec, box_org[i], box_dst, norm=mean_std, lut=lut)
        out[st.tgt] = res
    return ctx.finish(out, fused)


_GPU_KINDS = {"float32": 0, "float16": 1, "int16": 2, "uint8": 3, "int8": 4, "int32": 5}


def gpu_gather_ok(planner, device, workers: int = 0) -> bool:
    """Whether a CUDA loader over ``planner`` should leave the whole decode to the main-process GPU gather
    (:func:`fused_batch_gpu`): the codec is ``volume-chunks``, Triton can launch on ``device``, and the arrays' dtypes are
    ones the kernel assembles and their chunks raw or zstd with nvcomp there to decompress them. The workers then only
    read chunk bytes. Anything else keeps the CPU workers' native gather.

    With ``workers > 0`` that holds only when some array is compressed (nvcomp then does work the workers cannot). Raw
    chunks are cheaper gathered in the workers (``volume_gather.c`` copies only the crop or the kept cubelets, in
    parallel) than shipped whole through worker IPC and the host-to-device copy: measured 0.36x (masked) to 0.74x
    (dense) of the workers' throughput. With no workers the main process reads the bytes itself, so raw is gathered on
    the GPU as well."""
    from ...codecs.volume import _NVCOMP_ALGORITHMS, nvcomp_available
    from .volume_triton import triton_usable

    if getattr(planner.codec, "name", None) != "volume-chunks" or not triton_usable(device):
        return False
    try:
        specs = planner.records.row(0)["arrays"][: len(planner.codec.arrays)]
    except (IndexError, KeyError):
        return False
    for spec in specs:
        if np.dtype(spec["dtype"]).name not in _GPU_KINDS:
            return False
        if spec["compression"] != "none" and not (spec["compression"] in _NVCOMP_ALGORITHMS and nvcomp_available()):
            return False
    return workers <= 0 or any(spec["compression"] != "none" for spec in specs)


def fused_batch_gpu(plan, planner, buf: np.ndarray, piece_start: np.ndarray, view_plan, params, device) -> dict | None:
    """:func:`fused_batch` on the GPU: the batch's compressed bytes cross to the device once, nvcomp decompresses every
    chunk of an array in one call (no host round trip), and one Triton launch per array gathers all samples' crops or
    kept cubelets straight into device tensors. No ``.item()`` / ``.cpu()`` and one pinned host-to-device copy of packed
    index tables per array. ``None`` when anything is unavailable (no Triton, no nvcomp for compressed chunks, a dtype
    or pipeline the kernel does not take): the caller then decodes on the CPU."""
    import torch

    from ...loading.plan import MappedBytes
    from .volume_triton import gather_triton, triton_usable

    if not triton_usable(device):
        return None
    if isinstance(buf, MappedBytes):
        buf, piece_start = buf.materialize()
    ctx = _Fused(plan, planner, view_plan, params, dtypes=_GPU_KINDS)
    if not ctx.ok:
        return None
    dev = torch.device(device)
    host = torch.from_numpy(np.ascontiguousarray(buf))
    if dev.type == "cuda":
        host = host.pin_memory() if not host.is_pinned() else host
    dev_buf = host.to(dev, non_blocking=True)

    n = ctx.n
    out: dict[str, Any] = {}
    fused: set[tuple[int, str]] = set()
    for st in ctx.streams:
        tables = [ctx.cells(plan, piece_start, i, st.array) for i in range(n)]
        arena, offsets = dev_buf, [t[2] for t in tables]
        if st.compression != "none":
            decoded = _nvcomp_arena(buf, dev_buf, tables, st, dev)
            if decoded is None:
                return None
            arena, offsets = decoded
        norm = None
        if st.norm is not None and st.dtype in _GPU_KINDS:
            n_idx, n_op = st.norm
            norm = (float(n_op.mean[0]), float(n_op.std[0]))
            fused.add((n_idx, st.tgt))
        A, S = ctx.geometry(st)
        box_dim, box_org = ctx.boxes(st)
        out[st.tgt] = gather_triton(
            arena,
            offsets,
            shapes=np.array([t[0] for t in tables], np.int64),
            chunks=np.array([t[1] for t in tables], np.int64),
            A=A,
            S=S,
            box_dim=box_dim,
            box_org=box_org,
            out_shape=ctx.shape_out(st),
            channels=st.channels,
            dtype=st.dtype,
            norm=norm,
            device=dev,
        )
    return ctx.finish(out, fused)


def _decoded_sizes(vshape, chunk, cells: np.ndarray, channels: int, item: int) -> np.ndarray:
    """Bytes each grid cell of ``cells`` decompresses to (edge chunks are cut, not padded)."""
    grid = tuple(int(g) for g in -(-np.asarray(vshape) // np.asarray(chunk)))
    coord = np.stack(np.unravel_index(cells, grid), axis=-1)
    ext = np.minimum(np.asarray(chunk), np.asarray(vshape) - coord * np.asarray(chunk))
    return channels * item * ext.prod(axis=1)


def _aligned_copy(host: np.ndarray, off: np.ndarray, length: np.ndarray, align: int) -> tuple[np.ndarray, np.ndarray]:
    """The chunks ``host[off : off + length]`` back to back, each starting on a multiple of ``align``."""
    slots = -(-length // align) * align
    start = np.concatenate(([0], np.cumsum(slots)[:-1]))
    out = np.zeros(int(slots.sum()), np.uint8)
    for o, n, s in zip(off.tolist(), length.tolist(), start.tolist()):
        out[s : s + n] = host[o : o + n]
    return out, start


def _nvcomp_arena(host, dev_buf, tables, st, dev):
    """Every present chunk of one array decompressed by nvcomp in one call, straight into one device arena of the exact
    decompressed sizes: ``(uint8 arena, per-sample offsets)``, or ``None`` (with a one-time ``PerformanceWarning`` saying
    why) when the CPU has to decompress."""
    import torch

    from ...codecs.volume import _NVCOMP_ALGORITHMS, nvcomp_alignment, nvcomp_available, nvcomp_decode_into
    from ...core.fallbacks import warn_once

    algorithm = _NVCOMP_ALGORITHMS.get(st.compression)
    if algorithm is None:
        warn_once(
            f"nvcomp:arena-codec:{st.compression}",
            f"nvcomp decompresses zstd volume chunks only; {st.compression} chunks are decompressed on the CPU",
        )
        return None
    if not nvcomp_available():
        warn_once(
            "nvcomp:arena-unavailable",
            "zstd volume chunks need the nvcomp package and CUDA to be decompressed on the GPU: decompressing on the CPU",
            fix="pip install nvidia-nvcomp-cu12 on a CUDA node",
        )
        return None
    try:
        per = [np.flatnonzero(t[2] >= 0) for t in tables]
        if not any(len(c) for c in per):
            return torch.zeros(1, dtype=torch.uint8, device=dev), [np.full_like(t[2], -1) for t in tables]
        in_off = np.concatenate([t[2][c] for t, c in zip(tables, per)])
        in_len = np.concatenate([t[3][c] for t, c in zip(tables, per)])
        sizes = np.concatenate(
            [_decoded_sizes(t[0], t[1], c, st.channels, st.item) for t, c in zip(tables, per) if len(c)]
        )
        stream = int(torch.cuda.current_stream(dev).cuda_stream) if dev.type == "cuda" else None
        align = nvcomp_alignment(algorithm, stream)
        src = dev_buf
        if align > 1 and (in_off % align).any():
            packed, in_off = _aligned_copy(host, in_off, in_len, align)
            src = torch.from_numpy(packed)
            src = (src.pin_memory() if dev.type == "cuda" else src).to(dev, non_blocking=True)
        slots = -(-sizes // 16) * 16
        out_off = np.concatenate(([0], np.cumsum(slots)[:-1]))
        arena = torch.empty(int(slots.sum()), dtype=torch.uint8, device=dev)
        nvcomp_decode_into(algorithm, src, in_off, in_len, arena, out_off, sizes, stream)
        offsets, at = [], 0
        for t, c in zip(tables, per):
            o = np.full_like(t[2], -1)
            o[c] = out_off[at : at + len(c)]
            at += len(c)
            offsets.append(o)
        return arena, offsets
    except Exception as e:  # a failed GPU decode is never a failed batch: the CPU decodes it, and says why
        warn_once(
            f"nvcomp:arena:{type(e).__name__}:{e}"[:240],
            f"nvcomp could not decompress a volume batch ({type(e).__name__}: {e}): decompressing on the CPU",
            fix="check the nvcomp / CUDA install (pip install -U nvidia-nvcomp-cu12)",
        )
        return None


def _python_decompress(comp: str, buf: np.ndarray, off: np.ndarray, length: np.ndarray, vshape, chunk, channels, item):
    """Decompress every present chunk of one array with a Python codec into one arena: ``(arena, offsets into it, decoded byte lengths)``."""
    from ...codecs.chunks import _decompressor

    decompress = _decompressor(comp)
    cells = np.flatnonzero(off >= 0)
    grid = -(-np.asarray(vshape) // np.asarray(chunk))
    out_off = np.full(len(off), -1, np.int64)
    out_len = np.zeros(len(off), np.int64)
    parts, at = [], 0
    for c in cells.tolist():
        coord = np.unravel_index(c, tuple(int(g) for g in grid))
        ext = np.minimum(np.asarray(chunk), np.asarray(vshape) - np.asarray(coord) * np.asarray(chunk))
        raw = decompress(bytes(buf[off[c] : off[c] + length[c]]))
        out_off[c], out_len[c] = at, len(raw)
        parts.append(raw)
        at += len(raw)
        if len(raw) != channels * int(np.prod(ext)) * item:
            raise ValueError(
                f"chunk {c} decompressed to {len(raw)} bytes, expected {channels * int(np.prod(ext)) * item}"
            )
    arena = np.frombuffer(b"".join(parts), np.uint8) if parts else np.zeros(1, np.uint8)
    return arena, out_off, out_len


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
    register_view_torch(
        "vol3d",
        ("vol3d.sparse_patches",),
        "vol3d.sparse_patches",
        sparse_patches,
        tolerance={"max_abs_diff": 1e-5},
        description="fused 3D crop + flip + normalize + cubelet patchify: gathers only the kept patches' voxels",
    )
