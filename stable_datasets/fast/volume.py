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
    import torch

    from ..transforms.ops import device_param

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
        dev = x.device
        valid_t = None if valid.all() else torch.from_numpy(valid.reshape(n, -1)).to(dev)
        lin_t = torch.from_numpy(np.ascontiguousarray(lin.reshape(n, -1))).to(dev)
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


def _dense_crop(x, src, size, starts, extent, pre, post, origins, lengths, compile):
    import torch

    n = len(starts)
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
    return fn(x, *(torch.from_numpy(i).to(dev) for i in idx), valid_t)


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
    from ..transforms.ops import Normalize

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


def fused_batch(plan, planner, buf: np.ndarray, piece_start: np.ndarray, view_plan, params) -> dict | None:
    """A whole batch from its fetched bytes in one native pass per sample: chunks are decompressed once, and the crop,
    flips, cast, scalar ``Normalize`` and (for ``vol3d.sparse_patches``) the kept-cubelet gather are written straight into
    the output tensors, with no decoded canvas in between. ``None`` when the pipeline, arrays or dtypes are not ones the
    kernel takes (the caller then decodes the regions and runs the torch kernels)."""
    import torch

    from ..codecs.volume_gather import MODE_COPY, MODE_F32_NORM, MODE_LUT, GatherSpec, gather, native, zstd_native
    from .registry import select_fast
    from .trailing import run_trailing_whole_batch

    if view_plan is None or view_plan.kind != "single" or not view_plan.matched_all or len(plan) == 0:
        return None
    bp = view_plan.branches[0]
    sparse = bp.signature == ("vol3d.sparse_patches",)
    if bp.codec != "vol3d" or not (sparse or bp.signature == ("vol3d.chunk_crop_norm",)):
        return None
    lib = native()
    if lib is None or getattr(planner.codec, "name", None) != "volume-chunks" or planner.codec.gpu:
        return None
    sel = select_fast("view", "vol3d", bp.signature, "cpu")
    if sel.entry is None:
        return None

    n_trailing = len(bp.trailing_indices)
    n_native = len(bp.ops) - n_trailing
    ops = bp.ops[:n_native]
    all_params = [params] if bp.is_single_op else list(params)
    p_list = all_params[:n_native]
    crop_idx = next(i for i, op in enumerate(ops) if isinstance(op, (RandomCrop, CenterCrop)) and op.ndim == 3)
    crop_op, crop_p = ops[crop_idx], p_list[crop_idx]
    n = len(plan)
    size = tuple(int(s) for s in crop_op._size(3))
    starts = np.asarray(crop_p["start"], np.int64)
    extent = np.asarray(crop_p["_in"], np.int64)
    if (starts < 0).any() or (starts + np.asarray(size) > extent).any():
        return None  # a crop that runs past its box is padded (or refused) by the reference chain
    pre, post = _flip_parity(ops, p_list, crop_idx, n)
    base_lo = np.asarray(plan.base, np.int64)[:, :3]

    pm_idx = len(ops) - 1 if sparse else None
    if sparse:
        pm_op, pm_p = ops[pm_idx], p_list[pm_idx]
        patch = np.asarray(pm_op._patch_shape(), np.int64)
        if any(sz % q for sz, q in zip(size, patch)):
            raise ValueError(f"crop {size} must be divisible by patch_size {tuple(patch.tolist())}")
        grid = np.asarray(size, np.int64) // patch
        patch_idx = np.asarray(pm_p["patch_idx"], np.int64)
        s_keep = patch_idx.shape[1]
        cube = np.stack(
            [(patch_idx // int(np.prod(grid[a + 1 :]))) % int(grid[a]) * int(patch[a]) for a in range(3)], axis=-1
        )  # (n, S, 3): each kept cubelet's first voxel in the crop
        sparse_keys = set(pm_op.sources)

    codec = planner.codec
    rec = planner.records
    rows = [rec.row(int(r)) for r in plan.record]
    specs = rows[0]["arrays"]
    k_head = n  # unit pieces follow the n header pieces
    unit_off = plan.units.offsets
    out: dict[str, Any] = {}
    fused: set[tuple[int, str]] = set()
    streams = []
    for src, tgt in zip(crop_op.sources, crop_op.targets):
        if src not in codec.arrays:
            return None
        a = codec.arrays.index(src)
        spec = specs[a]
        dtype_name = np.dtype(spec["dtype"]).name
        if dtype_name not in _TORCH_DTYPES or any(r["arrays"][a]["compression"] != spec["compression"] for r in rows):
            return None
        channels = int(spec["channels"]) if "channels" in spec else 1
        item = np.dtype(spec["dtype"]).itemsize
        as_tokens = sparse and (src in sparse_keys or _feeds(ops[crop_idx + 1 : pm_idx], p_list, tgt, sparse_keys))
        norm = _fused_norm(ops, p_list, crop_idx, len(ops), tgt)
        mode, lut, out_name, mean_std = MODE_COPY, None, dtype_name, (0.0, 1.0)
        if norm is not None:
            n_idx, n_op = norm
            if dtype_name == "float32":
                mode, mean_std = MODE_F32_NORM, (n_op.mean[0], n_op.std[0])
            elif dtype_name in _LUT_SOURCES:
                lut, out_name = _norm_lut(n_op, dtype_name)
                mode = MODE_LUT
            else:
                norm = None
            if norm is not None:
                fused.add((n_idx, tgt))
        ditem = np.dtype(out_name).itemsize
        streams.append((src, tgt, a, channels, item, ditem, as_tokens, mode, lut, out_name, mean_std, spec["compression"]))

    for src, tgt, a, channels, item, ditem, as_tokens, mode, lut, out_name, mean_std, comp in streams:
        shape_out = (n, channels, s_keep * int(patch[0]), int(patch[1]), int(patch[2])) if as_tokens else (
            n, channels, *size)  # fmt: skip
        res = _empty_batch(shape_out, getattr(torch, out_name))
        per = int(np.prod(shape_out[2:]))
        pre_s, post_s = pre.get(src, np.zeros((n, 3), bool)), post.get(src, np.zeros((n, 3), bool))
        sp = np.where(post_s, -1, 1)
        a1 = starts + np.where(post_s, np.asarray(size) - 1, 0)
        flip_pre = pre_s
        A = np.where(flip_pre, extent - 1 - a1, a1) + base_lo
        S = np.where(flip_pre, -sp, sp)
        box_org0 = np.zeros((1, 3), np.int64)
        if as_tokens:
            box_dim = tuple(int(q) for q in patch)
            box_dst = np.arange(s_keep, dtype=np.int64) * int(np.prod(patch))
            cstride = per
        else:
            box_dim = size
            box_dst = np.zeros(1, np.int64)
            cstride = per
        for i in range(n):
            row = rows[i]
            vshape = tuple(int(v) for v in row["shape"])
            chunk = tuple(int(v) for v in row["chunk"])
            cells = int(np.prod(-(-np.asarray(vshape) // np.asarray(chunk))))
            lo, hi = int(unit_off[i]), int(unit_off[i + 1])
            ids = plan.units.ids[lo:hi]
            mine = (ids >= a * cells) & (ids < (a + 1) * cells)
            cell = ids[mine] - a * cells
            piece = k_head + lo + np.flatnonzero(mine)
            off = np.full(cells, -1, np.int64)
            length = np.zeros(cells, np.int64)
            off[cell] = piece_start[piece]
            length[cell] = plan.size[piece]
            blob, use_zstd = buf, False
            if comp == "zstd" and zstd_native():
                use_zstd = True
            elif comp != "none":
                blob, off = _python_decompress(comp, buf, off, length, vshape, chunk, channels, item)
            gspec = GatherSpec(vshape, chunk, channels, item, ditem, box_dim, tuple(int(v) for v in A[i]),
                               tuple(int(v) for v in S[i]), cstride, mode, use_zstd)  # fmt: skip
            gather(lib, res[i], blob, off, length, gspec, cube[i] if as_tokens else box_org0, box_dst,
                   norm=mean_std, lut=lut)  # fmt: skip
        out[tgt] = res

    for idx, (op, p) in enumerate(zip(ops, p_list)):
        if idx <= crop_idx or isinstance(op, Flip) or idx == pm_idx:
            continue
        for src, tgt in zip(op.sources, op.targets):
            if (idx, src) in fused:
                continue
            out = set_path(out, tgt, apply_staged(op, get_path(out, src), p, key=src))

    if sparse:
        from ..transforms.ops import device_param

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
    if n_trailing:
        out = run_trailing_whole_batch(out, bp.ops[n_native:], all_params[n_native:], reference=False)
    return out


def _python_decompress(comp: str, buf: np.ndarray, off: np.ndarray, length: np.ndarray, vshape, chunk, channels, item):
    """Decompress every present chunk of one array with a Python codec into one arena: ``(arena, offsets into it)``."""
    from ..codecs.chunks import _decompressor

    decompress = _decompressor(comp)
    cells = np.flatnonzero(off >= 0)
    grid = -(-np.asarray(vshape) // np.asarray(chunk))
    out_off = np.full(len(off), -1, np.int64)
    parts, at = [], 0
    for c in cells.tolist():
        coord = np.unravel_index(c, tuple(int(g) for g in grid))
        ext = np.minimum(np.asarray(chunk), np.asarray(vshape) - np.asarray(coord) * np.asarray(chunk))
        raw = decompress(bytes(buf[off[c] : off[c] + length[c]]))
        out_off[c] = at
        parts.append(raw)
        at += len(raw)
        if len(raw) != channels * int(np.prod(ext)) * item:
            raise ValueError(f"chunk {c} decompressed to {len(raw)} bytes, expected {channels * int(np.prod(ext)) * item}")
    arena = np.frombuffer(b"".join(parts), np.uint8) if parts else np.zeros(1, np.uint8)
    return arena, out_off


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
