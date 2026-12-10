"""Triton chunk-table gather for 3D volumes: the GPU twin of ``codecs/volume_gather.c``.

One launch per source array fills the output of a whole batch: for every sample and every output box (the whole crop
for a dense crop, one cubelet per kept patch for a sparse one) each voxel reads its source at ``A + S * j`` (the flips and
the crop offset folded together), looks up the chunk that holds it in the sample's chunk table and loads it straight
from the decompressed arena. Nothing is materialised in between: no padded region canvas, no per-axis gathers, no
``(B, S, P)`` index tensor. The only host-to-device traffic is the batch's compressed bytes and one packed int64
table; the kernel never synchronises with the host.

The arena is bytes, so a chunk may start at any offset (a fetched buffer is not aligned); the kernel assembles each
element from its bytes. ``Normalize`` (scalar mean and std) is fused with the exact rounding of the torch op: float32
in float32, float16 stepwise in float16, integers through float32 (uint8 scaled to [0, 1] first).

``TRITON_INTERPRET=1`` runs the same kernel on CPU tensors, which is how the CPU-only test suite checks it.
"""

from __future__ import annotations

import functools
import os

import numpy as np


_META = 16  # int64 per sample: shape(3) chunk(3) grid(3) A(3) S(3) first-cell
_KINDS = {"float32": 0, "float16": 1, "int16": 2, "uint8": 3, "int8": 4, "int32": 5}
_ITEMS = {"float32": 4, "float16": 2, "int16": 2, "uint8": 1, "int8": 1, "int32": 4}
_BLOCK = 1024


@functools.cache
def _has_triton() -> bool:
    try:
        import triton  # noqa: F401
    except ImportError:
        return False
    return True


def triton_usable(device) -> bool:
    """True when the gather can run on ``device``: Triton plus CUDA, or Triton's CPU interpreter on a CPU device."""
    if not _has_triton():
        return False
    import torch

    dev = torch.device(device)
    if dev.type == "cuda":
        return bool(torch.cuda.is_available())
    return os.environ.get("TRITON_INTERPRET") == "1"


def _interpreting() -> bool:
    return os.environ.get("TRITON_INTERPRET") == "1"


@functools.cache
def _kernel(interpret: bool):
    """The gather kernel. ``triton.jit`` decides at decoration time between a real kernel and the CPU interpreter from
    ``TRITON_INTERPRET``, so the cache is keyed on it: a kernel built while interpreting must never serve a CUDA launch."""
    import triton
    import triton.language as tl

    @triton.jit
    def vol_gather(
        arena, packed, out, mean, std, cells_off, org_off, C, K, BD0, BD1, BD2,
        KIND: tl.constexpr, ITEM: tl.constexpr, NORM: tl.constexpr, BLOCK: tl.constexpr,
    ):  # fmt: skip
        pid = tl.program_id(0)
        blk = tl.program_id(1)
        b = pid // K
        k = pid - b * K
        m = packed + b.to(tl.int64) * 16
        D0 = tl.load(m + 0)
        D1 = tl.load(m + 1)
        D2 = tl.load(m + 2)
        CH0 = tl.load(m + 3)
        CH1 = tl.load(m + 4)
        CH2 = tl.load(m + 5)
        G1 = tl.load(m + 7)
        G2 = tl.load(m + 8)
        A0 = tl.load(m + 9)
        A1 = tl.load(m + 10)
        A2 = tl.load(m + 11)
        S0 = tl.load(m + 12)
        S1 = tl.load(m + 13)
        S2 = tl.load(m + 14)
        cell_base = tl.load(m + 15)
        o = packed + org_off + (b.to(tl.int64) * K + k) * 3
        O0 = tl.load(o + 0)
        O1 = tl.load(o + 1)
        O2 = tl.load(o + 2)

        P = BD0 * BD1 * BD2
        idx = blk.to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        inb = idx < C * P
        c = idx // P
        r = idx - c * P
        j0 = r // (BD1 * BD2)
        rem = r - j0 * (BD1 * BD2)
        j1 = rem // BD2
        j2 = rem - j1 * BD2
        v0 = A0 + S0 * (O0 + j0)
        v1 = A1 + S1 * (O1 + j1)
        v2 = A2 + S2 * (O2 + j2)
        ok = inb & (v0 >= 0) & (v0 < D0) & (v1 >= 0) & (v1 < D1) & (v2 >= 0) & (v2 < D2)
        v0 = tl.where(ok, v0, 0)
        v1 = tl.where(ok, v1, 0)
        v2 = tl.where(ok, v2, 0)
        z = v0 // CH0
        y = v1 // CH1
        x = v2 // CH2
        cell = (z * G1 + y) * G2 + x
        off = tl.load(packed + cells_off + cell_base + cell, mask=ok, other=-1)
        ok = ok & (off >= 0)
        e0 = tl.minimum(CH0, D0 - z * CH0)
        e1 = tl.minimum(CH1, D1 - y * CH1)
        e2 = tl.minimum(CH2, D2 - x * CH2)
        within = ((v0 - z * CH0) * e1 + (v1 - y * CH1)) * e2 + (v2 - x * CH2)
        src = off + (c * (e0 * e1 * e2) + within) * ITEM

        bits = tl.load(arena + src, mask=ok, other=0).to(tl.int32)
        for t in tl.static_range(1, ITEM):
            byte = tl.load(arena + src + t, mask=ok, other=0).to(tl.int32)
            bits = bits | (byte << (8 * t))
        if KIND == 0:
            v = bits.to(tl.float32, bitcast=True)
        elif KIND == 1:
            v = bits.to(tl.int16).to(tl.float16, bitcast=True)
        elif KIND == 2:
            v = bits.to(tl.int16)
        elif KIND == 3:
            v = bits.to(tl.uint8)
        elif KIND == 4:
            v = bits.to(tl.int8)
        else:
            v = bits
        if NORM:
            if KIND == 1:
                t = (v.to(tl.float32) - mean).to(tl.float16)
                v = tl.math.div_rn(t.to(tl.float32), std).to(tl.float16)
            elif KIND == 3:
                v = tl.math.div_rn(tl.math.div_rn(v.to(tl.float32), 255.0) - mean, std)
            else:
                v = tl.math.div_rn(v.to(tl.float32) - mean, std)
        v = tl.where(ok, v, 0)
        dst = out + (b.to(tl.int64) * C + c) * (K * P) + k * P + r
        tl.store(dst, v.to(out.dtype.element_ty), mask=inb)

    return vol_gather


def gather_triton(
    arena, offsets, *, shapes, chunks, A, S, box_dim, box_org, out_shape, channels, dtype, norm, device
):  # fmt: skip
    """The whole batch's output of one array, in one launch.

    arena: uint8 tensor of decompressed chunk bytes; offsets: per sample an int64 array of each grid cell's start in
    the arena (-1: absent); shapes, chunks, A, S: ``(n, 3)``; box_dim: ``(bd, bh, bw)``; box_org: ``(n, K, 3)`` each box's
    first voxel in the crop; out_shape: ``(n, C, K * bd, bh, bw)`` for cubelets or ``(n, C, *crop)``; norm: scalar
    ``(mean, std)`` to fuse or None."""
    import torch

    n = len(offsets)
    grids = -(-np.asarray(shapes) // np.asarray(chunks))
    ncells = np.array([len(o) for o in offsets], np.int64)
    base = np.concatenate([[0], np.cumsum(ncells)[:-1]])
    meta = np.concatenate([shapes, chunks, grids, A, S, base[:, None]], axis=1).astype(np.int64)
    assert meta.shape == (n, _META)
    k = int(box_org.shape[1])
    table = np.concatenate(
        [meta.ravel(), *[np.asarray(o, np.int64) for o in offsets], box_org.astype(np.int64).ravel()]
    )
    org_off = int(meta.size + ncells.sum())
    host = torch.from_numpy(table)
    if torch.device(device).type == "cuda":
        host = host.pin_memory()
    packed = host.to(device, non_blocking=True)

    kind = _KINDS[dtype]
    out_dtype = getattr(torch, dtype) if norm is None or dtype == "float16" else torch.float32
    out = torch.empty(out_shape, dtype=out_dtype, device=device)
    per = int(np.prod(box_dim))
    grid = (n * k, -(-channels * per // _BLOCK))
    mean, std = norm if norm is not None else (0.0, 1.0)
    _kernel(_interpreting())[grid](
        arena, packed, out, mean, std, meta.size, org_off, channels, k, *(int(q) for q in box_dim),
        KIND=kind, ITEM=_ITEMS[dtype], NORM=norm is not None, BLOCK=_BLOCK,
    )  # fmt: skip
    return out
