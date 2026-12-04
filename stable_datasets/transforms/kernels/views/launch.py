"""Packed host parameters of the fused CUDA view-stage launches: one host-to-device copy per batch instead of ~11 per view.

A fused view launch reads a dozen small per-sample arrays (crop boxes, canvas offsets, jitter factors, flip / solarize
flags, patch indices, ...). Copying each one with its own ``as_tensor`` costs a pageable host-to-device transfer apiece
(about 88 per batch for an 8-view multi-crop batch). :class:`PackedViews` lays all of them of all branches out in one
contiguous ``uint8`` buffer, so the copy is a single non-blocking ``.to(device)`` and every array is a free
device-side view of it. A CPU ``DataLoader`` worker can build the buffer (:func:`pack_launches`, driven by
:func:`stable_datasets.transforms.kernels.views.execute.prepare_view_launches`), which also moves the numpy parameter extraction out
of the main process and lets the pin-memory thread pin the buffer, making the copy truly asynchronous.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


_ALIGN = 16
TRAILING_PREFIX = "t"

# Device array name -> dtype the kernels read it as. Trailing-op arrays (``"t{j}:{name}"``) keep their own dtype.
_DTYPES: dict[str, str] = {
    "sample_idx": "int32",
    "ly0": "int32",
    "lx0": "int32",
    "vh": "int32",
    "vw": "int32",
    "boxes": "float32",
    "flip": "uint8",
    "sr": "int32",
    "jitter": "float32",
    "hue": "float32",
    "solarize": "uint8",
    "patch_idx": "int32",
}


@dataclass(frozen=True)
class ViewLaunch:
    """One branch's launch inputs: ``meta`` (host scalars and flags), ``fields`` (device arrays by name) and ``trailing``
    (device arrays of trailing op ``j`` by parameter name, see :func:`trailing_key`)."""

    meta: dict[str, Any]
    fields: dict[str, Any]
    trailing: dict[int, dict[str, Any]] = field(default_factory=dict)


def trailing_key(j: int, name: str) -> str:
    """Key of trailing op ``j``'s array ``name`` among a branch's packed arrays."""
    return f"{TRAILING_PREFIX}{j}:{name}"


def launch_meta(
    info: dict[str, Any], vh: np.ndarray, vw: np.ndarray, ly0: np.ndarray | None = None, lx0: np.ndarray | None = None
) -> dict[str, Any]:
    """The host scalars and flags of a fused launch, derived once from :func:`extract_branch_arrays`'s ``info``.

    ``zero_offsets`` / ``uniform_hw`` say whether every sample's valid region starts at its canvas slot's origin and has
    the same size, which the tensor-core video kernels (they read whole canvases) require."""
    boxes = info["boxes"]
    sr = info["sr"]
    hue, sol, patch_idx = info["hue"], info["solarize"], info["patch_idx"]
    return {
        "B": info["B"],
        "out_h": info["out_h"],
        "out_w": info["out_w"],
        "patch_hw": info["patch_hw"],
        "patch_flatten": info["patch_flatten"],
        "has_jitter": info["jitter"] is not None,
        "has_contrast": info["has_contrast"],
        "has_hue": hue is not None and bool(np.any(hue != 0.0)),
        "has_sol": sol is not None and bool(np.any(sol)),
        "sol_thresh": info["sol_thresh"],
        "apply_norm": info["apply_norm"],
        "mean": tuple(info["mean"]),
        "std": tuple(info["std"]),
        "contrast_pivot": info["contrast_pivot"],
        "uniform_sr": bool(len(sr) and np.all(sr == sr[0])),
        "sr0": int(sr[0]) if len(sr) else 1,
        "max_side": float(max(np.max(boxes[:, 2] - boxes[:, 0]), np.max(boxes[:, 3] - boxes[:, 1])))
        if len(boxes)
        else 0.0,
        "vh0": int(vh[0]) if len(vh) else 0,
        "vw0": int(vw[0]) if len(vw) else 0,
        "zero_offsets": not ((ly0 is not None and np.any(ly0)) or (lx0 is not None and np.any(lx0))),
        "uniform_hw": bool(len(vh) and np.all(vh == vh[0]) and np.all(vw == vw[0])),
        "s_sp": None if patch_idx is None else int(patch_idx.shape[1]),
    }


def launch_arrays(
    info: dict[str, Any], meta: dict[str, Any], ly0: np.ndarray, lx0: np.ndarray, vh: np.ndarray, vw: np.ndarray
) -> dict[str, np.ndarray]:
    """The per-sample arrays a fused launch reads, typed as the kernels read them (absent ones are omitted)."""
    arrays = {
        "sample_idx": np.arange(info["B"]),
        "ly0": ly0,
        "lx0": lx0,
        "vh": vh,
        "vw": vw,
        "boxes": info["boxes"],
        "flip": info["flip"],
        "sr": info["sr"],
    }
    if meta["has_jitter"]:
        arrays["jitter"] = info["jitter"]
    if meta["has_hue"]:
        arrays["hue"] = info["hue"]
    if meta["has_sol"]:
        arrays["solarize"] = info["solarize"]
    if meta["s_sp"] is not None:
        arrays["patch_idx"] = info["patch_idx"]
    return arrays


@dataclass
class PackedViews:
    """All branches' launch arrays in one contiguous ``uint8`` buffer, plus each branch's scalars and array layout.

    ``buf`` is a CPU tensor when built (a worker hands it over through shared memory) and a device tensor after
    :meth:`to`. ``layouts[i]`` maps an array name to ``(byte offset, dtype name, shape)`` inside ``buf``.
    """

    buf: Any
    metas: tuple[dict[str, Any], ...]
    layouts: tuple[dict[str, tuple[int, str, tuple[int, ...]]], ...]

    def to(self, device: Any) -> PackedViews:
        """The same views with ``buf`` copied to ``device`` (one non-blocking copy; a no-op when already there)."""
        import torch

        if self.buf.device == device or str(self.buf.device) == str(device):
            return self
        buf = self.buf
        if torch.device(device).type == "cuda" and not buf.is_pinned():
            buf = buf.pin_memory()  # a copy from pageable memory is not asynchronous
        return PackedViews(buf.to(device, non_blocking=True), self.metas, self.layouts)

    def launch(self, i: int) -> ViewLaunch:
        """Branch ``i``'s inputs: its scalars and a free view of ``buf`` for each array."""
        import torch

        typed: dict[str, Any] = {}
        fields: dict[str, Any] = {}
        trailing: dict[int, dict[str, Any]] = {}
        for name, (off, dtype, shape) in self.layouts[i].items():
            if dtype not in typed:
                typed[dtype] = self.buf.view(getattr(torch, dtype))
            size = np.dtype(dtype).itemsize
            flat = typed[dtype][off // size : off // size + _count(shape)]
            view = flat if len(shape) == 1 else flat.view(shape)
            if ":" in name:
                j, _, arr = name[len(TRAILING_PREFIX) :].partition(":")
                trailing.setdefault(int(j), {})[arr] = view
            else:
                fields[name] = view
        return ViewLaunch(self.metas[i], fields, trailing)


def _count(shape: tuple[int, ...]) -> int:
    n = 1
    for d in shape:
        n *= d
    return n


def pack_launches(parts: list[tuple[dict[str, Any], dict[str, np.ndarray]]]) -> PackedViews:
    """Pack ``(meta, arrays)`` of every branch into one CPU :class:`PackedViews` (arrays 16-byte aligned)."""
    import torch

    layouts: list[dict[str, tuple[int, str, tuple[int, ...]]]] = []
    placed: list[tuple[int, np.ndarray]] = []
    off = 0
    for _, arrays in parts:
        layout = {}
        for name, a in arrays.items():
            a = np.asarray(a)
            dtype = _DTYPES.get(name) or a.dtype.name
            a = np.ascontiguousarray(a, dtype=dtype)
            off = -(-off // _ALIGN) * _ALIGN
            layout[name] = (off, dtype, tuple(a.shape))
            placed.append((off, a))
            off += a.nbytes
        layouts.append(layout)
    buf = np.zeros(-(-max(off, 1) // _ALIGN) * _ALIGN, dtype=np.uint8)
    for start, a in placed:
        buf[start : start + a.nbytes] = a.reshape(-1).view(np.uint8)
    return PackedViews(torch.from_numpy(buf), tuple(m for m, _ in parts), tuple(layouts))
