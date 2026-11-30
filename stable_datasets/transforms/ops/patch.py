"""``PatchMask``: sparse ViT/JEPA patch masking."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..regions import Regions
from .base import Op, _is_torch_tensor, _sizes


@dataclass(frozen=True)
class PatchMask(Op):
    """Sparse ViT/JEPA patch masking that narrows backward ``Regions`` to kept patch boxes.

    Draws ``S`` unique sorted patch indices in ``[0, Gh * Gw)`` per sample. ``regions()`` emits ``S``
    ``(ph, pw)`` boxes per sample (``kind="sparse_patches"``), which propagate backward through ``Normalize``,
    ``ColorJitter``, ``Flip``, and ``RandomResizedCrop`` (``token_footprints``) so codecs decode only MCUs
    overlapping kept patches.

    ``apply()`` gathers the kept patches in ``PatchEmbed`` ``(c, ph, pw)`` order: ``(..., S, C * ph * pw)``
    when ``flatten=True`` (matching ``fast.views.view_patches``) or ``(..., S, C, ph, pw)`` otherwise.
    When ``mask_target`` is set, the kept index tensor ``(S,)`` int64 is also written under that key.
    """

    patch_size: int | tuple[int, int] = 16
    keep_ratio: float | None = 0.25
    num_keep: int | None = field(default=None, kw_only=True)
    flatten: bool = field(default=True, kw_only=True)
    source: str | tuple[str, ...] = field(default="image", kw_only=True)
    target: str | tuple[str, ...] | None = field(default=None, kw_only=True)
    mask_target: str | None = field(default=None, kw_only=True)

    def __post_init__(self) -> None:
        self._validate_keys()
        ps = _sizes(self.patch_size, 2)
        if any(p <= 0 for p in ps):
            raise ValueError(f"patch_size must be positive, got {self.patch_size}")
        object.__setattr__(self, "patch_size", ps if not isinstance(self.patch_size, int) else int(self.patch_size))
        if self.num_keep is None and self.keep_ratio is None:
            raise ValueError("PatchMask requires either keep_ratio or num_keep")
        if self.keep_ratio is not None and not (0.0 < self.keep_ratio <= 1.0):
            raise ValueError(f"keep_ratio must be in (0, 1], got {self.keep_ratio}")
        if self.num_keep is not None and self.num_keep <= 0:
            raise ValueError(f"num_keep must be positive, got {self.num_keep}")

    @property
    def extra_targets(self) -> tuple[str, ...]:
        return (self.mask_target,) if self.mask_target is not None else ()

    def _patch_hw(self) -> tuple[int, int]:
        return _sizes(self.patch_size, 2)

    def _num_keep(self, gh: int, gw: int) -> int:
        total = gh * gw
        if self.num_keep is not None:
            if self.num_keep > total:
                raise ValueError(f"num_keep={self.num_keep} exceeds total patches {total} ({gh}x{gw})")
            return self.num_keep
        assert self.keep_ratio is not None
        return max(1, min(total, int(round(total * self.keep_ratio))))

    def draw(self, rng: np.random.Generator, shapes: np.ndarray) -> dict[str, np.ndarray]:
        ph, pw = self._patch_hw()
        if np.any(shapes[:, 0] % ph != 0) or np.any(shapes[:, 1] % pw != 0):
            raise ValueError(f"Input shapes {shapes.tolist()} must be divisible by patch_size {(ph, pw)}")
        gh = shapes[:, 0] // ph
        gw = shapes[:, 1] // pw
        totals = gh * gw
        if not np.all(totals == totals[0]):
            raise ValueError("PatchMask requires all samples in a batch to have the same patch count")
        total = int(totals[0])
        s = self._num_keep(int(gh[0]), int(gw[0]))
        n = len(shapes)
        if s == total:
            idx = np.broadcast_to(np.arange(total, dtype=np.int64), (n, total)).copy()
        else:
            # Vectorized without-replacement draw sorted ascending per sample.
            keys = rng.random((n, total))
            idx = np.argpartition(keys, s, axis=1)[:, :s].astype(np.int64)
            idx.sort(axis=1)
        return {"patch_idx": idx}

    def out_shape(self, params: dict[str, Any], shapes: np.ndarray) -> np.ndarray:
        ph, pw = self._patch_hw()
        s = params["patch_idx"].shape[1]
        return np.broadcast_to(np.array([s, ph * pw], dtype=np.int64), (len(shapes), 2)).copy()

    def regions(self, params: dict[str, Any], downstream: Regions, shapes: np.ndarray) -> Regions:
        ph, pw = self._patch_hw()
        idx = params["patch_idx"]
        n, s = idx.shape
        gw = shapes[:, 1] // pw
        prow = idx // gw[:, None]
        pcol = idx % gw[:, None]
        y0 = prow * ph
        x0 = pcol * pw
        boxes = np.stack([y0, x0, y0 + ph, x0 + pw], axis=-1).reshape(n * s, 4).astype(np.int64)
        offsets = np.arange(0, (n + 1) * s, s, dtype=np.int64)
        return Regions(boxes, offsets, kind="sparse_patches").clip(shapes)

    def extra_outputs(self, params: dict[str, Any], i: int, x: Any) -> tuple[Any, ...]:
        if self.mask_target is None:
            return ()
        idx_i = params["patch_idx"][i]
        if hasattr(x, "device") and hasattr(x, "dtype"):
            import torch

            return (torch.as_tensor(idx_i, dtype=torch.int64, device=x.device),)
        return (idx_i.copy(),)

    def apply(self, x, params, i, origin=None, *, key=None, interpolation=None):
        import torch

        ph, pw = self._patch_hw()
        h, w = x.shape[-2], x.shape[-1]
        if h % ph != 0 or w % pw != 0:
            raise ValueError(f"Tensor spatial shape {(h, w)} not divisible by patch_size {(ph, pw)}")
        gh, gw = h // ph, w // pw
        lead = x.shape[:-3]
        c = x.shape[-3]
        # (..., C, Gh, ph, Gw, pw) -> (..., Gh * Gw, C, ph, pw)
        patches = x.reshape(*lead, c, gh, ph, gw, pw).movedim((-4, -2), (-5, -4))
        patches = patches.reshape(*lead, gh * gw, c, ph, pw)
        idx = torch.as_tensor(params["patch_idx"][i], dtype=torch.long, device=x.device)
        kept = patches.index_select(len(lead), idx)
        if self.flatten:
            return kept.reshape(*lead, len(idx), c * ph * pw)
        return kept

    def extra_outputs_batch(self, params: dict[str, Any], xs: Any) -> tuple[Any, ...]:
        if self.mask_target is None:
            return ()
        idx = params["patch_idx"]
        if _is_torch_tensor(xs):
            import torch

            return (torch.as_tensor(idx, dtype=torch.int64, device=xs.device),)
        return (idx.copy(),)

    def apply_batch_tensor(self, xs, params, origins=None, *, key=None, interpolation=None):
        if not _is_torch_tensor(xs) or xs.shape[0] == 0:
            return super().apply_batch_tensor(xs, params, origins=origins, key=key, interpolation=interpolation)
        import torch

        ph, pw = self._patch_hw()
        h, w = xs.shape[-2], xs.shape[-1]
        if h % ph != 0 or w % pw != 0:
            raise ValueError(f"Tensor spatial shape {(h, w)} not divisible by patch_size {(ph, pw)}")
        gh, gw = h // ph, w // pw
        b = xs.shape[0]
        lead_mid = xs.shape[1:-3]
        c = xs.shape[-3]
        patches = xs.reshape(b, *lead_mid, c, gh, ph, gw, pw).movedim((-4, -2), (-5, -4))
        patches = patches.reshape(b, *lead_mid, gh * gw, c * ph * pw)
        idx = torch.as_tensor(params["patch_idx"], dtype=torch.long, device=xs.device)  # (B, S)
        s = idx.shape[1]
        view_shape = (b, *([1] * len(lead_mid)), s, 1)
        gather_idx = idx.view(*view_shape).expand(b, *lead_mid, s, c * ph * pw)
        kept = torch.gather(patches, dim=1 + len(lead_mid), index=gather_idx)
        if self.flatten:
            return kept
        return kept.reshape(b, *lead_mid, s, c, ph, pw)

    def signature(self) -> tuple:
        return ("PatchMask", self._patch_hw(), self.keep_ratio, self.num_keep, self.flatten)
