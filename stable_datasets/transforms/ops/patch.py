"""``PatchMask``: sparse ViT/JEPA patch masking."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..regions import Regions
from .base import Op, _is_torch_tensor, _sizes, device_param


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

    **Video tubelets.** ``tubelet_size=t`` switches to spatiotemporal masking over a clip ``(T, C, H, W)``: the
    grid is ``(T / t, H / ph, W / pw)`` and ``S`` unique sorted tubelet indices (``(g_t * Gh + row) * Gw + col``)
    are kept per sample, giving ``(S, C * t * ph * pw)`` tokens in Conv3d ``PatchEmbed`` ``(c, t, ph, pw)`` order
    (``(S, C, t, ph, pw)`` with ``flatten=False``). The clip length is only known at apply time, so the indices
    are drawn from a per-sample seed the first time they are needed (identical on CPU, CUDA and JAX); the Planner
    draws them before planning the reads, so a video store fetches and decodes only the frames and blocks the kept
    tubelets touch, and ``ColorJitter(contrast_pivot="view")`` is not supported in front of it.
    """

    patch_size: int | tuple[int, int] = 16
    keep_ratio: float | None = 0.25
    num_keep: int | None = field(default=None, kw_only=True)
    flatten: bool = field(default=True, kw_only=True)
    tubelet_size: int | None = field(default=None, kw_only=True)
    source: str | tuple[str, ...] | None = field(default=None, kw_only=True)
    default_source = "image"
    modalities = ("image", "video")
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
        if self.tubelet_size is not None:
            if int(self.tubelet_size) != self.tubelet_size or self.tubelet_size < 1:
                raise ValueError(f"tubelet_size must be a positive integer, got {self.tubelet_size}")
            object.__setattr__(self, "tubelet_size", int(self.tubelet_size))

    @property
    def is_tubelet(self) -> bool:
        return self.tubelet_size is not None

    @property
    def extra_targets(self) -> tuple[str, ...]:
        return (self.mask_target,) if self.mask_target is not None else ()

    def _patch_hw(self) -> tuple[int, int]:
        return _sizes(self.patch_size, 2)

    def _num_keep(self, gh: int, gw: int, gt: int = 1) -> int:
        total = gt * gh * gw
        if self.num_keep is not None:
            if self.num_keep > total:
                raise ValueError(f"num_keep={self.num_keep} exceeds total patches {total} ({gt}x{gh}x{gw})")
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
        if self.is_tubelet:
            seeds = rng.integers(0, np.iinfo(np.int64).max, size=len(shapes), dtype=np.int64)
            return {"tube_seed": seeds, "_grid_hw": np.array([int(gh[0]), int(gw[0])], dtype=np.int64)}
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

    def tubelet_indices(self, params: dict[str, Any], frames: int) -> np.ndarray:
        """``(N, S)`` int64 kept tubelet indices for clips of ``frames`` frames, drawn once and cached in ``params``."""
        if params.get("_grid_t") == frames and "patch_idx" in params:
            return params["patch_idx"]
        tt = int(self.tubelet_size or 1)
        if frames % tt != 0:
            raise ValueError(f"Clip length {frames} not divisible by tubelet_size {tt}")
        gt = frames // tt
        gh, gw = (int(v) for v in params["_grid_hw"])
        total = gt * gh * gw
        s = self._num_keep(gh, gw, gt)
        seeds = np.asarray(params["tube_seed"], dtype=np.int64)
        idx = np.empty((len(seeds), s), dtype=np.int64)
        for i, seed in enumerate(seeds):
            keys = np.random.default_rng(int(seed)).random(total)
            sel = np.arange(total) if s == total else np.argpartition(keys, s)[:s]
            idx[i] = np.sort(sel)
        params["patch_idx"] = idx
        params["_grid_t"] = frames
        return idx

    def out_shape(self, params: dict[str, Any], shapes: np.ndarray) -> np.ndarray:
        ph, pw = self._patch_hw()
        if self.is_tubelet:
            return np.broadcast_to(
                np.array([1, int(self.tubelet_size) * ph * pw], dtype=np.int64), (len(shapes), 2)
            ).copy()
        s = params["patch_idx"].shape[1]
        return np.broadcast_to(np.array([s, ph * pw], dtype=np.int64), (len(shapes), 2)).copy()

    def regions(self, params: dict[str, Any], downstream: Regions, shapes: np.ndarray) -> Regions:
        if self.is_tubelet and "patch_idx" not in params:
            return Regions.full(shapes)
        ph, pw = self._patch_hw()
        idx = params["patch_idx"]
        n, s = idx.shape
        gw = shapes[:, 1] // pw
        if self.is_tubelet:
            idx = idx % (gw * (shapes[:, 0] // ph))[:, None]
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
        if self.is_tubelet and "patch_idx" not in params:
            raise RuntimeError("tubelet indices are drawn on apply; run the op before reading its mask_target")
        idx_i = params["patch_idx"][i]
        if hasattr(x, "device") and hasattr(x, "dtype"):
            import torch

            return (torch.as_tensor(idx_i, dtype=torch.int64, device=x.device),)
        return (idx_i.copy(),)

    def _tubelet_tokens(self, xs, idx, *, jax_array: bool = False):
        """Gather kept tubelets from clips ``(B, T, C, H, W)`` into ``(B, S, C * t * ph * pw)`` tokens."""
        ph, pw = self._patch_hw()
        tt = int(self.tubelet_size)
        b, t, c, h, w = xs.shape
        if h % ph != 0 or w % pw != 0:
            raise ValueError(f"Tensor spatial shape {(h, w)} not divisible by patch_size {(ph, pw)}")
        if t % tt != 0:
            raise ValueError(f"Clip length {t} not divisible by tubelet_size {tt}")
        gt, gh, gw = t // tt, h // ph, w // pw
        grid = xs.reshape(b, gt, tt, c, gh, ph, gw, pw)
        if jax_array:
            import jax.numpy as jnp

            grid = jnp.transpose(grid, (0, 1, 4, 6, 3, 2, 5, 7))
            tokens = grid.reshape(b, gt * gh * gw, c * tt * ph * pw)
            idx_j = jnp.asarray(idx, dtype=jnp.int32)
            kept = jnp.take_along_axis(tokens, idx_j[:, :, None], axis=1)
        else:
            import torch

            grid = grid.permute(0, 1, 4, 6, 3, 2, 5, 7)
            tokens = grid.reshape(b, gt * gh * gw, c * tt * ph * pw)
            idx_t = torch.as_tensor(idx, dtype=torch.long, device=xs.device)
            kept = torch.gather(tokens, 1, idx_t[:, :, None].expand(b, idx_t.shape[1], tokens.shape[-1]))
        if self.flatten:
            return kept
        return kept.reshape(b, kept.shape[1], c, tt, ph, pw)

    def apply(self, x, params, i, origin=None, *, key=None, interpolation=None):
        import torch

        if self.is_tubelet:
            if x.ndim != 4:
                raise ValueError(f"tubelet PatchMask expects a clip (T, C, H, W), got shape {tuple(x.shape)}")
            idx = self.tubelet_indices(params, int(x.shape[0]))
            return self._tubelet_tokens(x[None], idx[i : i + 1])[0]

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
        if self.is_tubelet and "patch_idx" not in params:
            raise RuntimeError("tubelet indices are drawn on apply; run the op before reading its mask_target")
        idx = params["patch_idx"]
        if _is_torch_tensor(xs):
            import torch

            return (torch.as_tensor(idx, dtype=torch.int64, device=xs.device),)
        return (idx.copy(),)

    def apply_batch_tensor(self, xs, params, origins=None, *, key=None, interpolation=None):
        if not _is_torch_tensor(xs) or xs.shape[0] == 0:
            return super().apply_batch_tensor(xs, params, origins=origins, key=key, interpolation=interpolation)
        import torch

        if self.is_tubelet:
            if xs.ndim != 5:
                raise ValueError(f"tubelet PatchMask expects clips (B, T, C, H, W), got shape {tuple(xs.shape)}")
            return self._tubelet_tokens(xs, self.tubelet_indices(params, int(xs.shape[1])))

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
        idx = device_param("patch_idx", params["patch_idx"], dtype=torch.long, device=xs.device)  # (B, S)
        s = idx.shape[1]
        view_shape = (b, *([1] * len(lead_mid)), s, 1)
        gather_idx = idx.view(*view_shape).expand(b, *lead_mid, s, c * ph * pw)
        kept = torch.gather(patches, dim=1 + len(lead_mid), index=gather_idx)
        if self.flatten:
            return kept
        return kept.reshape(b, *lead_mid, s, c, ph, pw)

    def signature(self) -> tuple:
        return ("PatchMask", self._patch_hw(), self.keep_ratio, self.num_keep, self.flatten, self.tubelet_size)
