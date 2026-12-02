"""Transform ops: draw random parameters before disk decode, propagate multi-box ``Regions`` backward,
and execute cleanly on plain Python dicts (``Mapping``) or raw tensors.

Drawing first lets a reader fetch and decode only the input regions the ops need (``regions``), and lets
fused GPU kernels take the exact same parameters as the reference ``apply``.

A spatial tensor has shape ``(..., C, *spatial)`` (or ``(*spatial)`` for channel-less masks/volumes):

- ``(C, H, W)`` for an image
- ``(T, C, H, W)`` for a clip (every frame shares drawn parameters)
- ``(C, D, H, W)`` for a 3D volume
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np

from ._paths import extract_sample_params, get_path, normalize_keys, set_path, spatial_shape_of
from .regions import Regions


MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
_VALID_INTERP = ("bilinear", "nearest", "bicubic")


def _sizes(size: int | Sequence[int], ndim: int) -> tuple[int, ...]:
    return (size,) * ndim if isinstance(size, int) else tuple(int(s) for s in size)


def _normalize_interpolation(
    interpolation: str | Mapping[str, str] | Sequence[str],
    sources: tuple[str, ...],
    allowed: tuple[str, ...] = ("bilinear", "nearest"),
) -> tuple[str, ...]:
    """Resolve per-field interpolation modes into a tuple aligned with ``sources``."""
    if isinstance(interpolation, str):
        if interpolation not in allowed:
            raise ValueError(f"interpolation must be one of {allowed}, got {interpolation!r}")
        return (interpolation,) * len(sources)
    if isinstance(interpolation, Mapping):
        modes = []
        for s in sources:
            m = interpolation.get(s, "bilinear")
            if m not in allowed:
                raise ValueError(f"interpolation for {s!r} must be one of {allowed}, got {m!r}")
            modes.append(m)
        return tuple(modes)
    modes = tuple(interpolation)
    if len(modes) != len(sources):
        raise ValueError(f"interpolation sequence length {len(modes)} != sources length {len(sources)}")
    for m in modes:
        if m not in allowed:
            raise ValueError(f"interpolation must be one of {allowed}, got {m!r}")
    return modes


def _adjust_hue_torch(x, hue_factor: float | Any):
    """Pure-PyTorch RGB->HSV->RGB hue shift matching ``torchvision.transforms.functional.adjust_hue``."""
    import torch

    if isinstance(hue_factor, (int, float)) and hue_factor == 0.0:
        return x
    if x.shape[-3] != 3:
        return x
    r, g, b = x.unbind(dim=-3)
    maxc = torch.maximum(torch.maximum(r, g), b)
    minc = torch.minimum(torch.minimum(r, g), b)
    eqc = maxc == minc
    cr = maxc - minc
    ones = torch.ones_like(maxc)
    s = cr / torch.where(eqc, ones, maxc)
    cr_divisor = torch.where(eqc, ones, cr)
    rc = (maxc - r) / cr_divisor
    gc = (maxc - g) / cr_divisor
    bc = (maxc - b) / cr_divisor
    hr = (maxc == r) * (bc - gc)
    hg = ((maxc == g) & (maxc != r)) * (2.0 + rc - bc)
    hb = ((maxc != g) & (maxc != r)) * (4.0 + gc - rc)
    h = ((hr + hg + hb) / 6.0 + 1.0) % 1.0
    h = (h + hue_factor) % 1.0

    # HSV -> RGB
    i = torch.floor(h * 6.0)
    f = (h * 6.0) - i
    i = i.to(dtype=torch.int32)
    p = torch.clamp(maxc * (1.0 - s), 0.0, 1.0)
    q = torch.clamp(maxc * (1.0 - s * f), 0.0, 1.0)
    t = torch.clamp(maxc * (1.0 - s * (1.0 - f)), 0.0, 1.0)
    i = i % 6
    mask = i.unsqueeze(-3) == torch.arange(6, device=x.device, dtype=torch.int32).view(6, 1, 1)
    a1 = torch.stack((maxc, q, p, p, t, maxc), dim=-3)
    a2 = torch.stack((t, maxc, maxc, q, p, p), dim=-3)
    a3 = torch.stack((p, p, t, maxc, maxc, q), dim=-3)
    a4 = torch.stack((a1, a2, a3), dim=-4)
    return torch.einsum("...ijk, ...xijk -> ...xjk", mask.to(dtype=x.dtype), a4)


def _broadcast_batch_param(arr: np.ndarray, ndim: int, *, device, dtype=None):
    """Convert a ``(B,)`` numpy array into a ``(B, 1, ..., 1)`` torch tensor matching ``ndim``."""
    import torch

    t = torch.as_tensor(arr, device=device, dtype=dtype)
    return t.view(t.shape[0], *([1] * (ndim - 1)))


def _is_torch_tensor(x: Any) -> bool:
    return hasattr(x, "device") and hasattr(x, "dtype") and hasattr(x, "shape") and not isinstance(x, np.ndarray)


class Op:
    """Base transform primitive.

    Every ``Op`` implements:

    - ``draw(rng, shapes)``: draw per-sample random parameters before decoding bytes from disk.
    - ``out_shape(params, shapes)``: output spatial shape for every sample.
    - ``regions(params, downstream, shapes) -> Regions``: backward CSR multi-box region propagation.
    - ``apply(x, params, i, origin=None)``: reference execution for sample ``i`` on one tensor.

    Dict-in/dict-out routing via ``source`` and ``target`` supports flat keys (``"image"``), dotted paths
    (``"views.0.image"``), and list-valued shared keys (``source=["image", "mask"]``).
    """

    ndim: int = 2
    crops: bool = False
    pointwise: bool = False
    preserves_origin: bool = False
    opaque: bool = False
    is_recognized: bool = True

    source: str | tuple[str, ...] = "image"
    target: str | tuple[str, ...] | None = None

    def _validate_keys(self) -> None:
        srcs = normalize_keys(self.source)
        tgts = srcs if self.target is None else normalize_keys(self.target)
        if len(tgts) != len(srcs):
            raise ValueError(f"target length {len(tgts)} must match source length {len(srcs)}")
        object.__setattr__(self, "source", srcs[0] if len(srcs) == 1 else srcs)
        object.__setattr__(self, "target", None if tgts == srcs else (tgts[0] if len(tgts) == 1 else tgts))

    @property
    def sources(self) -> tuple[str, ...]:
        return (self.source,) if isinstance(self.source, str) else tuple(self.source)

    @property
    def targets(self) -> tuple[str, ...]:
        if self.target is None:
            return self.sources
        return (self.target,) if isinstance(self.target, str) else tuple(self.target)

    @property
    def extra_targets(self) -> tuple[str, ...]:
        """Additional output keys written by this op (e.g. ``mask_target`` on ``PatchMask``)."""
        return ()

    def draw(self, rng: np.random.Generator, shapes: np.ndarray) -> dict[str, np.ndarray]:
        return {}

    def out_shape(self, params: dict[str, Any], shapes: np.ndarray) -> np.ndarray:
        return shapes

    def regions(self, params: dict[str, Any], downstream: Regions, shapes: np.ndarray) -> Regions:
        """Map ``downstream`` output boxes backward into this op's input coordinate space."""
        if self.pointwise:
            return downstream.clip(shapes)
        return Regions.full(shapes)

    def region(self, params: dict[str, Any], shapes: np.ndarray) -> np.ndarray:
        """``(N, 2 * ndim)`` enclosing input bounding box per sample."""
        out_s = np.asarray(self.out_shape(params, shapes), dtype=np.int64)
        return self.regions(params, Regions.full(out_s), shapes).bounding_boxes(shapes)

    def out_origin(
        self,
        params: dict[str, Any],
        i: int,
        origin: np.ndarray | None,
        in_spatial: tuple[int, ...],
    ) -> np.ndarray | None:
        """Transform ``origin`` forward when executing on a cropped input region."""
        if self.pointwise:
            return origin
        return None

    def interpolation_for(self, key: str | None = None, idx: int = 0) -> str | None:
        return None

    def apply(
        self,
        x: Any,
        params: dict[str, Any],
        i: int,
        origin: np.ndarray | None = None,
        *,
        key: str | None = None,
        interpolation: str | None = None,
    ) -> Any:
        """Apply this op to sample ``i``'s tensor ``x``."""
        raise NotImplementedError

    def extra_outputs(self, params: dict[str, Any], i: int, x: Any) -> tuple[Any, ...]:
        """Values corresponding to ``extra_targets`` for sample ``i``."""
        return ()

    def extra_outputs_batch(self, params: dict[str, Any], xs: Any) -> tuple[Any, ...]:
        """Batched values corresponding to ``extra_targets`` for a batched tensor ``xs``."""
        if not self.extra_targets:
            return ()
        n = len(xs)
        per_sample = [self.extra_outputs(params, i, xs[i]) for i in range(n)]
        out = []
        for k in range(len(self.extra_targets)):
            vals = [row[k] for row in per_sample]
            if _is_torch_tensor(vals[0]):
                import torch

                out.append(torch.stack(vals, dim=0))
            elif isinstance(vals[0], np.ndarray):
                out.append(np.stack(vals, axis=0))
            else:
                out.append(vals)
        return tuple(out)

    def apply_batch_tensor(
        self,
        xs: Any,
        params: dict[str, Any],
        origins: np.ndarray | None = None,
        *,
        key: str | None = None,
        interpolation: str | None = None,
    ) -> Any:
        """Apply this op to a batched tensor ``xs`` of shape ``(B, ...)`` on its current device (CPU or GPU).

        Built-in ops override this with vectorized PyTorch kernels so GPU batches run without CPU round-trips.
        """
        n = len(xs)
        items = [
            self.apply(
                xs[i],
                params,
                i,
                origin=None if origins is None else origins[i],
                key=key,
                interpolation=interpolation,
            )
            for i in range(n)
        ]
        if not items:
            return xs
        if _is_torch_tensor(items[0]):
            import torch

            return torch.stack(items, dim=0)
        if isinstance(items[0], np.ndarray):
            return np.stack(items, axis=0)
        return items

    def apply_batch(
        self,
        xs: Any,
        params: dict[str, Any] | None = None,
        origins: Any = None,
        *,
        rng: np.random.Generator | None = None,
        record_params: bool = False,
    ) -> Any:
        """Apply this op to a batched dict of tensors or a batched tensor (CPU or GPU) with zero disk decode."""
        if isinstance(xs, Mapping):
            first = get_path(xs, self.sources[0])
            b = len(first)
            if params is None:
                rng = np.random.default_rng() if rng is None else rng
                nd = self._spatial_ndim(first[0] if b > 0 else first)
                sp = tuple(int(d) for d in first.shape[-nd:]) if hasattr(first, "shape") else (1,) * nd
                shapes = np.broadcast_to(np.array(sp, dtype=np.int64), (b, nd)).copy()
                params = self.draw(rng, shapes)
                params["_in"] = shapes
            out = dict(xs)
            first_val = None
            for idx, (src, tgt) in enumerate(zip(self.sources, self.targets)):
                val = get_path(xs, src)
                orig = origins.get(src) if isinstance(origins, Mapping) else origins
                interp = self.interpolation_for(src, idx)
                res = self.apply_batch_tensor(val, params, origins=orig, key=src, interpolation=interp)
                if first_val is None:
                    first_val = val
                out = set_path(out, tgt, res)
            if self.extra_targets:
                for ek, ev in zip(self.extra_targets, self.extra_outputs_batch(params, first_val)):
                    out = set_path(out, ek, ev)
            if record_params:
                out["_params"] = [
                    [extract_sample_params(type(self).__name__, params, i, self.sources, self.targets)]
                    for i in range(b)
                ]
            return out

        b = len(xs)
        if params is None:
            rng = np.random.default_rng() if rng is None else rng
            nd = self._spatial_ndim(xs[0] if b > 0 else xs)
            sp = tuple(int(d) for d in xs.shape[-nd:]) if hasattr(xs, "shape") else (1,) * nd
            shapes = np.broadcast_to(np.array(sp, dtype=np.int64), (b, nd)).copy()
            params = self.draw(rng, shapes)
            params["_in"] = shapes
        return self.apply_batch_tensor(xs, params, origins=origins)

    def apply_sample(
        self,
        sample: Mapping[str, Any],
        params: dict[str, Any],
        i: int,
        origin: np.ndarray | None = None,
        *,
        record_params: bool = False,
    ) -> dict[str, Any]:
        """Dict-in/dict-out application on a single sample without mutating ``sample``."""
        out = dict(sample)
        first_val = None
        for idx, (src, tgt) in enumerate(zip(self.sources, self.targets)):
            val = get_path(sample, src)
            interp = self.interpolation_for(src, idx)
            res = self.apply(val, params, i, origin=origin, key=src, interpolation=interp)
            if first_val is None:
                first_val = val
            out = set_path(out, tgt, res)
        if self.extra_targets:
            for extra_key, extra_val in zip(self.extra_targets, self.extra_outputs(params, i, first_val)):
                out = set_path(out, extra_key, extra_val)
        if record_params:
            rec = list(out.get("_params", []))
            rec.append(extract_sample_params(type(self).__name__, params, i, self.sources, self.targets))
            out["_params"] = rec
        return out

    def __call__(
        self,
        sample: Any,
        *,
        rng: np.random.Generator | None = None,
        record_params: bool = False,
    ) -> Any:
        """Single-sample execution on a plain Python dict (``Mapping``) or raw tensor."""
        rng = np.random.default_rng() if rng is None else rng
        if isinstance(sample, Mapping):
            first = get_path(sample, self.sources[0])
            shapes = spatial_shape_of(first, self._spatial_ndim(first))
            params = self.draw(rng, shapes)
            params["_in"] = shapes
            return self.apply_sample(sample, params, 0, record_params=record_params)
        shapes = spatial_shape_of(sample, self._spatial_ndim(sample))
        params = self.draw(rng, shapes)
        params["_in"] = shapes
        return self.apply(sample, params, 0)

    def _spatial_ndim(self, x: Any) -> int:
        if hasattr(x, "shape"):
            return min(self.ndim, len(x.shape))
        return self.ndim

    def compile(
        self,
        *,
        input_keys: Sequence[str] | None = None,
        record_params: bool = False,
        warn_fusion_breaks: bool = True,
    ):
        """Compile this op into an integer-slot pipeline (zero dict lookups in the hot loop)."""
        from .compiler import compile_pipeline

        return compile_pipeline(
            self, input_keys=input_keys, record_params=record_params, warn_fusion_breaks=warn_fusion_breaks
        )

    def explain(self, *, input_shape: Sequence[int] | None = None, emit_warnings: bool = True):
        """Static explanation of decode pushdown, fusion sites, and any fusion breaks."""
        from .explain import explain

        return explain(self, input_shape=input_shape, emit_warnings=emit_warnings)

    def signature(self) -> tuple:
        return (type(self).__name__,)


@dataclass(frozen=True)
class RandomCrop(Op):
    """A crop of ``size`` at a uniform random position; inputs smaller than ``size`` on an axis are zero-padded at
    the end. N-D: ``size`` has one entry per spatial axis."""

    size: tuple[int, ...] | int
    source: str | tuple[str, ...] = field(default="image", kw_only=True)
    target: str | tuple[str, ...] | None = field(default=None, kw_only=True)
    crops = True

    def __post_init__(self) -> None:
        self._validate_keys()
        if not isinstance(self.size, int):
            object.__setattr__(self, "size", tuple(int(s) for s in self.size))

    @property
    def ndim(self) -> int:
        return 2 if isinstance(self.size, int) else len(self.size)

    def _size(self, ndim: int) -> np.ndarray:
        return np.array(_sizes(self.size, ndim), dtype=np.int64)

    def draw(self, rng: np.random.Generator, shapes: np.ndarray) -> dict[str, np.ndarray]:
        size = self._size(shapes.shape[1])
        room = np.maximum(shapes - size, 0)
        return {"start": np.floor(rng.random(shapes.shape) * (room + 1)).astype(np.int64)}

    def out_shape(self, params: dict[str, Any], shapes: np.ndarray) -> np.ndarray:
        return np.broadcast_to(self._size(shapes.shape[1]), shapes.shape).copy()

    def regions(self, params: dict[str, Any], downstream: Regions, shapes: np.ndarray) -> Regions:
        return downstream.translate(params["start"]).clip(shapes)

    def apply(self, x, params, i, origin=None, *, key=None, interpolation=None):
        import torch.nn.functional as F

        nd = len(params["start"][i])
        size = self._size(nd)
        start = params["start"][i] - (0 if origin is None else np.asarray(origin, dtype=np.int64))
        spatial = np.array(x.shape[-nd:], dtype=np.int64)
        stop = np.minimum(start + size, spatial)
        out = x[(..., *[slice(int(a), int(b)) for a, b in zip(start, stop)])]
        pad = size - (stop - start)
        if pad.any():
            out = F.pad(out, [p for q in reversed(pad.tolist()) for p in (0, q)])
        return out

    def signature(self) -> tuple:
        return ("RandomCrop", self.size)


@dataclass(frozen=True)
class CenterCrop(Op):
    """Deterministic center crop of ``size``; inputs smaller than ``size`` are zero-padded at the end. N-D."""

    size: tuple[int, ...] | int
    source: str | tuple[str, ...] = field(default="image", kw_only=True)
    target: str | tuple[str, ...] | None = field(default=None, kw_only=True)
    crops = True

    def __post_init__(self) -> None:
        self._validate_keys()
        if not isinstance(self.size, int):
            object.__setattr__(self, "size", tuple(int(s) for s in self.size))

    @property
    def ndim(self) -> int:
        return 2 if isinstance(self.size, int) else len(self.size)

    def _size(self, ndim: int) -> np.ndarray:
        return np.array(_sizes(self.size, ndim), dtype=np.int64)

    def draw(self, rng: np.random.Generator, shapes: np.ndarray) -> dict[str, np.ndarray]:
        size = self._size(shapes.shape[1])
        start = np.maximum((shapes - size) // 2, 0).astype(np.int64)
        return {"start": start}

    def out_shape(self, params: dict[str, Any], shapes: np.ndarray) -> np.ndarray:
        return np.broadcast_to(self._size(shapes.shape[1]), shapes.shape).copy()

    def regions(self, params: dict[str, Any], downstream: Regions, shapes: np.ndarray) -> Regions:
        return downstream.translate(params["start"]).clip(shapes)

    def apply(self, x, params, i, origin=None, *, key=None, interpolation=None):
        import torch.nn.functional as F

        nd = len(params["start"][i])
        size = self._size(nd)
        start = params["start"][i] - (0 if origin is None else np.asarray(origin, dtype=np.int64))
        spatial = np.array(x.shape[-nd:], dtype=np.int64)
        stop = np.minimum(start + size, spatial)
        out = x[(..., *[slice(int(a), int(b)) for a, b in zip(start, stop)])]
        pad = size - (stop - start)
        if pad.any():
            out = F.pad(out, [p for q in reversed(pad.tolist()) for p in (0, q)])
        return out

    def apply_batch_tensor(self, xs, params, origins=None, *, key=None, interpolation=None):
        if _is_torch_tensor(xs) and origins is None and len(xs) > 0:
            starts = params["start"]
            if np.all(starts == starts[0]):
                import torch.nn.functional as F

                nd = starts.shape[1]
                size = self._size(nd)
                start = starts[0]
                spatial = np.array(xs.shape[-nd:], dtype=np.int64)
                stop = np.minimum(start + size, spatial)
                out = xs[(..., *[slice(int(a), int(b)) for a, b in zip(start, stop)])]
                pad = size - (stop - start)
                if pad.any():
                    out = F.pad(out, [p for q in reversed(pad.tolist()) for p in (0, q)])
                return out
        return super().apply_batch_tensor(xs, params, origins=origins, key=key, interpolation=interpolation)

    def signature(self) -> tuple:
        return ("CenterCrop", self.size)


@dataclass(frozen=True)
class RandomResizedCrop(Op):
    """A box of random area (``scale`` of the input's) and aspect ratio (``ratio``), resampled to ``size``
    by ``roi_align`` (bilinear, aligned, mean of ``sampling_ratio**2`` samples per pixel; float in [0, 1] from
    uint8 input) or exact grid-center nearest-neighbor indexing (preserving integer/bool mask dtypes).

    Supports per-field ``interpolation`` (e.g. ``interpolation={"image": "bilinear", "mask": "nearest"}``)
    when ``source`` lists paired fields. Backward ``regions()`` propagates both dense boxes and sparse
    ``PatchMask`` boxes (``token_footprints``).
    """

    size: int | tuple[int, int] = 224
    scale: tuple[float, float] = (0.08, 1.0)
    ratio: tuple[float, float] = (3 / 4, 4 / 3)
    interpolation: str | Mapping[str, str] | Sequence[str] = field(default="bilinear", kw_only=True)
    source: str | tuple[str, ...] = field(default="image", kw_only=True)
    target: str | tuple[str, ...] | None = field(default=None, kw_only=True)
    crops = True

    def __post_init__(self) -> None:
        self._validate_keys()
        if not isinstance(self.size, int):
            object.__setattr__(self, "size", tuple(int(s) for s in self.size))
        object.__setattr__(self, "scale", (float(self.scale[0]), float(self.scale[1])))
        object.__setattr__(self, "ratio", (float(self.ratio[0]), float(self.ratio[1])))
        modes = _normalize_interpolation(self.interpolation, self.sources, allowed=("bilinear", "nearest"))
        object.__setattr__(self, "_interp_modes", modes)

    def _out_hw(self) -> tuple[int, int]:
        return _sizes(self.size, 2)

    def interpolation_for(self, key: str | None = None, idx: int = 0) -> str:
        modes: tuple[str, ...] = self._interp_modes
        if key is not None:
            for k, m in zip(self.sources, modes):
                if k == key:
                    return m
        return modes[idx] if idx < len(modes) else modes[0]

    def draw(self, rng: np.random.Generator, shapes: np.ndarray) -> dict[str, np.ndarray]:
        n = len(shapes)
        H, W = shapes[:, 0].astype(np.float64), shapes[:, 1].astype(np.float64)
        area = H * W * rng.uniform(*self.scale, n)
        r = np.exp(rng.uniform(math.log(self.ratio[0]), math.log(self.ratio[1]), n))
        w = np.minimum(np.sqrt(area * r), W)
        h = np.minimum(np.sqrt(area / r), H)
        x0 = rng.random(n) * (W - w)
        y0 = rng.random(n) * (H - h)
        # float32, the precision roi_align and the fused kernel compute in
        return {"box": np.stack([y0, x0, y0 + h, x0 + w], 1).astype(np.float32)}

    def sampling_ratio(self, shape) -> int:
        out_h, out_w = self._out_hw()
        max_side = math.sqrt(self.scale[1] * shape[0] * shape[1] * self.ratio[1])
        return max(1, math.ceil(max_side / min(out_h, out_w)))

    def out_shape(self, params: dict[str, Any], shapes: np.ndarray) -> np.ndarray:
        out_h, out_w = self._out_hw()
        return np.broadcast_to(np.array([out_h, out_w], dtype=np.int64), shapes.shape).copy()

    def regions(self, params: dict[str, Any], downstream: Regions, shapes: np.ndarray) -> Regions:
        """Map downstream output boxes (dense crop or sparse patch boxes) back through ``roi_align``."""
        if downstream.num_boxes == 0:
            return downstream
        out_h, out_w = self._out_hw()
        s_idx = downstream.sample_ids()
        b = params["box"][s_idx].astype(np.float64)
        by0, bx0, by1, bx1 = b[:, 0], b[:, 1], b[:, 2], b[:, 3]
        oy0, ox0, oy1, ox1 = (
            downstream.boxes[:, 0].astype(np.float64),
            downstream.boxes[:, 1].astype(np.float64),
            downstream.boxes[:, 2].astype(np.float64),
            downstream.boxes[:, 3].astype(np.float64),
        )
        fy0 = np.where(oy0 == 0.0, by0, by0 + (oy0 / out_h) * (by1 - by0))
        fx0 = np.where(ox0 == 0.0, bx0, bx0 + (ox0 / out_w) * (bx1 - bx0))
        fy1 = np.where(oy1 == out_h, by1, by0 + (oy1 / out_h) * (by1 - by0))
        fx1 = np.where(ox1 == out_w, bx1, bx0 + (ox1 / out_w) * (bx1 - bx0))

        # Every pixel a bilinear tap reaches, plus a 1px margin so roi_align's border rules see no false edge.
        lo_y = np.floor(fy0 - 0.5).astype(np.int64) - 1
        lo_x = np.floor(fx0 - 0.5).astype(np.int64) - 1
        hi_y = np.floor(fy1 - 0.5).astype(np.int64) + 3
        hi_x = np.floor(fx1 - 0.5).astype(np.int64) + 3
        boxes = np.stack([lo_y, lo_x, hi_y, hi_x], axis=1)
        return Regions(boxes, downstream.offsets, kind=downstream.kind).clip(shapes)

    def apply(self, x, params, i, origin=None, *, key=None, interpolation=None):
        import torch

        mode = interpolation if interpolation is not None else self.interpolation_for(key)
        out_h, out_w = self._out_hw()
        y0, x0, y1, x1 = (float(v) for v in params["box"][i])
        if origin is not None:
            y0, y1 = y0 - float(origin[0]), y1 - float(origin[0])
            x0, x1 = x0 - float(origin[1]), x1 - float(origin[1])

        if mode == "nearest":
            h_in, w_in = x.shape[-2], x.shape[-1]
            bin_h = (y1 - y0) / out_h
            bin_w = (x1 - x0) / out_w
            ys = (
                torch.floor(y0 + (torch.arange(out_h, device=x.device, dtype=torch.float32) + 0.5) * bin_h)
                .long()
                .clamp(0, h_in - 1)
            )
            xs = (
                torch.floor(x0 + (torch.arange(out_w, device=x.device, dtype=torch.float32) + 0.5) * bin_w)
                .long()
                .clamp(0, w_in - 1)
            )
            return x[..., ys[:, None], xs[None, :]]

        from torchvision.ops import roi_align

        squeeze_ch = x.ndim == 2
        t = x[None] if squeeze_ch else x
        lead = t.shape[:-3]
        frames = t.reshape(-1, *t.shape[-3:])
        frames = frames.float() if frames.is_floating_point() else frames.float().div(255)
        rois = torch.tensor([[k, x0, y0, x1, y1] for k in range(len(frames))], dtype=torch.float32, device=x.device)
        out = roi_align(frames, rois, (out_h, out_w), 1.0, self.sampling_ratio(params["_in"][i]), aligned=True)
        out = out.reshape(*lead, *out.shape[-3:])
        return out[0] if squeeze_ch else out

    def apply_batch_tensor(self, xs, params, origins=None, *, key=None, interpolation=None):
        if not _is_torch_tensor(xs) or xs.shape[0] == 0:
            return super().apply_batch_tensor(xs, params, origins=origins, key=key, interpolation=interpolation)
        import torch

        mode = interpolation if interpolation is not None else self.interpolation_for(key)
        out_h, out_w = self._out_hw()
        b = xs.shape[0]
        boxes = params["box"].astype(np.float32, copy=True)
        if origins is not None:
            orig_arr = np.asarray(origins, dtype=np.float32)
            boxes[:, 0] -= orig_arr[:, 0]
            boxes[:, 2] -= orig_arr[:, 0]
            boxes[:, 1] -= orig_arr[:, 1]
            boxes[:, 3] -= orig_arr[:, 1]

        if mode == "nearest":
            h_in, w_in = xs.shape[-2], xs.shape[-1]
            box_t = torch.as_tensor(boxes, dtype=torch.float32, device=xs.device)
            y0, x0, y1, x1 = box_t[:, 0:1], box_t[:, 1:2], box_t[:, 2:3], box_t[:, 3:4]
            bin_h = (y1 - y0) / out_h
            bin_w = (x1 - x0) / out_w
            ry = torch.arange(out_h, device=xs.device, dtype=torch.float32).unsqueeze(0) + 0.5
            rx = torch.arange(out_w, device=xs.device, dtype=torch.float32).unsqueeze(0) + 0.5
            ys = torch.floor(y0 + ry * bin_h).long().clamp(0, h_in - 1)  # (B, out_h)
            xs_idx = torch.floor(x0 + rx * bin_w).long().clamp(0, w_in - 1)  # (B, out_w)
            b_idx = torch.arange(b, device=xs.device, dtype=torch.long)
            if xs.ndim == 3:  # (B, H, W)
                return xs[b_idx[:, None, None], ys[:, :, None], xs_idx[:, None, :]]
            lead_mid = xs.shape[1:-2]
            flat = xs.reshape(b, -1, h_in, w_in)
            out = flat[
                b_idx[:, None, None, None],
                torch.arange(flat.shape[1], device=xs.device)[None, :, None, None],
                ys[:, None, :, None],
                xs_idx[:, None, None, :],
            ]
            return out.reshape(b, *lead_mid, out_h, out_w)

        in_shapes = params["_in"]
        ratios = {self.sampling_ratio(in_shapes[i]) for i in range(b)}
        if len(ratios) != 1:
            return super().apply_batch_tensor(xs, params, origins=origins, key=key, interpolation=interpolation)
        sampling_ratio = next(iter(ratios))

        from torchvision.ops import roi_align

        squeeze_ch = xs.ndim == 3  # (B, H, W)
        t = xs.unsqueeze(1) if squeeze_ch else xs  # (B, ..., C, H, W)
        lead_mid = t.shape[1:-3]
        frames_per_sample = int(np.prod(lead_mid)) if lead_mid else 1
        frames = t.reshape(b * frames_per_sample, *t.shape[-3:])
        frames = frames.float() if frames.is_floating_point() else frames.float().div(255)
        batch_ids = torch.arange(b * frames_per_sample, dtype=torch.float32, device=xs.device).unsqueeze(1)
        box_t = torch.as_tensor(boxes[:, [1, 0, 3, 2]], dtype=torch.float32, device=xs.device)
        if frames_per_sample > 1:
            box_t = box_t.repeat_interleave(frames_per_sample, dim=0)
        rois = torch.cat([batch_ids, box_t], dim=1)
        out = roi_align(frames, rois, (out_h, out_w), 1.0, sampling_ratio, aligned=True)
        out = out.reshape(b, *lead_mid, *out.shape[-3:])
        return out.squeeze(1) if squeeze_ch else out

    def signature(self) -> tuple:
        interp_sig = self._interp_modes[0] if len(set(self._interp_modes)) == 1 else self._interp_modes
        base = ("RandomResizedCrop", self.size, self.scale, self.ratio)
        return base if interp_sig == "bilinear" else (*base, interp_sig)


@dataclass(frozen=True)
class Resize(Op):
    """Resize to ``size`` with per-field interpolation (``"bilinear"``, ``"nearest"``, or ``"bicubic"``).

    Bilinear/bicubic converts uint8 input to float in [0, 1]; nearest preserves original dtype (for masks).
    """

    size: tuple[int, int] | int
    interpolation: str | Mapping[str, str] | Sequence[str] = field(default="bilinear", kw_only=True)
    source: str | tuple[str, ...] = field(default="image", kw_only=True)
    target: str | tuple[str, ...] | None = field(default=None, kw_only=True)

    def __post_init__(self) -> None:
        self._validate_keys()
        if not isinstance(self.size, int):
            object.__setattr__(self, "size", tuple(int(s) for s in self.size))
        modes = _normalize_interpolation(self.interpolation, self.sources, allowed=_VALID_INTERP)
        object.__setattr__(self, "_interp_modes", modes)

    def interpolation_for(self, key: str | None = None, idx: int = 0) -> str:
        modes: tuple[str, ...] = self._interp_modes
        if key is not None:
            for k, m in zip(self.sources, modes):
                if k == key:
                    return m
        return modes[idx] if idx < len(modes) else modes[0]

    def out_shape(self, params: dict[str, Any], shapes: np.ndarray) -> np.ndarray:
        return np.broadcast_to(np.array(_sizes(self.size, shapes.shape[1]), dtype=np.int64), shapes.shape).copy()

    def apply(self, x, params, i, origin=None, *, key=None, interpolation=None):
        import torch
        import torch.nn.functional as F

        mode = interpolation if interpolation is not None else self.interpolation_for(key)
        out_h, out_w = _sizes(self.size, 2)

        if mode == "nearest":
            h_in, w_in = x.shape[-2], x.shape[-1]
            ys = (
                torch.floor((torch.arange(out_h, device=x.device, dtype=torch.float32) + 0.5) * (h_in / out_h))
                .long()
                .clamp(0, h_in - 1)
            )
            xs = (
                torch.floor((torch.arange(out_w, device=x.device, dtype=torch.float32) + 0.5) * (w_in / out_w))
                .long()
                .clamp(0, w_in - 1)
            )
            return x[..., ys[:, None], xs[None, :]]

        squeeze_ch = x.ndim == 2
        t = x[None] if squeeze_ch else x
        y = t.float().div(255) if not t.is_floating_point() else t.float()
        lead = y.shape[:-3]
        y = y.reshape(-1, *y.shape[-3:])
        y = F.interpolate(y, size=(out_h, out_w), mode=mode, antialias=True, align_corners=False)
        y = y.reshape(*lead, *y.shape[-3:])
        return y[0] if squeeze_ch else y

    def apply_batch_tensor(self, xs, params, origins=None, *, key=None, interpolation=None):
        if not _is_torch_tensor(xs) or xs.shape[0] == 0:
            return super().apply_batch_tensor(xs, params, origins=origins, key=key, interpolation=interpolation)
        import torch
        import torch.nn.functional as F

        mode = interpolation if interpolation is not None else self.interpolation_for(key)
        out_h, out_w = _sizes(self.size, 2)
        if mode == "nearest":
            h_in, w_in = xs.shape[-2], xs.shape[-1]
            ys = (
                torch.floor((torch.arange(out_h, device=xs.device, dtype=torch.float32) + 0.5) * (h_in / out_h))
                .long()
                .clamp(0, h_in - 1)
            )
            xs_idx = (
                torch.floor((torch.arange(out_w, device=xs.device, dtype=torch.float32) + 0.5) * (w_in / out_w))
                .long()
                .clamp(0, w_in - 1)
            )
            return xs[..., ys[:, None], xs_idx[None, :]]

        squeeze_ch = xs.ndim == 3  # (B, H, W)
        t = xs.unsqueeze(1) if squeeze_ch else xs
        y = t.float().div(255) if not t.is_floating_point() else t.float()
        lead = y.shape[:-3]
        y = y.reshape(-1, *y.shape[-3:])
        y = F.interpolate(y, size=(out_h, out_w), mode=mode, antialias=True, align_corners=False)
        y = y.reshape(*lead, *y.shape[-3:])
        return y.squeeze(1) if squeeze_ch else y

    def signature(self) -> tuple:
        interp_sig = self._interp_modes[0] if len(set(self._interp_modes)) == 1 else self._interp_modes
        base = ("Resize", _sizes(self.size, 2))
        return base if interp_sig == "bilinear" else (*base, interp_sig)


@dataclass(frozen=True)
class Flip(Op):
    """Mirror a spatial axis (default ``axis=-1``, horizontal flip) with probability ``p``.

    Commutes cleanly with downstream crops/resizes via backward ``regions()`` and forward ``out_origin()`` so
    ``Compose(Flip(), RandomResizedCrop(...))`` reads only the flipped crop.
    """

    p: float = 0.5
    axis: int = -1
    source: str | tuple[str, ...] = field(default="image", kw_only=True)
    target: str | tuple[str, ...] | None = field(default=None, kw_only=True)
    preserves_origin = True

    def __post_init__(self) -> None:
        self._validate_keys()

    def draw(self, rng: np.random.Generator, shapes: np.ndarray) -> dict[str, np.ndarray]:
        return {"flip": rng.random(len(shapes)) < self.p}

    def regions(self, params: dict[str, Any], downstream: Regions, shapes: np.ndarray) -> Regions:
        if downstream.num_boxes == 0:
            return downstream
        s_idx = downstream.sample_ids()
        flipped = params["flip"][s_idx]
        if not np.any(flipped):
            return downstream.clip(shapes)
        nd = downstream.ndim
        d = self.axis % nd
        boxes = downstream.boxes.copy()
        dim_size = shapes[s_idx[flipped], d]
        old_lo = boxes[flipped, d].copy()
        old_hi = boxes[flipped, nd + d].copy()
        boxes[flipped, d] = dim_size - old_hi
        boxes[flipped, nd + d] = dim_size - old_lo
        return Regions(boxes, downstream.offsets, kind=downstream.kind).clip(shapes)

    def out_origin(
        self,
        params: dict[str, Any],
        i: int,
        origin: np.ndarray | None,
        in_spatial: tuple[int, ...],
    ) -> np.ndarray | None:
        if origin is None or not params["flip"][i]:
            return origin
        orig = np.asarray(origin, dtype=np.int64).copy()
        nd = len(orig)
        d = self.axis % nd
        full_d = int(params["_in"][i, d])
        orig[d] = full_d - (orig[d] + int(in_spatial[d]))
        return orig

    def apply(self, x, params, i, origin=None, *, key=None, interpolation=None):
        return x.flip(self.axis) if params["flip"][i] else x

    def apply_batch_tensor(self, xs, params, origins=None, *, key=None, interpolation=None):
        if not _is_torch_tensor(xs) or xs.shape[0] == 0:
            return super().apply_batch_tensor(xs, params, origins=origins, key=key, interpolation=interpolation)
        import torch

        flips = params["flip"]
        if not np.any(flips):
            return xs
        if np.all(flips):
            return xs.flip(self.axis)
        mask = _broadcast_batch_param(flips, xs.ndim, device=xs.device, dtype=torch.bool)
        return torch.where(mask, xs.flip(self.axis), xs)

    def signature(self) -> tuple:
        return ("Flip",) if self.axis == -1 else ("Flip", self.axis)


@dataclass(frozen=True)
class ColorJitter(Op):
    """With probability ``p``: brightness, contrast (pivoted on Rec.601 grayscale luma mean), saturation,
    and optional hue; then optional grayscale with probability ``gray_p``. Input float in [0, 1].

    ``contrast_pivot`` controls how the Rec.601 luma contrast mean is computed:

    - ``"image"`` (default, exact): mean over each full image / frame ``(H, W)``.
    - ``"view"`` (C2 approximation for sparse patches / multi-frame clips): mean over the visible view
      (kept patches when combined with ``PatchMask``, or all frames ``(T, H, W)`` for dense clips), enabling
      sparse partial MCU decoding even when ``contrast > 0``.
    """

    brightness: float = 0.4
    contrast: float = 0.4
    saturation: float = 0.2
    hue: float = 0.0
    p: float = 0.8
    gray_p: float = 0.0
    contrast_pivot: Literal["image", "view"] = field(default="image", kw_only=True)
    source: str | tuple[str, ...] = field(default="image", kw_only=True)
    target: str | tuple[str, ...] | None = field(default=None, kw_only=True)

    def __post_init__(self) -> None:
        self._validate_keys()
        if self.contrast_pivot not in ("image", "view"):
            raise ValueError(f"contrast_pivot must be 'image' or 'view', got {self.contrast_pivot!r}")

    @property
    def pointwise(self) -> bool:
        return self.contrast == 0.0

    @property
    def preserves_origin(self) -> bool:
        return self.contrast == 0.0

    def draw(self, rng: np.random.Generator, shapes: np.ndarray) -> dict[str, np.ndarray]:
        n = len(shapes)
        on = rng.random(n) < self.p
        f = [
            np.where(on, rng.uniform(1 - s, 1 + s, n), 1.0) for s in (self.brightness, self.contrast, self.saturation)
        ]
        out = {"jitter": np.stack(f + [(rng.random(n) < self.gray_p).astype(np.float64)], 1)}
        if self.hue > 0.0:
            out["hue"] = np.where(on, rng.uniform(-self.hue, self.hue, n), 0.0).astype(np.float64)
        return out

    def regions(self, params: dict[str, Any], downstream: Regions, shapes: np.ndarray) -> Regions:
        # Zero-contrast jitter is strictly pointwise; C2 contrast_pivot="view" only reads kept patches.
        if self.contrast == 0.0 or (self.contrast_pivot == "view" and downstream.kind == "sparse_patches"):
            return downstream.clip(shapes)
        return Regions.full(shapes)

    def out_origin(self, params, i, origin, in_spatial):
        return origin if self.contrast == 0.0 else None

    def _contrast_mean(self, x, *, is_batched: bool, contrast_mask=None):
        luma = (
            0.299 * x[..., 0:1, :, :] + 0.587 * x[..., 1:2, :, :] + 0.114 * x[..., 2:3, :, :]
            if x.shape[-3] == 3
            else x.mean(dim=-3, keepdim=True)
        )
        if contrast_mask is not None:
            m = contrast_mask.to(device=luma.device, dtype=luma.dtype)
            while m.ndim < luma.ndim:
                m = m.unsqueeze(-3)
            reduce_dims = tuple(range(1 if is_batched else 0, luma.ndim))
            denom = (m * (1.0 + 0.0 * luma)).sum(dim=reduce_dims, keepdim=True).clamp(min=1.0)
            return (luma * m).sum(dim=reduce_dims, keepdim=True) / denom
        if self.contrast_pivot == "view":
            reduce_dims = tuple(range(1 if is_batched else 0, luma.ndim))
            return luma.mean(dim=reduce_dims, keepdim=True)
        return luma.mean(dim=(-2, -1), keepdim=True)

    def apply(self, x, params, i, origin=None, *, key=None, interpolation=None, contrast_mask=None):
        j = params["jitter"][i]
        if not x.is_floating_point():
            x = x.float().div(255)

        def lum(y):
            return 0.299 * y[..., 0:1, :, :] + 0.587 * y[..., 1:2, :, :] + 0.114 * y[..., 2:3, :, :]

        if j[0] != 1:
            x = (x * float(j[0])).clamp(0, 1)
        if j[1] != 1:
            mu = self._contrast_mean(x, is_batched=False, contrast_mask=contrast_mask)
            x = ((x - mu) * float(j[1]) + mu).clamp(0, 1)
        if j[2] != 1:
            lu = lum(x)
            x = ((x - lu) * float(j[2]) + lu).clamp(0, 1)
        if "hue" in params and params["hue"][i] != 0.0:
            x = _adjust_hue_torch(x, float(params["hue"][i]))
        return lum(x).expand_as(x) if j[3] else x

    def apply_batch_tensor(self, xs, params, origins=None, *, key=None, interpolation=None, contrast_mask=None):
        if not _is_torch_tensor(xs) or xs.shape[0] == 0:
            return super().apply_batch_tensor(xs, params, origins=origins, key=key, interpolation=interpolation)
        import torch

        x = xs if xs.is_floating_point() else xs.float().div(255)
        j = params["jitter"]

        def lum(y):
            return 0.299 * y[..., 0:1, :, :] + 0.587 * y[..., 1:2, :, :] + 0.114 * y[..., 2:3, :, :]

        b_fac = j[:, 0]
        if np.any(b_fac != 1.0):
            bf = _broadcast_batch_param(b_fac, x.ndim, device=x.device, dtype=x.dtype)
            x = torch.where(bf != 1.0, (x * bf).clamp(0, 1), x)
        c_fac = j[:, 1]
        if np.any(c_fac != 1.0):
            cf = _broadcast_batch_param(c_fac, x.ndim, device=x.device, dtype=x.dtype)
            mu = self._contrast_mean(x, is_batched=True, contrast_mask=contrast_mask)
            x = torch.where(cf != 1.0, ((x - mu) * cf + mu).clamp(0, 1), x)
        s_fac = j[:, 2]
        if np.any(s_fac != 1.0):
            sf = _broadcast_batch_param(s_fac, x.ndim, device=x.device, dtype=x.dtype)
            lu = lum(x)
            x = torch.where(sf != 1.0, ((x - lu) * sf + lu).clamp(0, 1), x)
        if "hue" in params and np.any(params["hue"] != 0.0) and x.shape[-3] == 3:
            hf = _broadcast_batch_param(params["hue"], x.ndim - 1, device=x.device, dtype=x.dtype)
            nz = _broadcast_batch_param(params["hue"] != 0.0, x.ndim, device=x.device, dtype=torch.bool)
            x = torch.where(nz, _adjust_hue_torch(x, hf), x)
        g_fac = j[:, 3]
        if np.any(g_fac != 0.0):
            gm = _broadcast_batch_param(g_fac != 0.0, x.ndim, device=x.device, dtype=torch.bool)
            x = torch.where(gm, lum(x).expand_as(x), x)
        return x

    def signature(self) -> tuple:
        base = ("ColorJitter", self.brightness, self.contrast, self.saturation, self.p, self.gray_p)
        if self.hue != 0.0:
            base = (*base, self.hue)
        if self.contrast_pivot != "image":
            base = (*base, ("pivot", self.contrast_pivot))
        return base


@dataclass(frozen=True)
class Grayscale(Op):
    """Convert RGB to Rec.601 grayscale (preserving 3 channels) with probability ``p``."""

    p: float = 0.2
    source: str | tuple[str, ...] = field(default="image", kw_only=True)
    target: str | tuple[str, ...] | None = field(default=None, kw_only=True)
    pointwise = True
    preserves_origin = True

    def __post_init__(self) -> None:
        self._validate_keys()

    def draw(self, rng: np.random.Generator, shapes: np.ndarray) -> dict[str, np.ndarray]:
        return {"gray": rng.random(len(shapes)) < self.p}

    def apply(self, x, params, i, origin=None, *, key=None, interpolation=None):
        if not params["gray"][i] or x.shape[-3] != 3:
            return x
        t = x if x.is_floating_point() else x.float()
        lum = 0.299 * t[..., 0:1, :, :] + 0.587 * t[..., 1:2, :, :] + 0.114 * t[..., 2:3, :, :]
        out = lum.expand_as(t)
        return out if x.is_floating_point() else out.round().clamp(0, 255).to(x.dtype)

    def apply_batch_tensor(self, xs, params, origins=None, *, key=None, interpolation=None):
        if not _is_torch_tensor(xs) or xs.shape[0] == 0 or xs.shape[-3] != 3:
            return (
                xs
                if _is_torch_tensor(xs)
                else super().apply_batch_tensor(xs, params, origins=origins, key=key, interpolation=interpolation)
            )
        import torch

        gray = params["gray"]
        if not np.any(gray):
            return xs
        t = xs if xs.is_floating_point() else xs.float()
        lum = 0.299 * t[..., 0:1, :, :] + 0.587 * t[..., 1:2, :, :] + 0.114 * t[..., 2:3, :, :]
        out = lum.expand_as(t)
        if not xs.is_floating_point():
            out = out.round().clamp(0, 255).to(xs.dtype)
        if np.all(gray):
            return out
        mask = _broadcast_batch_param(gray, xs.ndim, device=xs.device, dtype=torch.bool)
        return torch.where(mask, out, xs)

    def signature(self) -> tuple:
        return ("Grayscale", self.p)


@dataclass(frozen=True)
class Solarize(Op):
    """Invert pixels ``>= threshold`` with probability ``p`` (``1 - x`` for float, ``255 - x`` for uint8)."""

    threshold: float = 0.5
    p: float = 0.2
    source: str | tuple[str, ...] = field(default="image", kw_only=True)
    target: str | tuple[str, ...] | None = field(default=None, kw_only=True)
    pointwise = True
    preserves_origin = True

    def __post_init__(self) -> None:
        self._validate_keys()

    def draw(self, rng: np.random.Generator, shapes: np.ndarray) -> dict[str, np.ndarray]:
        return {"solarize": rng.random(len(shapes)) < self.p}

    def apply(self, x, params, i, origin=None, *, key=None, interpolation=None):
        import torch

        if not params["solarize"][i]:
            return x
        if x.is_floating_point():
            return torch.where(x >= self.threshold, 1.0 - x, x)
        thresh = int(round(self.threshold * 255)) if self.threshold <= 1.0 else int(self.threshold)
        return torch.where(x >= thresh, 255 - x, x)

    def apply_batch_tensor(self, xs, params, origins=None, *, key=None, interpolation=None):
        if not _is_torch_tensor(xs) or xs.shape[0] == 0:
            return super().apply_batch_tensor(xs, params, origins=origins, key=key, interpolation=interpolation)
        import torch

        sol = params["solarize"]
        if not np.any(sol):
            return xs
        mask = _broadcast_batch_param(sol, xs.ndim, device=xs.device, dtype=torch.bool)
        if xs.is_floating_point():
            return torch.where(mask & (xs >= self.threshold), 1.0 - xs, xs)
        thresh = int(round(self.threshold * 255)) if self.threshold <= 1.0 else int(self.threshold)
        return torch.where(mask & (xs >= thresh), 255 - xs, xs)

    def signature(self) -> tuple:
        return ("Solarize", self.threshold, self.p)


@dataclass(frozen=True)
class GaussianBlur(Op):
    """Separable 2D Gaussian blur (two 1D ``F.conv2d`` passes) with probability ``p``."""

    kernel_size: int | tuple[int, int] = 23
    sigma: float | tuple[float, float] = (0.1, 2.0)
    p: float = 0.5
    source: str | tuple[str, ...] = field(default="image", kw_only=True)
    target: str | tuple[str, ...] | None = field(default=None, kw_only=True)

    def __post_init__(self) -> None:
        self._validate_keys()
        ks = _sizes(self.kernel_size, 2)
        if any(k <= 0 or k % 2 == 0 for k in ks):
            raise ValueError(f"kernel_size must be positive odd integer(s), got {self.kernel_size}")
        object.__setattr__(self, "kernel_size", ks if not isinstance(self.kernel_size, int) else int(self.kernel_size))
        if isinstance(self.sigma, (int, float)):
            object.__setattr__(self, "sigma", float(self.sigma))
        else:
            object.__setattr__(self, "sigma", (float(self.sigma[0]), float(self.sigma[1])))

    def draw(self, rng: np.random.Generator, shapes: np.ndarray) -> dict[str, np.ndarray]:
        n = len(shapes)
        on = rng.random(n) < self.p
        if isinstance(self.sigma, float):
            sig = np.full(n, self.sigma, dtype=np.float32)
        else:
            sig = rng.uniform(self.sigma[0], self.sigma[1], n).astype(np.float32)
        return {"sigma": np.where(on, sig, 0.0).astype(np.float32)}

    def apply(self, x, params, i, origin=None, *, key=None, interpolation=None):
        import torch
        import torch.nn.functional as F

        sig = float(params["sigma"][i])
        if sig <= 0.0:
            return x
        kh, kw = _sizes(self.kernel_size, 2)
        lead = x.shape[:-3]
        t = x.reshape(-1, *x.shape[-3:])
        t = t.float() if t.is_floating_point() else t.float().div(255)
        c, h, w = t.shape[-3:]

        def _kernel_1d(k: int) -> torch.Tensor:
            coords = torch.arange(k, dtype=t.dtype, device=t.device) - (k - 1) / 2.0
            g = torch.exp(-0.5 * (coords / sig) ** 2)
            return g / g.sum()

        ky = _kernel_1d(kh).view(1, 1, kh, 1).expand(c, 1, kh, 1)
        kx = _kernel_1d(kw).view(1, 1, 1, kw).expand(c, 1, 1, kw)
        py, px = kh // 2, kw // 2
        pad_mode = "reflect" if (h > py and w > px) else "replicate"
        y = F.pad(t, (px, px, py, py), mode=pad_mode)
        y = F.conv2d(y, ky, groups=c)
        y = F.conv2d(y, kx, groups=c)
        return y.reshape(*lead, *y.shape[-3:])

    def apply_batch_tensor(self, xs, params, origins=None, *, key=None, interpolation=None):
        if not _is_torch_tensor(xs) or xs.shape[0] == 0:
            return super().apply_batch_tensor(xs, params, origins=origins, key=key, interpolation=interpolation)
        import torch
        import torch.nn.functional as F

        sigmas = params["sigma"]
        active = sigmas > 0.0
        if not np.any(active):
            return xs
        kh, kw = _sizes(self.kernel_size, 2)
        lead_mid = xs.shape[1:-3]
        frames_per_sample = int(np.prod(lead_mid)) if lead_mid else 1
        c, h, w = xs.shape[-3:]
        t = xs.float() if xs.is_floating_point() else xs.float().div(255)

        all_active = bool(np.all(active))
        if all_active:
            sub = t
            sig_act = sigmas.astype(np.float32, copy=False)
        else:
            active_idx = torch.as_tensor(np.flatnonzero(active), dtype=torch.long, device=xs.device)
            sub = t.index_select(0, active_idx)
            sig_act = sigmas[active].astype(np.float32, copy=False)

        b_act = sub.shape[0]
        flat = sub.reshape(b_act * frames_per_sample, c, h, w)
        sig_t = torch.as_tensor(sig_act, dtype=t.dtype, device=xs.device)
        if frames_per_sample > 1:
            sig_t = sig_t.repeat_interleave(frames_per_sample)
        n_f = len(sig_t)

        cy = torch.arange(kh, dtype=t.dtype, device=xs.device).unsqueeze(0) - (kh - 1) / 2.0
        gy = torch.exp(-0.5 * (cy / sig_t.unsqueeze(1)) ** 2)
        gy = gy / gy.sum(dim=1, keepdim=True)
        ky = gy.unsqueeze(1).expand(n_f, c, kh).reshape(n_f * c, 1, kh, 1)

        cx = torch.arange(kw, dtype=t.dtype, device=xs.device).unsqueeze(0) - (kw - 1) / 2.0
        gx = torch.exp(-0.5 * (cx / sig_t.unsqueeze(1)) ** 2)
        gx = gx / gx.sum(dim=1, keepdim=True)
        kx = gx.unsqueeze(1).expand(n_f, c, kw).reshape(n_f * c, 1, 1, kw)

        py, px = kh // 2, kw // 2
        pad_mode = "reflect" if (h > py and w > px) else "replicate"
        y = F.pad(flat, (px, px, py, py), mode=pad_mode).reshape(1, n_f * c, h + 2 * py, w + 2 * px)
        y = F.conv2d(y, ky, groups=n_f * c)
        y = F.conv2d(y, kx, groups=n_f * c)
        y = y.reshape(b_act, *lead_mid, c, h, w)
        if all_active:
            return y
        out = t.clone()
        out.index_copy_(0, active_idx, y)
        return out

    def signature(self) -> tuple:
        return ("GaussianBlur", _sizes(self.kernel_size, 2), self.sigma, self.p)


@dataclass(frozen=True)
class Normalize(Op):
    """``(x - mean) / std`` per channel (or scalar across all elements for 1-channel/volumetric data)."""

    mean: tuple[float, ...] | float = field(default=MEAN)
    std: tuple[float, ...] | float = field(default=STD)
    channel_axis: int = field(default=-3, kw_only=True)
    source: str | tuple[str, ...] = field(default="image", kw_only=True)
    target: str | tuple[str, ...] | None = field(default=None, kw_only=True)
    pointwise = True
    preserves_origin = True

    def __post_init__(self) -> None:
        self._validate_keys()
        m = (float(self.mean),) if isinstance(self.mean, (int, float)) else tuple(float(v) for v in self.mean)
        s = (float(self.std),) if isinstance(self.std, (int, float)) else tuple(float(v) for v in self.std)
        if len(m) != len(s):
            raise ValueError(f"mean length {len(m)} must match std length {len(s)}")
        object.__setattr__(self, "mean", m)
        object.__setattr__(self, "std", s)

    def apply(self, x, params, i, origin=None, *, key=None, interpolation=None):
        import torch

        t = x if x.is_floating_point() else x.float()
        if len(self.mean) == 1:
            return (t - self.mean[0]) / self.std[0]
        shape = [1] * t.ndim
        ax = self.channel_axis % t.ndim
        shape[ax] = len(self.mean)
        m = torch.tensor(self.mean, dtype=t.dtype, device=t.device).view(*shape)
        s = torch.tensor(self.std, dtype=t.dtype, device=t.device).view(*shape)
        return (t - m) / s

    def apply_batch_tensor(self, xs, params, origins=None, *, key=None, interpolation=None):
        if _is_torch_tensor(xs):
            return self.apply(xs, params, 0)
        return super().apply_batch_tensor(xs, params, origins=origins, key=key, interpolation=interpolation)

    def signature(self) -> tuple:
        return ("Normalize", self.mean, self.std)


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


def _extract_fit_array(data: Any, column: str | None) -> np.ndarray:
    """Collect a numpy array from an array, tensor, mapping, dataset, or iterable of sample dicts."""
    if isinstance(data, np.ndarray):
        return data.astype(np.float64, copy=False)
    if hasattr(data, "detach") and hasattr(data, "cpu"):
        return data.detach().cpu().numpy().astype(np.float64, copy=False)
    if isinstance(data, Mapping):
        if column is None:
            raise ValueError("column must be specified when fitting from a mapping")
        return _extract_fit_array(get_path(data, column), None)
    if isinstance(data, Iterable):
        items = []
        for row in data:
            val = get_path(row, column) if (column is not None and isinstance(row, Mapping)) else row
            if hasattr(val, "detach") and hasattr(val, "cpu"):
                val = val.detach().cpu().numpy()
            items.append(np.asarray(val, dtype=np.float64))
        if not items:
            raise ValueError("Cannot fit FittedOp on empty data")
        return np.stack(items, axis=0)
    raise TypeError(f"Unsupported data type for FittedOp.fit(): {type(data).__name__}")


class FittedOp(Op):
    """Stateful, invertible transform fitted from dataset statistics (e.g. world-model action/state scalers)."""

    pointwise = True
    preserves_origin = True
    ndim = 1

    def __init__(self, *, source: str | Sequence[str] = "image", target: str | Sequence[str] | None = None):
        self.source = source  # type: ignore[assignment]
        self.target = target  # type: ignore[assignment]
        self._validate_keys()
        self._fitted = False

    @property
    def is_fitted(self) -> bool:
        return self._fitted

    def _require_fitted(self) -> None:
        if not self._fitted:
            raise RuntimeError(f"{type(self).__name__} must be fitted via .fit(...) before apply() or inverse()")

    def fit(self, data: Any, *, column: str | None = None) -> FittedOp:
        raise NotImplementedError

    def inverse(self, x: Any) -> Any:
        raise NotImplementedError

    def state_dict(self) -> dict[str, Any]:
        raise NotImplementedError

    def load_state_dict(self, state: Mapping[str, Any]) -> FittedOp:
        raise NotImplementedError

    def _spatial_ndim(self, x: Any) -> int:
        if hasattr(x, "shape"):
            return max(1, min(self.ndim, len(x.shape)))
        return 1

    def __call__(
        self,
        sample: Any,
        *,
        rng: np.random.Generator | None = None,
        record_params: bool = False,
    ) -> Any:
        self._require_fitted()
        if isinstance(sample, Mapping):
            return self.apply_sample(sample, {}, 0, record_params=record_params)
        return self.apply(sample, {}, 0)


class ZScoreScaler(FittedOp):
    """Invertible feature-wise z-score scaler: ``y = (x - mean) / scale``, ``inverse(y) = y * scale + mean``."""

    def __init__(
        self,
        *,
        eps: float = 1e-6,
        axis: int | tuple[int, ...] = 0,
        source: str | Sequence[str] = "image",
        target: str | Sequence[str] | None = None,
    ):
        super().__init__(source=source, target=target)
        self.eps = float(eps)
        self.axis = axis
        self.mean_: np.ndarray | None = None
        self.scale_: np.ndarray | None = None

    def fit(self, data: Any, *, column: str | None = None) -> ZScoreScaler:
        col = column if column is not None else self.sources[0]
        arr = _extract_fit_array(data, col)
        mean = np.mean(arr, axis=self.axis)
        std = np.std(arr, axis=self.axis)
        self.mean_ = np.asarray(mean, dtype=np.float64)
        self.scale_ = np.maximum(np.asarray(std, dtype=np.float64), self.eps)
        self._fitted = True
        return self

    def _transform_tensor(self, x: Any, invert: bool) -> Any:
        self._require_fitted()
        assert self.mean_ is not None and self.scale_ is not None
        if isinstance(x, np.ndarray):
            t = x.astype(np.float32, copy=False) if not np.issubdtype(x.dtype, np.floating) else x
            m = self.mean_.astype(t.dtype, copy=False)
            s = self.scale_.astype(t.dtype, copy=False)
            return t * s + m if invert else (t - m) / s
        import torch

        t = x if x.is_floating_point() else x.float()
        m = torch.as_tensor(self.mean_, dtype=t.dtype, device=t.device)
        s = torch.as_tensor(self.scale_, dtype=t.dtype, device=t.device)
        return t * s + m if invert else (t - m) / s

    def apply(self, x, params, i, origin=None, *, key=None, interpolation=None):
        return self._transform_tensor(x, invert=False)

    def apply_batch_tensor(self, xs, params, origins=None, *, key=None, interpolation=None):
        return self._transform_tensor(xs, invert=False)

    def inverse(self, x: Any) -> Any:
        self._require_fitted()
        if isinstance(x, Mapping):
            out = dict(x)
            for tgt in self.targets:
                out = set_path(out, tgt, self._transform_tensor(get_path(x, tgt), invert=True))
            return out
        return self._transform_tensor(x, invert=True)

    def state_dict(self) -> dict[str, Any]:
        self._require_fitted()
        assert self.mean_ is not None and self.scale_ is not None
        return {"mean": self.mean_.copy(), "scale": self.scale_.copy(), "eps": self.eps}

    def load_state_dict(self, state: Mapping[str, Any]) -> ZScoreScaler:
        self.mean_ = np.asarray(state["mean"], dtype=np.float64).copy()
        self.scale_ = np.asarray(state["scale"], dtype=np.float64).copy()
        self.eps = float(state.get("eps", self.eps))
        self._fitted = True
        return self

    def signature(self) -> tuple:
        return ("ZScoreScaler", self.eps)

    def __repr__(self) -> str:
        return f"ZScoreScaler(source={self.source!r}, fitted={self._fitted})"


class PercentileScaler(FittedOp):
    """Invertible percentile scaler mapping ``[q_low, q_high]`` linearly to ``out_range`` (default ``(-1, 1)``)."""

    def __init__(
        self,
        low: float = 2.0,
        high: float = 98.0,
        *,
        out_range: tuple[float, float] = (-1.0, 1.0),
        clip: bool = False,
        eps: float = 1e-6,
        axis: int | tuple[int, ...] = 0,
        source: str | Sequence[str] = "image",
        target: str | Sequence[str] | None = None,
    ):
        super().__init__(source=source, target=target)
        if not (0.0 <= low < high <= 100.0):
            raise ValueError(f"Expected 0 <= low < high <= 100, got ({low}, {high})")
        self.low = float(low)
        self.high = float(high)
        self.out_range = (float(out_range[0]), float(out_range[1]))
        self.clip = bool(clip)
        self.eps = float(eps)
        self.axis = axis
        self.q_low_: np.ndarray | None = None
        self.scale_: np.ndarray | None = None

    def fit(self, data: Any, *, column: str | None = None) -> PercentileScaler:
        col = column if column is not None else self.sources[0]
        arr = _extract_fit_array(data, col)
        ql = np.percentile(arr, self.low, axis=self.axis)
        qh = np.percentile(arr, self.high, axis=self.axis)
        self.q_low_ = np.asarray(ql, dtype=np.float64)
        self.scale_ = np.maximum(np.asarray(qh - ql, dtype=np.float64), self.eps)
        self._fitted = True
        return self

    def _transform_tensor(self, x: Any, invert: bool) -> Any:
        self._require_fitted()
        assert self.q_low_ is not None and self.scale_ is not None
        lo_out, hi_out = self.out_range
        span = hi_out - lo_out
        if isinstance(x, np.ndarray):
            t = x.astype(np.float32, copy=False) if not np.issubdtype(x.dtype, np.floating) else x
            ql = self.q_low_.astype(t.dtype, copy=False)
            sc = self.scale_.astype(t.dtype, copy=False)
            if invert:
                return (t - lo_out) / span * sc + ql
            y = (t - ql) / sc * span + lo_out
            return np.clip(y, lo_out, hi_out) if self.clip else y
        import torch

        t = x if x.is_floating_point() else x.float()
        ql = torch.as_tensor(self.q_low_, dtype=t.dtype, device=t.device)
        sc = torch.as_tensor(self.scale_, dtype=t.dtype, device=t.device)
        if invert:
            return (t - lo_out) / span * sc + ql
        y = (t - ql) / sc * span + lo_out
        return y.clamp(lo_out, hi_out) if self.clip else y

    def apply(self, x, params, i, origin=None, *, key=None, interpolation=None):
        return self._transform_tensor(x, invert=False)

    def apply_batch_tensor(self, xs, params, origins=None, *, key=None, interpolation=None):
        return self._transform_tensor(xs, invert=False)

    def inverse(self, x: Any) -> Any:
        self._require_fitted()
        if isinstance(x, Mapping):
            out = dict(x)
            for tgt in self.targets:
                out = set_path(out, tgt, self._transform_tensor(get_path(x, tgt), invert=True))
            return out
        return self._transform_tensor(x, invert=True)

    def state_dict(self) -> dict[str, Any]:
        self._require_fitted()
        assert self.q_low_ is not None and self.scale_ is not None
        return {
            "q_low": self.q_low_.copy(),
            "scale": self.scale_.copy(),
            "low": self.low,
            "high": self.high,
            "out_range": self.out_range,
            "clip": self.clip,
            "eps": self.eps,
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> PercentileScaler:
        self.q_low_ = np.asarray(state["q_low"], dtype=np.float64).copy()
        self.scale_ = np.asarray(state["scale"], dtype=np.float64).copy()
        self.low = float(state.get("low", self.low))
        self.high = float(state.get("high", self.high))
        self.out_range = tuple(float(v) for v in state.get("out_range", self.out_range))  # type: ignore[assignment]
        self.clip = bool(state.get("clip", self.clip))
        self.eps = float(state.get("eps", self.eps))
        self._fitted = True
        return self

    def signature(self) -> tuple:
        return ("PercentileScaler", self.low, self.high, self.out_range, self.clip)

    def __repr__(self) -> str:
        return f"PercentileScaler(low={self.low}, high={self.high}, source={self.source!r}, fitted={self._fitted})"


class Opaque(Op):
    """Explicit escape hatch for arbitrary user callables.

    Marks an intentional partial-decode / GPU-fusion boundary and suppresses ``FusionBreakWarning``.
    """

    opaque = True
    is_recognized = False

    def __init__(
        self,
        fn: Callable[[Any], Any],
        *,
        source: str | Sequence[str] = "image",
        target: str | Sequence[str] | None = None,
        name: str | None = None,
        ndim: int = 2,
    ):
        if not callable(fn):
            raise TypeError(f"Opaque expects a callable, got {type(fn).__name__}")
        self.fn = fn
        self.name = name or getattr(fn, "__name__", type(fn).__name__)
        self.ndim = int(ndim)
        self.source = source  # type: ignore[assignment]
        self.target = target  # type: ignore[assignment]
        self._validate_keys()

    def apply(self, x, params, i, origin=None, *, key=None, interpolation=None):
        return self.fn(x)

    def signature(self) -> tuple:
        return ("Opaque", self.name)

    def __repr__(self) -> str:
        return f"Opaque({self.name!r}, source={self.source!r})"


class _UnmarkedCallable(Op):
    """Internal wrapper for raw Python callables passed directly into combinators (emits FusionBreakWarning)."""

    opaque = False
    is_recognized = False

    def __init__(self, fn: Callable[[Any], Any], *, source: str | Sequence[str] = "image"):
        self.fn = fn
        self.name = getattr(fn, "__name__", type(fn).__name__)
        self.source = source  # type: ignore[assignment]
        self.target = None
        self._validate_keys()

    def apply(self, x, params, i, origin=None, *, key=None, interpolation=None):
        return self.fn(x)

    def signature(self) -> tuple:
        return ("Callable", self.name)

    def __repr__(self) -> str:
        return f"<callable {self.name}>"


# Registry of built-in recognized ops (custom user subclasses not listed here trigger FusionBreakWarning
# unless they explicitly set ``opaque = True`` or wrap in ``Opaque``).
BUILTIN_OPS: tuple[type[Op], ...] = (
    RandomCrop,
    CenterCrop,
    RandomResizedCrop,
    Resize,
    Flip,
    ColorJitter,
    Grayscale,
    Solarize,
    GaussianBlur,
    Normalize,
    PatchMask,
    FittedOp,
)


def is_recognized_op(op: Op) -> bool:
    """Return True if ``op`` is a recognized built-in transform op (no FusionBreakWarning)."""
    if isinstance(op, (Opaque, _UnmarkedCallable)):
        return False
    return isinstance(op, BUILTIN_OPS) and getattr(op, "is_recognized", True)
