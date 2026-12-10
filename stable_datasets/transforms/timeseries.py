"""Axis-explicit 1D time-series transform ops with aligned per-step label slicing and 1D partial-read pushdown.

All ops follow the v2 applicative ``Op`` contract:

- Draw random parameters in ``draw(rng, shapes)`` before disk decode.
- Propagate 1D ``Regions`` backward (enabling partial chunk reads through ``Planner`` + ``Chunks``).
- Support plain dicts (flat, dotted, shared list keys), raw tensors, numpy arrays, and ``Audio`` feature dicts.
- Default ``time_axis=0`` matches ``stable-datasets`` ``(T, C)`` time-first series and ``(T,)`` univariate layouts;
  set ``time_axis=-1`` for channel-first ``(C, T)`` tensors or pass a per-key mapping for mixed layouts.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .ops import Op, _broadcast_batch_param, _is_torch_tensor, device_param
from .regions import Regions


_VALID_PAD_MODES = ("constant", "edge", "reflect")
_VALID_PAD_SIDES = ("right", "left", "both")
_VALID_NAN_STRATEGIES = ("constant", "ffill", "bfill", "mean")
_MASK32 = 0xFFFFFFFF


def _is_audio_dict(x: Any) -> bool:
    return isinstance(x, Mapping) and "array" in x and "sample_rate" in x


def _unwrap_audio(x: Any) -> tuple[Any, int | None]:
    if _is_audio_dict(x):
        return x["array"], int(x["sample_rate"])
    return x, None


def _rewrap_audio(y: Any, orig: Any) -> Any:
    if _is_audio_dict(orig):
        return {"array": y, "sample_rate": orig["sample_rate"]}
    return y


def _as_torch(x: Any):
    import torch

    if isinstance(x, torch.Tensor):
        return x, False
    if isinstance(x, np.ndarray):
        return torch.from_numpy(np.ascontiguousarray(x)), True
    return torch.as_tensor(x), False


def _restore_type(y: Any, was_numpy: bool) -> Any:
    if was_numpy and hasattr(y, "detach"):
        return y.detach().cpu().numpy()
    return y


def _resolve_time_axis(ndim: int, time_axis: int, *, batched: bool = False) -> int:
    """Resolve a per-sample ``time_axis`` onto an unbatched or batched tensor of rank ``ndim``."""
    if batched:
        sample_ndim = ndim - 1
        if sample_ndim <= 1:
            return 1
        return 1 + (time_axis % sample_ndim)
    if ndim <= 1:
        return 0
    return time_axis % ndim


def _resolve_channel_axis(
    ndim: int,
    channel_axis: int | None,
    time_axis: int,
    *,
    batched: bool = False,
) -> int | None:
    """Resolve channel axis (or ``None`` for univariate 1D signals without a channel dimension)."""
    if batched:
        sample_ndim = ndim - 1
        if sample_ndim <= 1:
            return None
        if channel_axis is not None:
            return 1 + (channel_axis % sample_ndim)
        if sample_ndim == 2:
            t_ax = time_axis % 2
            return 1 + (1 - t_ax)
        return 1 + (sample_ndim - 1)
    if ndim <= 1:
        return None
    if channel_axis is not None:
        return channel_axis % ndim
    if ndim == 2:
        t_ax = time_axis % 2
        return 1 - t_ax
    return ndim - 1


def _normalize_per_key_int(
    value: int | Mapping[str, int] | Sequence[int],
    sources: tuple[str, ...],
    *,
    default: int = 0,
    name: str = "time_axis",
) -> tuple[int, ...]:
    if isinstance(value, int):
        return (int(value),) * len(sources)
    if isinstance(value, Mapping):
        return tuple(int(value.get(s, default)) for s in sources)
    vals = tuple(int(v) for v in value)
    if len(vals) != len(sources):
        raise ValueError(f"{name} sequence length {len(vals)} != sources length {len(sources)}")
    return vals


def _normalize_per_key_scalar(
    value: float | int | Mapping[str, float | int] | Sequence[float | int],
    sources: tuple[str, ...],
    *,
    default: float | int = 0.0,
    name: str = "pad_value",
) -> tuple[float | int, ...]:
    if isinstance(value, (int, float)):
        return (value,) * len(sources)
    if isinstance(value, Mapping):
        return tuple(value.get(s, default) for s in sources)
    vals = tuple(value)
    if len(vals) != len(sources):
        raise ValueError(f"{name} sequence length {len(vals)} != sources length {len(sources)}")
    return vals


def _lookup_per_key(
    sources: tuple[str, ...],
    values: tuple[Any, ...],
    key: str | None = None,
) -> Any:
    if key is not None:
        for s, v in zip(sources, values):
            if s == key:
                return v
    return values[0]


def _mix32(z):
    """MurmurHash3 32-bit finalizer in int64 arithmetic (deterministic across CPU, CUDA, and torch.compile)."""
    z = ((z ^ (z >> 16)) * 0x85EBCA6B) & _MASK32
    z = ((z ^ (z >> 13)) * 0xC2B2AE35) & _MASK32
    return (z ^ (z >> 16)) & _MASK32


def _stateless_uniform(shape: tuple[int, ...], seeds, *, device, dtype):
    """Deterministic uniform ``(0, 1)`` tensor with identical values across single-sample, batched, CPU, and CUDA."""
    import torch

    if seeds.ndim == 0:
        numel = math.prod(shape)
        idx = torch.arange(numel, device=device, dtype=torch.int64) & 0x7FFFFFFF
        s = seeds.to(device=device, dtype=torch.int64) & _MASK32
        h = _mix32((s ^ ((idx * 0x9E3779B1) & _MASK32)) & _MASK32)
        u = (h.to(torch.float32) + 0.5) * (1.0 / 4294967296.0)
        return u.reshape(shape).to(dtype=dtype)

    per_sample = math.prod(shape[1:])
    idx = (torch.arange(per_sample, device=device, dtype=torch.int64) & 0x7FFFFFFF).unsqueeze(0)
    s = (seeds.to(device=device, dtype=torch.int64) & _MASK32).unsqueeze(1)
    h = _mix32((s ^ ((idx * 0x9E3779B1) & _MASK32)) & _MASK32)
    u = (h.to(torch.float32) + 0.5) * (1.0 / 4294967296.0)
    return u.reshape(shape).to(dtype=dtype)


def _stateless_randn(shape: tuple[int, ...], seeds, *, device, dtype):
    """Deterministic standard normal tensor (Box-Muller over Murmur3 hash) with CPU/GPU/compile parity."""
    import torch

    if seeds.ndim == 0:
        numel = math.prod(shape)
        if numel == 0:
            return torch.empty(shape, device=device, dtype=dtype)
        half = (numel + 1) // 2
        idx = torch.arange(half, device=device, dtype=torch.int64) & 0x7FFFFFFF
        s = seeds.to(device=device, dtype=torch.int64) & _MASK32
        k1 = (s ^ ((idx * 0x9E3779B1) & _MASK32)) & _MASK32
        k2 = (((s + 0x7F4A7C15) & _MASK32) ^ (((idx + half) * 0x85EBCA6B) & _MASK32)) & _MASK32
        u1 = (_mix32(k1).to(torch.float32) + 0.5) * (1.0 / 4294967296.0)
        u2 = (_mix32(k2).to(torch.float32) + 0.5) * (1.0 / 4294967296.0)
        r = torch.sqrt(-2.0 * torch.log(u1))
        theta = (2.0 * math.pi) * u2
        z = torch.cat([r * torch.cos(theta), r * torch.sin(theta)], dim=0)[:numel]
        return z.reshape(shape).to(dtype=dtype)

    b = shape[0]
    per_sample = math.prod(shape[1:])
    if b == 0 or per_sample == 0:
        return torch.empty(shape, device=device, dtype=dtype)
    half = (per_sample + 1) // 2
    idx = (torch.arange(half, device=device, dtype=torch.int64) & 0x7FFFFFFF).unsqueeze(0)
    s = (seeds.to(device=device, dtype=torch.int64) & _MASK32).unsqueeze(1)
    k1 = (s ^ ((idx * 0x9E3779B1) & _MASK32)) & _MASK32
    k2 = (((s + 0x7F4A7C15) & _MASK32) ^ (((idx + half) * 0x85EBCA6B) & _MASK32)) & _MASK32
    u1 = (_mix32(k1).to(torch.float32) + 0.5) * (1.0 / 4294967296.0)
    u2 = (_mix32(k2).to(torch.float32) + 0.5) * (1.0 / 4294967296.0)
    r = torch.sqrt(-2.0 * torch.log(u1))
    theta = (2.0 * math.pi) * u2
    z = torch.cat([r * torch.cos(theta), r * torch.sin(theta)], dim=1)[:, :per_sample]
    return z.reshape(shape).to(dtype=dtype)


def _pad_1d_tensor(x, pad_left: int, pad_right: int, axis: int, mode: str, value: float | int):
    """Pad a torch tensor along ``axis`` on any ndim and any dtype (float, int, bool) on CPU or GPU."""
    import torch

    if pad_left == 0 and pad_right == 0:
        return x
    ax = axis % x.ndim
    t_len = x.shape[ax]

    if mode == "constant":
        parts = []
        if pad_left > 0:
            left_shape = list(x.shape)
            left_shape[ax] = pad_left
            parts.append(torch.full(left_shape, value, dtype=x.dtype, device=x.device))
        parts.append(x)
        if pad_right > 0:
            right_shape = list(x.shape)
            right_shape[ax] = pad_right
            parts.append(torch.full(right_shape, value, dtype=x.dtype, device=x.device))
        return torch.cat(parts, dim=ax)

    if mode == "edge":
        if t_len == 0:
            return _pad_1d_tensor(x, pad_left, pad_right, ax, "constant", value)
        parts = []
        if pad_left > 0:
            first = x.narrow(ax, 0, 1)
            exp_shape = list(x.shape)
            exp_shape[ax] = pad_left
            parts.append(first.expand(exp_shape))
        parts.append(x)
        if pad_right > 0:
            last = x.narrow(ax, t_len - 1, 1)
            exp_shape = list(x.shape)
            exp_shape[ax] = pad_right
            parts.append(last.expand(exp_shape))
        return torch.cat(parts, dim=ax)

    if mode == "reflect":
        if t_len == 0:
            return _pad_1d_tensor(x, pad_left, pad_right, ax, "constant", value)
        if t_len == 1:
            idx = torch.zeros(pad_left + 1 + pad_right, dtype=torch.long, device=x.device)
        else:
            period = 2 * (t_len - 1)
            pos = torch.arange(-pad_left, t_len + pad_right, dtype=torch.long, device=x.device) % period
            idx = torch.where(pos >= t_len, period - pos, pos)
        return torch.index_select(x, ax, idx)

    raise ValueError(f"Unsupported pad mode {mode!r}; expected one of {_VALID_PAD_MODES}")


def _extract_1d_sample_shape(x: Any, time_axis: int) -> np.ndarray:
    arr, _ = _unwrap_audio(x)
    if not hasattr(arr, "shape"):
        arr = np.asarray(arr)
    if arr.ndim == 0:
        return np.ones((1, 1), dtype=np.int64)
    ax = _resolve_time_axis(arr.ndim, time_axis, batched=False)
    return np.array([[int(arr.shape[ax])]], dtype=np.int64)


def _extract_1d_batch_shapes(xs: Any, time_axis: int) -> np.ndarray:
    b = len(xs)
    if hasattr(xs, "shape"):
        ax = _resolve_time_axis(len(xs.shape), time_axis, batched=True)
        return np.full((b, 1), int(xs.shape[ax]), dtype=np.int64)
    if isinstance(xs, (list, tuple)) and b > 0:
        return np.concatenate([_extract_1d_sample_shape(v, time_axis) for v in xs], axis=0)
    return np.zeros((b, 1), dtype=np.int64)


def _apply_band_mask(x, starts_np: np.ndarray, widths_np: np.ndarray, active_np: np.ndarray, axis: int, mask_value):
    """Vectorized 1D band masking along ``axis`` for unbatched ``(M,)`` or batched ``(B, M)`` params."""
    import torch

    ax = axis % x.ndim
    L = x.shape[ax]
    if L == 0:
        return x

    batched = starts_np.ndim == 2
    if not batched:
        if not bool(active_np):
            return x
        pos = torch.arange(L, device=x.device, dtype=torch.int64).unsqueeze(0)  # (1, L)
        st = torch.as_tensor(starts_np, device=x.device, dtype=torch.int64).unsqueeze(1)  # (M, 1)
        wd = torch.as_tensor(widths_np, device=x.device, dtype=torch.int64).unsqueeze(1)  # (M, 1)
        mask = ((pos >= st) & (pos < st + wd)).any(dim=0)  # (L,)
        if not mask.any():
            return x
        shape = [1] * x.ndim
        shape[ax] = L
        fill = torch.tensor(mask_value, dtype=x.dtype, device=x.device)
        return torch.where(mask.view(*shape), fill, x)

    if not np.any(active_np):
        return x
    b = x.shape[0]
    pos = torch.arange(L, device=x.device, dtype=torch.int64).view(1, 1, L)  # (1, 1, L)
    st = torch.as_tensor(starts_np, device=x.device, dtype=torch.int64).unsqueeze(2)  # (B, M, 1)
    wd = torch.as_tensor(widths_np, device=x.device, dtype=torch.int64).unsqueeze(2)  # (B, M, 1)
    act = torch.as_tensor(active_np, device=x.device, dtype=torch.bool).view(b, 1)  # (B, 1)
    mask = ((pos >= st) & (pos < st + wd)).any(dim=1) & act  # (B, L)
    shape = [1] * x.ndim
    shape[0] = b
    shape[ax] = L
    fill = torch.tensor(mask_value, dtype=x.dtype, device=x.device)
    return torch.where(mask.view(*shape), fill, x)


@dataclass(frozen=True)
class RandomCrop1D(Op):
    """Random 1D temporal crop of ``length`` samples with padding for short signals and backward 1D ``Regions``.

    Supports:

    - Axis-explicit layouts via ``time_axis`` (default ``0`` for ``(T, C)`` / ``(T,)``; use ``-1`` for ``(C, T)``,
      or a mapping ``{"signal": -1, "step_labels": 0}`` for mixed layouts).
    - Aligned per-step label/mask slicing when ``source`` lists paired fields (e.g.
      ``source=["signal", "step_labels"]``), preserving integer label dtypes and supporting per-key ``pad_value``.
    - Backward 1D ``Regions`` propagation so ``Planner`` + ``Chunks`` fetches only the touched 1D chunk window.
    """

    length: int
    time_axis: int | Mapping[str, int] | Sequence[int] = field(default=0, kw_only=True)
    pad_mode: str = field(default="constant", kw_only=True)
    pad_value: float | int | Mapping[str, float | int] | Sequence[float | int] = field(default=0.0, kw_only=True)
    source: str | tuple[str, ...] | None = field(default=None, kw_only=True)
    default_source = "series"
    modalities = ("series", "audio")
    target: str | tuple[str, ...] | None = field(default=None, kw_only=True)
    ndim = 1
    crops = True

    def __post_init__(self) -> None:
        self._validate_keys()
        if int(self.length) <= 0:
            raise ValueError(f"length must be positive, got {self.length}")
        if self.pad_mode not in _VALID_PAD_MODES:
            raise ValueError(f"pad_mode must be one of {_VALID_PAD_MODES}, got {self.pad_mode!r}")
        object.__setattr__(self, "length", int(self.length))
        object.__setattr__(self, "_time_axes", _normalize_per_key_int(self.time_axis, self.sources, default=0))
        object.__setattr__(
            self, "_pad_values", _normalize_per_key_scalar(self.pad_value, self.sources, default=0.0, name="pad_value")
        )

    def _time_axis_for(self, key: str | None = None) -> int:
        return _lookup_per_key(self.sources, self._time_axes, key)

    def _pad_value_for(self, key: str | None = None) -> float | int:
        return _lookup_per_key(self.sources, self._pad_values, key)

    def _sample_shape(self, x: Any, *, key: str | None = None) -> np.ndarray:
        return _extract_1d_sample_shape(x, self._time_axis_for(key))

    def _batch_shapes(self, xs: Any, *, key: str | None = None) -> np.ndarray:
        return _extract_1d_batch_shapes(xs, self._time_axis_for(key))

    def draw(self, rng: np.random.Generator, shapes: np.ndarray) -> dict[str, np.ndarray]:
        shapes = np.atleast_2d(np.asarray(shapes, dtype=np.int64))
        t_col = self._time_axes[0] % shapes.shape[1]
        t_len = shapes[:, t_col]
        room = np.maximum(t_len - self.length, 0)
        start = np.floor(rng.random(len(shapes)) * (room + 1)).astype(np.int64)
        return {"start": start}

    def out_shape(self, params: dict[str, Any], shapes: np.ndarray) -> np.ndarray:
        out = np.atleast_2d(np.asarray(shapes, dtype=np.int64)).copy()
        t_col = self._time_axes[0] % out.shape[1]
        out[:, t_col] = self.length
        return out

    def regions(self, params: dict[str, Any], downstream: Regions, shapes: np.ndarray) -> Regions:
        shapes = np.atleast_2d(np.asarray(shapes, dtype=np.int64))
        nd = shapes.shape[1]
        t_col = self._time_axes[0] % nd
        origins = np.zeros((len(shapes), nd), dtype=np.int64)
        origins[:, t_col] = params["start"]
        if downstream.ndim != nd:
            # Downstream changed rank (e.g. LogMelSpectrogram outputs 2D); cover the full cropped 1D window.
            out_s = self.out_shape(params, shapes)
            downstream = Regions.full(out_s)
        return downstream.translate(origins).clip(shapes)

    def apply(self, x, params, i, origin=None, *, key=None, interpolation=None):
        arr, _ = _unwrap_audio(x)
        t, was_np = _as_torch(arr)
        t_axis_cfg = self._time_axis_for(key)
        if origin is not None:
            orig_arr = np.asarray(origin, dtype=np.int64)
            nd = len(orig_arr)
            t_col = t_axis_cfg % nd
            t_ax = t.ndim - nd + t_col
            orig_t = int(orig_arr[t_col])
        else:
            t_ax = _resolve_time_axis(t.ndim, t_axis_cfg, batched=False)
            orig_t = 0

        start = int(params["start"][i]) - orig_t
        t_len = t.shape[t_ax]
        stop = min(start + self.length, t_len)
        take = max(stop - start, 0)
        out = t.narrow(t_ax, start, take)
        pad_right = self.length - take
        if pad_right > 0:
            out = _pad_1d_tensor(out, 0, pad_right, t_ax, self.pad_mode, self._pad_value_for(key))
        return _rewrap_audio(_restore_type(out, was_np), x)

    def apply_batch_tensor(self, xs, params, origins=None, *, key=None, interpolation=None):
        if not _is_torch_tensor(xs) or xs.shape[0] == 0:
            return super().apply_batch_tensor(xs, params, origins=origins, key=key, interpolation=interpolation)
        import torch

        b = xs.shape[0]
        t_axis_cfg = self._time_axis_for(key)
        batch_t_ax = _resolve_time_axis(xs.ndim, t_axis_cfg, batched=True)
        t_len = xs.shape[batch_t_ax]
        starts = params["start"].astype(np.int64, copy=True)
        if origins is not None:
            orig_arr = np.atleast_2d(np.asarray(origins, dtype=np.int64))
            t_col = t_axis_cfg % orig_arr.shape[1]
            starts = starts - orig_arr[:, t_col]

        if t_len < self.length:
            # Every sample is shorter than length so start==0; pad the full batch once.
            if np.all(starts == 0):
                return _pad_1d_tensor(xs, 0, self.length - t_len, batch_t_ax, self.pad_mode, self._pad_value_for(key))
            return super().apply_batch_tensor(xs, params, origins=origins, key=key, interpolation=interpolation)

        if np.any(starts < 0) or np.any(starts + self.length > t_len):
            return super().apply_batch_tensor(xs, params, origins=origins, key=key, interpolation=interpolation)

        st_t = torch.as_tensor(starts, dtype=torch.long, device=xs.device)
        offs = torch.arange(self.length, dtype=torch.long, device=xs.device)
        idx = st_t.unsqueeze(1) + offs.unsqueeze(0)  # (B, length)
        view_shape = [1] * xs.ndim
        view_shape[0] = b
        view_shape[batch_t_ax] = self.length
        expand_shape = list(xs.shape)
        expand_shape[batch_t_ax] = self.length
        idx = idx.view(*view_shape).expand(*expand_shape)
        return torch.gather(xs, dim=batch_t_ax, index=idx)

    def signature(self) -> tuple:
        base: tuple[Any, ...] = ("RandomCrop1D", self.length, self.pad_mode)
        if self._time_axes != (0,) * len(self._time_axes):
            base = (*base, self._time_axes)
        return base


@dataclass(frozen=True)
class Pad1D(Op):
    """Pad a 1D signal (and optional aligned per-step labels) along ``time_axis``.

    Specify either target ``length`` (pads inputs shorter than ``length`` according to ``side``) or explicit
    ``pad=(left, right)`` (or scalar ``pad`` applied to both sides). Supports ``mode="constant" | "edge" | "reflect"``,
    shared list keys with per-key ``value`` (e.g. ``value={"signal": 0.0, "step_labels": -100}``), and integer dtypes.
    """

    length: int | None = None
    mode: str = "constant"
    pad: tuple[int, int] | int | None = field(default=None, kw_only=True)
    value: float | int | Mapping[str, float | int] | Sequence[float | int] = field(default=0.0, kw_only=True)
    side: str = field(default="right", kw_only=True)
    time_axis: int | Mapping[str, int] | Sequence[int] = field(default=0, kw_only=True)
    source: str | tuple[str, ...] | None = field(default=None, kw_only=True)
    default_source = "series"
    modalities = ("series", "audio")
    target: str | tuple[str, ...] | None = field(default=None, kw_only=True)
    ndim = 1

    def __post_init__(self) -> None:
        self._validate_keys()
        if self.length is None and self.pad is None:
            raise ValueError("Pad1D requires either length or pad")
        if self.length is not None and int(self.length) <= 0:
            raise ValueError(f"length must be positive, got {self.length}")
        if self.mode not in _VALID_PAD_MODES:
            raise ValueError(f"mode must be one of {_VALID_PAD_MODES}, got {self.mode!r}")
        if self.side not in _VALID_PAD_SIDES:
            raise ValueError(f"side must be one of {_VALID_PAD_SIDES}, got {self.side!r}")
        if self.length is not None:
            object.__setattr__(self, "length", int(self.length))
        if self.pad is not None:
            p = (int(self.pad), int(self.pad)) if isinstance(self.pad, int) else (int(self.pad[0]), int(self.pad[1]))
            if p[0] < 0 or p[1] < 0:
                raise ValueError(f"pad amounts must be non-negative, got {p}")
            object.__setattr__(self, "pad", p)
        object.__setattr__(self, "_time_axes", _normalize_per_key_int(self.time_axis, self.sources, default=0))
        object.__setattr__(
            self, "_values", _normalize_per_key_scalar(self.value, self.sources, default=0.0, name="value")
        )

    def _time_axis_for(self, key: str | None = None) -> int:
        return _lookup_per_key(self.sources, self._time_axes, key)

    def _value_for(self, key: str | None = None) -> float | int:
        return _lookup_per_key(self.sources, self._values, key)

    def _sample_shape(self, x: Any, *, key: str | None = None) -> np.ndarray:
        return _extract_1d_sample_shape(x, self._time_axis_for(key))

    def _batch_shapes(self, xs: Any, *, key: str | None = None) -> np.ndarray:
        return _extract_1d_batch_shapes(xs, self._time_axis_for(key))

    def _compute_pads(self, t_len: int) -> tuple[int, int]:
        if self.pad is not None:
            assert isinstance(self.pad, tuple)
            return self.pad
        assert self.length is not None
        need = max(self.length - t_len, 0)
        if need == 0:
            return (0, 0)
        if self.side == "right":
            return (0, need)
        if self.side == "left":
            return (need, 0)
        left = need // 2
        return (left, need - left)

    def out_shape(self, params: dict[str, Any], shapes: np.ndarray) -> np.ndarray:
        out = np.atleast_2d(np.asarray(shapes, dtype=np.int64)).copy()
        t_col = self._time_axes[0] % out.shape[1]
        if self.pad is not None:
            assert isinstance(self.pad, tuple)
            out[:, t_col] = out[:, t_col] + (self.pad[0] + self.pad[1])
        else:
            assert self.length is not None
            out[:, t_col] = np.maximum(out[:, t_col], self.length)
        return out

    def regions(self, params: dict[str, Any], downstream: Regions, shapes: np.ndarray) -> Regions:
        return Regions.full(shapes)

    def apply(self, x, params, i, origin=None, *, key=None, interpolation=None):
        arr, _ = _unwrap_audio(x)
        t, was_np = _as_torch(arr)
        t_ax = _resolve_time_axis(t.ndim, self._time_axis_for(key), batched=False)
        pl, pr = self._compute_pads(t.shape[t_ax])
        out = _pad_1d_tensor(t, pl, pr, t_ax, self.mode, self._value_for(key))
        return _rewrap_audio(_restore_type(out, was_np), x)

    def apply_batch_tensor(self, xs, params, origins=None, *, key=None, interpolation=None):
        if not _is_torch_tensor(xs) or xs.shape[0] == 0:
            return super().apply_batch_tensor(xs, params, origins=origins, key=key, interpolation=interpolation)
        batch_t_ax = _resolve_time_axis(xs.ndim, self._time_axis_for(key), batched=True)
        pl, pr = self._compute_pads(xs.shape[batch_t_ax])
        return _pad_1d_tensor(xs, pl, pr, batch_t_ax, self.mode, self._value_for(key))

    def signature(self) -> tuple:
        return ("Pad1D", self.length, self.pad, self.mode, self.side)


def _ffill_along_last(t, fill_value: float):
    """Vectorized causal forward-fill along the last dimension (CPU/CUDA/torch.compile-ready)."""
    import torch

    length = t.shape[-1]
    if length == 0:
        return t
    valid = ~torch.isnan(t)
    idx = torch.arange(length, device=t.device, dtype=torch.long)
    idx = idx.view(*([1] * (t.ndim - 1)), length).expand_as(t)
    valid_idx = torch.where(valid, idx, torch.zeros_like(idx))
    last_idx, _ = torch.cummax(valid_idx, dim=-1)
    gathered = torch.gather(t, dim=-1, index=last_idx)
    has_seen = torch.cummax(valid.to(torch.int8), dim=-1).values.bool()
    return torch.where(has_seen, gathered, torch.tensor(fill_value, dtype=t.dtype, device=t.device))


@dataclass(frozen=True)
class NanFill(Op):
    """Replace NaN values along ``time_axis`` using ``"constant"``, ``"ffill"``, ``"bfill"``, or ``"mean"``."""

    value: float = 0.0
    strategy: str = field(default="constant", kw_only=True)
    time_axis: int = field(default=0, kw_only=True)
    source: str | tuple[str, ...] | None = field(default=None, kw_only=True)
    default_source = "series"
    modalities = ("series", "audio")
    target: str | tuple[str, ...] | None = field(default=None, kw_only=True)
    ndim = 1

    def __post_init__(self) -> None:
        self._validate_keys()
        if self.strategy not in _VALID_NAN_STRATEGIES:
            raise ValueError(f"strategy must be one of {_VALID_NAN_STRATEGIES}, got {self.strategy!r}")
        object.__setattr__(self, "value", float(self.value))

    @property
    def pointwise(self) -> bool:
        return self.strategy == "constant"

    @property
    def preserves_origin(self) -> bool:
        return self.strategy == "constant"

    def _sample_shape(self, x: Any, *, key: str | None = None) -> np.ndarray:
        del key
        return _extract_1d_sample_shape(x, self.time_axis)

    def _batch_shapes(self, xs: Any, *, key: str | None = None) -> np.ndarray:
        del key
        return _extract_1d_batch_shapes(xs, self.time_axis)

    def _apply_tensor(self, t, t_ax: int):
        import torch

        if not t.is_floating_point():
            return t
        if self.strategy == "constant":
            return torch.where(torch.isnan(t), torch.tensor(self.value, dtype=t.dtype, device=t.device), t)
        if self.strategy == "mean":
            valid = ~torch.isnan(t)
            count = valid.sum(dim=t_ax, keepdim=True)
            safe = torch.where(valid, t, torch.zeros_like(t))
            mean = safe.sum(dim=t_ax, keepdim=True) / count.clamp_min(1).to(dtype=t.dtype)
            fill = torch.where(count > 0, mean, torch.tensor(self.value, dtype=t.dtype, device=t.device))
            return torch.where(valid, t, fill.expand_as(t))
        if self.strategy == "ffill":
            moved = t.movedim(t_ax, -1)
            filled = _ffill_along_last(moved, self.value)
            return filled.movedim(-1, t_ax)
        # strategy == "bfill"
        moved = t.movedim(t_ax, -1).flip(-1)
        filled = _ffill_along_last(moved, self.value).flip(-1)
        return filled.movedim(-1, t_ax)

    def apply(self, x, params, i, origin=None, *, key=None, interpolation=None):
        arr, _ = _unwrap_audio(x)
        t, was_np = _as_torch(arr)
        t_ax = _resolve_time_axis(t.ndim, self.time_axis, batched=False)
        out = self._apply_tensor(t, t_ax)
        return _rewrap_audio(_restore_type(out, was_np), x)

    def apply_batch_tensor(self, xs, params, origins=None, *, key=None, interpolation=None):
        if not _is_torch_tensor(xs) or xs.shape[0] == 0:
            return super().apply_batch_tensor(xs, params, origins=origins, key=key, interpolation=interpolation)
        batch_t_ax = _resolve_time_axis(xs.ndim, self.time_axis, batched=True)
        return self._apply_tensor(xs, batch_t_ax)

    def signature(self) -> tuple:
        return ("NanFill", self.strategy, self.value)


@dataclass(frozen=True)
class InstanceNorm1D(Op):
    """Per-sample, per-channel zero-mean unit-variance normalization along ``time_axis``."""

    eps: float = 1e-5
    time_axis: int = field(default=0, kw_only=True)
    channel_axis: int | None = field(default=None, kw_only=True)
    weight: tuple[float, ...] | float | None = field(default=None, kw_only=True)
    bias: tuple[float, ...] | float | None = field(default=None, kw_only=True)
    source: str | tuple[str, ...] | None = field(default=None, kw_only=True)
    default_source = "series"
    modalities = ("series", "audio")
    target: str | tuple[str, ...] | None = field(default=None, kw_only=True)
    ndim = 1

    def __post_init__(self) -> None:
        self._validate_keys()
        if float(self.eps) <= 0.0:
            raise ValueError(f"eps must be positive, got {self.eps}")
        object.__setattr__(self, "eps", float(self.eps))
        if self.weight is not None and not isinstance(self.weight, (int, float)):
            object.__setattr__(self, "weight", tuple(float(v) for v in self.weight))
        if self.bias is not None and not isinstance(self.bias, (int, float)):
            object.__setattr__(self, "bias", tuple(float(v) for v in self.bias))

    def _sample_shape(self, x: Any, *, key: str | None = None) -> np.ndarray:
        del key
        return _extract_1d_sample_shape(x, self.time_axis)

    def _batch_shapes(self, xs: Any, *, key: str | None = None) -> np.ndarray:
        del key
        return _extract_1d_batch_shapes(xs, self.time_axis)

    def _apply_tensor(self, t, *, batched: bool):
        import torch

        y = t if t.is_floating_point() else t.float()
        t_ax = _resolve_time_axis(y.ndim, self.time_axis, batched=batched)
        mean = y.mean(dim=t_ax, keepdim=True)
        var = ((y - mean) ** 2).mean(dim=t_ax, keepdim=True)
        out = (y - mean) * torch.rsqrt(var + self.eps)
        if self.weight is not None or self.bias is not None:
            c_ax = _resolve_channel_axis(y.ndim, self.channel_axis, self.time_axis, batched=batched)
            if self.weight is not None:
                if isinstance(self.weight, (int, float)):
                    out = out * float(self.weight)
                else:
                    shape = [1] * y.ndim
                    if c_ax is not None:
                        shape[c_ax] = len(self.weight)
                    out = out * torch.tensor(self.weight, dtype=out.dtype, device=out.device).view(*shape)
            if self.bias is not None:
                if isinstance(self.bias, (int, float)):
                    out = out + float(self.bias)
                else:
                    shape = [1] * y.ndim
                    if c_ax is not None:
                        shape[c_ax] = len(self.bias)
                    out = out + torch.tensor(self.bias, dtype=out.dtype, device=out.device).view(*shape)
        return out

    def apply(self, x, params, i, origin=None, *, key=None, interpolation=None):
        arr, _ = _unwrap_audio(x)
        t, was_np = _as_torch(arr)
        out = self._apply_tensor(t, batched=False)
        return _rewrap_audio(_restore_type(out, was_np), x)

    def apply_batch_tensor(self, xs, params, origins=None, *, key=None, interpolation=None):
        if not _is_torch_tensor(xs) or xs.shape[0] == 0:
            return super().apply_batch_tensor(xs, params, origins=origins, key=key, interpolation=interpolation)
        return self._apply_tensor(xs, batched=True)

    def signature(self) -> tuple:
        return ("InstanceNorm1D", self.eps, self.time_axis, self.weight, self.bias)


@dataclass(frozen=True)
class GaussianNoise(Op):
    """Additive zero-mean Gaussian noise with fixed or uniform-range ``std`` applied with probability ``p``.

    Uses pre-drawn per-sample seeds and a stateless Box-Muller generator so single-sample, batched, CPU,
    CUDA, and ``torch.compile`` fast paths produce identical outputs for the same drawn ``params``.
    """

    std: float | tuple[float, float] = 0.05
    p: float = 1.0
    time_axis: int = field(default=0, kw_only=True)
    source: str | tuple[str, ...] | None = field(default=None, kw_only=True)
    default_source = "series"
    modalities = ("series", "audio")
    target: str | tuple[str, ...] | None = field(default=None, kw_only=True)
    ndim = 1
    pointwise = True
    preserves_origin = True

    def __post_init__(self) -> None:
        self._validate_keys()
        if isinstance(self.std, (int, float)):
            if float(self.std) < 0.0:
                raise ValueError(f"std must be non-negative, got {self.std}")
            object.__setattr__(self, "std", float(self.std))
        else:
            lo, hi = float(self.std[0]), float(self.std[1])
            if lo < 0.0 or hi < lo:
                raise ValueError(f"Invalid std range ({lo}, {hi})")
            object.__setattr__(self, "std", (lo, hi))
        if not (0.0 <= float(self.p) <= 1.0):
            raise ValueError(f"p must be in [0, 1], got {self.p}")
        object.__setattr__(self, "p", float(self.p))

    def _sample_shape(self, x: Any, *, key: str | None = None) -> np.ndarray:
        del key
        return _extract_1d_sample_shape(x, self.time_axis)

    def _batch_shapes(self, xs: Any, *, key: str | None = None) -> np.ndarray:
        del key
        return _extract_1d_batch_shapes(xs, self.time_axis)

    def draw(self, rng: np.random.Generator, shapes: np.ndarray) -> dict[str, np.ndarray]:
        n = len(shapes)
        on = rng.random(n) < self.p
        if isinstance(self.std, float):
            sig = np.full(n, self.std, dtype=np.float32)
        else:
            sig = rng.uniform(self.std[0], self.std[1], n).astype(np.float32)
        sigma = np.where(on, sig, 0.0).astype(np.float32)
        seeds = rng.integers(0, (1 << 31) - 1, size=n, dtype=np.int64)
        return {"std": sigma, "seed": seeds}

    def apply(self, x, params, i, origin=None, *, key=None, interpolation=None):
        import torch

        arr, _ = _unwrap_audio(x)
        t, was_np = _as_torch(arr)
        sig = float(params["std"][i])
        y = t if t.is_floating_point() else t.float()
        if sig == 0.0:
            return _rewrap_audio(_restore_type(y, was_np), x)
        seed_t = torch.tensor(int(params["seed"][i]), dtype=torch.int64, device=y.device)
        noise = _stateless_randn(tuple(y.shape), seed_t, device=y.device, dtype=y.dtype)
        return _rewrap_audio(_restore_type(y + noise * sig, was_np), x)

    def apply_batch_tensor(self, xs, params, origins=None, *, key=None, interpolation=None):
        if not _is_torch_tensor(xs) or xs.shape[0] == 0:
            return super().apply_batch_tensor(xs, params, origins=origins, key=key, interpolation=interpolation)
        import torch

        y = xs if xs.is_floating_point() else xs.float()
        stds = params["std"]
        if not np.any(stds != 0.0):
            return y
        seed_t = device_param("seed", params["seed"], dtype=torch.int64, device=y.device)
        noise = _stateless_randn(tuple(y.shape), seed_t, device=y.device, dtype=y.dtype)
        sig_t = _broadcast_batch_param(stds, y.ndim, device=y.device, dtype=y.dtype, name="std")
        return y + noise * sig_t

    def signature(self) -> tuple:
        return ("GaussianNoise", self.std, self.p)


@dataclass(frozen=True)
class RandomScale(Op):
    """Multiply signal amplitude by a random factor drawn uniformly from ``scale`` with probability ``p``."""

    scale: tuple[float, float] = (0.8, 1.2)
    p: float = 0.5
    per_channel: bool = field(default=False, kw_only=True)
    time_axis: int = field(default=0, kw_only=True)
    channel_axis: int | None = field(default=None, kw_only=True)
    source: str | tuple[str, ...] | None = field(default=None, kw_only=True)
    default_source = "series"
    modalities = ("series", "audio")
    target: str | tuple[str, ...] | None = field(default=None, kw_only=True)
    ndim = 1
    pointwise = True
    preserves_origin = True

    def __post_init__(self) -> None:
        self._validate_keys()
        lo, hi = float(self.scale[0]), float(self.scale[1])
        if hi < lo:
            raise ValueError(f"Invalid scale range ({lo}, {hi})")
        object.__setattr__(self, "scale", (lo, hi))
        if not (0.0 <= float(self.p) <= 1.0):
            raise ValueError(f"p must be in [0, 1], got {self.p}")
        object.__setattr__(self, "p", float(self.p))

    def _sample_shape(self, x: Any, *, key: str | None = None) -> np.ndarray:
        del key
        return _extract_1d_sample_shape(x, self.time_axis)

    def _batch_shapes(self, xs: Any, *, key: str | None = None) -> np.ndarray:
        del key
        return _extract_1d_batch_shapes(xs, self.time_axis)

    def draw(self, rng: np.random.Generator, shapes: np.ndarray) -> dict[str, np.ndarray]:
        n = len(shapes)
        on = rng.random(n) < self.p
        if self.per_channel:
            seeds = rng.integers(0, (1 << 31) - 1, size=n, dtype=np.int64)
            return {"apply": on, "seed": seeds}
        fac = np.where(on, rng.uniform(self.scale[0], self.scale[1], n), 1.0).astype(np.float32)
        return {"factor": fac}

    def apply(self, x, params, i, origin=None, *, key=None, interpolation=None):
        import torch

        arr, _ = _unwrap_audio(x)
        t, was_np = _as_torch(arr)
        y = t if t.is_floating_point() else t.float()
        if not self.per_channel:
            fac = float(params["factor"][i])
            out = y if fac == 1.0 else y * fac
            return _rewrap_audio(_restore_type(out, was_np), x)
        if not bool(params["apply"][i]):
            return _rewrap_audio(_restore_type(y, was_np), x)
        c_ax = _resolve_channel_axis(y.ndim, self.channel_axis, self.time_axis, batched=False)
        c_len = 1 if c_ax is None else y.shape[c_ax]
        seed_t = torch.tensor(int(params["seed"][i]), dtype=torch.int64, device=y.device)
        u = _stateless_uniform((c_len,), seed_t, device=y.device, dtype=y.dtype)
        fac_t = self.scale[0] + u * (self.scale[1] - self.scale[0])
        shape = [1] * y.ndim
        if c_ax is not None:
            shape[c_ax] = c_len
        return _rewrap_audio(_restore_type(y * fac_t.view(*shape), was_np), x)

    def apply_batch_tensor(self, xs, params, origins=None, *, key=None, interpolation=None):
        if not _is_torch_tensor(xs) or xs.shape[0] == 0:
            return super().apply_batch_tensor(xs, params, origins=origins, key=key, interpolation=interpolation)
        import torch

        y = xs if xs.is_floating_point() else xs.float()
        if not self.per_channel:
            facs = params["factor"]
            if not np.any(facs != 1.0):
                return y
            ft = _broadcast_batch_param(facs, y.ndim, device=y.device, dtype=y.dtype, name="factor")
            return y * ft
        active = params["apply"]
        if not np.any(active):
            return y
        b = y.shape[0]
        c_ax = _resolve_channel_axis(y.ndim, self.channel_axis, self.time_axis, batched=True)
        c_len = 1 if c_ax is None else y.shape[c_ax]
        seed_t = device_param("seed", params["seed"], dtype=torch.int64, device=y.device)
        u = _stateless_uniform((b, c_len), seed_t, device=y.device, dtype=y.dtype)
        fac_t = self.scale[0] + u * (self.scale[1] - self.scale[0])
        act_t = device_param("apply", active, device=y.device, dtype=torch.bool).unsqueeze(1)
        fac_t = torch.where(act_t, fac_t, torch.ones_like(fac_t))
        shape = [1] * y.ndim
        shape[0] = b
        if c_ax is not None:
            shape[c_ax] = c_len
        return y * fac_t.view(*shape)

    def signature(self) -> tuple:
        return ("RandomScale", self.scale, self.p, self.per_channel)


@dataclass(frozen=True)
class ChannelMask(Op):
    """Mask contiguous channel spans (up to ``max_channels`` wide, ``num_masks`` times) with probability ``p``."""

    max_channels: int = 1
    num_masks: int = 1
    p: float = 0.5
    mask_value: float = field(default=0.0, kw_only=True)
    time_axis: int = field(default=0, kw_only=True)
    channel_axis: int | None = field(default=None, kw_only=True)
    source: str | tuple[str, ...] | None = field(default=None, kw_only=True)
    default_source = "series"
    modalities = ("series", "audio")
    target: str | tuple[str, ...] | None = field(default=None, kw_only=True)
    ndim = 1
    pointwise = True
    preserves_origin = True

    def __post_init__(self) -> None:
        self._validate_keys()
        if int(self.max_channels) < 0:
            raise ValueError(f"max_channels must be non-negative, got {self.max_channels}")
        if int(self.num_masks) <= 0:
            raise ValueError(f"num_masks must be positive, got {self.num_masks}")
        if not (0.0 <= float(self.p) <= 1.0):
            raise ValueError(f"p must be in [0, 1], got {self.p}")
        object.__setattr__(self, "max_channels", int(self.max_channels))
        object.__setattr__(self, "num_masks", int(self.num_masks))
        object.__setattr__(self, "p", float(self.p))
        object.__setattr__(self, "mask_value", float(self.mask_value))

    def _sample_shape(self, x: Any, *, key: str | None = None) -> np.ndarray:
        del key
        return _extract_1d_sample_shape(x, self.time_axis)

    def _batch_shapes(self, xs: Any, *, key: str | None = None) -> np.ndarray:
        del key
        return _extract_1d_batch_shapes(xs, self.time_axis)

    def draw(self, rng: np.random.Generator, shapes: np.ndarray) -> dict[str, np.ndarray]:
        n = len(shapes)
        return {
            "apply": rng.random(n) < self.p,
            "u_width": rng.random((n, self.num_masks)),
            "u_start": rng.random((n, self.num_masks)),
        }

    def _resolve_spans(self, u_width: np.ndarray, u_start: np.ndarray, c_len: int) -> tuple[np.ndarray, np.ndarray]:
        max_w = min(self.max_channels, c_len)
        if max_w <= 0:
            zeros = np.zeros_like(u_width, dtype=np.int64)
            return zeros, zeros
        widths = np.floor(u_width * max_w).astype(np.int64) + 1
        starts = np.floor(u_start * np.maximum(c_len - widths + 1, 1)).astype(np.int64)
        return starts, widths

    def apply(self, x, params, i, origin=None, *, key=None, interpolation=None):
        arr, _ = _unwrap_audio(x)
        t, was_np = _as_torch(arr)
        c_ax = _resolve_channel_axis(t.ndim, self.channel_axis, self.time_axis, batched=False)
        if c_ax is None or self.max_channels == 0:
            return _rewrap_audio(_restore_type(t, was_np), x)
        starts, widths = self._resolve_spans(params["u_width"][i], params["u_start"][i], t.shape[c_ax])
        out = _apply_band_mask(t, starts, widths, params["apply"][i], c_ax, self.mask_value)
        return _rewrap_audio(_restore_type(out, was_np), x)

    def apply_batch_tensor(self, xs, params, origins=None, *, key=None, interpolation=None):
        if not _is_torch_tensor(xs) or xs.shape[0] == 0:
            return super().apply_batch_tensor(xs, params, origins=origins, key=key, interpolation=interpolation)
        c_ax = _resolve_channel_axis(xs.ndim, self.channel_axis, self.time_axis, batched=True)
        if c_ax is None or self.max_channels == 0:
            return xs
        starts, widths = self._resolve_spans(params["u_width"], params["u_start"], xs.shape[c_ax])
        return _apply_band_mask(xs, starts, widths, params["apply"], c_ax, self.mask_value)

    def signature(self) -> tuple:
        return ("ChannelMask", self.max_channels, self.num_masks, self.p, self.mask_value)


@dataclass(frozen=True)
class PatchMask1D(Op):
    """Sparse 1D patch / block masking for time-series JEPA and MAE: keep ``S`` of the ``T / patch_size`` patches.

    A window ``(T, C)`` (``time_axis=0``) or ``(C, T)`` (``time_axis=-1``) is cut into ``G = T / patch_size``
    non-overlapping patches and ``S`` of them are kept, giving ``(S, C * patch_size)`` tokens in 1D ``PatchEmbed``
    ``(c, t)`` order (``(S, C, patch_size)`` with ``flatten=False``). Set ``mask_target`` to also write the kept patch
    indices ``(S,)`` int64 (``keep_idx``). The number kept comes from ``keep_ratio`` (a fraction of the patches) or
    ``num_keep``.

    ``block_size=b`` keeps contiguous runs of ``b`` patches (random block starts on the ``b``-aligned grid), the
    1D analogue of block masking; ``G`` must be divisible by ``b`` and ``S`` becomes a multiple of ``b``. The kept
    patch footprints propagate backward as sparse 1D ``Regions`` so chunked stores fetch only what is kept.
    """

    patch_size: int
    keep_ratio: float | None = 0.25
    num_keep: int | None = field(default=None, kw_only=True)
    block_size: int | None = field(default=None, kw_only=True)
    flatten: bool = field(default=True, kw_only=True)
    time_axis: int = field(default=0, kw_only=True)
    source: str | tuple[str, ...] | None = field(default=None, kw_only=True)
    default_source = "series"
    modalities = ("series",)
    target: str | tuple[str, ...] | None = field(default=None, kw_only=True)
    mask_target: str | None = field(default=None, kw_only=True)
    ndim = 1

    def __post_init__(self) -> None:
        self._validate_keys()
        if int(self.patch_size) <= 0:
            raise ValueError(f"patch_size must be positive, got {self.patch_size}")
        if self.num_keep is None and self.keep_ratio is None:
            raise ValueError("PatchMask1D requires either keep_ratio or num_keep")
        if self.keep_ratio is not None and not (0.0 < self.keep_ratio <= 1.0):
            raise ValueError(f"keep_ratio must be in (0, 1], got {self.keep_ratio}")
        if self.num_keep is not None and self.num_keep <= 0:
            raise ValueError(f"num_keep must be positive, got {self.num_keep}")
        if self.block_size is not None and int(self.block_size) <= 0:
            raise ValueError(f"block_size must be positive, got {self.block_size}")
        if self.num_keep is not None and self.block_size is not None and self.num_keep % int(self.block_size):
            raise ValueError(f"num_keep={self.num_keep} must be a multiple of block_size={self.block_size}")
        object.__setattr__(self, "patch_size", int(self.patch_size))
        if self.block_size is not None:
            object.__setattr__(self, "block_size", int(self.block_size))

    @property
    def extra_targets(self) -> tuple[str, ...]:
        return (self.mask_target,) if self.mask_target is not None else ()

    def _sample_shape(self, x: Any, *, key: str | None = None) -> np.ndarray:
        del key
        return _extract_1d_sample_shape(x, self.time_axis)

    def _batch_shapes(self, xs: Any, *, key: str | None = None) -> np.ndarray:
        del key
        return _extract_1d_batch_shapes(xs, self.time_axis)

    def _units(self, t_len: int) -> tuple[int, int, int]:
        """``(patches, block, kept_blocks)`` for a window of ``t_len`` samples."""
        if t_len % self.patch_size:
            raise ValueError(f"Window length {t_len} not divisible by patch_size {self.patch_size}")
        g = t_len // self.patch_size
        block = self.block_size or 1
        if g % block:
            raise ValueError(f"{g} patches not divisible by block_size {block}")
        units = g // block
        if self.num_keep is not None:
            keep = self.num_keep // block
            if keep > units:
                raise ValueError(f"num_keep={self.num_keep} exceeds total patches {g}")
        else:
            assert self.keep_ratio is not None
            keep = max(1, min(units, int(round(units * self.keep_ratio))))
        return g, block, keep

    def _sample_shape(self, x: Any, *, key: str | None = None) -> np.ndarray:
        del key
        return _extract_1d_sample_shape(x, self.time_axis)

    def _batch_shapes(self, xs: Any, *, key: str | None = None) -> np.ndarray:
        del key
        return _extract_1d_batch_shapes(xs, self.time_axis)

    def draw(self, rng: np.random.Generator, shapes: np.ndarray) -> dict[str, np.ndarray]:
        shapes = np.atleast_2d(np.asarray(shapes, dtype=np.int64))
        t_len = shapes[:, 0]
        if not np.all(t_len == t_len[0]):
            raise ValueError("PatchMask1D requires all samples in a batch to have the same window length")
        g, block, keep = self._units(int(t_len[0]))
        n, units = len(shapes), g // block
        if keep == units:
            sel = np.broadcast_to(np.arange(units, dtype=np.int64), (n, units)).copy()
        else:
            sel = np.argpartition(rng.random((n, units)), keep, axis=1)[:, :keep].astype(np.int64)
            sel.sort(axis=1)
        idx = (sel[:, :, None] * block + np.arange(block, dtype=np.int64)).reshape(n, keep * block)
        return {"patch_idx": idx}

    def out_shape(self, params: dict[str, Any], shapes: np.ndarray) -> np.ndarray:
        s = params["patch_idx"].shape[1]
        return np.broadcast_to(np.array([s, self.patch_size], dtype=np.int64), (len(shapes), 2)).copy()

    def regions(self, params: dict[str, Any], downstream: Regions, shapes: np.ndarray) -> Regions:
        idx = params["patch_idx"]
        n, s = idx.shape
        t0 = idx * self.patch_size
        boxes = np.stack([t0, t0 + self.patch_size], axis=-1).reshape(n * s, 2).astype(np.int64)
        offsets = np.arange(0, (n + 1) * s, s, dtype=np.int64)
        return Regions(boxes, offsets, kind="sparse_patches").clip(np.atleast_2d(np.asarray(shapes, dtype=np.int64)))

    def extra_outputs(self, params: dict[str, Any], i: int, x: Any) -> tuple[Any, ...]:
        if self.mask_target is None:
            return ()
        idx_i = params["patch_idx"][i]
        if hasattr(x, "device") and hasattr(x, "dtype"):
            import torch

            return (torch.as_tensor(idx_i, dtype=torch.int64, device=x.device),)
        return (idx_i.copy(),)

    def extra_outputs_batch(self, params: dict[str, Any], xs: Any) -> tuple[Any, ...]:
        if self.mask_target is None:
            return ()
        idx = params["patch_idx"]
        if _is_torch_tensor(xs):
            import torch

            return (torch.as_tensor(idx, dtype=torch.int64, device=xs.device),)
        return (idx.copy(),)

    def _tokens(self, xs, idx):
        """``(B, T, C)``-after-``movedim`` gather: batched windows ``(B, T[, C])`` -> kept tokens."""
        import torch

        b = xs.shape[0]
        t_ax = _resolve_time_axis(xs.ndim, self.time_axis, batched=True)
        x = xs.movedim(t_ax, 1)
        if x.ndim == 2:
            x = x.unsqueeze(-1)
        x = x.reshape(b, x.shape[1], -1)
        t, c = x.shape[1], x.shape[2]
        ps = self.patch_size
        if t % ps:
            raise ValueError(f"Window length {t} not divisible by patch_size {ps}")
        patches = x.reshape(b, t // ps, ps, c).permute(0, 1, 3, 2)
        idx_t = torch.as_tensor(idx, dtype=torch.long, device=xs.device)
        kept = torch.gather(patches, 1, idx_t[:, :, None, None].expand(b, idx_t.shape[1], c, ps))
        if self.flatten:
            return kept.reshape(b, idx_t.shape[1], c * ps)
        return kept

    def apply(self, x, params, i, origin=None, *, key=None, interpolation=None):
        arr, _ = _unwrap_audio(x)
        t, was_np = _as_torch(arr)
        idx = params["patch_idx"][i : i + 1]
        out = self._tokens(t[None], idx)[0]
        return _restore_type(out, was_np)

    def apply_batch_tensor(self, xs, params, origins=None, *, key=None, interpolation=None):
        if not _is_torch_tensor(xs) or xs.shape[0] == 0:
            return super().apply_batch_tensor(xs, params, origins=origins, key=key, interpolation=interpolation)
        return self._tokens(xs, params["patch_idx"])

    def signature(self) -> tuple:
        return ("PatchMask1D", self.patch_size, self.keep_ratio, self.num_keep, self.block_size, self.flatten)


__all__ = [
    "ChannelMask",
    "GaussianNoise",
    "InstanceNorm1D",
    "NanFill",
    "Pad1D",
    "PatchMask1D",
    "RandomCrop1D",
    "RandomScale",
]
