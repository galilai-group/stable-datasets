"""Axis-explicit 1D time-series transform ops with aligned per-step label slicing and 1D partial-read pushdown.

All ops follow the ``Op`` contract of :mod:`stable_datasets.transforms.ops.base`:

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
from .ops.base import CPU_BLOCK_BYTES, to_unit_float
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


_I32_GOLDEN = -1640531535  # 0x9E3779B1 as int32
_I32_M1 = -2048144789  # 0x85EBCA6B
_I32_M2 = -1028477387  # 0xC2B2AE35
_NOISE_SALT = 0x7F4A7C15
_INDEX_CACHE_MAX = 1 << 22


def _fmix32_(z):
    """MurmurHash3's 32-bit finalizer, in place on an int32 tensor (the same bits as :func:`_mix32`)."""
    z.bitwise_xor_((z >> 16).bitwise_and_(0xFFFF))
    z.mul_(_I32_M1)
    z.bitwise_xor_((z >> 13).bitwise_and_(0x7FFFF))
    z.mul_(_I32_M2)
    z.bitwise_xor_((z >> 16).bitwise_and_(0xFFFF))
    return z


def _hash_to_unit(h):
    """float32 ``(h + 0.5) / 2**32`` of the unsigned value whose bits are the int32 tensor ``h`` (consumes ``h``)."""
    import torch

    return h.to(torch.int64).bitwise_and_(_MASK32).to(torch.float32).add_(0.5).mul_(1.0 / 4294967296.0)


def _noise_index_products(half: int, device):
    """``(idx * 0x9E3779B1, (idx + half) * 0x85EBCA6B)`` as int32 for ``idx < half``: independent of the seed, so kept."""
    import torch

    key = (half, str(device))
    hit = _INDEX_PRODUCTS.get(key)
    if hit is None:
        idx = torch.arange(half, device=device, dtype=torch.int32)
        hit = (idx * _I32_GOLDEN, (idx + half) * _I32_M1)
        if half <= _INDEX_CACHE_MAX:
            if len(_INDEX_PRODUCTS) >= 8:
                _INDEX_PRODUCTS.pop(next(iter(_INDEX_PRODUCTS)))
            _INDEX_PRODUCTS[key] = hit
    return hit


_INDEX_PRODUCTS: dict[tuple[int, str], tuple[Any, Any]] = {}


def _seed_words(seeds, device):
    """The two int32 hash seeds of each noise seed: ``s & MASK32`` and ``(s + salt) & MASK32``."""
    import torch

    s = seeds.to(device=device, dtype=torch.int64)
    return (s & _MASK32).to(torch.int32), ((s + _NOISE_SALT) & _MASK32).to(torch.int32)


def _box_muller(k1, k2, out=(None, None)):
    """``(r cos(theta), r sin(theta))`` for the two hash words ``k1``, ``k2`` (consumed), written into ``out``."""
    import torch

    u1 = _hash_to_unit(_fmix32_(k1))
    theta = _hash_to_unit(_fmix32_(k2)).mul_(2.0 * math.pi)
    r = torch.log(u1).mul_(-2.0).sqrt_()
    cos, sin = torch.cos(theta, out=out[0]), torch.sin(theta, out=out[1])
    return cos.mul_(r), sin.mul_(r)


def _stateless_randn(shape: tuple[int, ...], seeds, *, device, dtype):
    """Deterministic standard normal tensor (Box-Muller over Murmur3 hash) with CPU/GPU/compile parity.

    Element ``j`` of a sample of ``N`` elements is ``r(j mod h) * cos(theta(j mod h))`` for ``j < h = ceil(N / 2)`` and
    ``r * sin(theta)`` of the same pair above it, with ``r`` and ``theta`` from the hashes of ``(seed, j mod h)``.
    """
    import torch

    scalar = seeds.ndim == 0
    if scalar:
        shape, seeds = (1, *shape), seeds.reshape(1)
    b, per_sample = shape[0], math.prod(shape[1:])
    if b == 0 or per_sample == 0:
        return torch.empty(shape[1:] if scalar else shape, device=device, dtype=dtype)
    half = (per_sample + 1) // 2
    c1, c2 = _noise_index_products(half, device)
    s1, s2 = _seed_words(seeds, device)
    z = torch.empty(b, 2 * half, device=device, dtype=torch.float32)
    _box_muller(s1.unsqueeze(1) ^ c1, s2.unsqueeze(1) ^ c2, (z[:, :half], z[:, half:]))
    return z[:, :per_sample].reshape(shape[1:] if scalar else shape).to(dtype=dtype)


def _stateless_randn_at(flat_index, per_sample: int, seeds, *, dtype):
    """:func:`_stateless_randn` of samples of ``per_sample`` elements, evaluated only at ``flat_index`` ``(B, K)`` (positions
    within each sample); the same values as the dense tensor, without generating the elements in between."""
    import torch

    device = flat_index.device
    half = (per_sample + 1) // 2
    k = flat_index.to(torch.int64) % half
    s1, s2 = _seed_words(seeds, device)
    k1 = s1.unsqueeze(1) ^ (k.to(torch.int32) * _I32_GOLDEN)
    k2 = s2.unsqueeze(1) ^ ((k + half).to(torch.int32) * _I32_M1)
    cos, sin = _box_muller(k1, k2)
    return torch.where(flat_index >= half, sin, cos).to(dtype=dtype)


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


def window_in_range(starts: np.ndarray, t_len: int, length: int) -> bool:
    """Whether one gather serves every window: all starts are 0 for a signal shorter than ``length`` (the whole batch
    is padded), else every window lies inside the signal."""
    if t_len < length:
        return bool(np.all(starts == 0))
    return not (np.any(starts < 0) or np.any(starts + length > t_len))


def window_batch(xs, starts_t, length: int, t_ax: int, pad_side: str, pad_mode: str, pad_value: float | int):
    """``length``-step windows of a batch along ``t_ax``, one start per sample (a signal shorter than ``length`` is
    padded on ``pad_side`` instead). The kernel of :class:`RandomCrop1D` and ``TokenWindow``; the caller checked
    :func:`window_in_range`."""
    import torch

    t_len = xs.shape[t_ax]
    if t_len < length:
        pad_amt = length - t_len
        pl, pr = (pad_amt, 0) if pad_side == "left" else (0, pad_amt)
        return _pad_1d_tensor(xs, pl, pr, t_ax, pad_mode, pad_value)
    offs = torch.arange(length, dtype=torch.long, device=xs.device)
    idx = starts_t.unsqueeze(1) + offs.unsqueeze(0)  # (B, length)
    view_shape = [1] * xs.ndim
    view_shape[0] = xs.shape[0]
    view_shape[t_ax] = length
    expand_shape = list(xs.shape)
    expand_shape[t_ax] = length
    return torch.gather(xs, dim=t_ax, index=idx.view(*view_shape).expand(*expand_shape))


class _Window1D:
    """What :class:`RandomCrop1D` and ``TokenWindow`` share: per-key time axis and pad value, the window's output
    shape, the backward ``Regions`` shift, and the single-sample and batched window. A subclass supplies ``length``,
    ``_time_axes``, ``_pad_values`` and ``draw``; ``pad_side`` / ``pad_mode`` default to a right-side constant pad."""

    pad_side = "right"
    pad_mode = "constant"

    def _time_axis_for(self, key: str | None = None) -> int:
        return _lookup_per_key(self.sources, self._time_axes, key)

    def _pad_value_for(self, key: str | None = None) -> float | int:
        return _lookup_per_key(self.sources, self._pad_values, key)

    def _sample_shape(self, x: Any, *, key: str | None = None) -> np.ndarray:
        return _extract_1d_sample_shape(x, self._time_axis_for(key))

    def _batch_shapes(self, xs: Any, *, key: str | None = None) -> np.ndarray:
        return _extract_1d_batch_shapes(xs, self._time_axis_for(key))

    def out_shape(self, params: dict[str, Any], shapes: np.ndarray) -> np.ndarray:
        out = np.atleast_2d(np.asarray(shapes, dtype=np.int64)).copy()
        t_col = self._time_axes[0] % out.shape[1]
        out[:, t_col] = self.length
        return out

    def regions(self, params: dict[str, Any], downstream: Regions, shapes: np.ndarray) -> Regions:
        shapes = np.atleast_2d(np.asarray(shapes, dtype=np.int64))
        nd = shapes.shape[1]
        t_col = self._time_axes[0] % nd
        shift = params["start"].copy()
        if self.pad_side == "left":
            shift = shift - np.maximum(self.length - shapes[:, t_col], 0)
        origins = np.zeros((len(shapes), nd), dtype=np.int64)
        origins[:, t_col] = shift
        if downstream.ndim != nd:  # downstream changed rank (e.g. a spectrogram): cover the whole window
            downstream = Regions.full(self.out_shape(params, shapes))
        return downstream.translate(origins).clip(shapes)

    def _apply_window(self, x, params, i, origin, key):
        t, was_np = _as_torch(x)
        t_axis_cfg = self._time_axis_for(key)
        if origin is not None:
            orig_arr = np.asarray(origin, dtype=np.int64)
            nd = len(orig_arr)
            t_col = t_axis_cfg % nd
            t_ax = t.ndim - nd + t_col
            start = max(0, int(params["start"][i]) - int(orig_arr[t_col]))
        else:
            t_ax = _resolve_time_axis(t.ndim, t_axis_cfg, batched=False)
            start = min(int(params["start"][i]), max(0, int(t.shape[t_ax]) - self.length))
        out = t.narrow(t_ax, start, max(min(start + self.length, t.shape[t_ax]) - start, 0))
        pad_amt = self.length - out.shape[t_ax]
        if pad_amt > 0:
            pl, pr = (pad_amt, 0) if self.pad_side == "left" else (0, pad_amt)
            out = _pad_1d_tensor(out, pl, pr, t_ax, self.pad_mode, self._pad_value_for(key))
        return _restore_type(out, was_np)

    def apply_batch_tensor(self, xs, params, origins=None, *, key=None, interpolation=None):
        fallback = super().apply_batch_tensor
        if not _is_torch_tensor(xs) or xs.shape[0] == 0:
            return fallback(xs, params, origins=origins, key=key, interpolation=interpolation)
        import torch

        t_axis_cfg = self._time_axis_for(key)
        t_ax = _resolve_time_axis(xs.ndim, t_axis_cfg, batched=True)
        starts = params["start"].astype(np.int64, copy=True)
        if origins is not None:
            orig_arr = np.atleast_2d(np.asarray(origins, dtype=np.int64))
            starts = starts - orig_arr[:, t_axis_cfg % orig_arr.shape[1]]
        if not window_in_range(starts, xs.shape[t_ax], self.length):
            return fallback(xs, params, origins=origins, key=key, interpolation=interpolation)
        starts_t = torch.as_tensor(starts, dtype=torch.long, device=xs.device)
        return window_batch(xs, starts_t, self.length, t_ax, self.pad_side, self.pad_mode, self._pad_value_for(key))


@dataclass(frozen=True)
class RandomCrop1D(_Window1D, Op):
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

    def draw(self, rng: np.random.Generator, shapes: np.ndarray) -> dict[str, np.ndarray]:
        shapes = np.atleast_2d(np.asarray(shapes, dtype=np.int64))
        t_col = self._time_axes[0] % shapes.shape[1]
        room = np.maximum(shapes[:, t_col] - self.length, 0)
        start = np.floor(rng.random(len(shapes)) * (room + 1)).astype(np.int64)
        return {"start": start}

    def apply(self, x, params, i, origin=None, *, key=None, interpolation=None):
        arr, _ = _unwrap_audio(x)
        return _rewrap_audio(self._apply_window(arr, params, i, origin, key), x)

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

    def device_arrays(self, params: Any) -> dict[str, np.ndarray]:
        pairs = (("weight", self.weight), ("bias", self.bias))
        return {name: np.atleast_1d(np.asarray(v, np.float32)) for name, v in pairs if v is not None}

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
    """Additive Gaussian noise of standard deviation ``std`` (fixed, or drawn uniformly from a ``(min, max)`` range)
    plus ``mean``, on a fraction ``p`` of the samples, optionally clipped to ``[0, 1]``.

    By default a 1D series or audio op (``time_axis`` names the time axis and the op reads ``"series"``). With
    ``time_axis=None`` it is pointwise noise for images and volumes: it reads ``"image"``, and ``uint8`` pixels are
    scaled to ``[0, 1]`` first so ``std`` is a fraction of the full range on every dtype
    (``torchvision.transforms.v2.GaussianNoise(mean, sigma, clip)`` is
    ``GaussianNoise(sigma, mean=mean, clip=clip, time_axis=None)``).

    Uses pre-drawn per-sample seeds and a stateless Box-Muller generator so single-sample, batched, CPU,
    CUDA, JAX and ``torch.compile`` fast paths produce identical outputs for the same drawn ``params``. Only the
    zero-mean, unclipped series form takes the fused 1D kernels.
    """

    std: float | tuple[float, float] = 0.05
    p: float = 1.0
    mean: float = field(default=0.0, kw_only=True)
    clip: bool = field(default=False, kw_only=True)
    time_axis: int | None = field(default=0, kw_only=True)
    source: str | tuple[str, ...] | None = field(default=None, kw_only=True)
    target: str | tuple[str, ...] | None = field(default=None, kw_only=True)
    ndim = 1
    pointwise = True
    preserves_origin = True
    block_bytes = CPU_BLOCK_BYTES

    @property
    def default_source(self) -> str:
        return "series" if self.time_axis is not None else "image"

    @property
    def modalities(self) -> tuple[str, ...]:
        return ("series", "audio") if self.time_axis is not None else ("image", "volume")

    @property
    def fusable_1d(self) -> bool:
        """Whether the fused series / audio kernels (zero-mean, unclipped, with a time axis) can run this op."""
        return self.time_axis is not None and self.mean == 0.0 and not self.clip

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
        object.__setattr__(self, "mean", float(self.mean))
        object.__setattr__(self, "clip", bool(self.clip))

    def _sample_shape(self, x: Any, *, key: str | None = None) -> np.ndarray:
        del key
        if self.time_axis is None:
            return np.zeros((1, 1), dtype=np.int64)
        return _extract_1d_sample_shape(x, self.time_axis)

    def _batch_shapes(self, xs: Any, *, key: str | None = None) -> np.ndarray:
        del key
        if self.time_axis is None:
            return np.zeros((len(xs), 1), dtype=np.int64)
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
        params = {"std": sigma, "seed": seeds}
        if self.mean != 0.0:
            params["mean"] = np.where(on, self.mean, 0.0).astype(np.float32)
        return params

    def _float(self, x):
        return to_unit_float(x) if self.time_axis is None else (x if x.is_floating_point() else x.float())

    def _finish(self, y, noisy, stds, means, *, batched: bool):
        """``noisy`` with the clip applied to the samples the noise touched (``y`` for the rest)."""
        if not self.clip:
            return noisy
        import torch

        active = (stds != 0.0) | (False if means is None else means != 0.0)
        if not batched:
            return noisy.clamp(0, 1) if active else y
        if active.all():
            return noisy.clamp_(0, 1)
        mask = _broadcast_batch_param(active, y.ndim, device=y.device, dtype=torch.bool)
        return torch.where(mask, noisy.clamp_(0, 1), y)

    def apply(self, x, params, i, origin=None, *, key=None, interpolation=None):
        import torch

        arr, _ = _unwrap_audio(x)
        t, was_np = _as_torch(arr)
        sig = float(params["std"][i])
        mu = float(params["mean"][i]) if "mean" in params else 0.0
        y = self._float(t)
        if sig == 0.0 and mu == 0.0:
            return _rewrap_audio(_restore_type(y, was_np), x)
        seed_t = torch.tensor(int(params["seed"][i]), dtype=torch.int64, device=y.device)
        noise = _stateless_randn(tuple(y.shape), seed_t, device=y.device, dtype=y.dtype)
        noisy = self._finish(y, y + noise * sig + mu, sig, mu, batched=False)
        return _rewrap_audio(_restore_type(noisy, was_np), x)

    def apply_batch_tensor(self, xs, params, origins=None, *, key=None, interpolation=None):
        if not _is_torch_tensor(xs) or xs.shape[0] == 0:
            return super().apply_batch_tensor(xs, params, origins=origins, key=key, interpolation=interpolation)
        if self.time_axis is None:
            from .ops import _pixel

            return _pixel.blocked(xs, params, self._noisy_batch, self.block_bytes)
        return self._noisy_batch(xs, params)

    def _noisy_batch(self, xs, params):
        import torch

        stds, means = params["std"], params.get("mean")
        if not np.any(stds != 0.0) and (means is None or not np.any(means != 0.0)):
            return self._float(xs)
        dev = xs.device
        seed_t = device_param("seed", params["seed"], dtype=torch.int64, device=dev)
        from .kernels import image_triton

        if image_triton.usable(xs):
            return image_triton.gaussian_noise(
                xs,
                seed_t,
                device_param("std", stds, dtype=torch.float32, device=dev),
                None if means is None else device_param("mean", means, dtype=torch.float32, device=dev),
                self.clip,
                self.time_axis is None,
            )
        y = self._float(xs)
        noisy = _stateless_randn(tuple(y.shape), seed_t, device=y.device, dtype=y.dtype)
        noisy.mul_(_broadcast_batch_param(stds, y.ndim, device=y.device, dtype=y.dtype, name="std")).add_(y)
        if means is not None:
            noisy.add_(_broadcast_batch_param(means, y.ndim, device=y.device, dtype=y.dtype, name="mean"))
        return self._finish(y, noisy, stds, means, batched=True)

    def apply_batch_jax(self, xs, params):
        from .kernels.jax.augment import gaussian_noise

        return gaussian_noise(xs, params["std"], params.get("mean"), params["seed"], self.clip, self.time_axis is None)

    def signature(self) -> tuple:
        return ("GaussianNoise", self.std, self.p, self.mean, self.clip, self.time_axis)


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


__all__ = [
    "ChannelMask",
    "GaussianNoise",
    "InstanceNorm1D",
    "NanFill",
    "Pad1D",
    "RandomCrop1D",
    "RandomScale",
]
