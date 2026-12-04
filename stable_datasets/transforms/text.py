"""Text and 1D token sequence transform ops with 1D partial-read pushdown, packing, and MLM/span masking.

All ops follow the plain-dict ``Op`` contract of :mod:`stable_datasets.transforms.ops.base` (``source``/``target``,
shared list keys, single-sample ``__call__``, batched ``apply_batch``, and integer-slot compilation):

- :class:`Tokenize`: callable / HuggingFace-style tokenizer wrapper (a Python boundary: reported as a fusion break).
- :class:`TruncatePad1D`: deterministic 1D truncate + left/right pad with 1D ``Regions`` pushdown and optional
  ``attention_mask``.
- :class:`TokenWindow`: random or deterministic (``"start"`` / ``"center"`` / ``"end"``) 1D window slice with
  1D ``Regions`` partial-read pushdown so ``TokenWindow(length=2048)`` reads only overlapping 1D chunks.
- :class:`PackSequences`: document/stream packing with ``eos_token_id`` separators and FlashAttention /
  FlexAttention metadata (``doc_ids``, ``position_ids``, ``cu_seqlens``, ``attention_mask``).
- :class:`TokenMask`: BERT-style independent MLM token masking (configurable ``mask_ratio``, ``mask_token_id``,
  80/10/10 replace rule, ``labels`` with ``ignore_index=-100``).
- :class:`SpanMask`: T5/UL2/SpanBERT-style contiguous span masking with exact stationary ``mask_ratio`` and
  ``mean_span_length``, vectorized via ``torch.cummax`` on CPU or GPU.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ._paths import get_path, set_path
from .ops import Op, _is_torch_tensor, device_param
from .regions import Regions
from .timeseries import (
    _as_torch,
    _extract_1d_batch_shapes,
    _extract_1d_sample_shape,
    _lookup_per_key,
    _normalize_per_key_int,
    _normalize_per_key_scalar,
    _pad_1d_tensor,
    _resolve_time_axis,
    _restore_type,
    _stateless_uniform,
)


_VALID_SIDES = ("right", "left")
_VALID_WINDOW_MODES = ("random", "start", "center", "end")
_TORCH_INT_DTYPES = ("int64", "int32", "int16", "uint16", "uint32", "uint8")


def _torch_dtype_from_name(name: str):
    import torch

    mapping = {
        "int64": torch.int64,
        "int32": torch.int32,
        "int16": torch.int16,
        "uint16": torch.uint16,
        "uint32": torch.uint32,
        "uint8": torch.uint8,
    }
    if name not in mapping:
        raise ValueError(f"Unsupported token dtype {name!r}; expected one of {_TORCH_INT_DTYPES}")
    return mapping[name]


def _normalize_replace_probs(
    replace_probs: tuple[float, float, float] | None,
    vocab_size: int | None,
) -> tuple[float, float, float]:
    if replace_probs is None:
        return (0.8, 0.1, 0.1) if vocab_size is not None else (1.0, 0.0, 0.0)
    if len(replace_probs) != 3:
        raise ValueError(f"replace_probs must be a 3-tuple (p_mask, p_random, p_keep), got {replace_probs!r}")
    probs = tuple(float(p) for p in replace_probs)
    if any(p < 0.0 for p in probs):
        raise ValueError(f"replace_probs entries must be non-negative, got {probs!r}")
    total = sum(probs)
    if not math.isclose(total, 1.0, rel_tol=1e-4, abs_tol=1e-4):
        raise ValueError(f"replace_probs must sum to 1.0, got {probs!r} (sum={total})")
    probs = tuple(p / total for p in probs)
    if probs[1] > 0.0 and vocab_size is None:
        raise ValueError("vocab_size is required when replace_probs[1] (random replacement prob) > 0")
    return probs


def _solve_span_params(mask_ratio: float, mean_span_length: float, max_span_length: int | None) -> tuple[float, float]:
    """Solve exact stationary ``(p_start, q_geom)`` for the vectorized ``cummax`` geometric-span process.

    In stationarity, ``P(M_t = 0, M_{t+1} = 1) = (1 - r) * p_start``, so setting ``p_start = r / ((1 - r) * mu)``
    yields exact mean contiguous run length ``mu``; bisecting ``q_geom`` matches exact marginal density ``r``.
    """
    if mask_ratio <= 0.0:
        return 0.0, 1.0
    if mask_ratio >= 1.0:
        return 1.0, 1e-6
    p_start = mask_ratio / ((1.0 - mask_ratio) * mean_span_length)
    if p_start >= mask_ratio:
        return mask_ratio, 1.0

    target = 1.0 - mask_ratio
    max_d = 10000 if max_span_length is None else int(max_span_length)
    lo, hi = 1e-6, 1.0
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        prod = 1.0
        term = p_start
        for _ in range(max_d):
            prod *= 1.0 - term
            term *= 1.0 - mid
            if term < 1e-12:
                break
        if prod < target:
            lo = mid
        else:
            hi = mid
    return p_start, 0.5 * (lo + hi)


def _make_attention_mask(
    valid_len: int,
    length: int,
    pad_side: str,
    *,
    lead_shape: tuple[int, ...] = (),
    device=None,
):
    import torch

    v = max(0, min(int(valid_len), int(length)))
    if pad_side == "right":
        m = torch.arange(length, device=device, dtype=torch.int64) < v
    else:
        m = torch.arange(length, device=device, dtype=torch.int64) >= (length - v)
    if lead_shape:
        m = m.view(*([1] * len(lead_shape)), length).expand(*lead_shape, length).clone()
    return m


def _make_attention_mask_batch(
    valid_lens: np.ndarray,
    length: int,
    pad_side: str,
    *,
    lead_mid: tuple[int, ...] = (),
    device=None,
):
    import torch

    b = len(valid_lens)
    vl = torch.as_tensor(np.clip(valid_lens, 0, length), dtype=torch.int64, device=device).unsqueeze(1)
    pos = torch.arange(length, device=device, dtype=torch.int64).unsqueeze(0)
    m = (pos < vl) if pad_side == "right" else (pos >= (length - vl))
    if lead_mid:
        m = m.view(b, *([1] * len(lead_mid)), length).expand(b, *lead_mid, length).clone()
    return m


def _eligible_token_mask(tokens_i64, special_ids: tuple[int, ...]):
    import torch

    eligible = torch.ones_like(tokens_i64, dtype=torch.bool)
    for sid in special_ids:
        eligible = eligible & (tokens_i64 != sid)
    return eligible


def _apply_replacement_rule(
    tokens,
    tokens_i64,
    selected,
    seeds,
    *,
    mask_token_id: int,
    vocab_size: int | None,
    replace_probs: tuple[float, float, float],
    ignore_index: int,
):
    """Apply BERT 80/10/10 (or custom) replacement rule deterministically from ``seeds``."""
    import torch

    p_mask, p_rand, _p_keep = replace_probs
    out_dtype = tokens.dtype
    labels = torch.where(selected, tokens_i64, torch.full_like(tokens_i64, ignore_index))

    if p_mask >= 1.0:
        mask_fill = torch.full_like(tokens, mask_token_id, dtype=out_dtype)
        masked_tokens = torch.where(selected, mask_fill, tokens)
        return masked_tokens, labels

    rule_seeds = seeds ^ 0x243F6A88
    u_rule = _stateless_uniform(tuple(tokens.shape), rule_seeds, device=tokens.device, dtype=torch.float32)
    do_mask = selected & (u_rule < p_mask)
    mask_fill = torch.full_like(tokens, mask_token_id, dtype=out_dtype)
    masked_tokens = torch.where(do_mask, mask_fill, tokens)

    if p_rand > 0.0:
        assert vocab_size is not None
        do_rand = selected & (u_rule >= p_mask) & (u_rule < (p_mask + p_rand))
        tok_seeds = seeds ^ 0x85A308D3
        u_tok = _stateless_uniform(tuple(tokens.shape), tok_seeds, device=tokens.device, dtype=torch.float32)
        rand_tok = torch.floor(u_tok * float(vocab_size)).to(torch.int64).clamp(0, vocab_size - 1)
        masked_tokens = torch.where(do_rand, rand_tok.to(dtype=out_dtype), masked_tokens)

    return masked_tokens, labels


def _token_mask_core(
    tokens,
    seeds,
    *,
    mask_ratio: float,
    mask_token_id: int,
    vocab_size: int | None,
    replace_probs: tuple[float, float, float],
    ignore_index: int,
    special_ids: tuple[int, ...],
):
    import torch

    tokens_i64 = tokens.to(torch.int64)
    eligible = _eligible_token_mask(tokens_i64, special_ids)
    if mask_ratio <= 0.0 or tokens.numel() == 0:
        selected = torch.zeros_like(eligible)
    elif mask_ratio >= 1.0:
        selected = eligible
    else:
        u_sel = _stateless_uniform(tuple(tokens.shape), seeds, device=tokens.device, dtype=torch.float32)
        selected = eligible & (u_sel < mask_ratio)

    masked_tokens, labels = _apply_replacement_rule(
        tokens,
        tokens_i64,
        selected,
        seeds,
        mask_token_id=mask_token_id,
        vocab_size=vocab_size,
        replace_probs=replace_probs,
        ignore_index=ignore_index,
    )
    return masked_tokens, labels, selected


def _span_mask_core(
    tokens,
    seeds,
    *,
    p_start: float,
    q_geom: float,
    max_span_length: int | None,
    mask_ratio: float,
    mask_token_id: int,
    vocab_size: int | None,
    replace_probs: tuple[float, float, float],
    ignore_index: int,
    special_ids: tuple[int, ...],
    seq_axis: int,
):
    import torch

    tokens_i64 = tokens.to(torch.int64)
    eligible = _eligible_token_mask(tokens_i64, special_ids)
    ax = seq_axis % tokens.ndim
    seq_len = tokens.shape[ax]

    if mask_ratio <= 0.0 or seq_len == 0 or tokens.numel() == 0:
        selected = torch.zeros_like(eligible)
    elif mask_ratio >= 1.0:
        selected = eligible
    else:
        t_moved = eligible.movedim(ax, -1)
        shape_m = tuple(t_moved.shape)
        u_start = _stateless_uniform(shape_m, seeds, device=tokens.device, dtype=torch.float32)
        starts = (u_start < p_start) & t_moved
        if q_geom >= 1.0:
            lens = torch.ones(shape_m, dtype=torch.int64, device=tokens.device)
        else:
            len_seeds = seeds ^ 0x13198A2E
            u_len = _stateless_uniform(shape_m, len_seeds, device=tokens.device, dtype=torch.float32).clamp(
                1e-7, 1.0 - 1e-7
            )
            lens = 1 + torch.floor(torch.log(u_len) / math.log(1.0 - q_geom)).to(torch.int64)
            if max_span_length is not None:
                lens = lens.clamp(max=max_span_length)
        pos = torch.arange(seq_len, device=tokens.device, dtype=torch.int64).view(*([1] * (len(shape_m) - 1)), seq_len)
        ends = torch.where(starts, pos + lens, torch.full_like(lens, -1))
        covered = torch.cummax(ends, dim=-1).values > pos
        selected = (covered & t_moved).movedim(-1, ax)

    masked_tokens, labels = _apply_replacement_rule(
        tokens,
        tokens_i64,
        selected,
        seeds,
        mask_token_id=mask_token_id,
        vocab_size=vocab_size,
        replace_probs=replace_probs,
        ignore_index=ignore_index,
    )
    return masked_tokens, labels, selected


def causal_doc_mask(doc_ids):
    """Build a ``(..., L, L)`` boolean causal document-boundary attention mask from ``doc_ids``.

    Position ``q`` may attend to key ``k`` iff ``k <= q``, ``doc_ids[q] >= 0``, and
    ``doc_ids[q] == doc_ids[k]`` (zero cross-document and zero padding attention leaks).
    """
    import torch

    t, was_np = _as_torch(doc_ids)
    seq_len = t.shape[-1]
    q = torch.arange(seq_len, device=t.device).unsqueeze(-1)
    k = torch.arange(seq_len, device=t.device).unsqueeze(-2)
    causal = k <= q
    same_doc = t.unsqueeze(-1) == t.unsqueeze(-2)
    valid_q = t.unsqueeze(-1) >= 0
    mask = causal & same_doc & valid_q
    return _restore_type(mask, was_np)


class Tokenize(Op):
    """Clean wrapper around any callable or HuggingFace-style tokenizer.

    Accepts either:

    - a plain callable ``fn(text) -> Sequence[int] | np.ndarray | torch.Tensor``, or
    - a HuggingFace-style tokenizer object (callable returning ``{"input_ids": ...}`` or providing ``.encode``).

    Tokenization is an intentional CPU/Python boundary, so it never emits a ``FusionBreakWarning``.
    """

    ndim = 1
    cpu_only = True
    default_source = "text"
    modalities = ("text",)

    def __init__(
        self,
        tokenizer: Any,
        *,
        max_length: int | None = None,
        truncation: bool = True,
        add_bos: bool = False,
        add_eos: bool = False,
        bos_token_id: int | None = None,
        eos_token_id: int | None = None,
        dtype: str = "int64",
        source: str | Sequence[str] | None = None,
        target: str | Sequence[str] | None = None,
        name: str | None = None,
    ):
        if not callable(tokenizer) and not hasattr(tokenizer, "encode"):
            raise TypeError(f"Tokenize expects a callable or tokenizer with .encode(), got {type(tokenizer).__name__}")
        if max_length is not None and int(max_length) <= 0:
            raise ValueError(f"max_length must be positive, got {max_length}")
        _torch_dtype_from_name(dtype)

        resolved_bos = bos_token_id if bos_token_id is not None else getattr(tokenizer, "bos_token_id", None)
        resolved_eos = eos_token_id if eos_token_id is not None else getattr(tokenizer, "eos_token_id", None)
        if add_bos and resolved_bos is None:
            raise ValueError("add_bos=True requires bos_token_id or tokenizer.bos_token_id")
        if add_eos and resolved_eos is None:
            raise ValueError("add_eos=True requires eos_token_id or tokenizer.eos_token_id")

        self.tokenizer = tokenizer
        self.max_length = None if max_length is None else int(max_length)
        self.truncation = bool(truncation)
        self.add_bos = bool(add_bos)
        self.add_eos = bool(add_eos)
        self.bos_token_id = None if resolved_bos is None else int(resolved_bos)
        self.eos_token_id = None if resolved_eos is None else int(resolved_eos)
        self.dtype = str(dtype)
        self.name = name or getattr(tokenizer, "__name__", type(tokenizer).__name__)
        self.source = source  # type: ignore[assignment]
        self.target = target  # type: ignore[assignment]
        self._validate_keys()

    def _sample_shape(self, x: Any, *, key: str | None = None) -> np.ndarray:
        del key
        if x is None:
            return np.zeros((1, 1), dtype=np.int64)
        if isinstance(x, str):
            return np.array([[len(x)]], dtype=np.int64)
        if hasattr(x, "__len__"):
            return np.array([[len(x)]], dtype=np.int64)
        return np.ones((1, 1), dtype=np.int64)

    def _batch_shapes(self, xs: Any, *, key: str | None = None) -> np.ndarray:
        if isinstance(xs, (list, tuple)):
            return (
                np.concatenate([self._sample_shape(v, key=key) for v in xs], axis=0)
                if xs
                else np.zeros((0, 1), dtype=np.int64)
            )
        return self._sample_shape(xs, key=key)

    def _call_tokenizer(self, text: Any) -> list[int]:
        if callable(self.tokenizer):
            raw = self.tokenizer(text)
        else:
            raw = self.tokenizer.encode(text)
        if isinstance(raw, Mapping) and "input_ids" in raw:
            raw = raw["input_ids"]
        if hasattr(raw, "detach") and hasattr(raw, "cpu"):
            raw = raw.detach().cpu().tolist()
        elif isinstance(raw, np.ndarray):
            raw = raw.tolist()
        else:
            raw = list(raw)
        # Squeeze HF batch-of-1 output [[1, 2, 3]] -> [1, 2, 3].
        if len(raw) == 1 and isinstance(raw[0], (list, tuple)):
            raw = list(raw[0])
        return [int(tok) for tok in raw]

    def apply(self, x, params, i, origin=None, *, key=None, interpolation=None):
        del params, i, origin, key, interpolation
        import torch

        ids = self._call_tokenizer(x)
        if self.max_length is not None:
            reserve = int(self.add_bos) + int(self.add_eos)
            body_limit = max(0, self.max_length - reserve)
            if len(ids) > body_limit:
                if self.truncation:
                    ids = ids[:body_limit]
                else:
                    raise ValueError(
                        f"Tokenized length {len(ids) + reserve} exceeds max_length={self.max_length} "
                        f"with truncation=False"
                    )
        if self.add_bos:
            assert self.bos_token_id is not None
            ids = [self.bos_token_id, *ids]
        if self.add_eos:
            assert self.eos_token_id is not None
            ids = [*ids, self.eos_token_id]
        return torch.tensor(ids, dtype=_torch_dtype_from_name(self.dtype))

    def apply_batch_tensor(self, xs, params, origins=None, *, key=None, interpolation=None):
        import torch

        items = [self.apply(v, params, i, key=key) for i, v in enumerate(xs)]
        if not items:
            return items
        shapes = {tuple(it.shape) for it in items}
        if len(shapes) == 1:
            return torch.stack(items, dim=0)
        return items

    def signature(self) -> tuple:
        return (
            "Tokenize",
            self.name,
            self.max_length,
            self.truncation,
            self.add_bos,
            self.add_eos,
            self.dtype,
        )

    def __repr__(self) -> str:
        return (
            f"Tokenize({self.name!r}, max_length={self.max_length!r}, source={self.source!r}, target={self.target!r})"
        )


@dataclass(frozen=True)
class TruncatePad1D(Op):
    """Deterministic 1D truncate-and-pad to fixed ``length`` with 1D ``Regions`` pushdown.

    Supports shared list keys (e.g. ``source=["tokens", "loss_mask"]`` with per-key ``pad_value``),
    left/right truncation and padding, and optional boolean ``attention_mask_target``.
    """

    length: int
    pad_value: int | float | Mapping[str, int | float] | Sequence[int | float] = field(default=0, kw_only=True)
    pad_side: str = field(default="right", kw_only=True)
    truncate_side: str = field(default="right", kw_only=True)
    time_axis: int | Mapping[str, int] | Sequence[int] = field(default=-1, kw_only=True)
    attention_mask_target: str | None = field(default=None, kw_only=True)
    source: str | tuple[str, ...] | None = field(default=None, kw_only=True)
    default_source = "tokens"
    modalities = ("tokens",)
    target: str | tuple[str, ...] | None = field(default=None, kw_only=True)
    ndim = 1
    crops = True

    def __post_init__(self) -> None:
        self._validate_keys()
        if int(self.length) <= 0:
            raise ValueError(f"length must be positive, got {self.length}")
        if self.pad_side not in _VALID_SIDES:
            raise ValueError(f"pad_side must be one of {_VALID_SIDES}, got {self.pad_side!r}")
        if self.truncate_side not in _VALID_SIDES:
            raise ValueError(f"truncate_side must be one of {_VALID_SIDES}, got {self.truncate_side!r}")
        object.__setattr__(self, "length", int(self.length))
        object.__setattr__(self, "_time_axes", _normalize_per_key_int(self.time_axis, self.sources, default=-1))
        object.__setattr__(
            self,
            "_pad_values",
            _normalize_per_key_scalar(self.pad_value, self.sources, default=0, name="pad_value"),
        )

    @property
    def extra_targets(self) -> tuple[str, ...]:
        return (self.attention_mask_target,) if self.attention_mask_target is not None else ()

    def _time_axis_for(self, key: str | None = None) -> int:
        return _lookup_per_key(self.sources, self._time_axes, key)

    def _pad_value_for(self, key: str | None = None) -> int | float:
        return _lookup_per_key(self.sources, self._pad_values, key)

    def _sample_shape(self, x: Any, *, key: str | None = None) -> np.ndarray:
        return _extract_1d_sample_shape(x, self._time_axis_for(key))

    def _batch_shapes(self, xs: Any, *, key: str | None = None) -> np.ndarray:
        return _extract_1d_batch_shapes(xs, self._time_axis_for(key))

    def draw(self, rng: np.random.Generator, shapes: np.ndarray) -> dict[str, np.ndarray]:
        del rng
        shapes = np.atleast_2d(np.asarray(shapes, dtype=np.int64))
        t_col = self._time_axes[0] % shapes.shape[1]
        t_len = shapes[:, t_col]
        if self.truncate_side == "right":
            start = np.zeros(len(shapes), dtype=np.int64)
        else:
            start = np.maximum(t_len - self.length, 0).astype(np.int64)
        valid_len = np.minimum(t_len, self.length).astype(np.int64)
        return {"start": start, "valid_len": valid_len}

    def out_shape(self, params: dict[str, Any], shapes: np.ndarray) -> np.ndarray:
        del params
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
            pad_left = np.maximum(self.length - shapes[:, t_col], 0)
            shift = shift - pad_left
        origins = np.zeros((len(shapes), nd), dtype=np.int64)
        origins[:, t_col] = shift
        if downstream.ndim != nd:
            downstream = Regions.full(self.out_shape(params, shapes))
        return downstream.translate(origins).clip(shapes)

    def apply(self, x, params, i, origin=None, *, key=None, interpolation=None):
        del interpolation
        t, was_np = _as_torch(x)
        t_axis_cfg = self._time_axis_for(key)
        if origin is not None:
            orig_arr = np.asarray(origin, dtype=np.int64)
            nd = len(orig_arr)
            t_col = t_axis_cfg % nd
            t_ax = t.ndim - nd + t_col
            orig_t = int(orig_arr[t_col])
            start = max(0, int(params["start"][i]) - orig_t)
        else:
            t_ax = _resolve_time_axis(t.ndim, t_axis_cfg, batched=False)
            t_len_actual = t.shape[t_ax]
            start = 0 if self.truncate_side == "right" else max(0, t_len_actual - self.length)

        t_len = t.shape[t_ax]
        stop = min(start + self.length, t_len)
        take = max(stop - start, 0)
        out = t.narrow(t_ax, start, take)
        pad_amt = self.length - take
        if pad_amt > 0:
            pl, pr = (pad_amt, 0) if self.pad_side == "left" else (0, pad_amt)
            out = _pad_1d_tensor(out, pl, pr, t_ax, "constant", self._pad_value_for(key))
        return _restore_type(out, was_np)

    def extra_outputs(self, params: dict[str, Any], i: int, x: Any) -> tuple[Any, ...]:
        if self.attention_mask_target is None:
            return ()
        t, was_np = _as_torch(x)
        t_ax = _resolve_time_axis(t.ndim, self._time_axes[0], batched=False)
        valid_len = min(int(t.shape[t_ax]), self.length)
        lead = tuple(t.shape[:t_ax])
        mask = _make_attention_mask(valid_len, self.length, self.pad_side, lead_shape=lead, device=t.device)
        return (_restore_type(mask, was_np),)

    def extra_outputs_batch(self, params: dict[str, Any], xs: Any) -> tuple[Any, ...]:
        if self.attention_mask_target is None:
            return ()
        if not _is_torch_tensor(xs):
            return super().extra_outputs_batch(params, xs)
        batch_t_ax = _resolve_time_axis(xs.ndim, self._time_axes[0], batched=True)
        valid_lens = np.full(xs.shape[0], min(int(xs.shape[batch_t_ax]), self.length), dtype=np.int64)
        lead_mid = tuple(xs.shape[1:batch_t_ax])
        mask = _make_attention_mask_batch(valid_lens, self.length, self.pad_side, lead_mid=lead_mid, device=xs.device)
        return (mask,)

    def apply_batch_tensor(self, xs, params, origins=None, *, key=None, interpolation=None):
        if not _is_torch_tensor(xs) or xs.shape[0] == 0:
            return super().apply_batch_tensor(xs, params, origins=origins, key=key, interpolation=interpolation)
        if origins is not None:
            return super().apply_batch_tensor(xs, params, origins=origins, key=key, interpolation=interpolation)
        batch_t_ax = _resolve_time_axis(xs.ndim, self._time_axis_for(key), batched=True)
        t_len = xs.shape[batch_t_ax]
        if t_len >= self.length:
            start = 0 if self.truncate_side == "right" else (t_len - self.length)
            return xs.narrow(batch_t_ax, start, self.length)
        pad_amt = self.length - t_len
        pl, pr = (pad_amt, 0) if self.pad_side == "left" else (0, pad_amt)
        return _pad_1d_tensor(xs, pl, pr, batch_t_ax, "constant", self._pad_value_for(key))

    def signature(self) -> tuple:
        return (
            "TruncatePad1D",
            self.length,
            self.pad_side,
            self.truncate_side,
            self._time_axes,
            self.attention_mask_target,
        )


@dataclass(frozen=True)
class TokenWindow(Op):
    """1D token window slice with backward 1D ``Regions`` partial-read pushdown.

    ``TokenWindow(length=2048)`` draws window offsets before reading disk bytes and propagates exact 1D
    ``Regions`` to :class:`~stable_datasets.codecs.Chunks` so only the overlapping 1D chunks of a long
    pre-tokenized document are fetched and decompressed.

    Supports ``mode="random" | "start" | "center" | "end"``, optional alignment ``stride``, shared aligned keys
    (e.g. ``source=["tokens", "loss_mask"]`` with per-key ``pad_value``), and optional ``attention_mask_target``.
    """

    length: int
    mode: str = field(default="random", kw_only=True)
    stride: int = field(default=1, kw_only=True)
    pad_value: int | float | Mapping[str, int | float] | Sequence[int | float] = field(default=0, kw_only=True)
    pad_side: str = field(default="right", kw_only=True)
    time_axis: int | Mapping[str, int] | Sequence[int] = field(default=-1, kw_only=True)
    attention_mask_target: str | None = field(default=None, kw_only=True)
    source: str | tuple[str, ...] | None = field(default=None, kw_only=True)
    default_source = "tokens"
    modalities = ("tokens",)
    target: str | tuple[str, ...] | None = field(default=None, kw_only=True)
    ndim = 1
    crops = True

    def __post_init__(self) -> None:
        self._validate_keys()
        if int(self.length) <= 0:
            raise ValueError(f"length must be positive, got {self.length}")
        if self.mode not in _VALID_WINDOW_MODES:
            raise ValueError(f"mode must be one of {_VALID_WINDOW_MODES}, got {self.mode!r}")
        if int(self.stride) <= 0:
            raise ValueError(f"stride must be positive, got {self.stride}")
        if self.pad_side not in _VALID_SIDES:
            raise ValueError(f"pad_side must be one of {_VALID_SIDES}, got {self.pad_side!r}")
        object.__setattr__(self, "length", int(self.length))
        object.__setattr__(self, "stride", int(self.stride))
        object.__setattr__(self, "_time_axes", _normalize_per_key_int(self.time_axis, self.sources, default=-1))
        object.__setattr__(
            self,
            "_pad_values",
            _normalize_per_key_scalar(self.pad_value, self.sources, default=0, name="pad_value"),
        )

    @property
    def extra_targets(self) -> tuple[str, ...]:
        return (self.attention_mask_target,) if self.attention_mask_target is not None else ()

    def _time_axis_for(self, key: str | None = None) -> int:
        return _lookup_per_key(self.sources, self._time_axes, key)

    def _pad_value_for(self, key: str | None = None) -> int | float:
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
        if self.mode == "random":
            if self.stride == 1:
                start = np.floor(rng.random(len(shapes)) * (room + 1)).astype(np.int64)
            else:
                steps = room // self.stride
                start = (np.floor(rng.random(len(shapes)) * (steps + 1)).astype(np.int64)) * self.stride
        elif self.mode == "start":
            start = np.zeros(len(shapes), dtype=np.int64)
        elif self.mode == "center":
            start = (room // 2).astype(np.int64)
        else:  # "end"
            start = room.astype(np.int64)
        valid_len = np.minimum(t_len, self.length).astype(np.int64)
        return {"start": start, "valid_len": valid_len}

    def out_shape(self, params: dict[str, Any], shapes: np.ndarray) -> np.ndarray:
        del params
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
            pad_left = np.maximum(self.length - shapes[:, t_col], 0)
            shift = shift - pad_left
        origins = np.zeros((len(shapes), nd), dtype=np.int64)
        origins[:, t_col] = shift
        if downstream.ndim != nd:
            downstream = Regions.full(self.out_shape(params, shapes))
        return downstream.translate(origins).clip(shapes)

    def apply(self, x, params, i, origin=None, *, key=None, interpolation=None):
        del interpolation
        t, was_np = _as_torch(x)
        t_axis_cfg = self._time_axis_for(key)
        if origin is not None:
            orig_arr = np.asarray(origin, dtype=np.int64)
            nd = len(orig_arr)
            t_col = t_axis_cfg % nd
            t_ax = t.ndim - nd + t_col
            orig_t = int(orig_arr[t_col])
            start = max(0, int(params["start"][i]) - orig_t)
        else:
            t_ax = _resolve_time_axis(t.ndim, t_axis_cfg, batched=False)
            max_start = max(0, int(t.shape[t_ax]) - self.length)
            start = min(int(params["start"][i]), max_start)

        t_len = t.shape[t_ax]
        stop = min(start + self.length, t_len)
        take = max(stop - start, 0)
        out = t.narrow(t_ax, start, take)
        pad_amt = self.length - take
        if pad_amt > 0:
            pl, pr = (pad_amt, 0) if self.pad_side == "left" else (0, pad_amt)
            out = _pad_1d_tensor(out, pl, pr, t_ax, "constant", self._pad_value_for(key))
        return _restore_type(out, was_np)

    def extra_outputs(self, params: dict[str, Any], i: int, x: Any) -> tuple[Any, ...]:
        if self.attention_mask_target is None:
            return ()
        t, was_np = _as_torch(x)
        t_ax = _resolve_time_axis(t.ndim, self._time_axes[0], batched=False)
        valid_len = min(int(t.shape[t_ax]), self.length)
        lead = tuple(t.shape[:t_ax])
        mask = _make_attention_mask(valid_len, self.length, self.pad_side, lead_shape=lead, device=t.device)
        return (_restore_type(mask, was_np),)

    def extra_outputs_batch(self, params: dict[str, Any], xs: Any) -> tuple[Any, ...]:
        if self.attention_mask_target is None:
            return ()
        if not _is_torch_tensor(xs):
            return super().extra_outputs_batch(params, xs)
        batch_t_ax = _resolve_time_axis(xs.ndim, self._time_axes[0], batched=True)
        valid_lens = np.full(xs.shape[0], min(int(xs.shape[batch_t_ax]), self.length), dtype=np.int64)
        lead_mid = tuple(xs.shape[1:batch_t_ax])
        mask = _make_attention_mask_batch(valid_lens, self.length, self.pad_side, lead_mid=lead_mid, device=xs.device)
        return (mask,)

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
            if np.all(starts == 0):
                pad_amt = self.length - t_len
                pl, pr = (pad_amt, 0) if self.pad_side == "left" else (0, pad_amt)
                return _pad_1d_tensor(xs, pl, pr, batch_t_ax, "constant", self._pad_value_for(key))
            return super().apply_batch_tensor(xs, params, origins=origins, key=key, interpolation=interpolation)

        if np.any(starts < 0) or np.any(starts + self.length > t_len):
            return super().apply_batch_tensor(xs, params, origins=origins, key=key, interpolation=interpolation)

        st_t = torch.as_tensor(starts, dtype=torch.long, device=xs.device)
        offs = torch.arange(self.length, dtype=torch.long, device=xs.device)
        idx = st_t.unsqueeze(1) + offs.unsqueeze(0)
        view_shape = [1] * xs.ndim
        view_shape[0] = b
        view_shape[batch_t_ax] = self.length
        expand_shape = list(xs.shape)
        expand_shape[batch_t_ax] = self.length
        return torch.gather(xs, dim=batch_t_ax, index=idx.view(*view_shape).expand(*expand_shape))

    def signature(self) -> tuple:
        return (
            "TokenWindow",
            self.length,
            self.mode,
            self.stride,
            self.pad_side,
            self._time_axes,
            self.attention_mask_target,
        )


def _split_stream_by_eos(seq_1d, eos_token_id: int, pad_token_id: int | None, add_eos: bool) -> list[Any]:
    """Split a 1D token tensor into document segments terminated by ``eos_token_id``."""
    import torch

    seq_i64 = seq_1d.to(torch.int64)
    n = int(seq_i64.shape[0])
    if n == 0:
        return []
    # Strip trailing padding if pad_token_id != eos_token_id.
    if pad_token_id is not None and pad_token_id != eos_token_id:
        non_pad = torch.nonzero(seq_i64 != pad_token_id, as_tuple=False)
        if non_pad.numel() == 0:
            return []
        n = int(non_pad[-1].item()) + 1
        seq_1d = seq_1d[:n]
        seq_i64 = seq_i64[:n]

    eos_pos = torch.nonzero(seq_i64 == eos_token_id, as_tuple=False).flatten().tolist()
    docs: list[Any] = []
    cur = 0
    for ep in eos_pos:
        seg = seq_1d[cur : ep + 1]
        if seg.numel() > 0:
            docs.append(seg)
        cur = ep + 1
    if cur < n:
        tail = seq_1d[cur:n]
        if add_eos:
            eos_t = torch.tensor([eos_token_id], dtype=seq_1d.dtype, device=seq_1d.device)
            tail = torch.cat([tail, eos_t], dim=0)
        docs.append(tail)
    return docs


def _pack_docs_into_one_bin(
    docs: Sequence[Any],
    *,
    length: int,
    eos_token_id: int,
    pad_token_id: int,
    add_eos: bool,
    pad_doc_id: int,
    dtype=None,
    device=None,
):
    """Pack a sequence of 1D document tensors into one fixed-length bin with exact Flash/FlexAttention metadata."""
    import torch

    prepared: list[torch.Tensor] = []
    for raw_doc in docs:
        d, _ = _as_torch(raw_doc)
        if d.ndim != 1:
            raise ValueError(f"PackSequences expects 1D documents, got shape {tuple(d.shape)}")
        if d.numel() == 0:
            continue
        if dtype is None:
            dtype = d.dtype
        if device is None:
            device = d.device
        d = d.to(device=device, dtype=dtype)
        if add_eos and int(d[-1].to(torch.int64).item()) != eos_token_id:
            eos_t = torch.tensor([eos_token_id], dtype=dtype, device=device)
            d = torch.cat([d, eos_t], dim=0)
        prepared.append(d)

    if dtype is None:
        dtype = torch.int64

    tokens = torch.full((length,), pad_token_id, dtype=dtype, device=device)
    doc_ids = torch.full((length,), pad_doc_id, dtype=torch.int64, device=device)
    position_ids = torch.zeros((length,), dtype=torch.int64, device=device)
    attention_mask = torch.zeros((length,), dtype=torch.bool, device=device)
    cu = [0]

    offset = 0
    doc_idx = 0
    for d in prepared:
        rem = length - offset
        if rem <= 0:
            break
        take = min(int(d.shape[0]), rem)
        tokens[offset : offset + take] = d[:take]
        doc_ids[offset : offset + take] = doc_idx
        position_ids[offset : offset + take] = torch.arange(take, dtype=torch.int64, device=device)
        attention_mask[offset : offset + take] = True
        offset += take
        cu.append(offset)
        doc_idx += 1

    cu_seqlens = torch.tensor(cu, dtype=torch.int32, device=device)
    return tokens, doc_ids, position_ids, cu_seqlens, attention_mask


@dataclass(frozen=True)
class PackSequences(Op):
    """Document / stream sequence packing with ``eos_token_id`` separators and boundary metadata.

    Emits packed ``tokens`` of fixed ``length`` alongside FlashAttention / FlexAttention causal
    document-boundary tensors:

    - ``doc_ids`` (``int64 (length,)``): document index per token, ``pad_doc_id`` (default ``-1``) on padding.
    - ``position_ids`` (``int64 (length,)``): resets to ``0`` at the start of every document.
    - ``cu_seqlens`` (``int32 (num_docs + 1,)``): cumulative document boundaries ``[0, L_0, L_0 + L_1, ...]``.
    - ``attention_mask`` (``bool (length,)``, optional): ``True`` on real tokens, ``False`` on padding.

    Supports:

    - Single-sample dict or tensor input (either a list of 1D document tensors to pack into one bin, or a 1D
      token stream containing ``eos_token_id`` boundaries — e.g. right after :class:`TokenWindow`).
    - Multi-bin stream packing via :meth:`pack` and :meth:`pack_batch` across an entire document stream.
    """

    length: int
    eos_token_id: int
    pad_token_id: int = field(default=0, kw_only=True)
    add_eos: bool = field(default=True, kw_only=True)
    drop_remainder: bool = field(default=False, kw_only=True)
    split_long_docs: bool = field(default=True, kw_only=True)
    pad_doc_id: int = field(default=-1, kw_only=True)
    doc_ids_target: str = field(default="doc_ids", kw_only=True)
    position_ids_target: str = field(default="position_ids", kw_only=True)
    cu_seqlens_target: str = field(default="cu_seqlens", kw_only=True)
    attention_mask_target: str | None = field(default="attention_mask", kw_only=True)
    source: str | tuple[str, ...] | None = field(default=None, kw_only=True)
    default_source = "tokens"
    modalities = ("tokens",)
    target: str | tuple[str, ...] | None = field(default=None, kw_only=True)
    ndim = 1

    def __post_init__(self) -> None:
        self._validate_keys()
        if int(self.length) <= 0:
            raise ValueError(f"length must be positive, got {self.length}")
        object.__setattr__(self, "length", int(self.length))
        object.__setattr__(self, "eos_token_id", int(self.eos_token_id))
        object.__setattr__(self, "pad_token_id", int(self.pad_token_id))
        object.__setattr__(self, "pad_doc_id", int(self.pad_doc_id))

    @property
    def extra_targets(self) -> tuple[str, ...]:
        targets = [self.doc_ids_target, self.position_ids_target, self.cu_seqlens_target]
        if self.attention_mask_target is not None:
            targets.append(self.attention_mask_target)
        return tuple(targets)

    def _sample_shape(self, x: Any, *, key: str | None = None) -> np.ndarray:
        del key
        if isinstance(x, (list, tuple)) and x and not isinstance(x[0], (int, np.integer)):
            total = sum(int(np.asarray(d).shape[0]) for d in x)
            return np.array([[total]], dtype=np.int64)
        return _extract_1d_sample_shape(x, -1)

    def _batch_shapes(self, xs: Any, *, key: str | None = None) -> np.ndarray:
        if isinstance(xs, (list, tuple)):
            return (
                np.concatenate([self._sample_shape(v, key=key) for v in xs], axis=0)
                if xs
                else np.zeros((0, 1), dtype=np.int64)
            )
        return _extract_1d_batch_shapes(xs, -1)

    def out_shape(self, params: dict[str, Any], shapes: np.ndarray) -> np.ndarray:
        del params
        out = np.atleast_2d(np.asarray(shapes, dtype=np.int64)).copy()
        out[:, -1] = self.length
        return out

    def _pack_single(self, x: Any):
        was_np = isinstance(x, np.ndarray)
        if isinstance(x, (list, tuple)) and (not x or not isinstance(x[0], (int, np.integer))):
            docs = list(x)
            tokens, doc_ids, pos_ids, cu_seqlens, attn = _pack_docs_into_one_bin(
                docs,
                length=self.length,
                eos_token_id=self.eos_token_id,
                pad_token_id=self.pad_token_id,
                add_eos=self.add_eos,
                pad_doc_id=self.pad_doc_id,
            )
            return tokens, doc_ids, pos_ids, cu_seqlens, attn, False

        t, _ = _as_torch(x)
        squeezed = t.ndim == 2 and t.shape[0] == 1
        seq = t[0] if squeezed else t
        if seq.ndim != 1:
            raise ValueError(
                f"PackSequences expects a 1D sequence or list of 1D documents, got shape {tuple(t.shape)}"
            )
        docs = _split_stream_by_eos(seq, self.eos_token_id, self.pad_token_id, add_eos=self.add_eos)
        tokens, doc_ids, pos_ids, cu_seqlens, attn = _pack_docs_into_one_bin(
            docs,
            length=self.length,
            eos_token_id=self.eos_token_id,
            pad_token_id=self.pad_token_id,
            add_eos=False,  # _split_stream_by_eos already handled trailing EOS
            pad_doc_id=self.pad_doc_id,
            dtype=seq.dtype,
            device=seq.device,
        )
        if squeezed:
            tokens = tokens.unsqueeze(0)
            doc_ids = doc_ids.unsqueeze(0)
            pos_ids = pos_ids.unsqueeze(0)
            attn = attn.unsqueeze(0)
        return tokens, doc_ids, pos_ids, cu_seqlens, attn, was_np

    def apply(self, x, params, i, origin=None, *, key=None, interpolation=None):
        del params, i, origin, key, interpolation
        tokens, _doc_ids, _pos_ids, _cu, _attn, was_np = self._pack_single(x)
        return _restore_type(tokens, was_np)

    def extra_outputs(self, params: dict[str, Any], i: int, x: Any) -> tuple[Any, ...]:
        del params, i
        _tokens, doc_ids, pos_ids, cu_seqlens, attn, was_np = self._pack_single(x)
        out = [
            _restore_type(doc_ids, was_np),
            _restore_type(pos_ids, was_np),
            _restore_type(cu_seqlens, was_np),
        ]
        if self.attention_mask_target is not None:
            out.append(_restore_type(attn, was_np))
        return tuple(out)

    def extra_outputs_batch(self, params: dict[str, Any], xs: Any) -> tuple[Any, ...]:
        import torch

        n = len(xs)
        per_sample = [self.extra_outputs(params, i, xs[i]) for i in range(n)]
        if not per_sample:
            return tuple([] for _ in self.extra_targets)
        doc_ids = (
            torch.stack([r[0] for r in per_sample], dim=0)
            if _is_torch_tensor(per_sample[0][0])
            else np.stack([r[0] for r in per_sample], axis=0)
        )
        pos_ids = (
            torch.stack([r[1] for r in per_sample], dim=0)
            if _is_torch_tensor(per_sample[0][1])
            else np.stack([r[1] for r in per_sample], axis=0)
        )
        # cu_seqlens can have different lengths per packed sample -> keep as list of 1D tensors.
        cu_list = [r[2] for r in per_sample]
        if self.attention_mask_target is not None:
            attn = (
                torch.stack([r[3] for r in per_sample], dim=0)
                if _is_torch_tensor(per_sample[0][3])
                else np.stack([r[3] for r in per_sample], axis=0)
            )
            return (doc_ids, pos_ids, cu_list, attn)
        return (doc_ids, pos_ids, cu_list)

    def pack(self, documents: Iterable[Any]) -> list[dict[str, Any]]:
        """Greedily pack a stream of variable-length 1D documents into fixed-``length`` bins.

        Each yielded dict contains ``target`` (packed token IDs), ``doc_ids``, ``position_ids``,
        ``cu_seqlens``, and (if configured) ``attention_mask``. Documents never bleed across bins or
        share a ``doc_id`` with another document or padding position.
        """
        import torch

        tgt_key = self.targets[0]
        src_key = self.sources[0]

        # Prepare document segments with EOS separators.
        segments: list[torch.Tensor] = []
        for item in documents:
            raw = get_path(item, src_key) if isinstance(item, Mapping) else item
            d, _ = _as_torch(raw)
            if d.ndim != 1:
                raise ValueError(f"PackSequences.pack expects 1D documents, got shape {tuple(d.shape)}")
            if d.numel() == 0:
                continue
            if self.add_eos and int(d[-1].to(torch.int64).item()) != self.eos_token_id:
                eos_t = torch.tensor([self.eos_token_id], dtype=d.dtype, device=d.device)
                d = torch.cat([d, eos_t], dim=0)
            if int(d.shape[0]) > self.length:
                if self.split_long_docs:
                    for start in range(0, int(d.shape[0]), self.length):
                        segments.append(d[start : start + self.length])
                else:
                    if self.add_eos:
                        eos_t = torch.tensor([self.eos_token_id], dtype=d.dtype, device=d.device)
                        segments.append(torch.cat([d[: self.length - 1], eos_t], dim=0))
                    else:
                        segments.append(d[: self.length])
            else:
                segments.append(d)

        bins: list[list[torch.Tensor]] = []
        cur_bin: list[torch.Tensor] = []
        cur_len = 0
        for seg in segments:
            seg_len = int(seg.shape[0])
            if cur_len + seg_len > self.length and cur_bin:
                bins.append(cur_bin)
                cur_bin = []
                cur_len = 0
            cur_bin.append(seg)
            cur_len += seg_len
            if cur_len == self.length:
                bins.append(cur_bin)
                cur_bin = []
                cur_len = 0

        if cur_bin and not self.drop_remainder:
            bins.append(cur_bin)

        packed_samples: list[dict[str, Any]] = []
        for b_docs in bins:
            tokens, doc_ids, pos_ids, cu_seqlens, attn = _pack_docs_into_one_bin(
                b_docs,
                length=self.length,
                eos_token_id=self.eos_token_id,
                pad_token_id=self.pad_token_id,
                add_eos=False,
                pad_doc_id=self.pad_doc_id,
            )
            sample: dict[str, Any] = {}
            sample = set_path(sample, tgt_key, tokens)
            sample = set_path(sample, self.doc_ids_target, doc_ids)
            sample = set_path(sample, self.position_ids_target, pos_ids)
            sample = set_path(sample, self.cu_seqlens_target, cu_seqlens)
            if self.attention_mask_target is not None:
                sample = set_path(sample, self.attention_mask_target, attn)
            packed_samples.append(sample)
        return packed_samples

    def pack_batch(self, documents: Iterable[Any] | Mapping[str, Any]) -> dict[str, Any]:
        """Pack a stream (or dict with ``source`` list of documents) into one stacked batch dict."""
        import torch

        if isinstance(documents, Mapping):
            docs = get_path(documents, self.sources[0])
        else:
            docs = documents
        packed = self.pack(docs)
        tgt_key = self.targets[0]
        if not packed:
            out: dict[str, Any] = {}
            out = set_path(out, tgt_key, torch.empty((0, self.length), dtype=torch.int64))
            out = set_path(out, self.doc_ids_target, torch.empty((0, self.length), dtype=torch.int64))
            out = set_path(out, self.position_ids_target, torch.empty((0, self.length), dtype=torch.int64))
            out = set_path(out, self.cu_seqlens_target, [])
            if self.attention_mask_target is not None:
                out = set_path(out, self.attention_mask_target, torch.empty((0, self.length), dtype=torch.bool))
            return out

        out = {}
        out = set_path(out, tgt_key, torch.stack([get_path(s, tgt_key) for s in packed], dim=0))
        out = set_path(
            out, self.doc_ids_target, torch.stack([get_path(s, self.doc_ids_target) for s in packed], dim=0)
        )
        out = set_path(
            out, self.position_ids_target, torch.stack([get_path(s, self.position_ids_target) for s in packed], dim=0)
        )
        out = set_path(out, self.cu_seqlens_target, [get_path(s, self.cu_seqlens_target) for s in packed])
        if self.attention_mask_target is not None:
            out = set_path(
                out,
                self.attention_mask_target,
                torch.stack([get_path(s, self.attention_mask_target) for s in packed], dim=0),
            )
        return out

    def signature(self) -> tuple:
        return (
            "PackSequences",
            self.length,
            self.eos_token_id,
            self.pad_token_id,
            self.add_eos,
            self.drop_remainder,
            self.split_long_docs,
        )


@dataclass(frozen=True)
class TokenMask(Op):
    """BERT-style independent random token masking (MLM).

    Selects eligible tokens independently with probability ``mask_ratio`` and replaces them according to
    ``replace_probs = (p_mask, p_random, p_keep)`` (default ``(0.8, 0.1, 0.1)`` when ``vocab_size`` is set,
    else ``(1.0, 0.0, 0.0)``). Writes ``labels`` (``int64``) containing the original token IDs at masked
    positions and ``ignore_index`` (default ``-100``) elsewhere.
    """

    mask_token_id: int
    mask_ratio: float = 0.15
    vocab_size: int | None = field(default=None, kw_only=True)
    replace_probs: tuple[float, float, float] | None = field(default=None, kw_only=True)
    ignore_index: int = field(default=-100, kw_only=True)
    pad_token_id: int | None = field(default=None, kw_only=True)
    special_token_ids: tuple[int, ...] = field(default=(), kw_only=True)
    labels_target: str | None = field(default="labels", kw_only=True)
    mask_target: str | None = field(default=None, kw_only=True)
    time_axis: int = field(default=-1, kw_only=True)
    source: str | tuple[str, ...] | None = field(default=None, kw_only=True)
    default_source = "tokens"
    modalities = ("tokens",)
    target: str | tuple[str, ...] | None = field(default=None, kw_only=True)
    ndim = 1
    pointwise = True
    preserves_origin = True

    def __post_init__(self) -> None:
        self._validate_keys()
        if not (0.0 <= float(self.mask_ratio) <= 1.0):
            raise ValueError(f"mask_ratio must be in [0, 1], got {self.mask_ratio}")
        if self.vocab_size is not None and int(self.vocab_size) <= 0:
            raise ValueError(f"vocab_size must be positive, got {self.vocab_size}")
        resolved_probs = _normalize_replace_probs(self.replace_probs, self.vocab_size)
        specials = tuple(
            sorted(
                {
                    *(int(s) for s in self.special_token_ids),
                    *(() if self.pad_token_id is None else (int(self.pad_token_id),)),
                }
            )
        )
        object.__setattr__(self, "mask_token_id", int(self.mask_token_id))
        object.__setattr__(self, "mask_ratio", float(self.mask_ratio))
        object.__setattr__(self, "vocab_size", None if self.vocab_size is None else int(self.vocab_size))
        object.__setattr__(self, "ignore_index", int(self.ignore_index))
        object.__setattr__(self, "pad_token_id", None if self.pad_token_id is None else int(self.pad_token_id))
        object.__setattr__(self, "special_token_ids", tuple(int(s) for s in self.special_token_ids))
        object.__setattr__(self, "_replace_probs", resolved_probs)
        object.__setattr__(self, "_all_special_ids", specials)

    @property
    def extra_targets(self) -> tuple[str, ...]:
        out: list[str] = []
        if self.labels_target is not None:
            out.append(self.labels_target)
        if self.mask_target is not None:
            out.append(self.mask_target)
        return tuple(out)

    def _sample_shape(self, x: Any, *, key: str | None = None) -> np.ndarray:
        del key
        return _extract_1d_sample_shape(x, self.time_axis)

    def _batch_shapes(self, xs: Any, *, key: str | None = None) -> np.ndarray:
        del key
        return _extract_1d_batch_shapes(xs, self.time_axis)

    def draw(self, rng: np.random.Generator, shapes: np.ndarray) -> dict[str, np.ndarray]:
        n = len(np.atleast_2d(np.asarray(shapes, dtype=np.int64)))
        return {"seed": rng.integers(0, 2**31 - 1, size=n, dtype=np.int64)}

    def _mask_single(self, x: Any, seed_val: int):
        import torch

        t, was_np = _as_torch(x)
        seed_t = torch.tensor(int(seed_val), dtype=torch.int64, device=t.device)
        masked, labels, selected = _token_mask_core(
            t,
            seed_t,
            mask_ratio=self.mask_ratio,
            mask_token_id=self.mask_token_id,
            vocab_size=self.vocab_size,
            replace_probs=self._replace_probs,
            ignore_index=self.ignore_index,
            special_ids=self._all_special_ids,
        )
        return masked, labels, selected, was_np

    def apply(self, x, params, i, origin=None, *, key=None, interpolation=None):
        del origin, key, interpolation
        masked, _labels, _sel, was_np = self._mask_single(x, int(params["seed"][i]))
        return _restore_type(masked, was_np)

    def extra_outputs(self, params: dict[str, Any], i: int, x: Any) -> tuple[Any, ...]:
        if not self.extra_targets:
            return ()
        _masked, labels, selected, was_np = self._mask_single(x, int(params["seed"][i]))
        out = []
        if self.labels_target is not None:
            out.append(_restore_type(labels, was_np))
        if self.mask_target is not None:
            out.append(_restore_type(selected, was_np))
        return tuple(out)

    def apply_batch_tensor(self, xs, params, origins=None, *, key=None, interpolation=None):
        if not _is_torch_tensor(xs) or xs.shape[0] == 0:
            return super().apply_batch_tensor(xs, params, origins=origins, key=key, interpolation=interpolation)
        import torch

        seeds = device_param("seed", params["seed"], dtype=torch.int64, device=xs.device)
        masked, _labels, _sel = _token_mask_core(
            xs,
            seeds,
            mask_ratio=self.mask_ratio,
            mask_token_id=self.mask_token_id,
            vocab_size=self.vocab_size,
            replace_probs=self._replace_probs,
            ignore_index=self.ignore_index,
            special_ids=self._all_special_ids,
        )
        return masked

    def extra_outputs_batch(self, params: dict[str, Any], xs: Any) -> tuple[Any, ...]:
        if not self.extra_targets:
            return ()
        if not _is_torch_tensor(xs):
            return super().extra_outputs_batch(params, xs)
        import torch

        seeds = device_param("seed", params["seed"], dtype=torch.int64, device=xs.device)
        _masked, labels, selected = _token_mask_core(
            xs,
            seeds,
            mask_ratio=self.mask_ratio,
            mask_token_id=self.mask_token_id,
            vocab_size=self.vocab_size,
            replace_probs=self._replace_probs,
            ignore_index=self.ignore_index,
            special_ids=self._all_special_ids,
        )
        out = []
        if self.labels_target is not None:
            out.append(labels)
        if self.mask_target is not None:
            out.append(selected)
        return tuple(out)

    def signature(self) -> tuple:
        return (
            "TokenMask",
            self.mask_token_id,
            self.mask_ratio,
            self.vocab_size,
            self._replace_probs,
            self.ignore_index,
            self._all_special_ids,
            self.labels_target,
            self.mask_target,
        )


@dataclass(frozen=True)
class SpanMask(Op):
    """T5 / UL2 / SpanBERT-style contiguous span masking.

    Draws contiguous spans with exact stationary ``mask_ratio`` and ``mean_span_length`` via a vectorized
    ``torch.cummax`` renewal process (CPU/GPU/``torch.compile`` ready), applies ``replace_probs`` (default
    ``(0.8, 0.1, 0.1)`` when ``vocab_size`` is provided else ``(1.0, 0.0, 0.0)``), and writes ``labels``
    (``int64``) with ``ignore_index=-100`` at unmasked positions.
    """

    mask_token_id: int
    mask_ratio: float = 0.15
    mean_span_length: float = 3.0
    max_span_length: int | None = field(default=None, kw_only=True)
    vocab_size: int | None = field(default=None, kw_only=True)
    replace_probs: tuple[float, float, float] | None = field(default=None, kw_only=True)
    ignore_index: int = field(default=-100, kw_only=True)
    pad_token_id: int | None = field(default=None, kw_only=True)
    special_token_ids: tuple[int, ...] = field(default=(), kw_only=True)
    labels_target: str | None = field(default="labels", kw_only=True)
    mask_target: str | None = field(default=None, kw_only=True)
    time_axis: int = field(default=-1, kw_only=True)
    source: str | tuple[str, ...] | None = field(default=None, kw_only=True)
    default_source = "tokens"
    modalities = ("tokens",)
    target: str | tuple[str, ...] | None = field(default=None, kw_only=True)
    ndim = 1

    def __post_init__(self) -> None:
        self._validate_keys()
        if not (0.0 <= float(self.mask_ratio) <= 1.0):
            raise ValueError(f"mask_ratio must be in [0, 1], got {self.mask_ratio}")
        if float(self.mean_span_length) < 1.0:
            raise ValueError(f"mean_span_length must be >= 1.0, got {self.mean_span_length}")
        if self.max_span_length is not None and int(self.max_span_length) < 1:
            raise ValueError(f"max_span_length must be >= 1, got {self.max_span_length}")
        if self.vocab_size is not None and int(self.vocab_size) <= 0:
            raise ValueError(f"vocab_size must be positive, got {self.vocab_size}")
        resolved_probs = _normalize_replace_probs(self.replace_probs, self.vocab_size)
        specials = tuple(
            sorted(
                {
                    *(int(s) for s in self.special_token_ids),
                    *(() if self.pad_token_id is None else (int(self.pad_token_id),)),
                }
            )
        )
        p_start, q_geom = _solve_span_params(
            float(self.mask_ratio), float(self.mean_span_length), self.max_span_length
        )
        object.__setattr__(self, "mask_token_id", int(self.mask_token_id))
        object.__setattr__(self, "mask_ratio", float(self.mask_ratio))
        object.__setattr__(self, "mean_span_length", float(self.mean_span_length))
        object.__setattr__(
            self, "max_span_length", None if self.max_span_length is None else int(self.max_span_length)
        )
        object.__setattr__(self, "vocab_size", None if self.vocab_size is None else int(self.vocab_size))
        object.__setattr__(self, "ignore_index", int(self.ignore_index))
        object.__setattr__(self, "pad_token_id", None if self.pad_token_id is None else int(self.pad_token_id))
        object.__setattr__(self, "special_token_ids", tuple(int(s) for s in self.special_token_ids))
        object.__setattr__(self, "_replace_probs", resolved_probs)
        object.__setattr__(self, "_all_special_ids", specials)
        object.__setattr__(self, "_p_start", p_start)
        object.__setattr__(self, "_q_geom", q_geom)

    @property
    def extra_targets(self) -> tuple[str, ...]:
        out: list[str] = []
        if self.labels_target is not None:
            out.append(self.labels_target)
        if self.mask_target is not None:
            out.append(self.mask_target)
        return tuple(out)

    def _sample_shape(self, x: Any, *, key: str | None = None) -> np.ndarray:
        del key
        return _extract_1d_sample_shape(x, self.time_axis)

    def _batch_shapes(self, xs: Any, *, key: str | None = None) -> np.ndarray:
        del key
        return _extract_1d_batch_shapes(xs, self.time_axis)

    def draw(self, rng: np.random.Generator, shapes: np.ndarray) -> dict[str, np.ndarray]:
        n = len(np.atleast_2d(np.asarray(shapes, dtype=np.int64)))
        return {"seed": rng.integers(0, 2**31 - 1, size=n, dtype=np.int64)}

    def _mask_single(self, x: Any, seed_val: int):
        import torch

        t, was_np = _as_torch(x)
        seq_ax = _resolve_time_axis(t.ndim, self.time_axis, batched=False)
        seed_t = torch.tensor(int(seed_val), dtype=torch.int64, device=t.device)
        masked, labels, selected = _span_mask_core(
            t,
            seed_t,
            p_start=self._p_start,
            q_geom=self._q_geom,
            max_span_length=self.max_span_length,
            mask_ratio=self.mask_ratio,
            mask_token_id=self.mask_token_id,
            vocab_size=self.vocab_size,
            replace_probs=self._replace_probs,
            ignore_index=self.ignore_index,
            special_ids=self._all_special_ids,
            seq_axis=seq_ax,
        )
        return masked, labels, selected, was_np

    def apply(self, x, params, i, origin=None, *, key=None, interpolation=None):
        del origin, key, interpolation
        masked, _labels, _sel, was_np = self._mask_single(x, int(params["seed"][i]))
        return _restore_type(masked, was_np)

    def extra_outputs(self, params: dict[str, Any], i: int, x: Any) -> tuple[Any, ...]:
        if not self.extra_targets:
            return ()
        _masked, labels, selected, was_np = self._mask_single(x, int(params["seed"][i]))
        out = []
        if self.labels_target is not None:
            out.append(_restore_type(labels, was_np))
        if self.mask_target is not None:
            out.append(_restore_type(selected, was_np))
        return tuple(out)

    def apply_batch_tensor(self, xs, params, origins=None, *, key=None, interpolation=None):
        if not _is_torch_tensor(xs) or xs.shape[0] == 0:
            return super().apply_batch_tensor(xs, params, origins=origins, key=key, interpolation=interpolation)
        import torch

        seq_ax = _resolve_time_axis(xs.ndim, self.time_axis, batched=True)
        seeds = device_param("seed", params["seed"], dtype=torch.int64, device=xs.device)
        masked, _labels, _sel = _span_mask_core(
            xs,
            seeds,
            p_start=self._p_start,
            q_geom=self._q_geom,
            max_span_length=self.max_span_length,
            mask_ratio=self.mask_ratio,
            mask_token_id=self.mask_token_id,
            vocab_size=self.vocab_size,
            replace_probs=self._replace_probs,
            ignore_index=self.ignore_index,
            special_ids=self._all_special_ids,
            seq_axis=seq_ax,
        )
        return masked

    def extra_outputs_batch(self, params: dict[str, Any], xs: Any) -> tuple[Any, ...]:
        if not self.extra_targets:
            return ()
        if not _is_torch_tensor(xs):
            return super().extra_outputs_batch(params, xs)
        import torch

        seq_ax = _resolve_time_axis(xs.ndim, self.time_axis, batched=True)
        seeds = device_param("seed", params["seed"], dtype=torch.int64, device=xs.device)
        _masked, labels, selected = _span_mask_core(
            xs,
            seeds,
            p_start=self._p_start,
            q_geom=self._q_geom,
            max_span_length=self.max_span_length,
            mask_ratio=self.mask_ratio,
            mask_token_id=self.mask_token_id,
            vocab_size=self.vocab_size,
            replace_probs=self._replace_probs,
            ignore_index=self.ignore_index,
            special_ids=self._all_special_ids,
            seq_axis=seq_ax,
        )
        out = []
        if self.labels_target is not None:
            out.append(labels)
        if self.mask_target is not None:
            out.append(selected)
        return tuple(out)

    def signature(self) -> tuple:
        return (
            "SpanMask",
            self.mask_token_id,
            self.mask_ratio,
            self.mean_span_length,
            self.max_span_length,
            self.vocab_size,
            self._replace_probs,
            self.ignore_index,
            self._all_special_ids,
            self.labels_target,
            self.mask_target,
        )


__all__ = [
    "PackSequences",
    "SpanMask",
    "TokenMask",
    "TokenWindow",
    "Tokenize",
    "TruncatePad1D",
    "causal_doc_mask",
]
