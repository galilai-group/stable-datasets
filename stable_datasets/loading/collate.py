"""Multi-column dict batch collation with ragged 1D/sequence padding and lengths."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np


def _to_tensor(value: Any):
    import torch

    if isinstance(value, torch.Tensor):
        return value
    if isinstance(value, np.ndarray):
        return torch.from_numpy(np.ascontiguousarray(value))
    return value


def _is_audio_mapping(value: Any) -> bool:
    return isinstance(value, Mapping) and "array" in value and "sample_rate" in value and len(value) == 2


def _pad_ragged_axis0(tensors: list, *, pad_value: float | int = 0):
    """Right-pad a list of tensors with matching trailing dims ``(T_i, *rest)`` along axis 0.

    Returns ``(padded, lengths)`` where ``padded`` has shape ``(B, max_T, *rest)`` and ``lengths`` is ``int64 (B,)``.
    """
    import torch

    lengths = torch.tensor([int(t.shape[0]) for t in tensors], dtype=torch.int64)
    max_len = int(lengths.max().item()) if len(tensors) > 0 else 0
    first = tensors[0]
    trailing = tuple(first.shape[1:])
    dtype = first.dtype
    device = first.device
    out = torch.full((len(tensors), max_len, *trailing), pad_value, dtype=dtype, device=device)
    for i, t in enumerate(tensors):
        t_len = int(t.shape[0])
        if t_len > 0:
            out[i, :t_len] = t if t.dtype == dtype else t.to(dtype=dtype)
    return out, lengths


def _collate_sequence(values: list[Any], *, pad_value: float | int = 0, force_lengths: bool = False):
    """Collate a sequence of per-sample values for a single field.

    Returns ``(collated_value, extra_fields)`` where ``extra_fields`` maps suffix names (e.g. ``"_lengths"``,
    ``"_sample_rate"``) to companion tensors when applicable.
    """
    import torch

    if not values:
        return values, {}

    first = values[0]

    # Audio feature dict: {"array": Tensor/ndarray, "sample_rate": int}
    if _is_audio_mapping(first) and all(_is_audio_mapping(v) for v in values):
        tensors = [_to_tensor(v["array"]) for v in values]
        srs = torch.tensor([int(v["sample_rate"]) for v in values], dtype=torch.int64)
        if all(isinstance(t, torch.Tensor) and t.ndim >= 1 for t in tensors):
            trailing0 = tuple(tensors[0].shape[1:])
            if all(tuple(t.shape[1:]) == trailing0 for t in tensors):
                padded, lengths = _pad_ragged_axis0(tensors, pad_value=pad_value)
                return padded, {"_lengths": lengths, "_sample_rate": srs}
        return tensors, {"_sample_rate": srs}

    # Nested mapping (e.g. MultiView named views or struct column)
    if isinstance(first, Mapping) and all(isinstance(v, Mapping) for v in values):
        return collate_samples(values, pad_value=pad_value), {}

    # List/tuple of per-view items (e.g. MultiView list output)
    if isinstance(first, list) and all(isinstance(v, list) and len(v) == len(first) for v in values):
        if len(first) == 0:
            return values, {}
        # Distinguish MultiView (list of dicts/tensors) from variable-length ragged numeric sequences
        elem0 = first[0]
        if isinstance(elem0, (Mapping, torch.Tensor, np.ndarray)):
            return [collate_values([v[j] for v in values], pad_value=pad_value) for j in range(len(first))], {}

    # Tensors or numpy arrays
    converted = [_to_tensor(v) for v in values]
    if all(isinstance(t, torch.Tensor) for t in converted):
        shapes = [tuple(t.shape) for t in converted]
        if len(set(shapes)) == 1:
            stacked = torch.stack(converted, dim=0)
            if force_lengths and converted[0].ndim >= 1:
                lengths = torch.full((len(converted),), int(converted[0].shape[0]), dtype=torch.int64)
                return stacked, {"_lengths": lengths}
            return stacked, {}
        # Ragged along axis 0 with matching trailing shape -> right-pad + emit lengths
        if all(t.ndim >= 1 for t in converted):
            trailing0 = shapes[0][1:]
            if all(s[1:] == trailing0 for s in shapes):
                padded, lengths = _pad_ragged_axis0(converted, pad_value=pad_value)
                return padded, {"_lengths": lengths}
        return converted, {}

    # Scalar primitives -> 1D tensor
    if all(isinstance(v, (bool, np.bool_)) for v in values):
        return torch.tensor([bool(v) for v in values], dtype=torch.bool), {}
    if all(isinstance(v, (int, np.integer)) and not isinstance(v, (bool, np.bool_)) for v in values):
        return torch.tensor([int(v) for v in values], dtype=torch.int64), {}
    if all(
        isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, (bool, np.bool_)) for v in values
    ):
        return torch.tensor([float(v) for v in values], dtype=torch.float32), {}

    # Strings, None, or arbitrary metadata -> keep as list
    return list(values), {}


def collate_values(values: list[Any], *, pad_value: float | int = 0) -> Any:
    """Collate a list of raw values (tensors, dicts, or MultiView lists) into a single batched value."""
    collated, _ = _collate_sequence(values, pad_value=pad_value, force_lengths=False)
    return collated


def collate_samples(
    samples: Sequence[Mapping[str, Any]],
    *,
    ragged_keys: Sequence[str] = (),
    pad_value: float | int | Mapping[str, float | int] = 0,
) -> dict[str, Any]:
    """Collate a sequence of per-sample dicts into a batched dict.

    - Uniform tensor/array columns stack along dim 0.
    - Variable-length 1D/sequence columns (matching trailing dims ``shape[1:]``) and columns listed in
      ``ragged_keys`` are right-padded along axis 0 with ``pad_value`` (scalar or per-key mapping) and
      receive a companion ``f"{key}_lengths"`` (``int64`` tensor of shape ``(B,)``).
    - ``Audio`` columns (``{"array": ..., "sample_rate": ...}``) unpack to ``key`` (padded waveform),
      ``f"{key}_lengths"``, and ``f"{key}_sample_rate"``.
    - Numeric scalar columns stack to 1D tensors; string/metadata columns and ``"_params"`` remain lists.
    """
    if not samples:
        return {}
    ragged_set = set(ragged_keys)
    keys = list(samples[0].keys())
    batch: dict[str, Any] = {}
    is_pad_map = isinstance(pad_value, Mapping)
    default_pad = pad_value.get("__default__", 0) if is_pad_map else pad_value
    for k in keys:
        vals = [s[k] for s in samples]
        if k == "_params":
            batch[k] = vals
            continue
        k_pad = pad_value.get(k, default_pad) if is_pad_map else default_pad
        collated, extras = _collate_sequence(vals, pad_value=k_pad, force_lengths=(k in ragged_set))
        batch[k] = collated
        for suffix, extra_val in extras.items():
            extra_key = f"{k}{suffix}"
            if extra_key not in batch:
                batch[extra_key] = extra_val
    return batch
