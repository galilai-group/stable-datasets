"""Optional ``torch.compile`` of the fused 1D / audio / text kernels, cached per kernel and falling back to eager."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any


_COMPILED_CACHE: dict[tuple[Any, ...], Callable] = {}


def maybe_compile(fn: Callable, cache_key: tuple[Any, ...], *, use_compile: bool) -> Callable:
    if not use_compile:
        return fn
    cached = _COMPILED_CACHE.get(cache_key)
    if cached is not None:
        return cached
    import torch

    if not hasattr(torch, "compile"):
        return fn
    try:
        compiled = torch.compile(fn)
    except Exception:
        _COMPILED_CACHE[cache_key] = fn
        return fn

    def _safe_compiled(*args, **kwargs):
        try:
            return compiled(*args, **kwargs)
        except Exception:
            # No C++ toolchain / Triton: fall back to eager for this kernel from now on.
            _COMPILED_CACHE[cache_key] = fn
            return fn(*args, **kwargs)

    _COMPILED_CACHE[cache_key] = _safe_compiled
    return _safe_compiled
