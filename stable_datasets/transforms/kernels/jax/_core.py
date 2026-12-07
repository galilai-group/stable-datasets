"""Core JAX backend utilities: optional import guard, batch conversion, layout conversion, and stateless PRNG.

``jax`` is strictly optional — importing this module never imports ``jax``. All JAX imports happen lazily inside
``jax_available()``, ``require_jax()``, and kernel execution functions.
"""

from __future__ import annotations

import importlib
import math
import sys
from collections.abc import Mapping
from typing import Any, Literal

import numpy as np


BackendType = Literal["torch", "jax"]
LayoutType = Literal["NCHW", "NHWC"]

_VALID_BACKENDS = ("torch", "jax")
_VALID_LAYOUTS = ("NCHW", "NHWC")
_MASK32 = 0xFFFFFFFF


def jax_available() -> bool:
    """Return True when ``jax`` is importable in the current Python environment."""
    if "jax" in sys.modules:
        return sys.modules["jax"] is not None
    try:
        importlib.import_module("jax")
        return True
    except ImportError:
        return False


def require_jax():
    """Import and return ``(jax, jax.numpy)``, raising a clear ``ImportError`` if ``jax`` is unavailable."""
    try:
        jax = importlib.import_module("jax")
        jnp = importlib.import_module("jax.numpy")
    except ImportError as exc:
        raise ImportError(
            "JAX backend requested (backend='jax'), but `jax` is not installed. "
            "Install it with `pip install jax` (or `pip install stable-datasets[jax]`)."
        ) from exc
    if jax is None or jnp is None:
        raise ImportError(
            "JAX backend requested (backend='jax'), but `jax` is not installed. "
            "Install it with `pip install jax` (or `pip install stable-datasets[jax]`)."
        )
    return jax, jnp


def to_unit_float(x):
    """``x`` as float for arithmetic: uint8 (8-bit image data) is scaled to ``[0, 1]``, other dtypes are cast as is."""
    _, jnp = require_jax()
    if jnp.issubdtype(x.dtype, jnp.floating):
        return x
    y = x.astype(jnp.float32)
    return y / jnp.float32(255) if x.dtype == jnp.uint8 else y


def resolve_backend_layout(
    backend: str = "torch",
    layout: str | None = None,
) -> tuple[BackendType, LayoutType]:
    """Validate and resolve ``(backend, layout)``.

    Defaults:
    - ``backend="torch"`` -> ``layout="NCHW"``
    - ``backend="jax"`` -> ``layout="NHWC"`` (also verifies ``jax`` is installed)
    """
    b = str(backend).strip().lower()
    if b not in _VALID_BACKENDS:
        raise ValueError(f"backend must be one of {_VALID_BACKENDS}, got {backend!r}")
    if b == "jax":
        require_jax()
    if layout is None:
        lay = "NHWC" if b == "jax" else "NCHW"
    else:
        lay = str(layout).strip().upper()
        if lay not in _VALID_LAYOUTS:
            raise ValueError(f"layout must be one of {_VALID_LAYOUTS}, got {layout!r}")
    return b, lay  # type: ignore[return-value]


def is_jax_array(x: Any) -> bool:
    """Return True if ``x`` is a ``jax.Array`` without triggering an eager ``import jax``."""
    jax_mod = sys.modules.get("jax")
    if jax_mod is None:
        return False
    arr_type = getattr(jax_mod, "Array", None)
    return arr_type is not None and isinstance(x, arr_type)


def to_numpy(x: Any) -> np.ndarray:
    """Convert a torch Tensor, jax.Array, or array-like to a NumPy ndarray."""
    if isinstance(x, np.ndarray):
        return x
    if hasattr(x, "detach") and hasattr(x, "cpu"):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def to_jax_array(x: Any):
    """Convert a NumPy ndarray, torch.Tensor, or jax.Array into a ``jax.Array``."""
    _, jnp = require_jax()
    if is_jax_array(x):
        return x
    if isinstance(x, np.ndarray):
        return jnp.asarray(x)
    if hasattr(x, "detach") and hasattr(x, "cpu"):
        return jnp.asarray(x.detach().cpu().numpy())
    return jnp.asarray(x)


def to_jax_batch(obj: Any, *, _preserve_keys: frozenset[str] = frozenset({"_params"})) -> Any:
    """Recursively convert tensors and arrays in a batch into ``jax.Array``s.

    Preserves plain dict structure, nested ``MultiView`` dicts/lists, and non-array metadata
    (strings, ``None``, ``_params``, Python scalar metadata such as ``batch``).
    """
    _, jnp = require_jax()

    if is_jax_array(obj):
        return obj
    if isinstance(obj, np.ndarray):
        return jnp.asarray(obj)
    if hasattr(obj, "detach") and hasattr(obj, "cpu") and hasattr(obj, "shape"):
        return jnp.asarray(obj.detach().cpu().numpy())
    if isinstance(obj, Mapping):
        out: dict[str, Any] = {}
        for k, v in obj.items():
            if k in _preserve_keys:
                out[k] = v
            else:
                out[k] = to_jax_batch(v, _preserve_keys=_preserve_keys)
        return out
    if isinstance(obj, list):
        return [to_jax_batch(v, _preserve_keys=_preserve_keys) for v in obj]
    if isinstance(obj, tuple):
        return tuple(to_jax_batch(v, _preserve_keys=_preserve_keys) for v in obj)
    return obj


def to_numpy_batch(obj: Any, *, _preserve_keys: frozenset[str] = frozenset({"_params"})) -> Any:
    """Recursively convert ``jax.Array``s in a batch to NumPy (used to cross spawned-worker IPC boundaries)."""
    if is_jax_array(obj):
        return np.asarray(obj)
    if isinstance(obj, Mapping):
        return {k: (v if k in _preserve_keys else to_numpy_batch(v)) for k, v in obj.items()}
    if isinstance(obj, list):
        return [to_numpy_batch(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(to_numpy_batch(v) for v in obj)
    return obj


def convert_nchw_to_layout(arr: Any, layout: LayoutType, *, kind: str = "img2d") -> Any:
    """Convert an array from canonical NCHW/channels-first layout to ``layout`` (``"NCHW"`` or ``"NHWC"``).

    Supported ``kind`` values:
    - ``"img2d"``: ``(B, C, H, W)`` -> ``(B, H, W, C)`` when ``layout == "NHWC"`` (3D ``(B, H, W)`` unchanged).
    - ``"video"``: ``(B, T, C, H, W)`` -> ``(B, T, H, W, C)`` when ``layout == "NHWC"``.
    - ``"vol3d"``: ``(B, C, D, H, W)`` -> ``(B, D, H, W, C)`` when ``layout == "NHWC"`` (4D ``(B, D, H, W)`` unchanged).
    - ``"patches_unflat"``: ``(..., S, C, ph, pw)`` -> ``(..., S, ph, pw, C)`` when ``layout == "NHWC"``.
    """
    if layout == "NCHW":
        return arr
    _, jnp = require_jax()
    nd = arr.ndim
    if kind == "img2d":
        if nd == 4:
            return jnp.transpose(arr, (0, 2, 3, 1))
        return arr
    if kind == "video":
        if nd == 5:
            return jnp.transpose(arr, (0, 1, 3, 4, 2))
        return arr
    if kind == "vol3d":
        if nd == 5:
            return jnp.transpose(arr, (0, 2, 3, 4, 1))
        return arr
    if kind == "patches_unflat":
        if nd >= 4:
            axes = (*range(nd - 3), nd - 2, nd - 1, nd - 3)
            return jnp.transpose(arr, axes)
        return arr
    return arr


def _mix32_jax(z):
    """MurmurHash3 32-bit finalizer in pure ``uint32`` JAX arithmetic (bit-exact with the PyTorch ``_mix32``)."""
    _, jnp = require_jax()
    z = z.astype(jnp.uint32)
    z = (z ^ jnp.right_shift(z, jnp.uint32(16))) * jnp.uint32(0x85EBCA6B)
    z = (z ^ jnp.right_shift(z, jnp.uint32(13))) * jnp.uint32(0xC2B2AE35)
    return z ^ jnp.right_shift(z, jnp.uint32(16))


def stateless_uniform_jax(shape: tuple[int, ...], seeds, *, dtype=None):
    """Deterministic uniform ``(0, 1)`` JAX array matching the PyTorch ``_stateless_uniform`` bit-for-bit."""
    _, jnp = require_jax()
    out_dtype = jnp.float32 if dtype is None else dtype
    seeds_u32 = jnp.asarray(seeds, dtype=jnp.uint32)

    if seeds_u32.ndim == 0:
        numel = math.prod(shape)
        idx = jnp.arange(numel, dtype=jnp.uint32) & jnp.uint32(0x7FFFFFFF)
        h = _mix32_jax(seeds_u32 ^ (idx * jnp.uint32(0x9E3779B1)))
        u = (h.astype(jnp.float32) + jnp.float32(0.5)) * jnp.float32(1.0 / 4294967296.0)
        return u.reshape(shape).astype(out_dtype)

    per_sample = math.prod(shape[1:])
    idx = (jnp.arange(per_sample, dtype=jnp.uint32) & jnp.uint32(0x7FFFFFFF))[None, :]
    s = seeds_u32[:, None]
    h = _mix32_jax(s ^ (idx * jnp.uint32(0x9E3779B1)))
    u = (h.astype(jnp.float32) + jnp.float32(0.5)) * jnp.float32(1.0 / 4294967296.0)
    return u.reshape(shape).astype(out_dtype)


def stateless_randn_jax(shape: tuple[int, ...], seeds, *, dtype=None):
    """Deterministic standard normal JAX array (Box-Muller over Murmur3) matching the PyTorch ``_stateless_randn``."""
    _, jnp = require_jax()
    out_dtype = jnp.float32 if dtype is None else dtype
    seeds_u32 = jnp.asarray(seeds, dtype=jnp.uint32)

    if seeds_u32.ndim == 0:
        numel = math.prod(shape)
        if numel == 0:
            return jnp.empty(shape, dtype=out_dtype)
        half = (numel + 1) // 2
        idx = jnp.arange(half, dtype=jnp.uint32) & jnp.uint32(0x7FFFFFFF)
        k1 = seeds_u32 ^ (idx * jnp.uint32(0x9E3779B1))
        k2 = (seeds_u32 + jnp.uint32(0x7F4A7C15)) ^ ((idx + jnp.uint32(half)) * jnp.uint32(0x85EBCA6B))
        u1 = (_mix32_jax(k1).astype(jnp.float32) + jnp.float32(0.5)) * jnp.float32(1.0 / 4294967296.0)
        u2 = (_mix32_jax(k2).astype(jnp.float32) + jnp.float32(0.5)) * jnp.float32(1.0 / 4294967296.0)
        r = jnp.sqrt(jnp.float32(-2.0) * jnp.log(u1))
        theta = jnp.float32(2.0 * math.pi) * u2
        z = jnp.concatenate([r * jnp.cos(theta), r * jnp.sin(theta)], axis=0)[:numel]
        return z.reshape(shape).astype(out_dtype)

    b = shape[0]
    per_sample = math.prod(shape[1:])
    if b == 0 or per_sample == 0:
        return jnp.empty(shape, dtype=out_dtype)
    half = (per_sample + 1) // 2
    idx = (jnp.arange(half, dtype=jnp.uint32) & jnp.uint32(0x7FFFFFFF))[None, :]
    s = seeds_u32[:, None]
    k1 = s ^ (idx * jnp.uint32(0x9E3779B1))
    k2 = (s + jnp.uint32(0x7F4A7C15)) ^ ((idx + jnp.uint32(half)) * jnp.uint32(0x85EBCA6B))
    u1 = (_mix32_jax(k1).astype(jnp.float32) + jnp.float32(0.5)) * jnp.float32(1.0 / 4294967296.0)
    u2 = (_mix32_jax(k2).astype(jnp.float32) + jnp.float32(0.5)) * jnp.float32(1.0 / 4294967296.0)
    r = jnp.sqrt(jnp.float32(-2.0) * jnp.log(u1))
    theta = jnp.float32(2.0 * math.pi) * u2
    z = jnp.concatenate([r * jnp.cos(theta), r * jnp.sin(theta)], axis=1)[:, :per_sample]
    return z.reshape(shape).astype(out_dtype)
