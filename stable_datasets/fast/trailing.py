"""Optional ``torch.compile`` fallback helper for uncommon trailing ops after Site-2 fused views.

Built-in high-volume trailing ops like separable ``GaussianBlur(23)`` and ``Normalize`` execute directly via
vectorized PyTorch kernels right after Site-2 without breaking Site-1/Site-2 fusion. Uncommon trailing ops
(custom tensor ops or ``Opaque`` callables) can opt into ``compile_trailing_op(...)`` which wraps ``torch.compile``
with safe eager fallback and always bypasses compilation when ``reference=True``.
"""

from __future__ import annotations

import weakref
from collections.abc import Callable, Sequence
from typing import Any


class TrailingCompiled:
    """Thin callable wrapper applying optional ``torch.compile`` with safe eager fallback.

    Always executes the original eager callable unmodified when ``reference=True`` or ``enabled=False``.
    """

    def __init__(
        self,
        fn: Callable[..., Any],
        *,
        enabled: bool = True,
        reference: bool = False,
        backend: str | None = None,
        mode: str | None = None,
        dynamic: bool = True,
        fullgraph: bool = False,
    ) -> None:
        if not callable(fn):
            raise TypeError(f"compile_trailing_op expects a callable, got {type(fn).__name__}")
        self.fn = fn
        self.enabled = bool(enabled)
        self.reference = bool(reference)
        self.backend = backend
        self.mode = mode
        self.dynamic = bool(dynamic)
        self.fullgraph = bool(fullgraph)
        self._compiled: Callable[..., Any] | None = None
        self._failed: bool = False
        self.fallback_reason: str | None = None

        if self.reference:
            self.fallback_reason = "reference=True"
        elif not self.enabled:
            self.fallback_reason = "compile_trailing=False"
        else:
            self._init_compile()

    def _init_compile(self) -> None:
        try:
            import torch

            if not hasattr(torch, "compile"):
                self._failed = True
                self.fallback_reason = "torch.compile unavailable"
                return
            kwargs: dict[str, Any] = {"dynamic": self.dynamic, "fullgraph": self.fullgraph}
            if self.backend is not None:
                kwargs["backend"] = self.backend
            if self.mode is not None:
                kwargs["mode"] = self.mode
            self._compiled = torch.compile(self.fn, **kwargs)
        except Exception as exc:  # pragma: no cover - defensive across torch versions
            self._compiled = None
            self._failed = True
            self.fallback_reason = f"torch.compile unavailable: {exc}"

    @property
    def is_compiled(self) -> bool:
        return self._compiled is not None and not self._failed and not self.reference and self.enabled

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        if not self.is_compiled or self._compiled is None:
            return self.fn(*args, **kwargs)
        try:
            return self._compiled(*args, **kwargs)
        except Exception as exc:
            # Cleanly fall back to eager execution if Dynamo/Inductor rejects a custom op at runtime.
            self._compiled = None
            self._failed = True
            self.fallback_reason = f"torch.compile runtime fallback: {exc}"
            return self.fn(*args, **kwargs)

    def __repr__(self) -> str:
        name = getattr(self.fn, "__name__", type(self.fn).__name__)
        state = "compiled" if self.is_compiled else f"eager({self.fallback_reason})"
        return f"TrailingCompiled({name!r}, state={state!r})"


def compile_trailing_op(
    fn: Callable[..., Any],
    *,
    enabled: bool = True,
    reference: bool = False,
    backend: str | None = None,
    mode: str | None = None,
    dynamic: bool = True,
    fullgraph: bool = False,
) -> TrailingCompiled:
    """Wrap an uncommon trailing op with optional ``torch.compile`` (always bypassed when ``reference=True``)."""
    return TrailingCompiled(
        fn,
        enabled=enabled,
        reference=reference,
        backend=backend,
        mode=mode,
        dynamic=dynamic,
        fullgraph=fullgraph,
    )


_TRAILING_CACHE: weakref.WeakKeyDictionary[Any, TrailingCompiled] = weakref.WeakKeyDictionary()


def _get_compiled_op_callable(op: Any, *, backend: str | None = None, mode: str | None = None) -> TrailingCompiled:
    cached = _TRAILING_CACHE.get(op)
    if cached is not None and cached.backend == backend and cached.mode == mode:
        return cached
    fn = op.fn if hasattr(op, "fn") and callable(op.fn) else None
    if fn is None:
        raise TypeError(f"Cannot compile trailing op {op!r}")
    wrapped = compile_trailing_op(fn, enabled=True, reference=False, backend=backend, mode=mode)
    try:
        _TRAILING_CACHE[op] = wrapped
    except TypeError:
        pass
    return wrapped


def run_trailing_ops(
    ops: Sequence[Any],
    params: Sequence[Any],
    x: Any,
    *,
    compile_trailing: bool = False,
    reference: bool = False,
    compile_backend: str | None = None,
    compile_mode: str | None = None,
) -> Any:
    """Execute trailing ops cleanly after a Site-2 fused view kernel on a batched tensor ``x``.

    Built-in ops (e.g. separable ``GaussianBlur(23)``, ``Normalize``) run their vectorized ``apply_batch_tensor``.
    Uncommon callable trailing ops (``Opaque`` / raw callables) optionally run via ``torch.compile`` when
    ``compile_trailing=True`` and ``reference=False``.
    """
    from ..transforms.ops import Op, Opaque, _UnmarkedCallable

    cur = x
    for op, p in zip(ops, params):
        if isinstance(op, (Opaque, _UnmarkedCallable)) and compile_trailing and not reference:
            runner = _get_compiled_op_callable(op, backend=compile_backend, mode=compile_mode)
            cur = runner(cur)
        elif isinstance(op, Op):
            cur = op.apply_batch_tensor(cur, p)
        else:
            cur = op.apply_batch(cur, p)
    return cur
