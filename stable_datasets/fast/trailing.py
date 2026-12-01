"""Opt-in ``torch.compile`` / ``jax.jit`` for custom callables, and trailing-op execution after Site-2 views.

Built-in high-volume trailing ops like separable ``GaussianBlur(23)`` and ``Normalize`` execute directly via
vectorized kernels right after Site-2 without breaking Site-1/Site-2 fusion. Plain custom callables run per sample;
``Compose(..., compile_custom_ops=True)`` is the explicit opt-in that compiles each of them with ``torch.compile``
(torch tensors) or ``jax.jit`` (JAX arrays), cached per backend, falling back to eager execution with a
``CompileFallbackWarning`` if compilation fails, and to plain eager execution for numpy / PIL inputs. Compilation is
always bypassed under ``custom_ops_reference(True)`` (``reference=True`` loaders and ``apply_batch``).

Nothing here imports ``torch`` or ``jax`` until a callable is actually compiled.
"""

from __future__ import annotations

import sys
from collections.abc import Callable, Sequence
from typing import Any, Literal

from ..transforms._custom_ops import custom_ops_reference, in_reference_mode


Kind = Literal["torch", "jax"]


def array_kind(x: Any) -> Kind | None:
    """``"torch"`` for a ``torch.Tensor``, ``"jax"`` for a ``jax.Array``, else ``None`` (numpy, PIL, ...)."""
    torch = sys.modules.get("torch")
    if torch is not None and isinstance(x, torch.Tensor):
        return "torch"
    jax = sys.modules.get("jax")
    if jax is not None and isinstance(x, getattr(jax, "Array", ())):
        return "jax"
    return None


def _warn_fallback(message: str) -> None:
    from ..fallbacks import warn_once
    from ..transforms.explain import CompileFallbackWarning

    warn_once(f"compile:{message}", message, category=CompileFallbackWarning, stacklevel=4)


class TrailingCompiled:
    """Callable wrapper applying ``torch.compile`` / ``jax.jit`` with a warned, clean eager fallback.

    Always executes the original eager callable unmodified when ``reference=True`` or ``enabled=False``. A compile or
    runtime failure emits one ``CompileFallbackWarning`` and permanently falls back to eager execution; an exception
    raised by the eager callable itself propagates unchanged.
    """

    def __init__(
        self,
        fn: Callable[..., Any],
        *,
        kind: Kind = "torch",
        enabled: bool = True,
        reference: bool = False,
        compile_fn: Callable[..., Any] | None = None,
        backend: str | None = None,
        mode: str | None = None,
        dynamic: bool = True,
        fullgraph: bool = False,
    ) -> None:
        if not callable(fn):
            raise TypeError(f"compile_trailing_op expects a callable, got {type(fn).__name__}")
        if kind not in ("torch", "jax"):
            raise ValueError(f"kind must be 'torch' or 'jax', got {kind!r}")
        self.fn = fn
        self.kind = kind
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
            self.fallback_reason = "compile_custom_ops=False"
        else:
            self._init_compile(compile_fn if compile_fn is not None else fn)

    def _fail(self, reason: str) -> None:
        self._compiled = None
        self._failed = True
        self.fallback_reason = reason
        name = getattr(self.fn, "__name__", type(self.fn).__name__)
        _warn_fallback(f"compile_custom_ops: {self.kind} compile of {name!r} failed ({reason}); running it eagerly")

    def _init_compile(self, target: Callable[..., Any]) -> None:
        try:
            if self.kind == "jax":
                import jax

                self._compiled = jax.jit(target)
                return
            import torch

            if not hasattr(torch, "compile"):
                self._fail("torch.compile unavailable")
                return
            kwargs: dict[str, Any] = {"dynamic": self.dynamic, "fullgraph": self.fullgraph}
            if self.backend is not None:
                kwargs["backend"] = self.backend
            if self.mode is not None:
                kwargs["mode"] = self.mode
            self._compiled = torch.compile(target, **kwargs)
        except Exception as exc:
            self._fail(f"{type(exc).__name__}: {exc}")

    @property
    def is_compiled(self) -> bool:
        return self._compiled is not None and not self._failed and not self.reference and self.enabled

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        if not self.is_compiled or self._compiled is None:
            return self.fn(*args, **kwargs)
        try:
            return self._compiled(*args, **kwargs)
        except Exception as exc:
            result = self.fn(*args, **kwargs)
            self._fail(f"{type(exc).__name__}: {exc}")
            return result

    def __repr__(self) -> str:
        name = getattr(self.fn, "__name__", type(self.fn).__name__)
        state = f"compiled[{self.kind}]" if self.is_compiled else f"eager({self.fallback_reason})"
        return f"TrailingCompiled({name!r}, state={state!r})"


def compile_trailing_op(fn: Callable[..., Any], **kwargs: Any) -> TrailingCompiled:
    """Wrap a custom callable with ``torch.compile`` / ``jax.jit`` (see :class:`TrailingCompiled`)."""
    return TrailingCompiled(fn, **kwargs)


def resolve_custom_callable(op: Any, x: Any) -> Callable[[Any], Any]:
    """The callable to run for ``op`` on input ``x``: the compiled variant for torch / JAX inputs (cached per
    backend on ``op``), the plain callable for reference mode and for numpy / PIL inputs."""
    if in_reference_mode():
        return op.fn
    kind = array_kind(x)
    if kind is None:
        return op.fn
    cached = op._compiled.get(kind)
    if cached is None:
        cached = op._compiled[kind] = TrailingCompiled(op.fn, kind=kind)
    return cached


def run_custom_callable_jax(op: Any, batch: Any) -> Any:
    """Run a per-sample callable over a JAX batch (``jax.jit(jax.vmap(fn))`` when ``compile_custom_ops`` is on)."""
    from .jax._core import require_jax, to_jax_array

    _, jnp = require_jax()
    fn = op.fn

    def _eager(xs: Any) -> Any:
        return jnp.stack([to_jax_array(fn(xs[i])) for i in range(xs.shape[0])])

    if not op.compile_custom_ops or in_reference_mode():
        return _eager(batch)
    cached = op._compiled.get("jax_batch")
    if cached is None:
        import jax

        cached = op._compiled["jax_batch"] = TrailingCompiled(_eager, kind="jax", compile_fn=jax.vmap(fn))
    return to_jax_array(cached(batch))


def trailing_arrays(ops: Sequence[Any], params: Sequence[Any]) -> dict[int, dict[str, Any]]:
    """The host arrays each built-in trailing op would copy to its device (:meth:`Op.device_arrays`), by op position."""
    from ..transforms.ops import Op

    out = {}
    for j, (op, p) in enumerate(zip(ops, params)):
        arrays = op.device_arrays(p) if isinstance(op, Op) else {}
        if arrays:
            out[j] = arrays
    return out


def stage_trailing(arrays: dict[int, dict[str, Any]], device: Any) -> dict[int, dict[str, Any]]:
    """Copy every trailing op's arrays to ``device`` as ONE buffer: ``{op position: {name: device tensor}}``.

    This is the main-process fallback of what a CPU worker does ahead of time (:class:`PackedViews` carries the same
    arrays), so a chain of N trailing ops costs one host-to-device copy instead of one per array.
    """
    from .views.launch import pack_launches, trailing_key

    flat = {trailing_key(j, name): a for j, named in arrays.items() for name, a in named.items()}
    if not flat:
        return {}
    return pack_launches([({}, flat)]).to(device).launch(0).trailing


def apply_staged(op: Any, xs: Any, params: Any, **kw: Any) -> Any:
    """``op.apply_batch_tensor(xs, params, **kw)`` with its device parameters copied in one transfer.

    For the whole-batch (audio / series / text) executors, which apply one op at a time: a CUDA ``xs`` gets the op's
    :meth:`Op.device_arrays` as one buffer, so e.g. a noise op's seeds, scales and flags are one copy, not three."""
    from ..transforms.ops import Op, staged_params

    device = getattr(xs, "device", None)
    if not isinstance(op, Op) or getattr(device, "type", "cpu") == "cpu":
        return op.apply_batch_tensor(xs, params, **kw)
    with staged_params(stage_trailing(trailing_arrays([op], [params]), device).get(0)):
        return op.apply_batch_tensor(xs, params, **kw)


def run_trailing_ops(
    ops: Sequence[Any],
    params: Sequence[Any],
    x: Any,
    *,
    reference: bool = False,
    staged: dict[int, dict[str, Any]] | None = None,
) -> Any:
    """Execute trailing ops cleanly after a Site-2 fused view kernel on a batched tensor ``x``.

    Built-in ops (e.g. separable ``GaussianBlur(23)``, ``Normalize``) run their vectorized ``apply_batch_tensor``.
    Plain custom callables run per sample, compiled when their ``Compose`` set ``compile_custom_ops=True`` unless
    ``reference=True``.

    ``staged`` holds the ops' device parameters when a worker already packed and the main stage already copied them
    (``ViewLaunch.trailing``). Without it a CUDA ``x`` stages them here in one copy; either way no op uploads a
    parameter of its own.
    """
    from ..transforms.ops import Op, staged_params

    if staged is None:
        device = getattr(x, "device", None)
        staged = (
            stage_trailing(trailing_arrays(ops, params), device) if getattr(device, "type", "cpu") != "cpu" else {}
        )
    cur = x
    with custom_ops_reference(reference):
        for j, (op, p) in enumerate(zip(ops, params)):
            if isinstance(op, Op):
                with staged_params(staged.get(j)):
                    cur = op.apply_batch_tensor(cur, p)
            else:
                cur = op.apply_batch(cur, p)
    return cur


def run_trailing_whole_batch(
    batch: Any,
    ops: Sequence[Any],
    params: Sequence[Any],
    *,
    jax_out: bool = False,
    reference: bool = False,
) -> Any:
    """Run trailing ``compile_custom_ops`` callables over a whole-batch Site-2 result dict (``audio`` / ``ts1d`` / ``text`` / ...).

    Each callable reads ``source`` from ``batch`` and writes ``target``: per sample on the batch's own device for
    torch (``torch.compile``d when opted in), ``jax.jit(jax.vmap(fn))`` for JAX arrays.
    """
    from ..transforms._paths import get_path, set_path

    out = batch
    with custom_ops_reference(reference):
        for op, p in zip(ops, params):
            for src, tgt in zip(op.sources, op.targets):
                val = get_path(out, src)
                res = run_custom_callable_jax(op, val) if jax_out else op.apply_batch_tensor(val, p, key=src)
                out = set_path(out, tgt, res)
    return out
