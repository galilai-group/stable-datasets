"""``Compose(..., compile_custom_ops=True)``: explicit opt-in torch.compile / jax.jit with warned eager fallback."""

from __future__ import annotations

import warnings

import numpy as np
import pytest
import torch

import stable_datasets.transforms as T
from stable_datasets.transforms._custom_ops import custom_ops_reference
from stable_datasets.transforms.kernels.trailing import (
    TrailingCompiled,
    array_kind,
    compile_trailing_op,
    run_custom_callable_jax,
    run_trailing_ops,
)
from stable_datasets.transforms.ops import _UnmarkedCallable


class _FakeCompiler:
    """Stands in for ``torch.compile``: records every wrap and every call of the wrapped function."""

    def __init__(self):
        self.wrapped: list = []
        self.calls = 0

    def __call__(self, fn, **kwargs):
        self.wrapped.append(fn)

        def _compiled(*args, **kw):
            self.calls += 1
            return fn(*args, **kw)

        return _compiled


@pytest.fixture
def fake_compile(monkeypatch):
    fake = _FakeCompiler()
    monkeypatch.setattr(torch, "compile", fake)
    return fake


def _double(x):
    return x * 2.0


def _batch(n=4):
    return {"image": torch.rand(n, 3, 16, 16)}


def test_compile_custom_ops_defaults_to_false_and_never_compiles_silently(fake_compile):
    tf = T.Compose(T.RandomCrop(8), _double, warn_fusion_breaks=False)
    assert tf.compile_custom_ops is False
    tf.apply_batch(_batch(), rng=np.random.default_rng(0))
    tf({"image": torch.rand(3, 16, 16)}, rng=np.random.default_rng(0))
    T.compile_pipeline(tf).apply_batch(_batch(), rng=np.random.default_rng(0))
    assert fake_compile.wrapped == [] and fake_compile.calls == 0


def test_compile_custom_ops_wraps_each_unrecognized_callable_once_and_matches_eager(fake_compile):
    def _shift(x):
        return x + 1.0

    kw = {"warn_fusion_breaks": False}
    eager = T.Compose(T.RandomCrop(8), _double, T.Flip(p=0.0), _shift, **kw)
    tf = T.Compose(T.RandomCrop(8), _double, T.Flip(p=0.0), _shift, compile_custom_ops=True, **kw)
    batch = _batch()
    params = eager.draw(np.random.default_rng(1), np.tile([16, 16], (4, 1)))
    want = eager.apply_batch(batch, params)
    for _ in range(3):
        got = tf.apply_batch(batch, params)
        torch.testing.assert_close(got["image"], want["image"])
    assert fake_compile.wrapped == [_double, _shift]  # cached: one wrap per callable, not per batch/sample
    assert fake_compile.calls == 2 * 4 * 3
    # compiled ops also run through the slot compiler and single-sample path
    out = T.compile_pipeline(tf).apply_batch(batch, params)
    torch.testing.assert_close(out["image"], want["image"])
    single = tf({"image": batch["image"][0]}, rng=np.random.default_rng(0))["image"]
    assert single.shape == (3, 8, 8)
    assert fake_compile.wrapped == [_double, _shift]


def test_compile_custom_ops_reaches_callables_nested_in_combinators(fake_compile):
    tf = T.Compose(
        T.MultiView([T.Compose(_double), T.RandomApply(lambda x: x + 1.0, p=1.0)]),
        T.RandomChoice([lambda x: x - 1.0, T.Flip(p=1.0)]),
        compile_custom_ops=True,
        warn_fusion_breaks=False,
    )
    wrappers = []

    def _collect(node):
        if isinstance(node, _UnmarkedCallable):
            wrappers.append(node)
        elif isinstance(node, T.Compose):
            [_collect(o) for o in node.ops]
        elif isinstance(node, T.MultiView):
            [_collect(b) for b in node.branches]
        elif isinstance(node, T.RandomApply):
            _collect(node.op)
        elif isinstance(node, T.RandomChoice):
            [_collect(o) for o in node.ops]

    _collect(tf)
    assert len(wrappers) == 3 and all(w.compile_custom_ops for w in wrappers)


def test_reference_mode_always_bypasses_compilation(fake_compile):
    tf = T.Compose(_double, compile_custom_ops=True, warn_fusion_breaks=False)
    pipe = T.compile_pipeline(tf, input_keys=["image"])
    batch = _batch()
    ref = pipe.apply_batch(batch, rng=np.random.default_rng(0), reference=True)
    assert fake_compile.wrapped == [] and fake_compile.calls == 0
    torch.testing.assert_close(ref["image"], batch["image"] * 2.0)
    with custom_ops_reference(True):
        tf.apply_batch(batch, rng=np.random.default_rng(0))
    assert fake_compile.calls == 0
    pipe.apply_batch(batch, rng=np.random.default_rng(0))
    assert fake_compile.calls == 4


def test_compile_failure_warns_and_falls_back_to_eager(monkeypatch):
    def _broken_compile(fn, **kwargs):
        raise RuntimeError("synthetic compile failure")

    monkeypatch.setattr(torch, "compile", _broken_compile)
    tf = T.Compose(_double, compile_custom_ops=True, warn_fusion_breaks=False)
    batch = _batch()
    with pytest.warns(T.CompileFallbackWarning, match="synthetic compile failure"):
        out = tf.apply_batch(batch, rng=np.random.default_rng(0))
    torch.testing.assert_close(out["image"], batch["image"] * 2.0)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        out2 = tf.apply_batch(batch, rng=np.random.default_rng(0))  # one warning per callable, then plain eager
    torch.testing.assert_close(out2["image"], batch["image"] * 2.0)


def test_runtime_compile_failure_falls_back_with_warning_but_real_errors_propagate(monkeypatch):
    def _compile_to_failing(fn, **kwargs):
        def _boom(*a, **k):
            raise RuntimeError("synthetic dynamo failure")

        return _boom

    monkeypatch.setattr(torch, "compile", _compile_to_failing)
    tf = T.Compose(_double, compile_custom_ops=True, warn_fusion_breaks=False)
    batch = _batch(2)
    with pytest.warns(T.CompileFallbackWarning, match="synthetic dynamo failure"):
        out = tf.apply_batch(batch, rng=np.random.default_rng(0))
    torch.testing.assert_close(out["image"], batch["image"] * 2.0)

    def _raises(x):
        raise ValueError("user bug")

    bad = T.Compose(_raises, compile_custom_ops=True, warn_fusion_breaks=False)
    with pytest.raises(ValueError, match="user bug"):
        bad({"image": torch.rand(3, 8, 8)}, rng=np.random.default_rng(0))


def test_non_tensor_inputs_run_eagerly_without_compiling(fake_compile):
    tf = T.Compose(lambda x: x + 1, compile_custom_ops=True, warn_fusion_breaks=False)
    out = tf({"image": np.zeros((3, 4, 4), dtype=np.float32)}, rng=np.random.default_rng(0))["image"]
    assert isinstance(out, np.ndarray) and np.all(out == 1)
    assert fake_compile.wrapped == []
    assert array_kind(np.zeros(2)) is None and array_kind(torch.zeros(2)) == "torch"


def test_real_torch_compile_smoke_matches_eager_or_falls_back_cleanly():
    def _affine(x):
        return x * 0.75 + 0.1

    tf = T.Compose(_affine, compile_custom_ops=True, warn_fusion_breaks=False)
    x = {"image": torch.rand(3, 8, 8)}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        got = tf(x, rng=np.random.default_rng(0))["image"]
    torch.testing.assert_close(got, _affine(x["image"]))


def test_trailing_compiled_helper_reference_and_kind_validation():
    wrapped = compile_trailing_op(_double, reference=True)
    assert isinstance(wrapped, TrailingCompiled) and wrapped.is_compiled is False
    assert wrapped.fallback_reason == "reference=True"
    assert compile_trailing_op(_double, enabled=False).fallback_reason == "compile_custom_ops=False"
    with pytest.raises(ValueError):
        TrailingCompiled(_double, kind="numpy")
    ops = T.Compose(_double, warn_fusion_breaks=False).ops
    x = torch.rand(2, 3, 4, 4)
    torch.testing.assert_close(run_trailing_ops(ops, ({},), x, reference=True), x * 2.0)


# ---------------------------------------------------------------------------------------------------------------
# JAX
# ---------------------------------------------------------------------------------------------------------------
@pytest.fixture
def jax():
    return pytest.importorskip("jax")


def test_compile_custom_ops_uses_jax_jit_for_jax_arrays(jax, monkeypatch):
    jnp = jax.numpy
    calls = []
    real_jit = jax.jit

    def _spy_jit(fn, *a, **k):
        calls.append(fn)
        return real_jit(fn, *a, **k)

    monkeypatch.setattr(jax, "jit", _spy_jit)

    def _scale(x):
        return x * 3.0

    tf = T.Compose(_scale, compile_custom_ops=True, warn_fusion_breaks=False)
    x = jnp.ones((3, 4, 4), dtype=jnp.float32)
    for _ in range(3):
        out = tf({"image": x}, rng=np.random.default_rng(0))["image"]
    assert array_kind(out) == "jax" and bool(jnp.all(out == 3.0))
    assert calls == [_scale]  # cached per backend

    off = T.Compose(_scale, warn_fusion_breaks=False)
    off({"image": x}, rng=np.random.default_rng(0))
    assert calls == [_scale]


def test_jax_jit_failure_warns_and_falls_back_to_eager(jax):
    jnp = jax.numpy

    def _branchy(x):
        return x * 2.0 if float(x.sum()) > 0 else x  # not traceable under jit

    tf = T.Compose(_branchy, compile_custom_ops=True, warn_fusion_breaks=False)
    x = jnp.ones((3, 4, 4), dtype=jnp.float32)
    with pytest.warns(T.CompileFallbackWarning):
        out = tf({"image": x}, rng=np.random.default_rng(0))["image"]
    assert bool(jnp.all(out == 2.0))


def test_jax_trailing_callable_runs_per_sample_and_compiles_only_when_opted_in(jax):
    from stable_datasets.transforms.kernels.jax import run_trailing_ops_jax

    jnp = jax.numpy

    batch = jnp.arange(2 * 4 * 4 * 3, dtype=jnp.float32).reshape(2, 4, 4, 3)
    plain = T.Compose(lambda x: x - x.mean(), warn_fusion_breaks=False).ops[0]
    opted = T.Compose(lambda x: x - x.mean(), compile_custom_ops=True, warn_fusion_breaks=False).ops[0]
    want = run_trailing_ops_jax((plain,), ({},), batch)
    # per-sample semantics: each sample is centred by its own mean
    assert bool(jnp.allclose(want.mean(axis=(1, 2, 3)), 0.0, atol=1e-4))
    got = run_trailing_ops_jax((opted,), ({},), batch)
    assert bool(jnp.allclose(got, want, atol=1e-5))
    assert set(opted._compiled) == {"jax_batch"} and not plain._compiled
    with custom_ops_reference(True):
        ref = run_custom_callable_jax(opted, batch)
    assert bool(jnp.allclose(ref, want, atol=1e-5))
