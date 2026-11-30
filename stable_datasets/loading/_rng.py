"""Stateless per-sample transform randomness for ``PlanLoader``.

A batch of transform parameters used to come from one generator keyed on ``(seed, epoch, batch_index)``, so a sample's
augmentation depended on which batch it landed in. That ties the stream to ``batch_size`` and to how the epoch was
sharded. :class:`SampleRngs` keys every random value on ``(seed, epoch, sample_pos, draw_counter, sub_index)`` instead,
where ``sample_pos`` is the sample's position in the epoch permutation, ``draw_counter`` numbers the RNG calls a
pipeline's ``draw`` makes and ``sub_index`` the column within one call. The stream no longer depends on
``num_workers``, ``batch_size``, ``world_size`` or where a run was resumed, so a resumed run reproduces the
uninterrupted augmentation stream exactly.

:class:`CounterRng` is the batch ``rng`` ``Op.draw`` receives: a counter-based SplitMix64 generator evaluated for the
whole batch in a handful of vectorized ``uint64`` NumPy operations per call. ``Op.draw`` stays one vectorized call per
op, with no per-sample generator objects or Python loops. It implements the methods the library's ops use (``random``,
``uniform``, ``integers``, ``standard_normal``, ``normal``, ``choice`` with replacement). A custom ``draw`` that calls
anything else (``permutation``, ``shuffle``, scalar draws, ...) transparently takes a per-sample fallback with one
``numpy.random.Generator`` per sample, which is correct but about 50 times slower.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

import numpy as np


_STREAM_TAG = 0x53414D50  # "SAMP": keeps this stream disjoint from other (seed, epoch, ...) keyed generators
_MASK = (1 << 64) - 1
_GAMMA = np.uint64(0x9E3779B97F4A7C15)
_M1 = np.uint64(0xBF58476D1CE4E5B9)
_M2 = np.uint64(0x94D049BB133111EB)
_SUB_BITS = 24  # draw_counter lives above this many bits of the per-call element index
_INV53 = 2.0**-53
_INV24 = 2.0**-24


def sample_rng(seed: int, epoch: int, sample_pos: int) -> np.random.Generator:
    """Per-sample ``numpy`` generator keyed on ``(seed, epoch, sample_pos)`` (the fallback for exotic ``draw``s)."""
    return np.random.default_rng([int(seed), int(epoch), int(sample_pos), _STREAM_TAG])


def _mix_int(z: int) -> int:
    z &= _MASK
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & _MASK
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & _MASK
    return z ^ (z >> 31)


def _mix(z: np.ndarray) -> np.ndarray:
    """SplitMix64 finalizer over a ``uint64`` array (wrapping arithmetic)."""
    z = (z ^ (z >> np.uint64(30))) * _M1
    z = (z ^ (z >> np.uint64(27))) * _M2
    return z ^ (z >> np.uint64(31))


class UnsupportedRngCall(Exception):
    """A ``draw`` used an RNG method :class:`CounterRng` does not provide; the caller falls back per sample."""


class CounterRng:
    """Vectorized counter-based RNG: row ``j`` of every draw depends only on ``(seed, epoch, positions[j])`` and on
    which call it is (``draw_counter``) and which column of that call (``sub_index``), never on the other rows.

    Every method takes a ``size`` whose leading axis is the number of samples. Each output element is the SplitMix64
    output at stream index ``draw_counter << 24 | sub_index`` of a stream seeded by the sample's key, a few vectorized
    ``uint64`` operations per element. Quality is that of SplitMix64 (passes BigCrush); the library only needs
    reproducibility and decorrelation across samples, calls and columns.
    """

    def __init__(self, seed: int, epoch: int, positions: Any):
        self.positions = np.asarray(positions, dtype=np.int64)
        key = _mix_int(_mix_int(_mix_int(int(seed) + 0x9E3779B97F4A7C15) ^ (int(epoch) & _MASK)) + _STREAM_TAG)
        pos = self.positions.astype(np.uint64)
        self._base = _mix(np.uint64(key) + (pos + np.uint64(1)) * _GAMMA)
        self.counter = 0

    @property
    def n(self) -> int:
        return len(self.positions)

    def _shape(self, size: Any) -> tuple[int, ...]:
        if size is None:
            raise UnsupportedRngCall("scalar draws are not per-sample")
        shape = (int(size),) if np.isscalar(size) else tuple(int(v) for v in size)
        if not shape or shape[0] != self.n:
            raise UnsupportedRngCall(f"size {size!r} does not lead with the batch axis ({self.n} samples)")
        return shape

    def _u64(self, shape: tuple[int, ...]) -> np.ndarray:
        """``uint64`` array of ``shape`` for the next call; advances the call counter."""
        k = int(np.prod(shape[1:], dtype=np.int64)) if len(shape) > 1 else 1
        if k >= 1 << _SUB_BITS:
            raise UnsupportedRngCall("too many values per sample")
        first = (self.counter << _SUB_BITS) + 1
        self.counter += 1
        if k == 1:
            return _mix(self._base + np.uint64((first * 0x9E3779B97F4A7C15) & _MASK)).reshape(shape)
        idx = np.uint64(first) + np.arange(k, dtype=np.uint64)
        return _mix(self._base[:, None] + idx[None, :] * _GAMMA).reshape(shape)

    def random(self, size: Any = None, dtype: Any = np.float64, out: Any = None) -> np.ndarray:
        u = self._u64(self._shape(size))
        if np.dtype(dtype) == np.float32:
            return (u >> np.uint64(40)).astype(np.float32) * np.float32(_INV24)
        return (u >> np.uint64(11)).astype(np.float64) * _INV53

    def uniform(self, low: Any = 0.0, high: Any = 1.0, size: Any = None) -> np.ndarray:
        low, high = np.asarray(low, dtype=np.float64), np.asarray(high, dtype=np.float64)
        return low + (high - low) * self.random(size)

    def standard_normal(self, size: Any = None, dtype: Any = np.float64, out: Any = None) -> np.ndarray:
        shape = self._shape(size)
        u = self.random((shape[0], 2 * int(np.prod(shape[1:], dtype=np.int64)))) if len(shape) > 1 else None
        if u is None:
            u = self.random((shape[0], 2))
        k = u.shape[1] // 2
        r = np.sqrt(-2.0 * np.log(1.0 - u[:, :k]))
        z = (r * np.cos(2.0 * np.pi * u[:, k:])).reshape(shape)
        return z.astype(dtype, copy=False)

    def normal(self, loc: Any = 0.0, scale: Any = 1.0, size: Any = None) -> np.ndarray:
        return np.asarray(loc) + np.asarray(scale) * self.standard_normal(size)

    def integers(self, low: Any, high: Any = None, size: Any = None, dtype: Any = np.int64, endpoint: bool = False):
        if high is None:
            low, high = 0, low
        low, high = np.asarray(low, dtype=np.int64), np.asarray(high, dtype=np.int64)
        span = high - low + (1 if endpoint else 0)
        if (span <= 0).any():
            raise ValueError("low >= high")
        u = self._u64(self._shape(size))
        top = int(span.max())
        if top <= 1 << 32:
            off = ((u >> np.uint64(32)) * span.astype(np.uint64)) >> np.uint64(32)
        else:
            off = u % span.astype(np.uint64)
        return (low + off.astype(np.int64)).astype(dtype, copy=False)

    def choice(self, a: Any, size: Any = None, replace: bool = True, p: Any = None) -> np.ndarray:
        if not replace:
            raise UnsupportedRngCall("choice without replacement")
        items = None
        if not np.isscalar(a):
            items = np.asarray(a)
            a = len(items)
        a = int(a)
        if p is None:
            idx = self.integers(0, a, size)
        else:
            cum = np.cumsum(np.asarray(p, dtype=np.float64))
            idx = np.minimum(np.searchsorted(cum / cum[-1], self.random(size), side="right"), a - 1).astype(np.int64)
        return idx if items is None else items[idx]

    def __getattr__(self, name: str) -> Any:
        if name.startswith("__"):
            raise AttributeError(name)
        raise UnsupportedRngCall(f"CounterRng does not implement rng.{name}()")


class SampleRngs:
    """The randomness of one batch: sample ``i`` is keyed on ``(seed, epoch, positions[i])``.

    ``positions[i]`` is the epoch-permutation position of the batch's i-th sample. Passing a ``SampleRngs`` where a
    generator is expected (see :func:`draw_params`) makes every draw per sample and independent of batch composition.
    The call counter persists across the several ``draw``s of one batch (CPU prefix then GPU suffix), so each call of
    the whole pipeline gets a distinct stream.
    """

    __slots__ = ("seed", "epoch", "positions", "_gens", "_counter_rng")

    def __init__(self, seed: int, epoch: int, positions: Any):
        self.seed = int(seed)
        self.epoch = int(epoch)
        self.positions = np.asarray(positions, dtype=np.int64)
        self._gens: list[np.random.Generator | None] = [None] * len(self.positions)
        self._counter_rng: CounterRng | None = None

    def __len__(self) -> int:
        return len(self.positions)

    @property
    def counter(self) -> CounterRng:
        if self._counter_rng is None:
            self._counter_rng = CounterRng(self.seed, self.epoch, self.positions)
        return self._counter_rng

    def generator(self, i: int) -> np.random.Generator:
        g = self._gens[i]
        if g is None:
            g = self._gens[i] = sample_rng(self.seed, self.epoch, int(self.positions[i]))
        return g

    def draw(self, draw: Callable[[Any, Any], Any], shapes: Any) -> Any:
        """``draw(rng, shapes)`` for the whole batch in one vectorized call, with per-sample deterministic values."""
        crng = self.counter
        before = crng.counter
        try:
            return draw(crng, shapes)
        except UnsupportedRngCall:
            crng.counter = before
        return self._draw_per_sample(draw, shapes)

    def _draw_per_sample(self, draw: Callable[[Any, Any], Any], shapes: Any) -> Any:
        """Fallback: ``draw(generator, shapes)`` once per sample on that sample's shape row, merged into batch params."""
        n = len(self)
        if n == 0:
            return draw(np.random.default_rng(0), _slice_shapes(shapes, 0, 0))
        parts = [draw(self.generator(i), _slice_shapes(shapes, i, i + 1)) for i in range(n)]
        if n == 1:
            return parts[0]
        # Throwaway draws of 2 and 3 samples reveal which parameter leaves carry a batch axis (and which are batch
        # constants such as grid sizes); they never touch a sample's generator.
        row = _slice_shapes(shapes, 0, 1)
        probe2 = draw(np.random.default_rng(0), _tile_shapes(row, 2))
        probe3 = draw(np.random.default_rng(0), _tile_shapes(row, 3))
        return merge_params(parts, probe2, probe3)


def draw_params(rng: Any, draw: Callable[[Any, Any], Any], shapes: Any) -> Any:
    """Draw batch parameters with a plain generator (one batch stream) or per sample with :class:`SampleRngs`."""
    if isinstance(rng, SampleRngs):
        return rng.draw(draw, shapes)
    return draw(rng, shapes)


def _slice_shapes(shapes: Any, lo: int, hi: int) -> Any:
    if isinstance(shapes, Mapping):
        return {k: np.atleast_2d(np.asarray(v))[lo:hi] for k, v in shapes.items()}
    return np.atleast_2d(np.asarray(shapes))[lo:hi]


def _tile_shapes(shapes: Any, k: int) -> Any:
    if isinstance(shapes, Mapping):
        return {key: np.repeat(v, k, axis=0) for key, v in shapes.items()}
    return np.repeat(shapes, k, axis=0)


def _leading(x: Any) -> int | None:
    if isinstance(x, np.ndarray):
        return int(x.shape[0]) if x.ndim else None
    if isinstance(x, list):
        return len(x)
    return None


def merge_params(parts: list[Any], probe2: Any, probe3: Any) -> Any:
    """Join per-sample parameter trees (each drawn for one sample) into one batch tree.

    ``probe2`` / ``probe3`` are draws of the same pipeline for 2 and 3 samples. A leaf whose leading axis is 1 per
    sample, 2 in ``probe2`` and 3 in ``probe3`` is per-sample and concatenates along axis 0; any other leaf is a batch
    constant and keeps the first sample's value. Mappings, lists and tuples of fixed length recurse.
    """
    first = parts[0]
    if isinstance(first, Mapping):
        return {k: merge_params([p[k] for p in parts], probe2[k], probe3[k]) for k in first}
    if isinstance(first, (list, tuple)) and len(probe2) == len(probe3) == len(first):
        merged = [merge_params([p[j] for p in parts], probe2[j], probe3[j]) for j in range(len(first))]
        return merged if isinstance(first, list) else tuple(merged)
    if _leading(first) == 1 and _leading(probe2) == 2 and _leading(probe3) == 3:
        if isinstance(first, list):
            return [item for p in parts for item in p]
        return np.concatenate(parts, axis=0)
    return first
