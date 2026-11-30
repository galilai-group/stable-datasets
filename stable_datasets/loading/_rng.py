"""Stateless per-sample transform randomness for ``PlanLoader``.

A batch of transform parameters used to come from one generator keyed on ``(seed, epoch, batch_index)``, so a sample's
augmentation depended on which batch it landed in. That ties the stream to ``batch_size`` and to how the epoch was
sharded. :class:`SampleRngs` instead keys one generator per sample on ``(seed, epoch, sample_pos)`` where ``sample_pos``
is the sample's position in the epoch permutation. The stream no longer depends on ``num_workers``, ``batch_size``,
``world_size`` or where a run was resumed, so a resumed run reproduces the uninterrupted augmentation stream exactly.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

import numpy as np


_STREAM_TAG = 0x53414D50  # "SAMP": keeps this stream disjoint from other (seed, epoch, ...) keyed generators


def sample_rng(seed: int, epoch: int, sample_pos: int) -> np.random.Generator:
    """The generator of the sample at ``sample_pos`` of epoch ``epoch``: a pure function of its arguments."""
    return np.random.default_rng([int(seed), int(epoch), int(sample_pos), _STREAM_TAG])


class SampleRngs:
    """One lazily built :class:`numpy.random.Generator` per sample of a batch, keyed on ``(seed, epoch, sample_pos)``.

    ``positions[i]`` is the epoch-permutation position of the batch's i-th sample. Passing a ``SampleRngs`` where a
    generator is expected (see :func:`draw_params`) makes every draw per sample and independent of batch composition.
    """

    __slots__ = ("seed", "epoch", "positions", "_gens")

    def __init__(self, seed: int, epoch: int, positions: Any):
        self.seed = int(seed)
        self.epoch = int(epoch)
        self.positions = np.asarray(positions, dtype=np.int64)
        self._gens: list[np.random.Generator | None] = [None] * len(self.positions)

    def __len__(self) -> int:
        return len(self.positions)

    def generator(self, i: int) -> np.random.Generator:
        g = self._gens[i]
        if g is None:
            g = self._gens[i] = sample_rng(self.seed, self.epoch, int(self.positions[i]))
        return g

    def draw(self, draw: Callable[[np.random.Generator, Any], Any], shapes: Any) -> Any:
        """``draw(generator, shapes)`` once per sample on that sample's shape row, merged into batch parameters."""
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


def draw_params(rng: Any, draw: Callable[[np.random.Generator, Any], Any], shapes: Any) -> Any:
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
