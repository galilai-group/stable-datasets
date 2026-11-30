"""What a sample is: rows of a sampling index, drawn by a sampler.

A sampling index row names a record and, optionally, a box of it (a tissue tile of a slide, a patch centred on a
tumour voxel, a clip window of a video) with a label, a weight and a tissue fraction. Transforms then draw inside that box. An index
with no boxes samples whole records.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class SamplingIndex:
    """record (n,), and optionally box (n, 2 * ndim) starts then stops, label (n,), weight (n,) and tissue (n,): the
    fraction of each row's box that is tissue, in [0, 1] (what ``Tissue`` draws by)."""

    record: np.ndarray
    box: np.ndarray | None = None
    label: np.ndarray | None = None
    weight: np.ndarray | None = None
    tissue: np.ndarray | None = None

    def __post_init__(self):
        n = len(self.record)
        for name in ("box", "label", "weight", "tissue"):
            v = getattr(self, name)
            if v is not None and len(v) != n:
                raise ValueError(f"sampling index column {name} has {len(v)} rows, record has {n}")
        if self.weight is not None and (np.asarray(self.weight) < 0).any():
            raise ValueError("sampling weights must be >= 0")
        if self.tissue is not None and not ((t := np.asarray(self.tissue)) >= 0).all() & (t <= 1).all():
            raise ValueError("tissue fractions must be in [0, 1]")

    def __len__(self) -> int:
        return len(self.record)

    @staticmethod
    def whole(n_records: int) -> SamplingIndex:
        return SamplingIndex(np.arange(n_records, dtype=np.int64))

    def boxes(self, rows, shapes) -> np.ndarray:
        """Box of each row: its own, else the whole record (``shapes``: each row's record shape)."""
        shapes = np.asarray(shapes, np.int64)
        if self.box is None:
            return np.concatenate([np.zeros_like(shapes), shapes], 1)
        return np.asarray(self.box, np.int64)[np.asarray(rows)]

    def write_lance(self, path: str) -> None:
        from ..storage.lance_arrays import write_arrays

        cols = {"record": np.asarray(self.record, np.int64)}
        if self.box is not None:
            cols["box"] = np.asarray(self.box, np.int64)
        if self.label is not None:
            cols["label"] = np.asarray(self.label)
        if self.weight is not None:
            cols["weight"] = np.asarray(self.weight, np.float64)
        if self.tissue is not None:
            cols["tissue"] = np.asarray(self.tissue, np.float32)
        write_arrays(path, cols)

    @staticmethod
    def read_lance(path: str) -> SamplingIndex:
        from ..storage.lance_arrays import read_arrays

        c = read_arrays(path)
        return SamplingIndex(
            c["record"], box=c.get("box"), label=c.get("label"), weight=c.get("weight"), tissue=c.get("tissue")
        )


class Sampler:
    """Draws rows of a sampling index. Seeded: the same seed gives the same rows, so a loader can plan reads ahead."""

    def draw(self, rng: np.random.Generator, index: SamplingIndex, n: int) -> np.ndarray:
        raise NotImplementedError


class Uniform(Sampler):
    """Rows uniformly at random, with replacement."""

    def draw(self, rng, index, n):
        return rng.integers(0, len(index), n)


class Weighted(Sampler):
    """Rows in proportion to their weight (the index's weight column)."""

    def draw(self, rng, index, n):
        if index.weight is None:
            raise ValueError("Weighted needs a sampling index with a weight column")
        w = np.asarray(index.weight, np.float64)
        total = w.sum()
        if total <= 0:
            raise ValueError("every sampling weight is 0")
        return np.minimum(np.searchsorted(np.cumsum(w), rng.random(n) * total, side="right"), len(w) - 1)


class ClassBalanced(Sampler):
    """A label uniformly among the labels present, then a row of it uniformly."""

    def draw(self, rng, index, n):
        if index.label is None:
            raise ValueError("ClassBalanced needs a sampling index with a label column")
        labels, inverse = np.unique(np.asarray(index.label), return_inverse=True)
        order = np.argsort(inverse, kind="stable")
        starts = np.searchsorted(inverse[order], np.arange(len(labels)))
        counts = np.bincount(inverse, minlength=len(labels))
        pick = rng.integers(0, len(labels), n)
        return order[starts[pick] + np.floor(rng.random(n) * counts[pick]).astype(np.int64)]


class Tissue(Sampler):
    """Rows of tissue, not of the glass around it: uniform among the rows whose tissue fraction is at least
    ``min_fraction``; a share ``background`` of the draws (default none) comes from the other rows instead, so a model
    still sees some background. Needs a sampling index with a tissue column."""

    def __init__(self, min_fraction: float = 0.5, background: float = 0.0):
        if not 0 <= min_fraction <= 1:
            raise ValueError(f"min_fraction must be in [0, 1], got {min_fraction}")
        if not 0 <= background <= 1:
            raise ValueError(f"background must be in [0, 1], got {background}")
        self.min_fraction, self.background = float(min_fraction), float(background)

    def draw(self, rng, index, n):
        if index.tissue is None:
            raise ValueError("Tissue needs a sampling index with a tissue column")
        tissue = np.asarray(index.tissue)
        tissue_rows = np.flatnonzero(tissue >= self.min_fraction)
        if len(tissue_rows) == 0:
            raise ValueError(f"no row has {self.min_fraction:.0%} tissue (the most has {tissue.max():.0%})")
        rows = tissue_rows[rng.integers(0, len(tissue_rows), n)]
        background_rows = np.flatnonzero(tissue < self.min_fraction)
        if self.background > 0 and len(background_rows):
            swap = rng.random(n) < self.background
            rows[swap] = background_rows[rng.integers(0, len(background_rows), int(swap.sum()))]
        return rows

    def __repr__(self) -> str:
        return f"Tissue(min_fraction={self.min_fraction}, background={self.background})"


class Foreground(Sampler):
    """With probability ``p`` a row centred on a foreground voxel (a class of ``classes`` uniformly, then one of its
    recorded voxels), else a whole-volume row: the nnU-Net oversampling of foreground crops, without loading volumes.

    The index comes from :meth:`~stable_datasets.storage.VolumeStorage.loader`, which builds it from the foreground
    voxels the label ``Volume`` recorded when the store was written: one row per volume (label ``-1``) and one
    ``size`` window per recorded voxel (label: its class). ``size`` is the crop size (D, H, W); when omitted, the
    loader takes it from the pipeline's 3D crop. ``column``: the label volume (default: the first)."""

    def __init__(self, classes, p: float = 0.33, *, size=None, column: str | None = None):
        classes = [int(classes)] if isinstance(classes, int | np.integer) else [int(c) for c in classes]
        if not classes or 0 in classes:
            raise ValueError(f"classes must be foreground classes (non-zero), got {classes!r}")
        if not 0.0 <= p <= 1.0:
            raise ValueError(f"p must be in [0, 1], got {p!r}")
        self.classes = tuple(classes)
        self.p = float(p)
        self.size = (
            None if size is None else (int(size),) * 3 if isinstance(size, int) else tuple(int(s) for s in size)
        )
        self.column = column

    def draw(self, rng, index, n):
        if index.label is None:
            raise ValueError("Foreground needs a sampling index with foreground rows (use VolumeStorage.loader)")
        label = np.asarray(index.label)
        foreground = [rows for c in self.classes if len(rows := np.flatnonzero(label == c))]
        whole = np.flatnonzero(label < 0)
        if not foreground:
            raise ValueError(f"no volume has foreground voxels of classes {list(self.classes)}")
        take = np.ones(n, bool) if not len(whole) else rng.random(n) < self.p
        which = rng.integers(0, len(foreground), n)
        out = np.empty(n, np.int64)
        for k, rows in enumerate(foreground):
            at = take & (which == k)
            out[at] = rows[rng.integers(0, len(rows), int(at.sum()))]
        out[~take] = whole[rng.integers(0, len(whole), int((~take).sum()))]
        return out

    def __repr__(self) -> str:
        return f"Foreground(classes={list(self.classes)}, p={self.p}, size={self.size})"


def clip_windows(lengths, frames: int, stride: int = 1) -> SamplingIndex:
    """Every window of ``frames`` frames, ``stride`` apart, of records of the given lengths: rows (record, box
    (start, stop)), one per possible start, so Uniform draws a window uniformly among all windows. Records shorter
    than a window have none."""
    lengths = np.asarray(lengths, np.int64)
    span = (frames - 1) * stride + 1
    starts = np.maximum(lengths - span + 1, 0)
    record = np.repeat(np.arange(len(lengths)), starts)
    first = np.repeat(np.cumsum(starts) - starts, starts)
    start = np.arange(int(starts.sum())) - first
    return SamplingIndex(record, box=np.stack([start, start + span], 1))


def _resolve_distributed(rank: int | None, world_size: int | None) -> tuple[int, int]:
    """Resolve ``(rank, world_size)``, falling back to ``torch.distributed`` when initialized, else ``(0, 1)``."""
    if rank is not None and world_size is not None:
        r, w = int(rank), int(world_size)
    else:
        r_det, w_det = 0, 1
        try:
            import torch.distributed as dist

            if dist.is_available() and dist.is_initialized():
                r_det = int(dist.get_rank())
                w_det = int(dist.get_world_size())
        except Exception:
            pass
        r = r_det if rank is None else int(rank)
        w = w_det if world_size is None else int(world_size)
    if w <= 0:
        raise ValueError(f"world_size must be positive, got {w}")
    if not (0 <= r < w):
        raise ValueError(f"rank must be in [0, {w}), got {r}")
    return r, w


class EpochSampler(Sampler):
    """Finite without-replacement sampler keyed by ``(seed, epoch)`` with exact DDP sharding.

    Across all ``world_size`` ranks:

    - With ``drop_last=False`` (default), rank ``r`` receives ``perm[r::world_size]`` so the disjoint union across
      all ranks covers every index ``0 .. N - 1`` **exactly once per epoch** (no duplicates, no omissions).
    - With ``drop_last=True``, ``perm`` is truncated to ``(N // world_size) * world_size`` before sharding so every
      rank has identical shard length ``N // world_size``.
    """

    def __init__(
        self,
        num_samples: int | None = None,
        *,
        shuffle: bool = True,
        seed: int = 0,
        epoch: int = 0,
        rank: int | None = None,
        world_size: int | None = None,
        drop_last: bool = False,
    ):
        if num_samples is not None and num_samples < 0:
            raise ValueError(f"num_samples must be >= 0, got {num_samples}")
        self._num_samples = None if num_samples is None else int(num_samples)
        self.shuffle = bool(shuffle)
        self.seed = int(seed)
        self.epoch = int(epoch)
        self._rank_arg = rank
        self._world_size_arg = world_size
        self.rank, self.world_size = _resolve_distributed(rank, world_size)
        self.drop_last = bool(drop_last)
        # Single-slot cache: (n, epoch) -> np.ndarray of this rank's row indices (keeps memory flat across epochs).
        self._cache_key: tuple[int, int] | None = None
        self._cache_rows: np.ndarray | None = None

    def set_epoch(self, epoch: int) -> None:
        """Advance or set the epoch, deterministically changing the shuffle order without retaining past epochs."""
        new_epoch = int(epoch)
        if new_epoch != self.epoch:
            self.epoch = new_epoch
            self._cache_key = None
            self._cache_rows = None

    def shard_size(self, n: int, cursor: int = 0) -> int:
        """Number of samples assigned to this rank for an index of length ``n`` once the first ``cursor`` samples of
        the epoch permutation have been consumed (``cursor=0``: the whole epoch)."""
        remaining = n - self._check_cursor(cursor)
        if remaining <= 0:
            return 0
        if self.drop_last:
            return remaining // self.world_size
        return (remaining - self.rank + self.world_size - 1) // self.world_size if self.rank < remaining else 0

    def num_batches(self, n: int, batch_size: int, *, drop_last: bool | None = None, cursor: int = 0) -> int:
        """Number of batches this rank yields for an index of length ``n`` after ``cursor`` consumed samples."""
        if batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {batch_size}")
        dl = self.drop_last if drop_last is None else bool(drop_last)
        # When drop_last=True, align shard length across ranks to a multiple of batch_size so DDP stays in lockstep.
        if dl:
            per_rank = max(n - self._check_cursor(cursor), 0) // self.world_size
            return per_rank // batch_size
        s = self.shard_size(n, cursor)
        return math.ceil(s / batch_size) if s > 0 else 0

    @staticmethod
    def _check_cursor(cursor: int) -> int:
        cursor = int(cursor)
        if cursor < 0:
            raise ValueError(f"cursor must be >= 0, got {cursor}")
        return cursor

    def epoch_rows(self, n: int, cursor: int = 0) -> np.ndarray:
        """This rank's exact row order for the current ``(seed, epoch)``, skipping the first ``cursor`` samples.

        ``cursor`` is a **global** count of consumed positions in the epoch permutation (across every rank), so it
        stays valid when ``world_size`` or ``batch_size`` change between runs: the remaining permutation
        ``perm[cursor:]`` is dealt round-robin to the current ranks, so the ranks together cover exactly the samples
        that were not consumed (with ``drop_last=True``, minus the tail that does not fill every rank). Skipped
        samples are never read, iterated or decoded; the permutation itself is one vectorized draw per ``(n, epoch)``.
        """
        cursor = self._check_cursor(cursor)
        key = (int(n), self.epoch, cursor)
        if self._cache_key == key and self._cache_rows is not None:
            return self._cache_rows
        remaining = n - cursor
        if n <= 0 or remaining <= 0:
            rows = np.empty(0, dtype=np.int64)
        else:
            if self.shuffle:
                rng = np.random.default_rng(np.random.SeedSequence([self.seed, self.epoch]))
                perm = rng.permutation(n).astype(np.int64, copy=False)
            else:
                perm = np.arange(n, dtype=np.int64)
            stop = n
            if self.drop_last:
                stop = cursor + (remaining // self.world_size) * self.world_size
            rows = np.ascontiguousarray(perm[cursor + self.rank : stop : self.world_size], dtype=np.int64)
        self._cache_key = key
        self._cache_rows = rows
        return rows

    def epoch_positions(self, n: int, cursor: int = 0) -> np.ndarray:
        """Epoch-permutation positions of :meth:`epoch_rows` (the sample position keying transform randomness)."""
        return self._positions(cursor, 0, self.shard_size(n, cursor))

    def _positions(self, cursor: int, lo: int, hi: int) -> np.ndarray:
        return int(cursor) + self.rank + self.world_size * np.arange(lo, hi, dtype=np.int64)

    def batch_rows(
        self, n: int, batch_size: int, batch_index: int, *, drop_last: bool | None = None, cursor: int = 0
    ) -> np.ndarray:
        """Exact row indices for batch ``batch_index`` on this rank, counted from ``cursor`` consumed samples."""
        rows = self.epoch_rows(n, cursor)
        start = batch_index * batch_size
        stop = min(start + batch_size, len(rows))
        dl = self.drop_last if drop_last is None else bool(drop_last)
        if dl and (stop - start) < batch_size:
            return np.empty(0, dtype=np.int64)
        return rows[start:stop]

    def batch_positions(
        self, n: int, batch_size: int, batch_index: int, *, drop_last: bool | None = None, cursor: int = 0
    ) -> np.ndarray:
        """Epoch-permutation positions of :meth:`batch_rows`, in O(batch) without touching the permutation."""
        shard = self.shard_size(n, cursor)
        start = batch_index * batch_size
        stop = min(start + batch_size, shard)
        dl = self.drop_last if drop_last is None else bool(drop_last)
        if (dl and (stop - start) < batch_size) or stop <= start:
            return np.empty(0, dtype=np.int64)
        return self._positions(cursor, start, stop)

    def __len__(self) -> int:
        if self._num_samples is None:
            raise TypeError("EpochSampler length is unknown until bound to a dataset or size")
        return self.shard_size(self._num_samples)

    def __iter__(self):
        if self._num_samples is None:
            raise TypeError("Cannot iterate an unbound EpochSampler without num_samples")
        return iter(self.epoch_rows(self._num_samples).tolist())

    def draw(self, rng: np.random.Generator, index: SamplingIndex, n: int) -> np.ndarray:
        """Draw ``n`` without-replacement rows from this rank's epoch permutation (wraps only if ``n > shard``)."""
        rows = self.epoch_rows(len(index))
        if len(rows) == 0 or n <= 0:
            return np.empty(0, dtype=np.int64)
        if n <= len(rows):
            return rows[:n].copy()
        reps = (n + len(rows) - 1) // len(rows)
        return np.tile(rows, reps)[:n].copy()

    def __getstate__(self) -> dict:
        # Freeze resolved (rank, world_size) for spawned workers and omit the cached permutation array.
        return {
            "_num_samples": self._num_samples,
            "shuffle": self.shuffle,
            "seed": self.seed,
            "epoch": self.epoch,
            "rank": self.rank,
            "world_size": self.world_size,
            "drop_last": self.drop_last,
        }

    def __setstate__(self, state: dict) -> None:
        self._num_samples = state["_num_samples"]
        self.shuffle = state["shuffle"]
        self.seed = state["seed"]
        self.epoch = state["epoch"]
        self._rank_arg = state["rank"]
        self._world_size_arg = state["world_size"]
        self.rank = state["rank"]
        self.world_size = state["world_size"]
        self.drop_last = state["drop_last"]
        self._cache_key = None
        self._cache_rows = None

    def __repr__(self) -> str:
        return (
            f"EpochSampler(num_samples={self._num_samples}, shuffle={self.shuffle}, seed={self.seed}, "
            f"epoch={self.epoch}, rank={self.rank}, world_size={self.world_size}, drop_last={self.drop_last})"
        )


def coerce_sampler(
    sampler: Sampler | str | None,
    *,
    num_samples: int | None = None,
    shuffle: bool = False,
    seed: int = 0,
    epoch: int = 0,
    rank: int | None = None,
    world_size: int | None = None,
    drop_last: bool = False,
) -> Sampler:
    """Resolve a sampler spec (``Sampler`` instance, string name, or ``None``) into a ``Sampler``."""
    if isinstance(sampler, Sampler):
        return sampler
    if sampler is None:
        return EpochSampler(
            num_samples,
            shuffle=shuffle,
            seed=seed,
            epoch=epoch,
            rank=rank,
            world_size=world_size,
            drop_last=drop_last,
        )
    if isinstance(sampler, str):
        key = sampler.lower().replace("-", "_")
        if key == "epoch":
            return EpochSampler(
                num_samples,
                shuffle=True,
                seed=seed,
                epoch=epoch,
                rank=rank,
                world_size=world_size,
                drop_last=drop_last,
            )
        if key == "sequential":
            return EpochSampler(
                num_samples,
                shuffle=False,
                seed=seed,
                epoch=epoch,
                rank=rank,
                world_size=world_size,
                drop_last=drop_last,
            )
        if key == "uniform":
            return Uniform()
        if key == "weighted":
            return Weighted()
        if key in ("class_balanced", "balanced"):
            return ClassBalanced()
        if key == "tissue":
            return Tissue()
        raise ValueError(
            f"Unknown sampler {sampler!r}; expected one of 'epoch', 'sequential', 'uniform', "
            f"'weighted', 'class_balanced', 'tissue', or a Sampler instance."
        )
    raise TypeError(f"Expected a Sampler, str, or None, got {type(sampler).__name__}")
