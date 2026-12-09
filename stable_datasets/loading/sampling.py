"""What a sample is: rows of a sampling index, drawn by a sampler.

A sampling index row names a record and, optionally, a box of it (a tissue tile of a slide, a patch centred on a
tumour voxel, a clip window of a video) with a label, a weight and a tissue fraction. Transforms then draw inside that box. An index
with no boxes samples whole records.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from .locality import (
    DEFAULT_WINDOW,
    ShardLayout,
    ShardsArg,
    default_num_streams,
    detect_ranks_per_node,
    order_key,
    rank_slot,
    resolve_layout,
    resolve_shuffle,
    windowed_epoch_order,
)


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


@dataclass(frozen=True)
class ClipWindows:
    """Where the clips of a video are: ``frames`` frames ``stride`` apart, a window spanning ``(frames - 1) * stride + 1``.

    mode ``"random"``: a uniformly random start in the video, drawn when the sample is planned (the index has a row
    per video). ``"uniform"``: ``clips`` windows evenly spread over the video (the centre window for 1), one index row
    each. ``"strided"``: a window every ``hop`` frames (default: back to back, ``frames * stride``). The fixed modes
    put the window in the index row's box, so any sampler (``EpochSampler`` for exactly one pass) draws them.
    Videos shorter than a window have no rows.

    align: None (default) starts a window on any frame. ``"keyframe"`` starts every window on a keyframe of the store
    it reads (a video store's ``keyint``; ``VideoStorage.loader`` resolves it), an int on a multiple of that many
    frames. A window that starts off a keyframe decodes up to ``keyint - 1`` leading frames it then drops, which an
    aligned start never does; the clips are fewer distinct windows per video, still uniform among them.

        windows = ClipWindows(frames=16, stride=4)                       # random clips
        windows = ClipWindows(frames=16, stride=4, mode="uniform", clips=3)
        windows = ClipWindows(frames=16, stride=4, align="keyframe")     # clips start on the store's keyframes
        index = windows.index(lengths)                                    # a SamplingIndex over the videos
    """

    frames: int
    stride: int = 1
    mode: str = "random"
    clips: int = 1
    hop: int | None = None
    align: int | str | None = None

    def __post_init__(self):
        if self.frames < 1 or self.stride < 1 or self.clips < 1:
            raise ValueError(f"frames, stride and clips must be >= 1, got {self.frames}, {self.stride}, {self.clips}")
        if self.mode not in ("random", "uniform", "strided"):
            raise ValueError(f"mode must be 'random', 'uniform' or 'strided', got {self.mode!r}")
        if self.hop is not None and self.hop < 1:
            raise ValueError(f"hop must be >= 1, got {self.hop}")
        if not (self.align is None or self.align == "keyframe" or (isinstance(self.align, int) and self.align >= 1)):
            raise ValueError(f"align must be None, 'keyframe' or an int >= 1, got {self.align!r}")

    def resolve(self, keyint: int = 1) -> ClipWindows:
        """These windows with ``align="keyframe"`` turned into the store's keyframe interval ``keyint``."""
        if self.align != "keyframe":
            return self
        return replace(self, align=int(keyint) if keyint > 1 else None)

    @property
    def grid(self) -> int:
        """The frame multiple a window starts on (1: any frame)."""
        if self.align == "keyframe":
            raise ValueError("align='keyframe' needs the store's keyframe interval: call resolve(keyint) first")
        return int(self.align or 1)

    @property
    def span(self) -> int:
        return (self.frames - 1) * self.stride + 1

    def index(self, lengths, *, label=None, weight=None) -> SamplingIndex:
        """The sampling index of videos of the given lengths (frames): rows (record, box (start, stop) of the window)."""
        lengths = np.asarray(lengths, np.int64)
        room = lengths - self.span
        grid = self.grid
        if self.mode == "random":
            record = np.flatnonzero(room >= 0)
            box = None
        else:
            if self.mode == "uniform":
                count = np.where(room >= 0, self.clips, 0)
                k = np.concatenate([np.arange(c) for c in count]) if count.sum() else np.empty(0, np.int64)
                record = np.repeat(np.arange(len(lengths)), count)
                frac = k / (self.clips - 1) if self.clips > 1 else np.full(len(k), 0.5)
                start = np.rint(frac * room[record]).astype(np.int64)
            else:
                hop = self.hop or self.frames * self.stride
                count = np.where(room >= 0, room // hop + 1, 0)
                record = np.repeat(np.arange(len(lengths)), count)
                first = np.repeat(np.cumsum(count) - count, count)
                start = (np.arange(int(count.sum())) - first) * hop
            start = start // grid * grid
            box = np.stack([start, start + self.span], 1)
        if len(record) == 0:
            raise ValueError(
                f"no video has {self.span} frames, the span of a window of {self.frames} at stride {self.stride}"
            )
        label = None if label is None else np.asarray(label)[record]
        weight = None if weight is None else np.asarray(weight)[record]
        return SamplingIndex(record, box=box, label=label, weight=weight)

    def start(self, rng: np.random.Generator, lo, hi) -> np.ndarray:
        """Each window's first frame, inside the sampling box ``[lo, hi)`` of its video: ``lo`` when the box is exactly
        a window, else uniformly random among the starts that fit."""
        lo, hi = np.asarray(lo, np.int64), np.asarray(hi, np.int64)
        draw = rng.random(len(lo))
        room = np.maximum(hi - lo - self.span + 1, 1)
        start = lo + np.floor(draw * room).astype(np.int64)
        a = self.grid
        if a == 1:
            return start
        first = -(-lo // a) * a
        count = (hi - self.span) // a - (first // a) + 1
        return np.where(count > 0, first + np.floor(draw * np.maximum(count, 1)).astype(np.int64) * a, start)

    def frame_ids(self, start) -> np.ndarray:
        """(n, frames) the frame numbers of windows starting at ``start``."""
        return np.asarray(start, np.int64)[:, None] + self.stride * np.arange(self.frames, dtype=np.int64)[None, :]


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


def _order_mode(shuffle) -> str:
    """``"sequential"``, ``"uniform"`` or ``"windowed"`` for an ``EpochSampler``'s ``shuffle`` argument."""
    if shuffle is False or shuffle is None:
        return "sequential"
    if shuffle is True:
        return "uniform"
    if shuffle == "auto":
        raise ValueError(
            'shuffle="auto" needs the dataset size and where it is read from: pass it to ds.loader(...) or resolve it '
            "with stable_datasets.loading.locality.resolve_shuffle; an EpochSampler takes True, False, 'uniform' or "
            "'windowed'"
        )
    if shuffle in ("uniform", "windowed"):
        return str(shuffle)
    raise ValueError(f"shuffle must be a bool, 'uniform' or 'windowed', got {shuffle!r}")


class EpochSampler(Sampler):
    """Finite without-replacement sampler keyed by ``(seed, epoch)`` with exact DDP sharding.

    Across all ``world_size`` ranks:

    - With ``drop_last=False`` (default), rank ``r`` receives ``order[r::world_size]`` so the disjoint union across
      all ranks covers every index ``0 .. N - 1`` **exactly once per epoch** (no duplicates, no omissions).
    - With ``drop_last=True``, ``order`` is truncated to ``(N // world_size) * world_size`` before sharding so every
      rank has identical shard length ``N // world_size``.

    ``shuffle`` picks ``order``: ``False`` is ``0 .. N - 1``; ``True`` or ``"uniform"`` a uniform permutation of
    ``(seed, epoch)``; ``"windowed"`` the locality-aware order of :func:`~stable_datasets.loading.locality.windowed_epoch_order`
    over ``shards`` (a :class:`~stable_datasets.loading.locality.ShardLayout`: which rows sit together in a Lance fragment,
    a file or a byte range), which keeps each node to about ``1 / nodes`` of the shards and a few shards in flight.
    ``num_streams`` and ``window`` tune it; ``ranks_per_node`` (default ``LOCAL_WORLD_SIZE`` or ``SLURM_NTASKS_PER_NODE``,
    else 1) says how ranks are grouped into nodes. Every order is one array fixed by its arguments, and ``cursor`` (here and
    in ``PlanLoader.state_dict()``) is a global position in it: elastic resume across world sizes is the same for all of them.
    """

    def __init__(
        self,
        num_samples: int | None = None,
        *,
        shuffle: bool | str = True,
        seed: int = 0,
        epoch: int = 0,
        rank: int | None = None,
        world_size: int | None = None,
        drop_last: bool = False,
        shards: ShardLayout | None = None,
        num_streams: int | None = None,
        window: int = DEFAULT_WINDOW,
        ranks_per_node: int | None = None,
    ):
        if num_samples is not None and num_samples < 0:
            raise ValueError(f"num_samples must be >= 0, got {num_samples}")
        self._num_samples = None if num_samples is None else int(num_samples)
        self.order = _order_mode(shuffle)
        self.shuffle = self.order != "sequential"
        self.seed = int(seed)
        self.epoch = int(epoch)
        self.rank, self.world_size = _resolve_distributed(rank, world_size)
        self.drop_last = bool(drop_last)
        self._init_locality(shards, num_streams, window, ranks_per_node)
        # Single-slot cache: (n, epoch) -> np.ndarray of this rank's row indices (keeps memory flat across epochs).
        self._cache_key: tuple[int, int] | None = None
        self._cache_rows: np.ndarray | None = None

    def _init_locality(self, shards, num_streams, window, ranks_per_node) -> None:
        self.layout = resolve_layout(shards)
        self.num_streams = None if num_streams is None else int(num_streams)
        self.window = int(window)
        if ranks_per_node is not None and (int(ranks_per_node) < 1 or self.world_size % int(ranks_per_node)):
            raise ValueError(f"ranks_per_node={ranks_per_node} must divide world_size={self.world_size}")
        self.ranks_per_node = int(ranks_per_node or detect_ranks_per_node(self.world_size) or 1)
        if self.order == "windowed":
            if self.layout is None:
                raise ValueError(
                    'shuffle="windowed" needs the shards (which rows sit together): pass shards=ShardLayout.from_sizes(...)'
                )
            if self._num_samples is not None and self.layout.num_rows != self._num_samples:
                raise ValueError(f"the shards hold {self.layout.num_rows} rows, num_samples is {self._num_samples}")
            if self.window < 1 or (self.num_streams is not None and self.num_streams < 1):
                raise ValueError(f"window and num_streams must be at least 1, got {self.window}, {self.num_streams}")
        self.slot = (
            rank_slot(self.rank, self.world_size, self.ranks_per_node) if self.order == "windowed" else self.rank
        )

    @property
    def order_key(self) -> str:
        """What a saved ``samples_consumed`` is a position in, besides ``(seed, epoch)``: the order, and for a windowed
        order its shards, streams and window (``PlanLoader.state_dict()`` records it and ``load_state_dict`` checks it)."""
        if self.order != "windowed":
            return self.order
        return f"windowed:{order_key(self.layout, self.num_streams, self.window)}"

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
        return (remaining - self.slot + self.world_size - 1) // self.world_size if self.slot < remaining else 0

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

    def epoch_order(self, n: int) -> np.ndarray:
        """The whole epoch's order for the current ``(seed, epoch)``: ``order[p]`` is the row at global position ``p``
        (what ``samples_consumed`` counts), the same on every rank."""
        if n <= 0:
            return np.empty(0, dtype=np.int64)
        if self.order == "sequential":
            return np.arange(n, dtype=np.int64)
        if self.order == "uniform":
            rng = np.random.default_rng(np.random.SeedSequence([self.seed, self.epoch]))
            return rng.permutation(n).astype(np.int64, copy=False)
        if self.layout is None or self.layout.num_rows != n:
            have = None if self.layout is None else self.layout.num_rows
            raise ValueError(f"a windowed order over {have} rows cannot order {n}")
        ids = windowed_epoch_order(
            self.layout.sizes, self.seed, self.epoch, num_streams=self.num_streams, window=self.window
        )
        return ids if self.layout.row_of_id is None else self.layout.row_of_id[ids]

    def epoch_rows(self, n: int, cursor: int = 0) -> np.ndarray:
        """This rank's exact row order for the current ``(seed, epoch)``, skipping the first ``cursor`` samples.

        ``cursor`` is a **global** count of consumed positions in the epoch order (across every rank), so it
        stays valid when ``world_size`` or ``batch_size`` change between runs: the remaining order
        ``order[cursor:]`` is dealt round-robin to the current ranks, so the ranks together cover exactly the samples
        that were not consumed (with ``drop_last=True``, minus the tail that does not fill every rank). Skipped
        samples are never read, iterated or decoded; the order itself is one vectorized draw per ``(n, epoch)``.
        """
        cursor = self._check_cursor(cursor)
        key = (int(n), self.epoch, cursor)
        if self._cache_key == key and self._cache_rows is not None:
            return self._cache_rows
        remaining = n - cursor
        if n <= 0 or remaining <= 0:
            rows = np.empty(0, dtype=np.int64)
        else:
            order = self.epoch_order(n)
            stop = n
            if self.drop_last:
                stop = cursor + (remaining // self.world_size) * self.world_size
            rows = np.ascontiguousarray(order[cursor + self.slot : stop : self.world_size], dtype=np.int64)
        self._cache_key = key
        self._cache_rows = rows
        return rows

    def epoch_positions(self, n: int, cursor: int = 0) -> np.ndarray:
        """Epoch-order positions of :meth:`epoch_rows` (the sample position keying transform randomness)."""
        return self._positions(cursor, 0, self.shard_size(n, cursor))

    def _positions(self, cursor: int, lo: int, hi: int) -> np.ndarray:
        return int(cursor) + self.slot + self.world_size * np.arange(lo, hi, dtype=np.int64)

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
        """Epoch-order positions of :meth:`batch_rows`, in O(batch) without touching the order."""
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
            "order": self.order,
            "seed": self.seed,
            "epoch": self.epoch,
            "rank": self.rank,
            "world_size": self.world_size,
            "drop_last": self.drop_last,
            "layout": self.layout,
            "num_streams": self.num_streams,
            "window": self.window,
            "ranks_per_node": self.ranks_per_node,
        }

    def __setstate__(self, state: dict) -> None:
        self._num_samples = state["_num_samples"]
        self.order = state["order"]
        self.shuffle = self.order != "sequential"
        self.seed = state["seed"]
        self.epoch = state["epoch"]
        self.rank = state["rank"]
        self.world_size = state["world_size"]
        self.drop_last = state["drop_last"]
        self._init_locality(state["layout"], state["num_streams"], state["window"], state["ranks_per_node"])
        self._cache_key = None
        self._cache_rows = None

    def __repr__(self) -> str:
        shuffle = {"sequential": False, "uniform": True}.get(self.order, self.order)
        extra = ""
        if self.order == "windowed":
            streams = default_num_streams(self.layout.num_shards) if self.num_streams is None else self.num_streams
            extra = (
                f", shards={self.layout.num_shards}, num_streams={streams}, window={self.window}, "
                f"ranks_per_node={self.ranks_per_node}"
            )
        return (
            f"EpochSampler(num_samples={self._num_samples}, shuffle={shuffle!r}, seed={self.seed}, "
            f"epoch={self.epoch}, rank={self.rank}, world_size={self.world_size}, drop_last={self.drop_last}{extra})"
        )


def _epoch_sampler(
    num_samples: int | None,
    shuffle: bool | str,
    *,
    seed: int,
    epoch: int,
    rank: int | None,
    world_size: int | None,
    drop_last: bool,
    shards: ShardsArg = None,
    source: Any = None,
    dataset_bytes: Any = None,
    num_streams: int | None = None,
    window: int = DEFAULT_WINDOW,
    ranks_per_node: int | None = None,
) -> EpochSampler:
    """An ``EpochSampler`` for a ``shuffle`` argument, resolving ``True`` / ``"auto"`` against the source and the size."""
    r, w = _resolve_distributed(rank, world_size)
    g = ranks_per_node if ranks_per_node is not None else detect_ranks_per_node(w)
    layout = None
    if shuffle == "windowed" or shuffle == "auto":
        layout = resolve_layout(shards)
    mode = resolve_shuffle(shuffle, source=source, dataset_bytes=dataset_bytes, world_size=w, ranks_per_node=g)
    if mode == "windowed" and layout is None and shuffle == "auto":
        mode = "uniform"
    return EpochSampler(
        num_samples,
        shuffle={"sequential": False, "uniform": True, "windowed": "windowed"}[mode],
        seed=seed,
        epoch=epoch,
        rank=r,
        world_size=w,
        drop_last=drop_last,
        shards=layout,
        num_streams=num_streams,
        window=window,
        ranks_per_node=g,
    )


def coerce_sampler(
    sampler: Sampler | str | None,
    *,
    num_samples: int | None = None,
    shuffle: bool | str = False,
    seed: int = 0,
    epoch: int = 0,
    rank: int | None = None,
    world_size: int | None = None,
    drop_last: bool = False,
    shards: ShardsArg = None,
    source: Any = None,
    dataset_bytes: Any = None,
    num_streams: int | None = None,
    window: int = DEFAULT_WINDOW,
    ranks_per_node: int | None = None,
) -> Sampler:
    """Resolve a sampler spec (``Sampler`` instance, string name, or ``None``) into a ``Sampler``.

    ``shuffle`` is ``False`` (sequential), ``True`` (uniform; warns once when that would thrash the node cache),
    ``"uniform"``, ``"windowed"`` (locality-aware, needs ``shards``) or ``"auto"`` (windowed when ``dataset_bytes``
    exceeds what ``source`` can cache, else uniform); see :mod:`stable_datasets.loading.locality`. ``shards`` is a
    :class:`~stable_datasets.loading.locality.ShardLayout` or a function returning one (called only for a windowed order).
    """
    if isinstance(sampler, Sampler):
        return sampler
    locality = {
        "shards": shards,
        "source": source,
        "dataset_bytes": dataset_bytes,
        "num_streams": num_streams,
        "window": window,
        "ranks_per_node": ranks_per_node,
    }
    common = {"seed": seed, "epoch": epoch, "rank": rank, "world_size": world_size, "drop_last": drop_last}
    if sampler is None:
        return _epoch_sampler(num_samples, shuffle, **common, **locality)
    if isinstance(sampler, str):
        key = sampler.lower().replace("-", "_")
        if key == "epoch":
            return _epoch_sampler(num_samples, True if shuffle in (False, None) else shuffle, **common, **locality)
        if key == "sequential":
            return _epoch_sampler(num_samples, False, **common, **locality)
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
