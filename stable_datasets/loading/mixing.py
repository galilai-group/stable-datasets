"""``DatasetMixer``: weighted mixing of several datasets or streams under one loader and one resume contract.

A mixer is plain data, so a Hydra config builds it and a command line edits it::

    mixer:
      _target_: stable_datasets.DatasetMixer
      datasets: {imagenet: ${imagenet}, laion: ${laion_stream}}
      weights: {imagenet: 0.7, laion: 0.3}        # +mixer.weights.imagenet=0.5 on the command line

``DatasetMixer.loader(batch_size, ...)`` builds one child loader per source (``ds.loader(...)`` for datasets, a factory
call for callables such as ``functools.partial(pack_loader, ds, "image", remote=...)``, or an existing
``PlanLoader`` / iterable used as given) and draws batches from them by one of three ``batching`` modes:

``"random"``
    every step draws how many rows each source contributes from ``multinomial(batch_size, weights)``, seeded by
    ``(seed, epoch, position in the epoch)``;
``"stratified"``
    every batch holds the same mix, ``batch_size * weight`` rows per source, rounded so that the remainders even out
    across steps and the epoch holds each source's exact quota;
``"per_source"``
    each batch comes whole from one source, in a smooth weighted schedule (sources whose batches differ in shape or
    modality never meet in one tensor).

In the first two modes each child loader runs its own compiled pipeline (GPU ``FAST`` decode and views included) on its
sub-batch, unchanged, and the mixer slices and concatenates the finished batches on the target device.

**Epochs and quotas.** ``epoch_size`` rows (all ranks together) form an epoch; the source quotas are
``epoch_size * weight`` rounded to integers that add up. Every rank takes the same rows from every source at every step,
so source ``i``'s rank-sharded stream advances in lockstep and the ranks together read each source's epoch exactly once.
An epoch is a whole number of steps of ``batch_size * world_size`` rows (the remainder is dropped). A source smaller
than its quota wraps into its next epoch; the rows of a source's epoch that do not fill every rank (under
``world_size`` of them) are dropped at each wrap, so the children are built with ``drop_last=False`` and the mixer
decides where each one's epoch ends. Pass a prebuilt ``PlanLoader`` with ``drop_last=False`` for the same reason.

**Resume.** ``state_dict()`` / ``load_state_dict()`` hold the epoch, the rows consumed per source, the schedule segment
and each child's own state (a ``PlanLoader`` state positioned at what the mixer consumed, never at what was prefetched).
``PlanLoader`` children resume exactly, also across a different ``world_size`` or ``batch_size``: the unconsumed rows of
every source are dealt to the new ranks and the rest of the epoch is rescheduled from the remaining quotas. Other
iterables resume through their own ``state_dict()`` / ``load_state_dict()`` when they have them, or by replaying their
stream; both need the same world size and batch layout.
"""

from __future__ import annotations

import math
import numbers
import time
import zlib
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from .engine import LoaderExplainReport, PlanLoader
from .sampling import _resolve_distributed


Batching = Literal["random", "stratified", "per_source"]
BATCHINGS: tuple[str, ...] = ("random", "stratified", "per_source")

_STATE_VERSION = 1
_RESERVED_KWARGS = ("batch_size", "rank", "world_size", "epoch", "drop_last")
_MIN_CHILD_BATCH = 4
_PREVIEW_STEPS = 6


# ---- validation ---------------------------------------------------------------------------------------------------


def _positive_numbers(kind: str, values: Mapping[str, Any], names: Sequence[str], *, integer: bool) -> dict[str, Any]:
    """``values`` as ``{name: number}`` in the order of ``names``: every dataset once, positive and finite."""
    if not isinstance(values, Mapping):
        raise TypeError(f"{kind} must be a mapping {{dataset name: number}}, got {type(values).__name__}")
    unknown = sorted(str(k) for k in values if k not in names)
    if unknown:
        raise ValueError(f"{kind} names {unknown} are not datasets; the datasets are {list(names)}")
    missing = [n for n in names if n not in values]
    if missing:
        raise ValueError(f"{kind} has no value for {missing}: give one for every dataset {list(names)}")
    out: dict[str, Any] = {}
    for name in names:
        value = values[name]
        if isinstance(value, bool) or not isinstance(value, numbers.Real):
            raise TypeError(f"{kind}[{name!r}] must be a number, got {value!r}")
        value = float(value)
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"{kind}[{name!r}] must be positive and finite, got {value!r}")
        if integer:
            if value != int(value):
                raise ValueError(f"{kind}[{name!r}] must be a whole number of samples, got {value!r}")
            out[name] = int(value)
        else:
            out[name] = value
    return out


def _apportion(total: int, shares: Sequence[float] | np.ndarray) -> np.ndarray:
    """``total`` split into integers proportional to ``shares`` by the largest remainder (ties: bigger share, first)."""
    shares = np.asarray(shares, dtype=np.float64)
    out = np.zeros(len(shares), dtype=np.int64)
    weight = float(shares.sum())
    if total <= 0 or weight <= 0:
        return out
    ideal = total * shares / weight
    out = np.floor(ideal + 1e-9).astype(np.int64)
    extra = int(total - out.sum())
    if extra > 0:
        order = np.lexsort((np.arange(len(shares)), -shares, -(ideal - out)))
        out[order[:extra]] += 1
    return out


def _stratified_step(quota: np.ndarray, done: np.ndarray, step: int, steps: int, batch: int) -> np.ndarray:
    """Rows per source of batch ``step`` of ``steps``: the integers nearest the quota's even pace.

    After ``step + 1`` batches source ``i`` should hold ``(step + 1) * quota[i] / steps`` rows; this batch gives what is
    missing from ``done`` (the rows handed out so far), rounded by the largest remainder so the batch holds ``batch``
    rows. Remainders therefore carry over from batch to batch, every prefix of the epoch stays within one row of the
    ideal mix, and the last batch lands each source exactly on its quota.
    """
    want = (step + 1) * quota / steps - done
    counts = np.clip(np.floor(want + 1e-9), 0, quota - done).astype(np.int64)
    short = int(batch - counts.sum())
    if short > 0:
        for i in np.lexsort((np.arange(len(quota)), -quota, -(want - counts))):
            if short == 0:
                break
            if counts[i] < quota[i] - done[i]:
                counts[i] += 1
                short -= 1
    elif short < 0:
        for i in np.lexsort((np.arange(len(quota)), quota, want - counts)):
            if short == 0:
                break
            if counts[i] > 0:
                counts[i] -= 1
                short += 1
    return counts


def _child_seed(seed: int, name: str) -> int:
    return int(np.random.SeedSequence([int(seed), zlib.crc32(name.encode())]).generate_state(1)[0])


# ---- batches: slice and concatenate whatever a loader yields ----------------------------------------------------------


def _is_array(x: Any) -> bool:
    return hasattr(x, "shape") and hasattr(x, "dtype") and len(x.shape) >= 1


def _is_torch(x: Any) -> bool:
    return type(x).__module__.split(".", 1)[0] == "torch"


def _is_container(x: Any) -> bool:
    return isinstance(x, (Mapping, list, tuple)) or _is_array(x)


def _rows_or_none(x: Any) -> int | None:
    if _is_array(x):
        return int(x.shape[0])
    items = x.values() if isinstance(x, Mapping) else x if isinstance(x, (list, tuple)) else ()
    for item in items:
        rows = _rows_or_none(item)
        if rows is not None:
            return rows
    return None


def _stream_report(explain: Any, analyze: bool, batches: int) -> Any:
    """What an iterable source's own ``explain(analyze=..., batches=...)`` (a ``ShardStream``'s) returns, or ``None`` if it
    takes other arguments or cannot describe itself."""
    try:
        return explain(analyze=analyze, batches=batches)
    except TypeError:
        return None


def _rows_of(batch: Any, who: str) -> int:
    rows = _rows_or_none(batch)
    if rows is None:
        raise TypeError(
            f"{who}: cannot find the rows of a {type(batch).__name__} batch; a mixed source must yield tensors"
        )
    return rows


def _leaves(x: Any):
    if _is_array(x):
        yield x
    elif isinstance(x, Mapping):
        for v in x.values():
            yield from _leaves(v)
    elif isinstance(x, (list, tuple)):
        for v in x:
            yield from _leaves(v)


def _slice(x: Any, a: int, b: int, rows: int) -> Any:
    if _is_array(x):
        return x[a:b] if x.shape[0] == rows else x
    if isinstance(x, Mapping):
        return {k: _slice(v, a, b, rows) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        if len(x) == rows and not any(_is_container(e) for e in x):
            return x[a:b]
        return (
            type(x)(_slice(e, a, b, rows) for e in x)
            if type(x) in (list, tuple)
            else [_slice(e, a, b, rows) for e in x]
        )
    return x


def _cat(parts: Sequence[Any], rows: Sequence[int], device: Any, who: str) -> Any:
    """The ``parts`` (sub-batches with ``rows`` rows each) as one batch.

    Tensors are concatenated where they are: the children already ran their pipelines on their device, so a GPU batch
    stays on the GPU. Only parts on different devices are first moved to ``device`` (or the first part's device).
    """
    first = parts[0]
    if _is_array(first):
        if any(p.shape[0] != r for p, r in zip(parts, rows)):
            return first
        if not _is_torch(first):
            return np.concatenate(parts)
        import torch

        if len({p.device for p in parts}) > 1:
            target = device if device is not None else first.device
            parts = [p.to(target, non_blocking=True) for p in parts]
        try:
            return torch.cat(list(parts))
        except RuntimeError as exc:
            raise ValueError(
                f"{who}: the sources yield tensors that cannot be concatenated ({exc}); give each the same shape "
                "(a per-source transforms={name: ...} with one output size), or use batching='per_source'"
            ) from exc
    if isinstance(first, Mapping):
        for p in parts[1:]:
            if not isinstance(p, Mapping) or set(p) != set(first):
                raise ValueError(
                    f"{who}: the sources yield batches with different keys ({sorted(map(str, first))} vs "
                    f"{sorted(map(str, p)) if isinstance(p, Mapping) else type(p).__name__}); give DatasetMixer.loader(keys=[...]) "
                    "the keys they share, or use batching='per_source'"
                )
        return {k: _cat([p[k] for p in parts], rows, device, who) for k in first}
    if isinstance(first, (list, tuple)):
        if all(len(p) == r and not any(_is_container(e) for e in p) for p, r in zip(parts, rows)):
            return [e for p in parts for e in p]
        if any(len(p) != len(first) for p in parts):
            raise ValueError(f"{who}: the sources yield sequences of different lengths")
        return [_cat([p[i] for p in parts], rows, device, who) for i in range(len(first))]
    return first


def _select_keys(batch: Any, keys: Sequence[str] | None, who: str) -> Any:
    if keys is None:
        return batch
    if not isinstance(batch, Mapping):
        raise TypeError(f"{who}: keys=... needs dict batches, got {type(batch).__name__}")
    missing = [k for k in keys if k not in batch]
    if missing:
        raise KeyError(f"{who}: batches have no key {missing}; they have {sorted(map(str, batch))}")
    return {k: batch[k] for k in keys}


# ---- the mixer ----------------------------------------------------------------------------------------------------


class DatasetMixer:
    """Mixes datasets (or any loaders) by weight or by sample count; ``loader(...)`` makes the batch loader.

    ``datasets`` maps a name to a source: a :class:`~stable_datasets.StableDataset` (its ``.loader(...)`` builds the
    child loader), a callable ``f(batch_size, *, rank, world_size, seed, shuffle, drop_last, device, ...) -> loader``
    (``functools.partial(pack_loader, ds, "image", remote=..., cache_dir=...)`` for a cached remote store), or a
    loader / iterable that is used as it is (a :class:`PlanLoader`, or a raw ``.tar`` / Parquet stream; with
    ``state_dict`` / ``load_state_dict`` if it has them). ``weights`` are relative sampling probabilities, ``counts``
    relative sample counts (the epoch holds ``sum(counts)`` rows unless ``epoch_size`` says otherwise); pass at most one
    of them, with a positive finite value for every dataset. Neither means equal weights. All of it is plain mappings, so
    Hydra ``instantiate`` and command-line overrides such as ``+mixer.weights.imagenet=0.7`` need no schema.
    """

    def __init__(
        self,
        datasets: Mapping[str, Any],
        *,
        weights: Mapping[str, float] | None = None,
        counts: Mapping[str, int] | None = None,
    ):
        if not isinstance(datasets, Mapping):
            raise TypeError(f"datasets must be a mapping {{name: dataset}}, got {type(datasets).__name__}")
        if not len(datasets):
            raise ValueError("datasets is empty: mix at least one source")
        names = tuple(str(k) for k in datasets)
        if len(set(names)) != len(names):
            raise ValueError(f"dataset names must be unique, got {list(names)}")
        if weights is not None and counts is not None:
            raise ValueError("pass weights or counts, not both")
        self.names = names
        self.datasets = {str(k): v for k, v in datasets.items()}
        if counts is not None:
            self.counts: dict[str, int] | None = _positive_numbers("counts", counts, names, integer=True)
            self.weights = {n: float(c) for n, c in self.counts.items()}
        else:
            self.counts = None
            self.weights = (
                _positive_numbers("weights", weights, names, integer=False)
                if weights is not None
                else dict.fromkeys(names, 1.0)
            )
        total = sum(self.weights.values())
        self.probabilities = {n: w / total for n, w in self.weights.items()}

    def __repr__(self) -> str:
        shares = ", ".join(f"{n}={p:.3g}" for n, p in self.probabilities.items())
        return f"DatasetMixer({shares})"

    def __len__(self) -> int:
        return len(self.names)

    def loader(
        self,
        batch_size: int,
        *,
        epoch_size: int | None = None,
        batching: Batching = "random",
        seed: int = 0,
        rank: int | None = None,
        world_size: int | None = None,
        transforms: Any = None,
        loader_kwargs: Mapping[str, Any] | None = None,
        source_kwargs: Mapping[str, Mapping[str, Any]] | None = None,
        device: Any = "cpu",
        keys: Sequence[str] | None = None,
        include_source: bool = False,
    ) -> MixedLoader:
        """A :class:`MixedLoader` of ``batch_size`` rows per step and rank.

        ``epoch_size``: rows per epoch over all ranks (default: ``sum(counts)``, or the total size of the sources, which
        then must all be datasets). ``batching``: ``"random"``, ``"stratified"`` or ``"per_source"``. ``transforms``: one
        pipeline for every source, or ``{name: pipeline}`` (a mapping whose keys are all dataset names) for per-source
        pipelines; a missing name keeps the dataset's own. ``rank`` / ``world_size`` default to ``torch.distributed`` when
        it is initialized (else 0 / 1), as for :class:`PlanLoader`. ``loader_kwargs`` go to every child loader built
        here (``shuffle``, ``workers``, ``optimize``, ...), ``source_kwargs[name]`` to one of them (it wins). ``device``: where the mixed batch
        lives; the children run their pipelines there. ``keys``: keep only these keys of every batch (mixed sources must
        yield the same keys). ``include_source``: add ``batch["source"]``: the source name in ``"per_source"`` batches, a
        ``(batch,)`` tensor of indices into ``loader.names`` otherwise.
        """
        return MixedLoader(
            self,
            batch_size,
            epoch_size=epoch_size,
            batching=batching,
            seed=seed,
            rank=rank,
            world_size=world_size,
            transforms=transforms,
            loader_kwargs=loader_kwargs,
            source_kwargs=source_kwargs,
            device=device,
            keys=keys,
            include_source=include_source,
        )


@dataclass
class _Child:
    """One source of a :class:`MixedLoader`: its loader, the rows buffered from its last batch, and where it stands."""

    name: str
    obj: Any
    plan: bool
    """A ``PlanLoader`` over an ``EpochSampler``: positioned exactly by ``(epoch, samples_consumed)``."""
    batch_size: int | None
    samples: int | None
    it: Iterator | None = None
    buf: Any = None
    buf_rows: int = 0
    buf_pos: int = 0
    epoch: int = 0
    offset: int = 0
    wraps: int = 0
    taken: int = 0
    snap_state: Any = None
    snap_skip: int = 0
    pending_state: Any = None
    pending_skip: int = 0
    pulls: int = 0
    rows: int = 0
    wait_s: float = 0.0

    @property
    def has_state(self) -> bool:
        return callable(getattr(self.obj, "state_dict", None)) and callable(getattr(self.obj, "load_state_dict", None))


@dataclass
class _Position:
    """Where an epoch stands: rows consumed per source and the schedule segment being played."""

    consumed: np.ndarray
    origin: np.ndarray
    world_size: int
    batch_size: int
    step: int = 0
    entries: dict[str, dict[str, Any]] | None = None

    def copy(self) -> _Position:
        return _Position(
            self.consumed.copy(), self.origin.copy(), self.world_size, self.batch_size, self.step, self.entries
        )


class MixedLoader:
    """Batches mixed from several sources by weight; built by :meth:`DatasetMixer.loader`.

    Iterating yields batches of ``batch_size`` rows (``"random"`` / ``"stratified"``) or whole child batches
    (``"per_source"``); ``len()`` is the steps this rank has left in the epoch. ``set_epoch``, ``state_dict`` and
    ``load_state_dict`` follow :class:`PlanLoader` (see the module docstring for what the mixer state holds), and
    ``explain(analyze=False)`` describes the plan source by source.
    """

    def __init__(
        self,
        mixer: DatasetMixer,
        batch_size: int,
        *,
        epoch_size: int | None = None,
        batching: Batching = "random",
        seed: int = 0,
        rank: int | None = None,
        world_size: int | None = None,
        transforms: Any = None,
        loader_kwargs: Mapping[str, Any] | None = None,
        source_kwargs: Mapping[str, Mapping[str, Any]] | None = None,
        device: Any = "cpu",
        keys: Sequence[str] | None = None,
        include_source: bool = False,
    ):
        if int(batch_size) <= 0:
            raise ValueError(f"batch_size must be positive, got {batch_size}")
        if batching not in BATCHINGS:
            raise ValueError(f"batching must be one of {BATCHINGS}, got {batching!r}")
        rank, world_size = _resolve_distributed(rank, world_size)
        if int(seed) < 0:
            raise ValueError(f"seed must be >= 0, got {seed}")
        self.mixer = mixer
        self.names = mixer.names
        self.batching: str = batching
        self.batch_size = int(batch_size)
        self.seed = int(seed)
        self.rank = int(rank)
        self.world_size = int(world_size)
        self.device = device
        self.keys = None if keys is None else tuple(keys)
        self.include_source = bool(include_source)
        self.probabilities = np.array([mixer.probabilities[n] for n in self.names], dtype=np.float64)
        self.epoch = 0
        self.last_counts: np.ndarray | None = None
        self.last_source: str | None = None
        self.cat_s = 0.0
        self.steps_run = 0

        per_source_tf = self._split_transforms(transforms)
        shared = dict(loader_kwargs or {})
        extra = dict(source_kwargs or {})
        unknown = sorted(set(extra) - set(self.names))
        if unknown:
            raise ValueError(f"source_kwargs names {unknown} are not datasets; the datasets are {list(self.names)}")
        self.children: list[_Child] = []
        for i, name in enumerate(self.names):
            options = {**shared, **dict(extra.get(name, {}))}
            self.children.append(self._build_child(i, name, mixer.datasets[name], options, per_source_tf[name]))

        self.epoch_size = self._resolve_epoch_size(epoch_size)
        self.quotas = _apportion(self.epoch_size, self.probabilities)
        if (self.quotas <= 0).any():
            starved = [n for n, q in zip(self.names, self.quotas) if q <= 0]
            raise ValueError(f"epoch_size={self.epoch_size} is too small for the weights: {starved} get no samples")
        self._start = self._fresh()
        self._live = self._start.copy()
        self._complete = False
        self._auto_advance = False

    # ---- construction -------------------------------------------------------------------------------------------

    def _split_transforms(self, transforms: Any) -> dict[str, Any]:
        if (
            transforms is not None
            and isinstance(transforms, Mapping)
            and transforms
            and set(transforms) <= set(self.names)
        ):
            return {n: transforms.get(n) for n in self.names}
        return dict.fromkeys(self.names, transforms)

    def _child_batch_size(self, name: str) -> int:
        """Rows a child loader yields at a time: its share of a batch (whole batches in ``"per_source"``)."""
        if self.batching == "per_source":
            return self.batch_size
        share = self.mixer.probabilities[name]
        return min(self.batch_size, max(math.ceil(self.batch_size * share), _MIN_CHILD_BATCH))

    def _build_child(self, index: int, name: str, source: Any, options: dict[str, Any], transforms: Any) -> _Child:
        reserved = [k for k in _RESERVED_KWARGS if k in options]
        if reserved:
            raise ValueError(f"loader options {reserved} of source {name!r} are set by the mixer")
        k = self._child_batch_size(name)
        if isinstance(source, PlanLoader):
            obj, size = source, None
        else:
            kwargs: dict[str, Any] = {
                "shuffle": True,
                "seed": _child_seed(self.seed, name),
                "device": self.device,
                **options,
                "rank": self.rank,
                "world_size": self.world_size,
                "drop_last": False,
            }
            if transforms is not None:
                kwargs["transforms"] = transforms
            builder = getattr(source, "loader", None)
            if callable(builder):
                obj, size = builder(k, **kwargs), k
            elif hasattr(source, "__iter__"):
                obj, size = source, None
            elif callable(source):
                obj, size = source(k, **kwargs), k
            else:
                raise TypeError(
                    f"source {name!r} is a {type(source).__name__}: expected a dataset with .loader(), a loader "
                    "factory (callable), or a loader / iterable"
                )
        plan = isinstance(obj, PlanLoader) and obj._epoch_sampler is not None
        if isinstance(obj, PlanLoader):
            size = obj.batch_size
        samples = obj._num_samples if plan else None
        return _Child(name, obj, plan, size, samples)

    def _resolve_epoch_size(self, epoch_size: int | None) -> int:
        counts = self.mixer.counts
        if epoch_size is not None:
            if isinstance(epoch_size, bool) or int(epoch_size) != epoch_size or int(epoch_size) <= 0:
                raise ValueError(f"epoch_size must be a positive integer, got {epoch_size!r}")
            if counts is not None and int(epoch_size) != sum(counts.values()):
                raise ValueError(
                    f"counts add up to {sum(counts.values())} samples per epoch but epoch_size={epoch_size}; "
                    "drop epoch_size, or use weights to scale an epoch"
                )
            return int(epoch_size)
        if counts is not None:
            return int(sum(counts.values()))
        sizes = {c.name: c.samples for c in self.children}
        unknown = [n for n, s in sizes.items() if s is None]
        if unknown:
            raise ValueError(
                f"epoch_size is needed: sources {unknown} are not datasets with a known length, so the epoch has no "
                "natural size (or give counts)"
            )
        return int(sum(sizes.values()))  # type: ignore[arg-type]

    # ---- the schedule -------------------------------------------------------------------------------------------

    @property
    def rows_per_step(self) -> int:
        """Rows per step over all ranks."""
        return self.batch_size * self.world_size

    def _fresh(self) -> _Position:
        zeros = np.zeros(len(self.names), dtype=np.int64)
        return _Position(zeros.copy(), zeros, self.world_size, self.batch_size)

    def _segment_steps(self, pos: _Position) -> int:
        return max(0, (self.epoch_size - int(pos.origin.sum())) // (pos.batch_size * pos.world_size))

    def _schedule(self, pos: _Position, skip: int = 0) -> Iterator[np.ndarray]:
        """Rows per source (this rank) of each step of the segment, from step ``skip`` on."""
        batch, world = pos.batch_size, pos.world_size
        steps = self._segment_steps(pos)
        start_rows = int(pos.origin.sum())
        k = len(self.names)
        if self.batching == "random":
            for j in range(skip, steps):
                rng = np.random.default_rng(
                    np.random.SeedSequence([self.seed, self.epoch, start_rows + j * batch * world])
                )
                yield rng.multinomial(batch, self.probabilities).astype(np.int64)
            return
        left = np.maximum(self.quotas - pos.origin, 0)
        if self.batching == "stratified":
            quota = _apportion(steps * batch, left)
            done = np.zeros(k, dtype=np.int64)
            for j in range(steps):
                counts = _stratified_step(quota, done, j, steps, batch)
                done = done + counts
                if j >= skip:
                    yield counts
            return
        quota = _apportion(steps, left)
        remaining = quota.copy()
        for j in range(steps):
            live = np.flatnonzero(remaining > 0)
            pick = live[np.argmax(remaining[live] / quota[live])]
            remaining[pick] -= 1
            if j >= skip:
                counts = np.zeros(k, dtype=np.int64)
                counts[pick] = batch
                yield counts

    # ---- epochs and state ---------------------------------------------------------------------------------------

    def set_epoch(self, epoch: int) -> None:
        """Set the epoch the next ``iter()`` plays; idempotent for the current one (it keeps a loaded mid-epoch state)."""
        epoch = int(epoch)
        if epoch != self.epoch:
            self.epoch = epoch
            self._start = self._fresh()
            self._live = self._start.copy()
            self._complete = self._auto_advance = False

    def __len__(self) -> int:
        return max(0, self._segment_steps(self._start) - self._start.step)

    def state_dict(self) -> dict[str, Any]:
        """A plain snapshot to resume exactly where the consumer stopped (see the module docstring)."""
        pos = self._live
        return {
            "version": _STATE_VERSION,
            "epoch": int(self.epoch),
            "samples_consumed": int(pos.consumed.sum()),
            "complete": pos.step >= self._segment_steps(pos),
            "batching": self.batching,
            "seed": self.seed,
            "epoch_size": int(self.epoch_size),
            "quotas": {n: int(q) for n, q in zip(self.names, self.quotas)},
            "world_size": self.world_size,
            "batch_size": self.batch_size,
            "segment": {
                "origin": {n: int(v) for n, v in zip(self.names, pos.origin)},
                "world_size": int(pos.world_size),
                "batch_size": int(pos.batch_size),
                "step": int(pos.step),
            },
            "sources": {
                c.name: {"consumed": int(pos.consumed[i]), **self._entry(c)} for i, c in enumerate(self.children)
            },
        }

    def _entry(self, c: _Child) -> dict[str, Any]:
        if c.plan:
            state = dict(c.obj.state_dict())
            state.update(epoch=int(c.epoch), samples_consumed=int(c.offset))
            return {"state": state, "skip": 0}
        if not c.has_state:
            return {"state": None, "skip": int(c.taken), "wraps": int(c.wraps)}
        if c.it is not None and c.buf_pos >= c.buf_rows and not c.pending_skip:
            return {"state": c.obj.state_dict(), "skip": 0, "wraps": int(c.wraps)}
        return {"state": c.snap_state, "skip": int(c.snap_skip), "wraps": int(c.wraps)}

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        """Resume from :meth:`state_dict`: the next ``iter()`` continues the epoch where it stopped.

        ``world_size`` and ``batch_size`` may differ from the saved run (the rest of the epoch is rescheduled from the
        remaining quotas); the sources, ``batching``, ``seed``, ``epoch_size`` and the weights must match.
        """
        if not isinstance(state, Mapping):
            raise TypeError(f"state must be a mapping from state_dict(), got {type(state).__name__}")
        if state.get("version") != _STATE_VERSION:
            raise ValueError(
                f"unsupported DatasetMixer state version {state.get('version')!r}; reads {_STATE_VERSION}"
            )
        for key in ("epoch", "segment", "sources", "batching", "seed", "epoch_size", "quotas"):
            if key not in state:
                raise ValueError(f"DatasetMixer state is missing {key!r}")
        if set(state["sources"]) != set(self.names):
            raise ValueError(
                f"state was saved over sources {sorted(state['sources'])}, this mixer has {sorted(self.names)}"
            )
        for key, mine in (("batching", self.batching), ("seed", self.seed), ("epoch_size", self.epoch_size)):
            if state[key] != mine:
                raise ValueError(f"state was saved with {key}={state[key]!r}, this loader has {key}={mine!r}")
        quotas = {n: int(q) for n, q in zip(self.names, self.quotas)}
        if {n: int(q) for n, q in state["quotas"].items()} != quotas:
            raise ValueError(f"state was saved with source quotas {dict(state['quotas'])}, this loader has {quotas}")
        if int(state["epoch"]) < 0:
            raise ValueError(f"epoch must be >= 0, got {state['epoch']}")
        entries = {n: dict(state["sources"][n]) for n in self.names}
        consumed = np.array([int(entries[n]["consumed"]) for n in self.names], dtype=np.int64)
        seg = state["segment"]
        origin = np.array([int(seg["origin"][n]) for n in self.names], dtype=np.int64)
        same_layout = int(seg["world_size"]) == self.world_size and int(seg["batch_size"]) == self.batch_size
        if same_layout:
            pos = _Position(consumed, origin, self.world_size, self.batch_size, int(seg["step"]), entries)
        else:
            pos = _Position(consumed, consumed.copy(), self.world_size, self.batch_size, 0, entries)
        saved_world = int(state.get("world_size", self.world_size))
        for c in self.children:
            entry = entries[c.name]
            if c.plan:
                c.obj.load_state_dict(entry["state"])
            elif entry.get("state") is not None and not c.has_state:
                raise ValueError(f"source {c.name!r} has no load_state_dict() but the state holds one for it")
            entry["saved_world_size"] = saved_world
        self.epoch = int(state["epoch"])
        self._start = pos
        self._live = pos.copy()
        self._complete = bool(state.get("complete", False)) and pos.step >= self._segment_steps(pos)
        self._auto_advance = True

    # ---- iteration ----------------------------------------------------------------------------------------------

    def _begin_iteration(self) -> None:
        if self._complete or (self._auto_advance and self._start.step >= self._segment_steps(self._start)):
            if self._auto_advance:
                self.epoch += 1
                self._start = self._fresh()
            self._complete = False
        self._close_iterators()
        self._live = self._start.copy()
        entries = self._start.entries
        for i, c in enumerate(self.children):
            self._reset_child(i, c, None if entries is None else entries[c.name])

    def _reset_child(self, index: int, c: _Child, entry: dict[str, Any] | None) -> None:
        c.buf, c.buf_rows, c.buf_pos = None, 0, 0
        c.pending_state, c.pending_skip, c.snap_state, c.snap_skip, c.wraps, c.taken = None, 0, None, 0, 0, 0
        if c.plan:
            if entry is not None:
                c.epoch, c.offset = int(entry["state"]["epoch"]), int(entry["state"]["samples_consumed"])
            else:
                c.epoch, c.offset = divmod(self.epoch * int(self.quotas[index]), c.samples)  # type: ignore[arg-type]
            return
        if entry is None:
            return
        c.wraps = int(entry.get("wraps", 0))
        if entry.get("state") is not None:
            c.pending_state, c.pending_skip = entry["state"], int(entry.get("skip", 0))
            c.snap_state, c.snap_skip = c.pending_state, c.pending_skip
        else:
            c.wraps, c.pending_skip, c.taken = 0, int(entry.get("skip", 0)), int(entry.get("skip", 0))
            if int(entry.get("saved_world_size", self.world_size)) != self.world_size and c.pending_skip:
                raise ValueError(
                    f"source {c.name!r} has no state_dict(): it can only be replayed on the world size it was saved with"
                )

    def _close_iterators(self) -> None:
        for c in self.children:
            it, c.it = c.it, None
            if it is not None and hasattr(it, "close"):
                it.close()

    def close(self) -> None:
        """Stop every child iteration and loader (persistent DataLoader workers included)."""
        self._close_iterators()
        for c in self.children:
            close = getattr(c.obj, "close", None)
            if callable(close):
                close()

    def __enter__(self) -> MixedLoader:
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self._close_iterators()
        except Exception:
            pass

    def _start_child(self, c: _Child) -> None:
        if c.plan:
            state = dict(c.obj.state_dict())
            state.update(epoch=int(c.epoch), samples_consumed=int(c.offset))
            c.obj.load_state_dict(state)
        else:
            set_epoch = getattr(c.obj, "set_epoch", None)
            if callable(set_epoch):
                set_epoch(self.epoch + c.wraps)
            if c.pending_state is not None:
                c.obj.load_state_dict(c.pending_state)
                c.pending_state = None
        c.it = iter(c.obj)

    def _pull(self, c: _Child) -> None:
        """Buffer the next batch of ``c``, starting its next epoch when the current one has run out."""
        dry = 0
        while True:
            if c.it is None:
                self._start_child(c)
            if not c.plan and c.has_state:
                c.snap_state = c.obj.state_dict()
            t0 = time.perf_counter()
            try:
                batch = next(c.it)  # type: ignore[arg-type]
            except StopIteration:
                c.it = None
                dry += 1
                if dry > 2:
                    raise RuntimeError(
                        f"source {c.name!r} yields no batches: it holds fewer samples than one batch per rank "
                        f"({c.batch_size} x {self.world_size}) or is a one-shot iterator"
                    ) from None
                self._wrap(c)
                continue
            c.wait_s += time.perf_counter() - t0
            batch = _select_keys(batch, self.keys, c.name)
            rows = _rows_of(batch, c.name)
            c.pulls += 1
            if rows == 0:
                continue
            c.buf, c.buf_rows, c.buf_pos, c.snap_skip = batch, rows, 0, 0
            if c.pending_skip:
                if c.pending_skip >= rows:
                    c.pending_skip -= rows
                    c.buf = None
                    continue
                c.buf_pos = c.snap_skip = c.pending_skip
                c.pending_skip = 0
            return

    def _wrap(self, c: _Child) -> None:
        """Start the next epoch of ``c``: whatever is left of this one (under one row per rank) is dropped."""
        it, c.it = c.it, None
        if it is not None and hasattr(it, "close"):
            it.close()
        c.buf, c.buf_rows, c.buf_pos = None, 0, 0
        if c.plan:
            c.epoch, c.offset = c.epoch + 1, 0
        else:
            c.wraps += 1

    def _take(self, c: _Child, n: int) -> tuple[list[Any], list[int]]:
        parts: list[Any] = []
        rows: list[int] = []
        world = self.world_size
        while n > 0:
            if c.plan and (c.samples - c.offset) // world <= 0:
                self._wrap(c)
            if c.buf is None or c.buf_pos >= c.buf_rows:
                self._pull(c)
            m = min(n, c.buf_rows - c.buf_pos)
            if c.plan:
                # a rank takes ``(samples - offset) // world`` more rows of this epoch, so all ranks wrap together
                m = min(m, (c.samples - c.offset) // world)
            whole = c.buf_pos == 0 and m == c.buf_rows
            parts.append(c.buf if whole else _slice(c.buf, c.buf_pos, c.buf_pos + m, c.buf_rows))
            rows.append(m)
            c.buf_pos += m
            c.snap_skip += m
            c.taken += m
            if c.plan:
                c.offset += m * self.world_size
            c.rows += m
            n -= m
        return parts, rows

    def _target_device(self) -> Any:
        if self.device is None:
            return None
        import torch

        return torch.device(self.device)

    def _make_batch(self, counts: np.ndarray) -> Any:
        parts: list[Any] = []
        rows: list[int] = []
        for c, n in zip(self.children, counts):
            if n > 0:
                p, r = self._take(c, int(n))
                parts += p
                rows += r
        who = "DatasetMixer"
        if len(parts) == 1:
            batch = parts[0]
        else:
            t0 = time.perf_counter()
            batch = _cat(parts, rows, self._target_device(), who)
            self.cat_s += time.perf_counter() - t0
        if not self.include_source:
            return batch
        if not isinstance(batch, Mapping):
            raise TypeError("include_source=True needs dict batches")
        batch = dict(batch)
        if self.batching == "per_source":
            batch["source"] = self.names[int(np.flatnonzero(counts)[0])]
        else:
            import torch

            ids = np.repeat(np.arange(len(self.names)), counts)
            like = next(v for v in _leaves(batch) if _is_torch(v))
            batch["source"] = torch.from_numpy(ids).to(like.device)
        return batch

    def __iter__(self):
        self._begin_iteration()
        pos = self._live
        steps = self._segment_steps(pos)
        schedule = self._schedule(pos, skip=pos.step)
        try:
            while pos.step < steps:
                counts = next(schedule)
                batch = self._make_batch(counts)
                pos.consumed += counts * self.world_size
                pos.step += 1
                self.last_counts = counts
                self.last_source = self.names[int(np.argmax(counts))] if self.batching == "per_source" else None
                self.steps_run += 1
                yield batch
        finally:
            self._close_iterators()
        self._complete = pos.step >= steps

    # ---- explain ------------------------------------------------------------------------------------------------

    def _preview(self, steps: int = _PREVIEW_STEPS) -> list[np.ndarray]:
        out = []
        for counts in self._schedule(self._start, skip=self._start.step):
            out.append(counts)
            if len(out) >= steps:
                break
        return out

    def explain(self, *, analyze: bool = False, batches: int = 1) -> MixerExplainReport:
        """Describe the mix: the plan, each source's share and its own ``explain()``, and the live row counters.

        ``analyze=True`` also profiles ``batches`` batches of every source loader (``explain(analyze=True)``).
        """
        sources = []
        for i, c in enumerate(self.children):
            report = None
            description = type(c.obj).__name__
            if isinstance(c.obj, PlanLoader):
                report = c.obj.explain(analyze=analyze, batches=batches)
            else:
                explain = getattr(c.obj, "explain", None)
                found = _stream_report(explain, analyze, batches) if callable(explain) else None
                report = found if isinstance(found, LoaderExplainReport) else None
            if report is None:
                describe = getattr(c.obj, "describe", None)
                description = describe() if callable(describe) else repr(c.obj)
                if len(description) > 160:
                    description = description[:157] + "..."
            sources.append(
                MixerSourceReport(
                    name=c.name,
                    weight=float(self.mixer.weights[c.name]),
                    share=float(self.probabilities[i]),
                    quota=int(self.quotas[i]),
                    child_batch=c.batch_size,
                    samples=c.samples,
                    description=description,
                    report=report,
                    rows=int(c.rows),
                    pulls=int(c.pulls),
                    wait_ms=c.wait_s * 1000.0,
                    state=("PlanLoader positions" if c.plan else "own state_dict" if c.has_state else "replay"),
                )
            )
        steps = self._segment_steps(self._fresh())
        return MixerExplainReport(
            batching=self.batching,
            batch_size=self.batch_size,
            rank=self.rank,
            world_size=self.world_size,
            epoch_size=self.epoch_size,
            steps=steps,
            seed=self.seed,
            device=str(self.device),
            sources=tuple(sources),
            preview=tuple(tuple(int(v) for v in counts) for counts in self._preview()),
            names=self.names,
            analyze=analyze,
            steps_run=self.steps_run,
            cat_ms=self.cat_s * 1000.0,
            keys=self.keys,
            include_source=self.include_source,
        )


# ---- explain ------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class MixerSourceReport:
    """One source of a mix: its share of the plan, its own loader report and what the mixer has drawn from it."""

    name: str
    weight: float
    share: float
    quota: int
    child_batch: int | None
    samples: int | None
    description: str
    report: LoaderExplainReport | None
    rows: int
    pulls: int
    wait_ms: float
    state: str


@dataclass(frozen=True)
class MixerExplainReport:
    """What :meth:`MixedLoader.explain` returns; ``str(report)`` is the readable plan."""

    batching: str
    batch_size: int
    rank: int
    world_size: int
    epoch_size: int
    steps: int
    seed: int
    device: str
    sources: tuple[MixerSourceReport, ...]
    preview: tuple[tuple[int, ...], ...]
    names: tuple[str, ...]
    analyze: bool = False
    steps_run: int = 0
    cat_ms: float = 0.0
    keys: tuple[str, ...] | None = None
    include_source: bool = False

    def __str__(self) -> str:
        width = max(6, *(len(s.name) for s in self.sources))
        lines = [
            f"DatasetMixer(batching={self.batching!r}, batch_size={self.batch_size}, rank={self.rank}/{self.world_size}, "
            f"device={self.device!r}, seed={self.seed})",
            f"  epoch: {self.epoch_size:,} rows = {self.steps:,} step(s) x {self.batch_size * self.world_size} rows "
            f"(batch_size x world_size); {self.epoch_size - self.steps * self.batch_size * self.world_size} left over are dropped",
            f"  how: {_HOW[self.batching]}",
        ]
        if self.keys is not None:
            lines.append(f"  keys: {', '.join(self.keys)}")
        lines.append(f"  {'source':<{width}}  weight   share   rows/epoch  batch  samples    resume")
        for s in self.sources:
            lines.append(
                f"  {s.name:<{width}}  {s.weight:<7.4g}  {s.share * 100:5.1f}%  {s.quota:>10,}  "
                f"{'-' if s.child_batch is None else s.child_batch:>5}  {'-' if s.samples is None else f'{s.samples:,}':>9}  {s.state}"
            )
        if self.preview:
            cols = ", ".join(self.names)
            lines.append(f"  first {len(self.preview)} step(s), rows per rank from ({cols}):")
            lines.append("    " + "  ".join(str(list(p)) for p in self.preview))
        if self.steps_run:
            total = sum(s.rows for s in self.sources) or 1
            drawn = ", ".join(f"{s.name} {s.rows:,} ({s.rows / total * 100:.1f}%)" for s in self.sources)
            lines.append(
                f"  drawn so far ({self.steps_run} step(s) on this rank): {drawn}; concat {self.cat_ms:.2f} ms"
            )
        for s in self.sources:
            lines.append(f"  source {s.name!r}: {s.description}")
            if s.pulls:
                lines.append(
                    f"    pulled {s.pulls} batch(es), {s.rows:,} row(s) used, waited {s.wait_ms:.2f} ms for batches"
                )
            if s.report is not None:
                lines += [f"    {line}" for line in str(s.report).splitlines()]
        return "\n".join(lines)


_HOW = {
    "random": "each step draws rows per source from multinomial(batch_size, weights), seeded by (seed, epoch, position)",
    "stratified": "every batch holds the same mix; remainders carry across steps so each source's quota is exact",
    "per_source": "each batch comes whole from one source, in a smooth weighted schedule",
}

__all__ = [
    "BATCHINGS",
    "DatasetMixer",
    "MixedLoader",
    "MixerExplainReport",
    "MixerSourceReport",
]
