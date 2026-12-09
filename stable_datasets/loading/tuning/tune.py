"""``auto_tune``: derive a layout for a pipeline on a kind of storage, then score it and its neighbours.

    report = auto_tune(Compose(RandomCrop((128, 128, 128)), Normalize()), storage="s3", shapes=(256, 256, 256))
    print(report)                                        # layout, scores, min cache, time to first batch, network bytes
    ds = KiTS23(split="train", storage=report.storage)   # the chosen layout, ready for load_dataset / a builder

:func:`~stable_datasets.loading.tuning.derive.derive` names the layout from the pipeline's regions and the storage's
latency; the simulator (:mod:`stable_datasets.loading.tuning.simulator`) runs the real planner over each candidate around it
and prices the plans, so the report says what the choice costs and what the neighbours would.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .derive import Derived, brief, derive, infer_modality
from .profiles import StorageProfile
from .simulator import DEFAULT_COHORT, Score, SizeModel, Workload, candidates, simulate


DEFAULT_SHAPES = {"image": (375, 500), "tiles": (30000, 30000), "volume": (256, 256, 256), "video": (240, 256, 342)}


def _human(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(n) < 1000 or unit == "TB":
            return f"{n:,.0f} {unit}" if unit == "B" else f"{n:,.1f} {unit}"
        n /= 1000
    return f"{n:.1f} TB"


SWITCH = 0.15  # a candidate must beat the derived layout by this fraction of its batch time to replace it


@dataclass(frozen=True)
class TuningReport:
    """What :func:`auto_tune` found: ``best`` (the :class:`Score` of the layout to use), every candidate's ``scores``
    cheapest first (``fastest`` is the first), ``derived`` (the layout the pure rules chose, whose score is
    ``derived_score``) and the ``profile`` and ``workload`` they were priced on. ``best`` is the derived layout unless
    a candidate is more than ``switch`` (15%) faster per batch: rebuilding a store is expensive, and a model's small
    differences are not worth it."""

    derived: Derived
    scores: tuple[Score, ...]
    profile: StorageProfile
    workload: Workload
    switch: float = SWITCH

    @property
    def fastest(self) -> Score:
        return self.scores[0]

    @property
    def best(self) -> Score:
        keep = self.derived_score
        return keep if keep.seconds_per_batch <= self.fastest.seconds_per_batch * (1 + self.switch) else self.fastest

    @property
    def storage(self):
        """The layout to use: ``load_dataset(..., storage=report.storage)``, or ``ds.materialize(storage=report.storage)``
        for images (a lossy ``ResizedImageStorage``)."""
        return self.best.storage

    @property
    def derived_score(self) -> Score:
        return next(s for s in self.scores if s.storage == self.derived.storage)

    def _gain(self) -> float:
        return 1 - self.best.seconds_per_batch / self.derived_score.seconds_per_batch

    @property
    def cache_key(self) -> str:
        from .derive import layout_key

        return layout_key(self.storage)

    @property
    def min_cache_bytes(self) -> float:
        return self.best.min_cache_bytes

    @property
    def ttfb_s(self) -> float:
        return self.best.ttfb_s

    @property
    def network_bytes_per_epoch(self) -> float:
        return self.best.network_bytes_per_epoch

    def __str__(self) -> str:
        b, wl = self.best, self.workload
        lines = [
            f"auto_tune: {wl.modality} on {self.profile.describe()}",
            f"  use      {brief(b.storage)}   [cache key {self.cache_key}]",
            f"  derived  {brief(self.derived.storage)}"
            + (
                ""
                if self.derived.storage == b.storage
                else f"   (the simulator found {b.label} {self._gain():.0%} faster)"
            ),
        ]
        lines += [f"    {name}: {why}" for name, why in self.derived.reasons.items()]
        lines += [
            f"  per epoch ({wl.epoch_of(b.storage):,} samples, batches of {wl.batch_size}):",
            f"    time to first batch   {b.ttfb_s * 1e3:,.1f} ms",
            f"    seconds per batch     {b.seconds_per_batch * 1e3:,.2f} ms  ({b.samples_per_second:,.0f} samples/s)"
            f"  = io {b.io_s * 1e3:,.2f} + latency {b.latency_s * 1e3:,.2f} + decode {b.decode_s * 1e3:,.2f} ms",
            f"    epoch                 {b.epoch_s:,.1f} s  ({_human(b.bytes_per_batch)}, {b.reads_per_batch:,.0f} reads per batch)",
            f"    network bytes / epoch {_human(b.network_bytes_per_epoch)}",
            f"    minimum cache         {_human(b.min_cache_bytes)} of {_human(b.stored_bytes)} stored",
            "  candidates (ms per batch, bytes and reads per batch, minimum cache):",
        ]
        for s in self.scores:
            mark = "*" if s is b else " "
            lines.append(
                f"   {mark} {s.label:<28} {s.seconds_per_batch * 1e3:9.2f}  {_human(s.bytes_per_batch):>10}  "
                f"{s.reads_per_batch:7,.0f} reads  {_human(s.min_cache_bytes):>10}"
            )
        return "\n".join(lines)


def _cohort(shapes: np.ndarray, size: int, seed: int) -> np.ndarray:
    """``size`` rows of ``shapes``: a seeded sample of them, or the rows repeated when there are fewer."""
    if len(shapes) < size:
        return np.resize(shapes, (size, shapes.shape[1]))
    return shapes[np.random.default_rng(seed).choice(len(shapes), size, replace=False)]


def auto_tune(
    pipeline: Any,
    storage: str | StorageProfile = "auto",
    *,
    path=None,
    modality: str | None = None,
    shapes: Any = None,
    num_samples: int | None = None,
    batch_size: int = 32,
    epoch_samples: int | None = None,
    frames: int | None = None,
    stride: int = 1,
    mpp: float | None = None,
    slide_mpp: float = 0.25,
    downsamples: tuple[int, ...] = (1, 2, 4, 8, 16, 32),
    arrays: int | None = None,
    sizes: SizeModel | None = None,
    cohort: int = DEFAULT_COHORT,
    batches: int = 4,
    seed: int = 0,
) -> TuningReport:
    """Tune the storage layout of a dataset for ``pipeline`` read from ``storage`` and report what it costs.

    ``storage``: ``"auto"`` (detected from ``path``, default the dataset cache directory), ``"nvme"``, ``"nfs"``,
    ``"s3"`` or a :class:`StorageProfile`. ``shapes``: the shape of a typical record, or an ``(n, ndim)`` array of
    them (images ``(H, W)``, volumes ``(D, H, W)``, videos ``(T, H, W)``, tiles: slides' ``(H, W)`` at their finest
    level); ``num_samples``: records in the dataset (default: ``len(shapes)`` when it is a list, else 10,000).
    ``frames`` / ``stride`` give clips, ``mpp`` / ``slide_mpp`` / ``downsamples`` tiles. ``arrays``: aligned arrays
    one crop cuts (default: the pipeline's), ``sizes``: a :class:`SizeModel` measured on real records.
    Nothing is read or written: the planner runs over synthetic metadata of ``cohort`` records.
    """
    modality = modality or infer_modality(pipeline, frames=frames, mpp=mpp)
    raw = np.asarray(DEFAULT_SHAPES[modality] if shapes is None else shapes, np.int64)
    many = raw.ndim == 2 and len(raw) > 1
    raw = raw.reshape(1, -1) if raw.ndim == 1 else raw
    n_given = len(raw)
    spatial = raw[:, 1:] if modality == "video" else raw
    derived = derive(
        pipeline, storage, path=path, modality=modality, shapes=spatial, frames=frames, stride=stride, mpp=mpp,
        slide_mpp=slide_mpp, downsamples=downsamples, seed=seed,
    )  # fmt: skip
    from ...transforms.node import coerce_op
    from ...transforms.random import fold_random_apply

    chain = fold_random_apply(coerce_op(pipeline.transform if hasattr(pipeline, "transform") else pipeline))
    slides = None
    if modality == "tiles":
        level = (derived.storage.levels or (0,))[0]
        slides = -(-raw // downsamples[level]) if derived.storage.levels else raw
        raw = np.zeros((1, 2), np.int64)
    wl = Workload(
        modality=modality,
        chain=chain,
        shapes=_cohort(raw, cohort, seed),
        num_records=int(num_samples or (n_given if many else 10_000)),
        batch_size=batch_size,
        epoch_samples=epoch_samples,
        arrays=derived.facts.arrays if arrays is None else arrays,
        frames=frames or 16,
        stride=stride,
        sizes=sizes or SizeModel(),
        batches=batches,
        seed=seed,
        slides=slides,
    )
    scores = simulate(wl, candidates(derived.storage, derived.facts.edge), derived.profile)
    return TuningReport(derived=derived, scores=tuple(scores), profile=derived.profile, workload=wl)
