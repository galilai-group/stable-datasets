"""A decode-only batch loader: sampling index, byte plan, fetch, decode. No augmentation pipeline.

    loader = ds.decode_loader(32, frames=16, stride=2, device="cuda")
    batch = next(iter(loader))

Video, restart-JPEG image, tile and volume stores plan byte ranges and call :func:`decode_batch`. Any other layout
reads formatted rows and collates them. One pass over the sampler's epoch.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .plan import DecodePlan, decode_batch, decode_plan, fetch
from .sampling import EpochSampler, Sampler, coerce_sampler


@dataclass
class DecodeSession:
    """What a storage layout hands the loader: codec, records, sampling index, byte source and sampler."""

    codec: Any
    records: Any
    index: Any
    source: Any
    sampler: Sampler
    column: str
    windows: Any = None
    shard_bytes: int | None = None


class DecodeLoader:
    """Batches of decoded samples from a :class:`~stable_datasets.core.dataset.StableDataset`.

    ``frames`` and ``stride`` build a :class:`~stable_datasets.loading.sampling.ClipWindows` when ``windows`` is omitted
    and the store is a video store. ``columns`` limits which keys a row-backed batch keeps; a codec batch always
    returns its media column, ``label`` when the index has one, and ``sample_idx`` (the record id). ``device`` is
    ``"cpu"`` or ``"cuda"``.
    """

    def __init__(
        self,
        dataset,
        batch_size: int,
        *,
        frames: int | None = None,
        stride: int = 1,
        windows=None,
        columns=None,
        shuffle: bool | str = False,
        seed: int = 0,
        epoch: int = 0,
        sampler=None,
        drop_last: bool = False,
        device: str = "cpu",
        rank: int | None = None,
        world_size: int | None = None,
        **options,
    ):
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")
        self.dataset = dataset
        self.batch_size = int(batch_size)
        self.frames = frames
        self.stride = int(stride)
        self.windows = windows
        self.columns = None if columns is None else tuple(columns)
        self.shuffle = shuffle
        self.seed = int(seed)
        self.epoch = int(epoch)
        self.drop_last = bool(drop_last)
        self.device = device
        self.rank = rank
        self.world_size = world_size
        self._sampler_arg = sampler
        self._options = options
        self.session = self._open()

    def _open(self) -> DecodeSession | None:
        storage = self.dataset.storage
        opener = getattr(storage, "decode_session", None)
        if opener is None:
            return None
        return opener(
            self.dataset,
            frames=self.frames,
            stride=self.stride,
            windows=self.windows,
            columns=self.columns,
            shuffle=self.shuffle,
            seed=self.seed,
            epoch=self.epoch,
            sampler=self._sampler_arg,
            drop_last=self.drop_last,
            rank=self.rank,
            world_size=self.world_size,
            **self._options,
        )

    def set_epoch(self, epoch: int) -> None:
        """Set the epoch on an :class:`EpochSampler` and reopen the session so the order changes."""
        self.epoch = int(epoch)
        self.session = self._open()

    def explain(self) -> str:
        """Describe the active decode pipeline, byte source, cache fit, and any thrashing warnings."""
        from ..storage.sources import CachedSource
        from .locality import check_windowed_cache_fit, source_bytes

        layout = getattr(self.dataset.storage, "layout", type(self.dataset.storage).__name__)
        session = self.session
        if session is None:
            n = len(self.dataset)
            sampler = self._row_sampler(n)
            return "\n".join(
                [
                    f"DecodeLoader(layout={layout}, mode=rows, samples={n}, batch_size={self.batch_size})",
                    f"  sampler: {sampler!r}",
                ]
            )
        lines = [
            f"DecodeLoader(layout={layout}, column={session.column!r}, codec={type(session.codec).__name__}, "
            f"device={self.device!r}, samples={len(session.index)}, batch_size={self.batch_size})",
            f"  sampler: {session.sampler!r}",
        ]
        source = session.source
        desc = source.describe() if hasattr(source, "describe") else type(source).__name__
        lines.append(f"  source:  {desc}")
        if hasattr(source, "stats"):
            st = source.stats()
            lines.append(f"  stats:   {st}")
        if isinstance(source, CachedSource) and source.mode == "block":
            size = source_bytes(source)
            if size is not None and size > source.cache_limit:
                ratio = source.cache_limit / size
                lines.append(
                    f"  cache:   bounded ({ratio:.0%} of dataset: "
                    f"{source.cache_limit // (1 << 20)} MiB / {size // (1 << 20)} MiB, "
                    f"block_size={source.block_size // 1024} KiB, eviction={source.eviction!r})"
                )
                sampler = session.sampler
                if isinstance(sampler, EpochSampler) and sampler.order == "windowed":
                    issue = check_windowed_cache_fit(
                        source,
                        sampler.layout,
                        session.shard_bytes,
                        dataset_bytes=size,
                        num_streams=sampler.num_streams,
                        window=sampler.window,
                        world_size=sampler.world_size,
                        ranks_per_node=sampler.ranks_per_node,
                        warn=False,
                    )
                    if issue is not None:
                        lines.append(f"  warning: {issue}")
                elif isinstance(sampler, EpochSampler) and sampler.order == "uniform":
                    if source.eviction == "lru":
                        lines.append(
                            "  warning: uniform random order on a bounded LRU block cache thrashes; "
                            'use shuffle="windowed" (or "auto"), eviction="auto", or raise cache_limit'
                        )
                    else:
                        lines.append(
                            "  hint:    uniform random order on a bounded cache cannot reuse evicted blocks; "
                            'use shuffle="windowed" (or "auto") for cache locality'
                        )
        return "\n".join(lines)

    def __len__(self) -> int:
        n = len(self.session.index) if self.session is not None else len(self.dataset)
        sampler = self.session.sampler if self.session is not None else self._row_sampler(n)
        if isinstance(sampler, EpochSampler):
            return sampler.num_batches(n, self.batch_size, drop_last=self.drop_last)
        if self.drop_last:
            return n // self.batch_size
        return (n + self.batch_size - 1) // self.batch_size if n else 0

    def __iter__(self):
        if self.session is None:
            yield from self._iter_rows()
            return
        session = self.session
        n = len(session.index)
        sampler = session.sampler
        if isinstance(sampler, EpochSampler):
            batches = sampler.num_batches(n, self.batch_size, drop_last=self.drop_last)
            groups = (sampler.batch_rows(n, self.batch_size, i, drop_last=self.drop_last) for i in range(batches))
        else:
            rng = np.random.default_rng(self.seed + self.epoch * 1_000_003)
            total = n // self.batch_size if self.drop_last else (n + self.batch_size - 1) // self.batch_size
            groups = (sampler.draw(rng, session.index, self.batch_size) for _ in range(total))
        rng = np.random.default_rng(self.seed + self.epoch * 1_000_003)
        for rows in groups:
            if len(rows) == 0:
                continue
            plan = decode_plan(
                session.codec,
                session.records,
                rows,
                index=session.index,
                windows=session.windows,
                rng=rng,
            )
            buf, _ = fetch(plan, session.source)
            decoded = decode_batch(plan, buf, self.device, records=session.records, codec=session.codec)
            yield _codec_batch(session.column, decoded, plan)

    def _row_sampler(self, n: int) -> Sampler:
        return coerce_sampler(
            self._sampler_arg,
            num_samples=n,
            shuffle=self.shuffle,
            seed=self.seed,
            epoch=self.epoch,
            rank=self.rank,
            world_size=self.world_size,
            drop_last=self.drop_last,
        )

    def _iter_rows(self):
        from .collate import collate_samples

        dataset = _frames_view(self.dataset, self.frames, self.stride)
        n = len(dataset)
        sampler = self._row_sampler(n)
        index_rows = _row_groups(sampler, n, self.batch_size, self.drop_last, self.seed, self.epoch)
        columns = self.columns
        for rows in index_rows:
            if len(rows) == 0:
                continue
            samples = []
            for row in rows:
                sample = dataset[int(row)]
                if columns is not None:
                    sample = {k: sample[k] for k in columns if k in sample}
                samples.append(sample)
            yield collate_samples(samples)


def _row_groups(sampler, n, batch_size, drop_last, seed, epoch):
    if isinstance(sampler, EpochSampler):
        batches = sampler.num_batches(n, batch_size, drop_last=drop_last)
        return [sampler.batch_rows(n, batch_size, i, drop_last=drop_last) for i in range(batches)]
    from .sampling import SamplingIndex

    rng = np.random.default_rng(seed + epoch * 1_000_003)
    index = SamplingIndex.whole(n)
    total = n // batch_size if drop_last else (n + batch_size - 1) // batch_size
    return [sampler.draw(rng, index, batch_size) for _ in range(total)]


def _frames_view(dataset, frames, stride):
    """A video-frames dataset narrowed to ``frames`` frames at ``stride``, when those arguments are set."""
    if frames is None or getattr(dataset.storage, "layout", None) != "lance-video-frames":
        return dataset
    from ..core.schema import Video

    column = next((name for name, feature in dataset.features.items() if isinstance(feature, Video)), None)
    if column is None:
        return dataset
    return dataset.set_video_decode(column=column, num_frames=int(frames), frame_stride=int(stride))


def _codec_batch(column: str, decoded, plan: DecodePlan) -> dict:
    if isinstance(decoded, list) and decoded and isinstance(decoded[0], dict):
        batch = {key: np.stack([np.asarray(sample[key]) for sample in decoded], 0) for key in decoded[0]}
    else:
        batch = {column: _stack_decoded(decoded, plan)}
    batch["sample_idx"] = np.asarray(plan.record, np.int64)
    if plan.label is not None:
        batch["label"] = np.asarray(plan.label)
    return batch


def _stack_decoded(decoded, plan: DecodePlan):
    from ..codecs.gpu_jpeg import DecodedCanvas

    if isinstance(decoded, DecodedCanvas):
        samples = [decoded.slice_sample(i) for i in range(len(plan))]
        import torch

        return torch.stack(samples, 0)
    arrays = [_channels_first(np.asarray(x)) for x in decoded]
    return np.stack(arrays, 0)


def _channels_first(array: np.ndarray) -> np.ndarray:
    if array.ndim >= 3 and array.shape[-1] in (1, 3, 4):
        return np.moveaxis(array, -1, -3)
    return array
