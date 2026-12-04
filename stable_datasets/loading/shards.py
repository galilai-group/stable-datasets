"""Raw shard streaming: batches straight from WebDataset ``.tar`` and Parquet shards, with no download and no Lance index.

::

    stream = stream_shards("s3://bucket/train-{000000..000511}.tar", 256, fields={"image": "jpg", "label": "cls"},
                           transforms=T.Compose(T.RandomResizedCrop(224), T.Normalize()), shuffle="windowed", seed=0)
    stream = stream_shards("gs://bucket/data/", 256, format="parquet", transforms=..., shuffle="windowed")
    for batch in stream:                     # the PlanLoader batches: dicts of tensors, the same transforms and fused views
        ...
    state = stream.state_dict()              # exact mid-shard resume: stream.load_state_dict(state)
    write_lance(stream.take(10_000), "subset")      # a bounded piece of the stream as a map-style store

A shard is read where the data is: ranged GETs (or a local read), a Parquet shard by the byte ranges of the footer and of
the row groups the order visits, a plain tar front to back in ``chunk_size`` ranges that skip the members no column
wants. Nothing is staged, cached on disk or converted. A stream is **iterable only**: no ``len`` of samples for tars, no
random access, and no ``materialize()`` / ``to_map_style()`` (a stream that needs them is a Lance store: ``take(N)`` and
:func:`~stable_datasets.write_lance` write a bounded piece of one, and a Lance store streams sequentially for free).

**Order and resume.** The epoch order is :func:`~stable_datasets.loading.locality.windowed_epoch_order` (``shuffle=
"windowed"``; the sequential order for ``shuffle=False``). There is no uniform shuffle: a stream has no cache to make
random access cheap, so ``shuffle=True`` / ``"uniform"`` raise. A shuffle *buffer* is not used either, since its content
cannot be resumed.

* **Parquet** orders the rows of every row group (counts from the footers, data pages untouched) exactly as
  ``EpochSampler`` does for Lance fragments, so ``samples_consumed`` is a global cursor into one deterministic order and
  resume is exact across changes of ``world_size``, ``batch_size`` and prefetching. A bounded cache of decoded row groups
  serves the interleaving (``streams * (window + 1)`` of them by default; ``num_streams=1`` keeps ``window + 1``).
* **tar** has no cheap sample count, so the order is over *shards*: the same windowed order over the shard list, dealt to
  the ranks, and the samples of a shard in file order. The state is ``(shard, samples done, byte offset)``: a plain
  ``.tar`` resumes at the byte offset with one range read, a compressed one skips the samples it already served. A tar
  state is per rank (``world_size`` must match on resume). Sample-level shuffling of tars needs a sidecar index of member
  offsets, which this does not build.

**Errors.** ``on_error="raise" | "skip" | "quarantine"`` and ``max_corrupt_ratio`` are
:class:`~stable_datasets.core.quarantine.ErrorPolicy`'s: a corrupt member, a row that does not decode, a truncated tar or an
unreadable row group is dropped (and recorded in ``quarantine.jsonl`` under ``quarantine_dir``), and the stream stops with
``CorruptRatioExceeded`` past the ratio. A shard whose size, ETag or SHA-256 does not match its
:class:`~stable_datasets.storage.sources.shards.ShardSpec` always raises ``ShardIntegrityError``.
"""

from __future__ import annotations

import hashlib
import itertools
import os
import queue
import threading
import time
from collections import OrderedDict, deque
from collections.abc import Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Literal

import numpy as np

from ..core.fallbacks import warn_once
from ..core.formatting import TorchFormatter
from ..core.quarantine import FAILED, ErrorPolicy
from ..core.quarantine import report as quarantine_report
from ..core.schema import Features
from ..storage.sources.shards import MiB, ShardFile, ShardResolver, check_digest, detect_format
from ..storage.sources.stats import SourceStats
from ..storage.sources.webdataset import TarFormatError, TarSample, iter_tar_samples, open_tar
from . import engine
from ._rng import SampleRngs
from .engine import AnalyzeStats as _AnalyzeStats
from .engine import (
    LoaderExplainReport,
    PlanLoader,
    _canonical_device,
    _dataset_pipeline,
    _DatasetBatchSpec,
    build_samples_batch,
    finish_dataset_staged,
    stage_samples_batch,
)
from .locality import DEFAULT_WINDOW, ShardLayout, default_num_streams
from .optimize import OptimizeMode, resolve_optimization
from .sampling import EpochSampler, _resolve_distributed


_STATE_VERSION = 1
_SAMPLE_BITS = 24  # transform randomness of a tar sample: (global shard position << 24) | index in the shard
IMAGE_EXTS = frozenset({"jpg", "jpeg", "png", "webp", "bmp", "gif", "tif", "tiff"})


def _raise(error: BaseException):
    raise error


def _auto_decode_threads() -> int:
    """Decode threads of a CUDA stream that was not told: its transforms run on the GPU, so decoding the samples is what
    the CPU has left to do (a CPU stream is bound by its transforms in the consumer and decodes in its prefetch thread)."""
    return max(1, min(8, (os.cpu_count() or 2) // 2))


@dataclass
class _Raw:
    """A sample as stored (``row``: column -> stored value), its key, its position in the epoch (what keys its transform
    randomness) and ``cursor``: the resume state once it has been consumed."""

    row: dict[str, Any]
    key: str
    position: int
    cursor: Any


# ---- a producer thread ----------------------------------------------------------------------------------------------


class _Prefetch:
    """Runs an iterator on a thread, ``depth`` items ahead of the consumer (errors surface where the consumer reads)."""

    _END = object()

    def __init__(self, it: Iterator, depth: int):
        self._it = it
        self._q: queue.Queue = queue.Queue(maxsize=max(1, depth))
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="sds-shard-stream", daemon=True)
        self._thread.start()

    def _put(self, item) -> bool:
        while not self._stop.is_set():
            try:
                self._q.put(item, timeout=0.05)
                return True
            except queue.Full:
                continue
        return False

    def _run(self) -> None:
        try:
            for item in self._it:
                if not self._put((None, item)):
                    return
            self._put((None, self._END))
        except BaseException as e:  # forwarded to the consumer
            self._put((e, None))
        finally:
            close = getattr(self._it, "close", None)
            if close is not None:
                try:
                    close()
                except Exception:
                    pass

    def __iter__(self):
        return self

    def __next__(self):
        error, item = self._q.get()
        if error is not None:
            raise error
        if item is self._END:
            raise StopIteration
        return item

    def close(self) -> None:
        self._stop.set()
        try:
            while True:
                self._q.get_nowait()
        except queue.Empty:
            pass
        self._thread.join(timeout=10)


# ---- what a stream looks like to the loader machinery ---------------------------------------------------------------


class _StreamView:
    """The ``features`` (and the words ``explain()`` prints) a shard stream gives the pipeline code it shares with
    ``PlanLoader.from_dataset``."""

    def __init__(self, features: Features, stages: Sequence[str], description: str):
        self.features = features
        self.stream_stages = tuple(stages)
        self.storage = description


class _StreamOrder:
    def __init__(self, text: str):
        self.text = text

    def __repr__(self) -> str:
        return self.text


# ---- stored values --------------------------------------------------------------------------------------------------


def _split_exts(spec) -> tuple[str, ...]:
    """``"jpg;jpeg"`` or ``["jpg", "jpeg"]`` -> ``("jpg", "jpeg")``: extensions lower-cased, dots dropped (``__key__`` and
    ``__url__`` are kept as they are)."""
    parts = [spec] if isinstance(spec, str) else list(spec)
    out: list[str] = []
    for part in parts:
        for ext in part.replace(",", ";").split(";"):
            ext = ext.strip()
            if ext:
                out.append(ext if ext.startswith("__") else ext.lstrip(".").lower())
    return tuple(out)


def _infer_member_feature(ext: str):
    from ..core.features import Image, Value

    if ext in IMAGE_EXTS:
        return Image()
    if ext in ("cls", "cls2", "id", "idx", "index"):
        return Value("int64")
    if ext in ("txt", "text", "caption", "json", "__key__", "__url__"):
        return Value("string")
    return Value("binary")


def _coerce_member(feature, data: bytes):
    """The stored value of a tar member's bytes for a column of ``feature``: numbers, labels and text are parsed from
    their text form, everything else (images, audio, ``npy``) stays bytes for the feature's own decoder."""
    from ..core.features import ClassLabel, Value

    if isinstance(feature, ClassLabel):
        text = data.decode("utf-8").strip()
        try:
            return int(text)
        except ValueError:
            return feature.str2int(text)
    if isinstance(feature, Value):
        text = data.decode("utf-8").strip() if feature.dtype not in ("binary",) else None
        if feature.dtype == "string":
            return data.decode("utf-8")
        if feature.dtype == "binary":
            return data
        if feature.dtype == "bool":
            return text.lower() in ("1", "true", "yes")
        if feature.dtype.startswith("float"):
            return float(text)
        return int(text)
    return data


# ---- the stream -----------------------------------------------------------------------------------------------------


class ShardStream:
    """An iterable of batches over WebDataset ``.tar`` or Parquet shards (see the module doc). Make one with
    :func:`stream_shards`; this class is the part the two formats share: the pipeline, the resume state and the
    iteration loop. Streams are iterable-only on purpose (no ``materialize`` / ``to_map_style``)."""

    format: str = ""

    def __init__(
        self,
        shards,
        batch_size: int,
        *,
        features: Mapping[str, Any] | None = None,
        transforms: Any = None,
        store: Any = None,
        storage_options: Mapping[str, Any] | None = None,
        shuffle: bool | str = False,
        seed: int = 0,
        epoch: int = 0,
        rank: int | None = None,
        world_size: int | None = None,
        drop_last: bool = False,
        num_streams: int | None = None,
        window: int = DEFAULT_WINDOW,
        ranks_per_node: int | None = None,
        device: Any = "cpu",
        backend: Literal["torch", "jax"] = "torch",
        layout: Literal["NCHW", "NHWC"] | None = None,
        optimize: OptimizeMode | None = None,
        disable=None,
        reference: bool = False,
        pad_value=None,
        warn_fusion_breaks: bool = True,
        on_error: str = "raise",
        max_corrupt_ratio: float | None = None,
        quarantine_dir: str | Path | None = None,
        verify: bool = True,
        chunk_size: int = 8 * MiB,
        prefetch: int = 2,
        decode_threads: int | None = None,
        retries: int = 3,
        _columns=None,
        _fields=None,
        _cache_row_groups: int | None = None,
    ):
        if int(batch_size) <= 0:
            raise ValueError(f"batch_size must be positive, got {batch_size}")
        if shuffle is True or shuffle == "uniform":
            raise ValueError(
                "a shard stream has no random access, so it has no uniform shuffle: use shuffle='windowed' "
                "(a locality-aware order that resumes exactly), or shuffle=False for file order"
            )
        if shuffle not in (False, None, "windowed", "auto"):
            raise ValueError(f"shuffle must be False, 'windowed' or 'auto' for a shard stream, got {shuffle!r}")
        self.shuffle = "windowed" if shuffle in ("windowed", "auto") else False
        if int(prefetch) < 0 or (decode_threads is not None and int(decode_threads) < 0):
            raise ValueError("prefetch and decode_threads must be >= 0")
        self.batch_size = int(batch_size)
        self.seed = int(seed)
        self.epoch = int(epoch)
        self.drop_last = bool(drop_last)
        self.num_streams = None if num_streams is None else int(num_streams)
        self.window = int(window)
        self.chunk_size = int(chunk_size)
        self.prefetch = int(prefetch)
        self.verify_shards = bool(verify)
        self.rank, self.world_size = _resolve_distributed(rank, world_size)
        self._ranks_per_node = ranks_per_node
        self._cache_row_groups = _cache_row_groups
        self._resolver = ShardResolver(store, storage_options, retries=retries)
        self.shards: list[ShardFile] = self._resolver.resolve(shards, self.format)
        self._checked: set[int] = set()
        self._policy_args = (on_error, max_corrupt_ratio)
        ErrorPolicy(on_error, max_corrupt_ratio)  # validate now
        self.quarantine_dir = None if quarantine_dir is None else Path(quarantine_dir)
        self.policy: ErrorPolicy = ErrorPolicy(on_error, max_corrupt_ratio, stage="stream")
        self._shards_key = hashlib.sha1("\n".join(s.uri for s in self.shards).encode()).hexdigest()[:16]

        self.stored_features: Features = self._probe(features, _columns, _fields)
        self._formatter = TorchFormatter(self.stored_features)

        optimization = resolve_optimization(optimize, disable, reference)
        eff_backend, eff_layout = _resolve_backend(backend, layout)
        dev = _canonical_device(device, eff_backend)
        self._view = _StreamView(self.stored_features, self._stages(), self._describe_store())
        pipe = _dataset_pipeline(
            self._view,
            transforms,
            columns=None,
            optimization=optimization,
            device=dev,
            backend=eff_backend,
            layout=eff_layout,
            pad_value=pad_value,
            workers=0,
            warn_fusion_breaks=warn_fusion_breaks,
        )
        self._order = _StreamOrder(self._order_repr())
        self._spec = _DatasetBatchSpec(
            dataset=self._view,
            index=None,
            sampler=self._order,
            transform=pipe.transform,
            compiled=pipe.compiled,
            columns=None,
            ragged_keys=pipe.ragged_keys,
            batch_size=self.batch_size,
            seed=self.seed,
            epoch=self.epoch,
            reference=not optimization.fused_views,
            drop_last=self.drop_last,
            pad_value=pipe.pad_value,
            device="cpu",
            view_plan=pipe.view_plan,
            backend=eff_backend,
            layout=eff_layout,
            modality=pipe.modality,
            cuda=pipe.cuda,
        )
        self._plan = PlanLoader(
            None,
            None,
            self.batch_size,
            seed=self.seed,
            epoch=self.epoch,
            workers=0,
            optimize=optimization.mode,
            disable=optimization.disable,
            drop_last=self.drop_last,
            pad_value=pipe.pad_value,
            device=dev,
            warn_fusion_breaks=warn_fusion_breaks,
            _dataset_spec=self._spec,
        )
        self.device = self._plan.device
        self._cuda = self._plan.cuda
        self.decode_threads = (
            _auto_decode_threads() if decode_threads is None and self._cuda else int(decode_threads or 0)
        )
        self._cuda_streams: dict[str, Any] = {}
        self._initial = self._initial_state()
        self._resume: Any = self._initial
        self._progress: Any = self._initial
        self._local = self._resume_local = 0
        self._complete = False
        self._auto_advance = False
        self._io_s = self._decode_s = 0.0

    # -- the two formats fill these in --------------------------------------------------------------------------------

    def _probe(self, features, columns, fields) -> Features:
        raise NotImplementedError

    def _stages(self) -> tuple[str, ...]:
        raise NotImplementedError

    def _describe_store(self) -> str:
        raise NotImplementedError

    def _order_repr(self) -> str:
        raise NotImplementedError

    def _initial_state(self) -> Any:
        raise NotImplementedError

    def _raw_iter(self, epoch: int, resume: Any, policy: ErrorPolicy) -> Iterator[_Raw]:
        raise NotImplementedError

    def _state_fields(self) -> dict[str, Any]:
        raise NotImplementedError

    def _check_state(self, state: Mapping[str, Any]) -> tuple[Any, bool]:
        """``(resume, complete)`` of a loaded state, after the format's own checks."""
        raise NotImplementedError

    def _complete_state(self) -> Any:
        raise NotImplementedError

    def _epoch_done(self) -> bool:
        return False

    @property
    def num_samples(self) -> int | None:
        """Rows in one epoch over all ranks (Parquet), ``None`` when the shards do not say (tar)."""
        return None

    # -- shared helpers -----------------------------------------------------------------------------------------------

    def _sampler(self, n: int, layout: ShardLayout | None, epoch: int) -> EpochSampler:
        return EpochSampler(
            n,
            shuffle="windowed" if self.shuffle else False,
            seed=self.seed,
            epoch=epoch,
            rank=self.rank,
            world_size=self.world_size,
            drop_last=self.drop_last,
            shards=layout if self.shuffle else None,
            num_streams=self.num_streams,
            window=self.window,
            ranks_per_node=self._ranks_per_node,
        )

    def _streams(self, num_shards: int) -> int:
        return default_num_streams(num_shards) if self.num_streams is None else self.num_streams

    def _open_check(self, i: int, *, sha256: bool) -> None:
        """Size and ETag (and, when asked, the digest) of shard ``i`` against its spec, once per stream."""
        if not self.verify_shards or i in self._checked:
            return
        self.shards[i].verify(sha256=sha256)
        self._checked.add(i)

    def stats(self) -> SourceStats:
        """Requests and bytes fetched from the shards since this stream was made (``stats() - before`` for a span)."""
        fetched = sum(s.fetched for s in self.shards)
        return SourceStats(
            requests=sum(s.requests for s in self.shards),
            retries=sum(s.retried for s in self.shards),
            useful_bytes=fetched,
            fetched_bytes=fetched,
        )

    def total_bytes(self) -> int:
        """The size of every shard together (a HEAD each)."""
        return sum(s.size() for s in self.shards)

    def verify(self) -> None:
        """Check every shard against its spec now (reads whole shards that carry a SHA-256)."""
        for s in self.shards:
            s.verify()

    # -- decoding ----------------------------------------------------------------------------------------------------

    def _decode(self, raw: _Raw, policy: ErrorPolicy):
        t0 = time.perf_counter()
        out = policy.guard(self._formatter.format_row, raw.row, key=raw.key, row=raw.position, example=raw.row)
        self._decode_s += time.perf_counter() - t0
        return out

    def _batches(self, epoch: int, resume: Any, policy: ErrorPolicy) -> Iterator[tuple[list, np.ndarray, Any]]:
        """``(samples, positions, cursor)`` of each batch: decoded samples, their positions in the epoch and the state
        the stream resumes from once the batch has been consumed. With ``decode_threads`` a sample is handed to the pool
        as soon as it is read, so decoding overlaps reading and the pool's threads (``PIL`` / ``simplejpeg`` release the
        GIL) decode the batch in parallel; results are taken in read order, so the order and the cursors do not change."""
        B = self.batch_size
        pool = ThreadPoolExecutor(self.decode_threads) if self.decode_threads > 0 else None
        pending: deque[tuple[dict, int, Any]] = deque()
        last: Any = resume
        raws = self._raw_iter(epoch, resume, policy)
        group: list[tuple[_Raw, Any]] = []

        def flush(final: bool):
            nonlocal last
            for raw, work in group:
                out = work.result() if pool is not None else self._decode(raw, policy)
                last = raw.cursor
                if out is not FAILED:
                    pending.append((out, raw.position, raw.cursor))
            group.clear()
            while len(pending) >= B or (final and pending and not self.drop_last):
                take = [pending.popleft() for _ in range(min(B, len(pending)))]
                yield (
                    [t[0] for t in take],
                    np.asarray([t[1] for t in take], dtype=np.int64),
                    take[-1][2],
                )

        try:
            t0 = time.perf_counter()
            for raw in raws:
                self._io_s += time.perf_counter() - t0
                group.append((raw, None if pool is None else pool.submit(self._decode, raw, policy)))
                if len(group) >= B:
                    yield from flush(False)
                t0 = time.perf_counter()
            yield from flush(True)
            policy.finish()
        finally:
            if pool is not None:
                pool.shutdown(wait=False, cancel_futures=True)
            close = getattr(raws, "close", None)
            if close is not None:
                close()

    # -- iteration and resume ----------------------------------------------------------------------------------------

    def set_epoch(self, epoch: int) -> None:
        """Play ``epoch`` next. Idempotent for the current epoch (keeps a loaded state); another epoch starts at zero."""
        epoch = int(epoch)
        if epoch != self.epoch:
            self._resume = self._progress = self._initial
            self._local = self._resume_local = 0
            self._complete = self._auto_advance = False
        self.epoch = epoch
        self._plan._apply_epoch(epoch)

    def _begin_iteration(self) -> None:
        if self._complete:
            if self._auto_advance:
                self.epoch += 1
                self._plan._apply_epoch(self.epoch)
            self._resume = self._initial
            self._complete = False
        self._progress = self._resume
        self._local = self._resume_local

    def state_dict(self) -> dict[str, Any]:
        """A plain, JSON-safe snapshot to resume this stream exactly where its consumer stopped: the batches yielded to
        the caller, never the ones prefetched. See the module doc for what each format records."""
        return {
            "version": _STATE_VERSION,
            "format": self.format,
            "epoch": int(self.epoch),
            "seed": self.seed,
            "world_size": self.world_size,
            "rank": self.rank,
            "batch_size": self.batch_size,
            "drop_last": self.drop_last,
            "shuffle": bool(self.shuffle),
            "shards": self._shards_key,
            "num_shards": len(self.shards),
            "samples_consumed": int(self._local),
            **self._state_fields(),
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        """Resume from :meth:`state_dict`: the next ``iter()`` continues the epoch where that state stopped."""
        if not isinstance(state, Mapping):
            raise TypeError(f"state must be a mapping from state_dict(), got {type(state).__name__}")
        if state.get("version") != _STATE_VERSION:
            raise ValueError(f"unsupported ShardStream state version {state.get('version')!r}")
        if state.get("format") != self.format:
            raise ValueError(f"state was saved by a {state.get('format')!r} stream, this one reads {self.format}")
        if "epoch" not in state or int(state["epoch"]) < 0:
            raise ValueError("ShardStream state is missing a valid 'epoch'")
        if int(state.get("seed", self.seed)) != self.seed:
            raise ValueError(f"state was saved with seed={state['seed']}, this stream has seed={self.seed}")
        if state.get("shards") not in (None, self._shards_key) or state.get("num_shards") not in (
            None,
            len(self.shards),
        ):
            raise ValueError("state was saved over a different list of shards")
        if state.get("shuffle") is not None and bool(state["shuffle"]) != bool(self.shuffle):
            raise ValueError(f"state was saved with shuffle={state['shuffle']}, this stream has {bool(self.shuffle)}")
        resume, complete = self._check_state(state)
        self.epoch = int(state["epoch"])
        self._plan._apply_epoch(self.epoch)
        self._complete = complete
        self._resume = self._initial if complete else resume
        self._progress = self._complete_state() if complete else resume
        self._local = self._resume_local = 0 if complete else int(state.get("samples_consumed", 0))
        self._auto_advance = True

    def _advance(self, cursor: Any, count: int) -> None:
        self._progress = cursor
        self._local += count

    def __iter__(self):
        self._begin_iteration()
        policy = self.policy = ErrorPolicy(*self._policy_args, stage="stream")
        inner = self._batches(self.epoch, self._resume, policy)
        # A loaded state is consumed by the pass it starts: a later pass (the next epoch, or a wrapped re-iteration by
        # a mixer) starts from the beginning of its epoch, like an uninterrupted stream.
        self._resume, self._resume_local = self._initial, 0
        if self._cuda:
            inner = self._staged_batches(inner, self.epoch)
        it = _Prefetch(inner, self.prefetch) if self.prefetch > 0 else inner
        try:
            yield from self._run(it)
            self._complete = True
            self._progress = self._complete_state()
        finally:
            close = getattr(it, "close", None)
            if close is not None:
                close()
            self._flush(policy)

    def _flush(self, policy: ErrorPolicy) -> None:
        if self.quarantine_dir is not None and policy.on_error == "quarantine":
            policy.flush(self.quarantine_dir)

    def _cuda_device(self):
        import torch

        device = torch.device(self.device)
        if device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        return device

    def _staged_batches(
        self, batches: Iterator[tuple[list, np.ndarray, Any]], epoch: int
    ) -> Iterator[tuple[Any, Any, int]]:
        """``(staged, cursor, samples)`` of each batch: the CPU stage of the CUDA path (parameter draws, stacking or
        padding the images, pinning) in place of the raw samples. It runs wherever the iterator is advanced, which is
        the prefetch thread: the consumer thread is left with the host-to-device copy and the kernel launches."""
        import torch

        spec = self._spec
        use_cuda = torch.cuda.is_available()
        if use_cuda:
            torch.cuda.set_device(self._cuda_device())
        try:
            for i, (samples, positions, cursor) in enumerate(batches):
                staged = stage_samples_batch(samples, spec, SampleRngs(self.seed, epoch, positions), i)
                yield (staged.pin_memory() if use_cuda else staged), cursor, len(samples)
        finally:
            close = getattr(batches, "close", None)
            if close is not None:
                close()

    def _run(self, it) -> Iterator[Any]:
        spec, epoch = self._spec, self.epoch
        if not self._cuda:
            for samples, positions, cursor in it:
                batch = build_samples_batch(samples, spec, SampleRngs(self.seed, epoch, positions))
                self._advance(cursor, len(samples))
                yield batch
            return
        import torch

        device = self._cuda_device()
        done: deque[tuple[Any, int]] = deque()

        def staged() -> Iterator[Any]:
            for s, cursor, n in it:
                done.append((cursor, n))
                yield s

        with torch.cuda.device(device):
            for batch in engine.prefetch_cuda(
                staged(), lambda s: finish_dataset_staged(s, spec, device), device, streams=self._cuda_streams
            ):
                cursor, n = done.popleft()
                self._advance(cursor, n)
                yield batch

    # -- bounded raw samples: take(N) -> write_lance -----------------------------------------------------------------

    def take(self, n: int) -> ShardSamples:
        """The next ``n`` samples of the stream as stored values (undecoded dicts, images as bytes), a bounded iterable
        for :func:`~stable_datasets.write_lance` or any Python code. It reads from the state this stream would iterate
        from (the start of the epoch, or a loaded state) and does not move it; ``on_error`` applies."""
        if int(n) < 0:
            raise ValueError(f"take(n) needs n >= 0, got {n}")
        return ShardSamples(self, int(n))

    def _stored(self, limit: int) -> Iterator[dict[str, Any]]:
        policy = ErrorPolicy(*self._policy_args, stage="stream")
        raws = self._raw_iter(self.epoch, self._resume, policy)
        try:
            if limit > 0:
                for raw in itertools.islice(raws, limit):
                    yield dict(raw.row)
            policy.finish()
        finally:
            raws.close()
            self._flush(policy)

    # -- reporting ---------------------------------------------------------------------------------------------------

    def quarantine_report(self):
        """The report of ``quarantine_dir/quarantine.jsonl`` (written when a pass ends)."""
        if self.quarantine_dir is None:
            raise ValueError("quarantine_dir was not given, so no quarantine.jsonl is written")
        return quarantine_report(self.quarantine_dir)

    def explain(self, *, analyze: bool = False, batches: int = 1, emit_warnings: bool = False) -> LoaderExplainReport:
        """The execution plan (the same report ``PlanLoader.explain`` prints: transforms, fused views, device stages), with
        the shard source in place of a storage; ``analyze=True`` also reads ``batches`` batches and reports bytes,
        requests and timings."""
        report = self._plan.explain(emit_warnings=emit_warnings)
        stats = self._analyze(max(1, int(batches))) if analyze else None
        return replace(
            report,
            mode="shard-stream",
            backend=f"{self.format} shards ({len(self.shards)})",
            sampler=self._order_repr(),
            source=self._describe_store(),
            analyze=stats,
        )

    def _analyze(self, num_batches: int) -> _AnalyzeStats:
        spec, epoch = self._spec, self.epoch
        policy = ErrorPolicy(*self._policy_args, stage="analyze")
        before = self.stats()
        self._io_s = self._decode_s = 0.0
        tf_s = 0.0
        samples = 0
        t_all = time.perf_counter()
        gen = self._batches(epoch, self._resume, policy)
        try:
            for done, (batch_samples, positions, _cursor) in enumerate(gen):
                if done >= num_batches:
                    break
                t0 = time.perf_counter()
                build_samples_batch(batch_samples, spec, SampleRngs(self.seed, epoch, positions))
                tf_s += time.perf_counter() - t0
                samples += len(batch_samples)
        finally:
            gen.close()
        used = self.stats() - before
        total = (time.perf_counter() - t_all) * 1000
        return _AnalyzeStats(
            batches=num_batches,
            samples=samples,
            bytes_read=used.fetched_bytes,
            full_record_bytes=used.fetched_bytes,
            read_calls=used.requests,
            decoded_units=samples,
            total_units=samples,
            plan_ms=0.0,
            io_ms=self._io_s * 1000,
            decode_ms=self._decode_s * 1000,
            transform_ms=tf_s * 1000,
            collate_ms=0.0,
            total_ms=total,
            remote=used,
        )

    def close(self) -> None:
        self._plan.close()

    def __enter__(self) -> ShardStream:
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}({len(self.shards)} shards, batch_size={self.batch_size}, "
            f"rank={self.rank}/{self.world_size}, epoch={self.epoch}, {self._order_repr()})"
        )


def _resolve_backend(backend: str, layout: str | None):
    from ..transforms.kernels.jax._core import resolve_backend_layout

    eff_backend, eff_layout = resolve_backend_layout(backend, layout)
    if eff_backend == "jax":
        from ..transforms.kernels.jax import require_jax

        require_jax()
    return eff_backend, eff_layout


class ShardSamples:
    """A bounded iterable of stored samples (``stream.take(N)``): each ``iter()`` reads the first ``n`` from the stream's
    current state. ``features`` are the stored columns' features, so a writer needs nothing else."""

    def __init__(self, stream: ShardStream, n: int):
        self.stream = stream
        self.n = n
        self.features: Features = stream.stored_features

    def __iter__(self) -> Iterator[dict[str, Any]]:
        return self.stream._stored(self.n)

    def __repr__(self) -> str:
        return f"ShardSamples(take {self.n} of {self.stream!r})"


# ---- tar ------------------------------------------------------------------------------------------------------------


class TarShardStream(ShardStream):
    """WebDataset tar shards: a windowed order over shards, samples in file order, byte-offset resume (plain tars)."""

    format = "tar"

    def __init__(self, shards, batch_size, *, fields: Mapping[str, Any] | None = None, columns=None, **kw):
        super().__init__(shards, batch_size, _fields=fields, _columns=columns, **kw)

    def _probe(self, features, columns, fields) -> Features:
        shard = self.shards[0]
        self._open_check(0, sha256=False)
        probe, _ = open_tar(shard, chunk_size=min(self.chunk_size, MiB), lookahead=False)
        try:
            first = next(iter_tar_samples(probe), None)
        finally:
            probe.close()
        if first is None:
            raise ValueError(f"the tar shard {shard.uri} holds no samples")
        if fields is None:
            fields = {ext.replace(".", "_"): ext for ext in first.fields}
        if columns is not None:
            missing = [c for c in columns if c not in fields]
            if missing:
                raise KeyError(f"unknown columns {missing!r}; the fields are {list(fields)}")
            fields = {c: fields[c] for c in columns}
        self._fields = {col: _split_exts(spec) for col, spec in fields.items()}
        if not self._fields:
            raise ValueError("a tar stream needs at least one field")
        self._want = frozenset(e for exts in self._fields.values() for e in exts if not e.startswith("__"))
        from ..core.features import Value

        stored = Features()
        for col, exts in self._fields.items():
            if features is not None and col in features:
                stored[col] = features[col]
                continue
            if features is not None:
                raise KeyError(f"features has no entry for the column {col!r}")
            present = next((e for e in exts if e.startswith("__") or e in first.fields), exts[0])
            stored[col] = Value("string") if present.startswith("__") else _infer_member_feature(present)
        return stored

    def _stages(self):
        return ("shard order (windowed)", "range-read tar members", "decode columns")

    def _describe_store(self) -> str:
        return f"tar shards ({len(self.shards)}) on {self._resolver.describe()}"

    def _order_repr(self) -> str:
        n = len(self.shards)
        order = (
            f"windowed(shards={n}, num_streams={self._streams(n)}, window={self.window})"
            if self.shuffle
            else "sequential"
        )
        return f"ShardOrder(tar, {order}, rank={self.rank}/{self.world_size})"

    def _initial_state(self):
        return {"shard": 0, "sample": 0, "offset": 0}

    def _my_shards(self, epoch: int) -> tuple[np.ndarray, np.ndarray]:
        n = len(self.shards)
        if self.world_size > n:
            raise ValueError(
                f"{n} tar shards cannot feed {self.world_size} ranks: the shards are dealt to ranks "
                "(a tar has no cheap sample count to split them by); use at least one shard per rank"
            )
        sampler = self._sampler(n, ShardLayout.from_sizes(np.ones(n, np.int64)), epoch)
        return sampler.epoch_rows(n), sampler.epoch_positions(n)

    def _state_fields(self):
        return {"position": dict(self._progress), "order": self._order_repr()}

    def _complete_state(self):
        return {"shard": len(self._my_shards(self.epoch)[0]), "sample": 0, "offset": 0}

    def _check_state(self, state):
        if (
            int(state.get("world_size", self.world_size)) != self.world_size
            or int(state.get("rank", self.rank)) != self.rank
        ):
            raise ValueError(
                f"a tar state is per rank: it was saved by rank {state.get('rank')} of {state.get('world_size')}, "
                f"this stream is rank {self.rank} of {self.world_size}"
            )
        if state.get("order") not in (None, self._order_repr()):
            raise ValueError(
                f"state was saved with the order {state['order']!r}, this stream's is {self._order_repr()!r}"
            )
        pos = state.get("position")
        if not isinstance(pos, Mapping) or not {"shard", "sample"} <= set(pos):
            raise ValueError("a tar state needs 'position' = {shard, sample, offset}")
        pos = {"shard": int(pos["shard"]), "sample": int(pos["sample"]), "offset": int(pos.get("offset") or 0)}
        mine = len(self._my_shards(int(state["epoch"]))[0])
        return pos, pos["shard"] >= mine

    def _row_of(self, ts: TarSample, shard: ShardFile) -> dict[str, Any]:
        row: dict[str, Any] = {}
        for col, exts in self._fields.items():
            if exts[0] == "__key__":
                row[col] = ts.key
            elif exts[0] == "__url__":
                row[col] = shard.uri
            else:
                for ext in exts:
                    if ext in ts.fields:
                        row[col] = _coerce_member(self.stored_features[col], ts.fields[ext])
                        break
                else:
                    raise KeyError(f"sample {ts.key!r} of {shard.uri} has no member for column {col!r} ({exts})")
        return row

    def _raw_iter(self, epoch: int, resume: Any, policy: ErrorPolicy) -> Iterator[_Raw]:
        mine, gpos = self._my_shards(epoch)
        j0, s0, o0 = int(resume["shard"]), int(resume["sample"]), int(resume["offset"])
        for j in range(j0, len(mine)):
            i = int(mine[j])
            shard = self.shards[i]
            resuming = j == j0 and s0 > 0
            self._open_check(i, sha256=False)
            hasher = hashlib.sha256() if self.verify_shards and shard.spec.sha256 is not None else None
            seek = resuming and o0 > 0 and hasher is None and not _compressed(shard)
            reader, plain = open_tar(
                shard,
                offset=o0 if seek else 0,
                chunk_size=self.chunk_size,
                hasher=hasher,
            )
            skip = 0 if (seek or not resuming) else s0
            seen = s0 if resuming else 0
            prev: _Raw | None = None
            try:
                try:
                    for ts in iter_tar_samples(reader, want=self._want.__contains__, skip_samples=skip):
                        seen += 1
                        position = (int(gpos[j]) << _SAMPLE_BITS) | (seen - 1)
                        row = policy.guard(self._row_of, ts, shard, key=ts.key, row=position)
                        if row is FAILED:
                            continue
                        raw = _Raw(
                            row,
                            ts.key,
                            position,
                            {"shard": j, "sample": seen, "offset": ts.offset if plain else 0},
                        )
                        if prev is not None:
                            yield prev
                        prev = raw
                except TarFormatError as error:
                    policy.guard(_raise, error, key=shard.uri, row=int(gpos[j]) << _SAMPLE_BITS)
                else:
                    if hasher is not None:
                        reader.drain()
                        check_digest(shard, hasher)
            finally:
                reader.close()
            if prev is not None:
                prev.cursor = {"shard": j + 1, "sample": 0, "offset": 0}
                yield prev


def _compressed(shard: ShardFile) -> bool:
    from ..storage.sources.webdataset import compression_of

    return compression_of(shard.uri) is not None


# ---- parquet --------------------------------------------------------------------------------------------------------


class ParquetShardStream(ShardStream):
    """Parquet shards: the rows of every row group in a windowed order, a global resumable cursor."""

    format = "parquet"

    def __init__(
        self, shards, batch_size, *, columns: Sequence[str] | None = None, cache_row_groups: int | None = None, **kw
    ):
        super().__init__(shards, batch_size, _columns=columns, _cache_row_groups=cache_row_groups, **kw)

    def _probe(self, features, columns, fields) -> Features:
        from ..storage import parquet_shards as pq

        if fields is not None:
            raise ValueError("fields maps tar members to columns; a Parquet stream takes columns=[...]")
        self._pq = pq
        self._open_check(0, sha256=False)
        info = pq.read_info(self.shards[0])
        self._infos: dict[int, Any] = {0: info}
        cols = (
            list(columns) if columns is not None else (list(features) if features is not None else list(info.columns))
        )
        missing = [c for c in cols if c not in info.columns]
        if missing:
            raise KeyError(f"{self.shards[0].uri} has no columns {missing!r}; it has {list(info.columns)}")
        self._columns = cols
        if features is not None:
            absent = [c for c in cols if c not in features]
            if absent:
                raise KeyError(f"features has no entry for the columns {absent!r}")
            return Features({c: features[c] for c in cols})
        bad = [c for c in cols if c in info.unsupported]
        if bad:
            raise TypeError(
                f"cannot infer features for the columns {bad!r} of {self.shards[0].uri}: pass features={{...}} "
                "(or columns=[...] without them)"
            )
        inferred = pq.infer_features(info.metadata.schema.to_arrow_schema())[0]
        return Features({c: inferred[c] for c in cols})

    def _stages(self):
        return ("windowed row order", "range-read row groups", "decode columns")

    def _describe_store(self) -> str:
        return f"parquet shards ({len(self.shards)}) on {self._resolver.describe()}"

    def _order_repr(self) -> str:
        if not self.shuffle:
            return f"ShardOrder(parquet, sequential, rank={self.rank}/{self.world_size})"
        cached = getattr(self, "_layout_cache", None)
        streams = self.num_streams if self.num_streams is not None else "auto"
        groups = ""
        if cached is not None:
            groups = f"row_groups={cached[0].num_shards}, "
            streams = self._streams(cached[0].num_shards)
        return (
            f"ShardOrder(parquet, windowed({groups}num_streams={streams}, window={self.window}), "
            f"rank={self.rank}/{self.world_size})"
        )

    def _initial_state(self):
        return 0

    def _layout(self):
        """``(row-group sizes layout, per-row-group shard index, row-group index in its shard)``: every footer, once."""
        got = getattr(self, "_layout_cache", None)
        if got is not None:
            return got
        todo = [i for i in range(len(self.shards)) if i not in self._infos]
        if todo:
            with ThreadPoolExecutor(min(16, len(todo))) as pool:
                for i, info in zip(todo, pool.map(lambda i: self._pq.read_info(self.shards[i]), todo)):
                    self._infos[i] = info
        sizes: list[int] = []
        shard_of: list[int] = []
        local_of: list[int] = []
        for i in range(len(self.shards)):
            info = self._infos[i]
            absent = [c for c in self._columns if c not in info.columns]
            if absent:
                raise KeyError(f"{self.shards[i].uri} has no columns {absent!r}")
            for k, rows in enumerate(info.row_group_rows):
                sizes.append(rows)
                shard_of.append(i)
                local_of.append(k)
        layout = ShardLayout.from_sizes(np.asarray(sizes, np.int64))
        ends = np.cumsum(layout.sizes)
        self._layout_cache = (layout, np.asarray(shard_of), np.asarray(local_of), ends)
        return self._layout_cache

    @property
    def num_samples(self) -> int:
        return self._layout()[0].num_rows

    def _sampler_for(self, epoch: int) -> EpochSampler:
        layout = self._layout()[0]
        return self._sampler(layout.num_rows, layout, epoch)

    def _state_fields(self):
        sampler = self._sampler_for(self.epoch)
        return {
            "samples_consumed": int(self._progress),
            "num_samples": self.num_samples,
            "order": sampler.order_key,
        }

    def _complete_state(self):
        return self.num_samples

    def _check_state(self, state):
        n = self.num_samples
        if state.get("num_samples") is not None and int(state["num_samples"]) != n:
            raise ValueError(f"state was saved over {state['num_samples']} rows, these shards hold {n}")
        sampler = self._sampler_for(int(state["epoch"]))
        if state.get("order") not in (None, sampler.order_key):
            raise ValueError(
                f"state was saved with the epoch order {state['order']!r}, this stream's is {sampler.order_key!r}: "
                "samples_consumed is a position in that order (same shards, shuffle, num_streams and window)"
            )
        consumed = int(state.get("samples_consumed", 0))
        if consumed < 0:
            raise ValueError(f"samples_consumed must be >= 0, got {consumed}")
        return consumed, consumed >= n

    def _cache_size(self, num_shards: int) -> int:
        if self._cache_row_groups is not None:
            return max(1, int(self._cache_row_groups))
        return self._streams(num_shards) * (self.window + 1) if self.shuffle else 2

    def _raw_iter(self, epoch: int, resume: Any, policy: ErrorPolicy) -> Iterator[_Raw]:
        layout, shard_of, local_of, ends = self._layout()
        n = layout.num_rows
        starts = ends - layout.sizes
        sampler = self._sampler_for(epoch)
        cursor = int(resume)
        ids = sampler.epoch_rows(n, cursor)
        positions = sampler.epoch_positions(n, cursor)
        world = sampler.world_size
        cache: OrderedDict[int, Any] = OrderedDict()
        capacity = self._cache_size(layout.num_shards)
        loaded: set[int] = set()
        files: OrderedDict[int, Any] = OrderedDict()
        pq = self._pq
        reloads = 0

        def row_group(rg: int):
            nonlocal reloads
            table = cache.get(rg)
            if table is not None:
                cache.move_to_end(rg)
                return table
            i = int(shard_of[rg])
            pf = files.get(i)
            if pf is None:
                self._open_check(i, sha256=True)
                pf = files[i] = pq.open_file(self.shards[i], self._infos[i])
                while len(files) > 8:
                    files.popitem(last=False)
            else:
                files.move_to_end(i)
            table = pq.read_row_group(pf, int(local_of[rg]), self._columns)
            if rg in loaded:
                reloads += 1
                warn_once(
                    "shard-stream:row-group-reload",
                    f"a Parquet row group was read again because the {capacity}-row-group cache evicted it",
                    fix="raise cache_row_groups, or lower window / num_streams so fewer row groups are in flight",
                )
            loaded.add(rg)
            cache[rg] = table
            while len(cache) > capacity:
                cache.popitem(last=False)
            return table

        total = len(ids)
        B = self.batch_size
        for lo in range(0, total, B):
            chunk = ids[lo : lo + B]
            groups = np.searchsorted(ends, chunk, side="right")
            local = chunk - starts[groups]
            rows: list[dict | None] = [None] * len(chunk)
            for rg in dict.fromkeys(groups.tolist()):
                sel = np.flatnonzero(groups == rg)
                try:
                    table = row_group(rg)
                    got = pq.take_rows(table, local[sel].tolist())
                except Exception as error:
                    uri = self.shards[int(shard_of[rg])].uri
                    for k in sel.tolist():
                        policy.guard(
                            _raise, error, key=f"{uri}#row_group={int(local_of[rg])}", row=int(positions[lo + k])
                        )
                    continue
                for k, row in zip(sel.tolist(), got):
                    rows[k] = row
            for k, row in enumerate(rows):
                if row is None:
                    continue
                at = lo + k
                after = n if at + 1 >= total else min(cursor + (at + 1) * world, n)
                yield _Raw(row, f"row {int(chunk[k])}", int(positions[at]), after)


# ---- the public constructor ----------------------------------------------------------------------------------------


def stream_shards(
    shards,
    batch_size: int,
    *,
    format: Literal["auto", "tar", "parquet"] = "auto",
    fields: Mapping[str, Any] | None = None,
    columns: Sequence[str] | None = None,
    features: Mapping[str, Any] | None = None,
    transforms: Any = None,
    store: Any = None,
    storage_options: Mapping[str, Any] | None = None,
    shuffle: bool | str = False,
    seed: int = 0,
    epoch: int = 0,
    rank: int | None = None,
    world_size: int | None = None,
    drop_last: bool = False,
    num_streams: int | None = None,
    window: int = DEFAULT_WINDOW,
    ranks_per_node: int | None = None,
    device: Any = "cpu",
    backend: Literal["torch", "jax"] = "torch",
    layout: Literal["NCHW", "NHWC"] | None = None,
    optimize: OptimizeMode | None = None,
    disable=None,
    reference: bool = False,
    pad_value=None,
    warn_fusion_breaks: bool = True,
    on_error: Literal["raise", "skip", "quarantine"] = "raise",
    max_corrupt_ratio: float | None = None,
    quarantine_dir: str | Path | None = None,
    verify: bool = True,
    chunk_size: int = 8 * MiB,
    prefetch: int = 2,
    decode_threads: int | None = None,
    retries: int = 3,
    cache_row_groups: int | None = None,
) -> ShardStream:
    """Stream batches from WebDataset ``.tar`` or HuggingFace Parquet shards, where they are: no download, no index.

    ``shards``: a path or URL pattern (``"s3://b/train-{000000..000511}.tar"``, a glob, a directory or a store prefix
    that is listed), a list of paths / URLs / :class:`~stable_datasets.storage.sources.shards.ShardSpec` (a shard with the size,
    ETag or SHA-256 it must have), or keys inside ``store``. ``store``: an ``obstore`` store (``LocalStore``, ``S3Store``,
    ``MemoryStore`` ...) or the URL of one; ``storage_options``: its credentials and settings. ``format``: ``"tar"`` or
    ``"parquet"`` (from the extensions by default).

    ``fields`` (tar): ``{column: extension}``, e.g. ``{"image": "jpg;jpeg;png", "label": "cls"}`` (the first extension a
    sample has wins; ``"__key__"`` and ``"__url__"`` are the sample key and the shard); without it every member of the
    first sample is a column named by its extension. ``columns`` (Parquet): the columns to read. ``features``: the
    stable-datasets feature of each column (``Image()``, ``ClassLabel(...)``, ``Value("int64")``); inferred from the first
    sample (tar) or the footer (Parquet, HuggingFace metadata included) when not given. Opening a stream reads the
    first shard's footer, or its first sample.

    ``transforms``, ``device``, ``backend``, ``layout``, ``optimize`` / ``disable`` / ``reference``, ``pad_value`` and
    ``warn_fusion_breaks`` are ``PlanLoader.from_dataset``'s: the batches are the same dicts of tensors, through the same
    slot compiler and fused views (``explain()`` shows them). ``shuffle``: ``False`` or ``"windowed"`` (``num_streams``,
    ``window``, ``ranks_per_node`` as in :mod:`~stable_datasets.loading.locality`); ``rank`` / ``world_size`` default to
    ``torch.distributed``. ``on_error`` / ``max_corrupt_ratio`` / ``quarantine_dir``: see the module doc.

    ``chunk_size``: bytes per ranged read of a tar. ``prefetch``: batches a background thread reads and decodes ahead
    (0: none). ``decode_threads``: threads decoding the samples of a batch, each handed to the pool as it is read (default:
    none for ``device="cpu"``, whose transforms run in the consumer; about half the cores, at most 8, for ``"cuda"``,
    whose decode is then all the CPU has left to do; 0 turns it off). ``cache_row_groups``: decoded Parquet row
    groups kept (default ``num_streams * (window + 1)``).
    """
    resolver = ShardResolver(store, storage_options, retries=retries)
    kind = None if format == "auto" else format
    if kind not in (None, "tar", "parquet"):
        raise ValueError(f"format must be 'auto', 'tar' or 'parquet', got {format!r}")
    if kind is None:
        listed = resolver.resolve(shards, None)
        kind = detect_format(s.uri for s in listed)
        shards = [s.spec for s in listed]
    common: dict[str, Any] = {
        "features": features,
        "transforms": transforms,
        "store": store,
        "storage_options": storage_options,
        "shuffle": shuffle,
        "seed": seed,
        "epoch": epoch,
        "rank": rank,
        "world_size": world_size,
        "drop_last": drop_last,
        "num_streams": num_streams,
        "window": window,
        "ranks_per_node": ranks_per_node,
        "device": device,
        "backend": backend,
        "layout": layout,
        "optimize": optimize,
        "disable": disable,
        "reference": reference,
        "pad_value": pad_value,
        "warn_fusion_breaks": warn_fusion_breaks,
        "on_error": on_error,
        "max_corrupt_ratio": max_corrupt_ratio,
        "quarantine_dir": quarantine_dir,
        "verify": verify,
        "chunk_size": chunk_size,
        "prefetch": prefetch,
        "decode_threads": decode_threads,
        "retries": retries,
    }
    if kind == "tar":
        if cache_row_groups is not None:
            raise ValueError("cache_row_groups applies to Parquet shards")
        return TarShardStream(shards, batch_size, fields=fields, columns=columns, **common)
    if fields is not None:
        raise ValueError("fields maps tar members to columns; for Parquet shards use columns=[...]")
    return ParquetShardStream(shards, batch_size, columns=columns, cache_row_groups=cache_row_groups, **common)


__all__ = [
    "ParquetShardStream",
    "ShardSamples",
    "ShardStream",
    "TarShardStream",
    "stream_shards",
]
