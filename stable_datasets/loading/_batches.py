"""The torch IterableDatasets behind PlanLoader (in a dedicated module so spawned workers import them cleanly).

Both read ``(epoch, start, stop, cursor)`` from a small control tensor each time they are iterated. That tensor lives in shared
memory when workers are used, so a persistent worker pool sees the epoch / window the main process sets for the next
``iter()`` without being restarted.
"""

import atexit
import os
import sys

import torch

from .engine import (
    _plan_for_batch,
    build_batch,
    build_dataset_batch,
    build_dataset_batch_staged,
    fetch_batch_bytes,
    prefetch_plan,
    prepare_site2,
    stage_codec_hybrid,
    torch_default_convert,
)
from .plan import prepare_decode
from .stages import StagedBatch, check_worker_stage_cpu, empty_bytes, pack_staged


_CPU_DECODE_WARM = False  # this process has run the CPU decode path once (see ``PlanBatches._warm_cpu_decode``)

_WINDOW = 4  # [epoch, start, stop, cursor]
_SHARE = _WINDOW  # then the adaptive CPU-decode share in thousandths (cpu_decode_offload="auto")
_SLOTS = _SHARE + 1


def make_control(epoch: int, start: int, stop: int | None, *, shared: bool, cursor: int = 0) -> torch.Tensor:
    """The ``[epoch, start, stop, cursor, share]`` control tensor (``stop = -1`` for an endless loader).

    ``cursor`` is the global count of epoch-permutation samples already consumed (``EpochSampler`` resume); ``start`` and
    ``stop`` are batch indices counted from it. ``share`` is the CPU-decode share, in thousandths, that the main process
    sets for ``cpu_decode_offload="auto"`` while workers read it for each batch."""
    ctrl = torch.zeros(_SLOTS, dtype=torch.int64)
    ctrl[:_WINDOW] = torch.tensor([epoch, start, -1 if stop is None else stop, cursor], dtype=torch.int64)
    return ctrl.share_memory_() if shared else ctrl


def write_control(
    ctrl: torch.Tensor, epoch: int, start: int, stop: int | None, cursor: int = 0, share: float = 0.0
) -> None:
    ctrl[:_WINDOW] = torch.tensor([epoch, start, -1 if stop is None else stop, cursor], dtype=torch.int64)
    set_share(ctrl, share)


def _read_control(ctrl: torch.Tensor) -> tuple[int, int, int | None, int]:
    epoch, start, stop, cursor = (int(v) for v in ctrl[:_WINDOW].tolist())
    return epoch, start, None if stop < 0 else stop, cursor


def set_share(ctrl: torch.Tensor, share: float) -> None:
    """The main process: the share of batches workers decode on the CPU from now on."""
    ctrl[_SHARE] = int(round(float(share) * 1000))


def read_share(ctrl: torch.Tensor) -> float:
    return int(ctrl[_SHARE]) / 1000.0


def _exit_without_native_teardown() -> None:
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


def worker_init(worker_id: int) -> None:
    """``DataLoader`` ``worker_init_fn``: make a worker leave through ``os._exit`` once Python's own cleanup is done.

    ``multiprocessing`` has already flushed the worker's queues and finalizers by the time ``atexit`` handlers run.
    What remains is the interpreter's module teardown, during which native thread pools of the libraries a worker
    imports (Lance's runtime, Arrow, OpenMP, numba) can still be running: ``std::terminate`` then aborts the worker
    (``terminate called without an active exception``) and the parent reports it as ``killed by signal: Aborted`` when
    ``close()`` stops workers mid-epoch.
    """
    atexit.register(_exit_without_native_teardown)


def _handoff(staged):
    """Pack a staged batch's small tensors into one shared-memory buffer when it is about to cross a process boundary."""
    if torch.utils.data.get_worker_info() is None or not isinstance(staged, StagedBatch):
        return staged
    return pack_staged(staged)


def _for_worker_ipc(batch, backend):
    """Spawned workers hand jax batches to the parent as NumPy so no ``jax.Array`` is ever pickled over IPC."""
    if backend != "jax" or torch.utils.data.get_worker_info() is None:
        return batch
    from ..transforms.kernels.jax import to_numpy_batch

    return to_numpy_batch(batch)


class _Lookahead:
    """Seeded prefetch for one worker: while it works on batch ``b``, the byte source (if it can ``prefetch``) is already
    reading the next ``source.prefetch_batches`` batches the worker will build.

    A batch is a function of ``(seed, epoch, b, cursor)``, so its plan is the same whenever it is made: the worker plans
    ahead, hands the plan's reads to the source and keeps the plan for when its turn comes (no second planning). The reads
    are exactly those the batch will issue, so each prefetched request is read once and none is wasted (the first batch of
    an epoch is prefetched too, so it queues ahead of the rest and a read two batches share is counted for both). Sources without
    ``prefetch`` (``LocalSource``) cost nothing.
    """

    def __init__(self, data, epoch: int, cursor: int, step: int, stop: int | None):
        self.data, self.epoch, self.cursor, self.step, self.stop = data, epoch, cursor, step, stop
        self.depth = int(getattr(data.source, "prefetch_batches", 0)) if hasattr(data.source, "prefetch") else 0
        self.plans: dict = {}
        if self.depth:
            data.source.clear_prefetch()  # reads left over from an earlier epoch or iteration

    def _make(self, b: int):
        d = self.data
        args = {"epoch": self.epoch, "reference": d.reference, "drop_last": d.drop_last, "cursor": self.cursor}
        return _plan_for_batch(d.planner, d.batch_size, d.seed, b, **args)[0]

    def plan(self, b: int):
        """Batch ``b``'s plan, after starting the prefetch of the batches that follow it (``None``: not planned ahead)."""
        if not self.depth:
            return None
        plan = self.plans.pop(b, None)
        if plan is None:
            plan = self._make(b)
            prefetch_plan(
                self.data.source, plan
            )  # first in line; also keeps the reads of later batches from being stolen
        for k in range(1, self.depth + 1):
            ahead = b + k * self.step
            if (self.stop is not None and ahead >= self.stop) or ahead in self.plans:
                continue
            self.plans[ahead] = ahead_plan = self._make(ahead)
            prefetch_plan(self.data.source, ahead_plan)
        return plan


class PlanBatches(torch.utils.data.IterableDataset):
    """Codec-planned batches start, start + 1, ... (to stop), dealt round-robin to workers so they arrive in order.

    ``stage`` selects what a worker does for a CUDA loader: ``"all"`` yields finished batches (CPU / JAX loaders),
    ``"ready"`` yields finished CPU batches for the CUDA stage to copy, ``"bytes"`` yields only the fetched compressed
    bytes (decode and views then run on the main-process CUDA stream), ``"hybrid"`` yields CPU-decoded canvases
    (after the CPU-only prefix) whose fused view runs on the main-process CUDA stream, and ``"dual"`` yields either of
    the last two for each batch, as ``split`` (a :class:`~stable_datasets.loading.decode_split.DecodeSplit`) says.
    """

    def __init__(
        self,
        planner,
        source,
        batch_size,
        seed,
        ctrl,
        key,
        reference=False,
        drop_last=False,
        pad_value=0,
        backend="torch",
        layout=None,
        stage="all",
        hybrid=None,
        fused_views=True,
        split=None,
    ):
        self.planner, self.source, self.batch_size = planner, source, batch_size
        self.seed, self.ctrl, self.key = seed, ctrl, key
        self.reference, self.drop_last, self.pad_value = reference, drop_last, pad_value
        self.backend, self.layout, self.stage = backend, layout, stage
        self.hybrid, self.fused_views, self.split = hybrid, fused_views, split

    def _route(self, b, epoch, cursor):
        """What a worker makes of batch ``b``: the stage, or for ``"dual"`` the one the split picks."""
        if self.stage != "dual":
            return self.stage
        share = read_share(self.ctrl) if self.split.adaptive else None
        return "hybrid" if self.split.cpu(b, epoch=epoch, cursor=cursor, share=share) else "bytes"

    def _warm_cpu_decode(self, b, epoch, cursor, decode_fast):
        """Run the CPU decode path once, in this worker, before its first batch.

        A spawned worker has imported and compiled nothing of the CPU canvas decoders (numba kernels, PyAV, scipy
        behind them) until its first CPU-decoded batch, which then takes about half a second. In a mixed loader that
        batch lands mid-run, once per worker, and the ordered stream (and the ``"auto"`` pacer, which reads the stall as
        starvation) waits for it. Decoding this worker's first batch and dropping it moves the cost to start-up."""
        global _CPU_DECODE_WARM
        if _CPU_DECODE_WARM:
            return
        _CPU_DECODE_WARM = True
        if self._route(b, epoch, cursor) == "hybrid":
            return  # this batch decodes on the CPU anyway
        try:
            stage_codec_hybrid(
                self.planner,
                self.source,
                self.hybrid,
                self.batch_size,
                self.seed,
                b,
                self.key,
                epoch=epoch,
                cursor=cursor,
                drop_last=self.drop_last,
                pad_value=self.pad_value,
                decode_fast=decode_fast,
            )
        except Exception:  # best effort: a batch that really goes to the CPU raises the same error where it is used
            pass

    def __iter__(self):
        from .engine import _infer_loader_modality, _select_site1_decode, _select_site2_view

        epoch, start, stop, cursor = _read_control(self.ctrl)
        decode_fast = view_plan = None
        if self.stage not in ("bytes", "hybrid", "dual"):
            mod = _infer_loader_modality(self.planner, None, self.planner.chain)
            view_dev = "jax" if self.backend == "jax" else "cpu"
            decode_fast = _select_site1_decode(self.planner, "cpu", self.reference)
            view_plan = _select_site2_view(self.planner.chain, view_dev, not self.fused_views, modality=mod)[2]

        info = torch.utils.data.get_worker_info()
        wid, nw = (0, 1) if info is None else (info.id, info.num_workers)
        b = start + wid
        hybrid_decode = _select_site1_decode(self.planner, "cpu", False) if self.stage in ("hybrid", "dual") else None
        bytes_decode = (
            _select_site1_decode(self.planner, "cpu", self.reference) if self.stage in ("bytes", "dual") else None
        )
        bytes_views = None
        if self.stage in ("bytes", "dual") and self.fused_views and not self.reference:
            mod = _infer_loader_modality(self.planner, None, self.planner.chain)
            bytes_views = _select_site2_view(self.planner.chain, "cpu", False, modality=mod)[2]
        if self.stage == "dual" and info is not None and (stop is None or b < stop):
            self._warm_cpu_decode(b, epoch, cursor, hybrid_decode)
        lookahead = _Lookahead(self, epoch, cursor, nw, stop)
        while stop is None or b < stop:
            plan = lookahead.plan(b)
            kind = self._route(b, epoch, cursor)
            if kind == "hybrid":
                staged = _handoff(
                    stage_codec_hybrid(
                        self.planner,
                        self.source,
                        self.hybrid,
                        self.batch_size,
                        self.seed,
                        b,
                        self.key,
                        epoch=epoch,
                        cursor=cursor,
                        drop_last=self.drop_last,
                        pad_value=self.pad_value,
                        decode_fast=hybrid_decode,
                        plan=plan,
                    )
                )
            elif kind == "bytes":
                volume = getattr(self.planner.codec, "name", None) == "volume-chunks"
                held = None
                if volume:
                    if plan is None:
                        plan = lookahead._make(b)
                    held = empty_bytes(int(plan.reads.size.sum()), pinned=info is None)
                plan, buf, piece_start = fetch_batch_bytes(
                    self.planner,
                    self.source,
                    self.batch_size,
                    self.seed,
                    b,
                    epoch=epoch,
                    cursor=cursor,
                    reference=self.reference,
                    drop_last=self.drop_last,
                    plan=plan,
                    out=None if held is None else held.numpy(),
                )
                prepared = prepare_decode(plan, self.planner, buf, piece_start, bytes_decode)
                if prepared is None:
                    staged = StagedBatch(
                        "codec",
                        index=b,
                        plan=plan,
                        buf=held if held is not None else torch.from_numpy(buf),
                        piece_start=torch.from_numpy(piece_start),
                    )
                else:
                    staged = StagedBatch(
                        "codec",
                        index=b,
                        plan=plan.slim(),
                        buf=held if held is not None else torch.from_numpy(buf),
                        piece_start=torch.zeros(0, dtype=torch.int64),
                        canvas=prepared.to_tensors() if hasattr(prepared, "to_tensors") else prepared,
                        views=prepare_site2(plan, self.planner, prepared, bytes_views),
                    )
                check_worker_stage_cpu(staged, stage="fetch")
                staged = _handoff(staged)
            else:
                batch = build_batch(
                    self.planner,
                    self.source,
                    self.batch_size,
                    self.seed,
                    b,
                    self.key,
                    epoch=epoch,
                    cursor=cursor,
                    reference=self.reference,
                    drop_last=self.drop_last,
                    pad_value=self.pad_value,
                    device="cpu",
                    decode_fast=decode_fast,
                    view_plan=view_plan,
                    backend=self.backend,
                    layout=self.layout,
                    fused_views=self.fused_views,
                    plan=plan,
                )
                if kind == "ready":
                    staged = StagedBatch("ready", index=b, batch=torch_default_convert(batch))
                    check_worker_stage_cpu(staged, stage="codec batch")
                    staged = _handoff(staged)
                else:
                    staged = _for_worker_ipc(batch, self.backend)
            yield staged
            b += nw


class DatasetPlanBatches(torch.utils.data.IterableDataset):
    """Dataset-backed batches dealt round-robin to spawned workers, preserving exact worker-count invariance.

    ``stage="cuda"`` yields :class:`~stable_datasets.loading.stages.StagedBatch` for the main-process CUDA stage.
    """

    def __init__(self, spec, ctrl, stage="all"):
        self.spec = spec
        self.ctrl = ctrl
        self.stage = stage

    def __iter__(self):
        from dataclasses import replace

        epoch, start, stop, cursor = _read_control(self.ctrl)
        if self.spec.epoch != epoch or self.spec.cursor != cursor:
            spec = replace(self.spec, epoch=epoch, cursor=cursor)
        else:
            spec = self.spec
        info = torch.utils.data.get_worker_info()
        wid, nw = (0, 1) if info is None else (info.id, info.num_workers)
        b = start + wid
        while stop is None or b < stop:
            if self.stage == "cuda":
                yield _handoff(build_dataset_batch_staged(spec, b))
            else:
                yield _for_worker_ipc(build_dataset_batch(spec, b), spec.backend)
            b += nw
