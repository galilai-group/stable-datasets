"""Execution stages of a ``PlanLoader`` that targets CUDA.

A CUDA loader splits every batch across two kinds of process so no worker ever creates a CUDA context:

* **CPU stage** (``torch.utils.data.DataLoader`` workers): planning, reads, CPU decode, and any op that cannot run on a
  GPU (a plain Python / PIL / numpy callable, ``Tokenize``, ...). It hands a :class:`StagedBatch` of CPU tensors to the
  main process through PyTorch's shared-memory IPC (pinned by its ``pin_memory`` thread).
* **CUDA stage** (the main process, one dedicated ``torch.cuda.Stream`` per loader, reused by every epoch):
  non-blocking host-to-device copy, GPU decode and view-stage fused views. :func:`prefetch_cuda` runs it one batch
  ahead of the consumer, so GPU decode and views overlap the consumer's compute on the default stream.
"""

from __future__ import annotations

import dataclasses
from collections import deque
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
from typing import Any, Literal

from ..transforms.compose import Compose
from ..transforms.node import Node, node_of, walk


WORKER_CUDA_MESSAGE = (
    "A DataLoader worker stage ({stage}) used CUDA. Workers are CPU-only so spawned / Slurm / DDP workers never "
    "create a CUDA context. Use workers=0 to run the whole pipeline in the main process, or place the CUDA op after "
    "every CPU-only op so it runs in the main-process CUDA stream stage."
)


def split_cpu_prefix(transform: Any) -> tuple[tuple[Node, ...], tuple[Node, ...]]:
    """Split a pipeline's top-level ops into ``(cpu_prefix, gpu_suffix)``.

    The prefix runs up to and including the last op that contains a ``cpu_only`` node (a plain callable that was not
    lowered to a native op, ``Tokenize``, ...). Every op after it can run on the GPU. Order is preserved, so the prefix
    always executes before the suffix.
    """
    node = node_of(transform)
    ops: tuple[Node, ...] = tuple(node.ops) if isinstance(node, Compose) else (node,)
    last = -1
    for i, op in enumerate(ops):
        if any(n.cpu_only for n in walk(op)):
            last = i
    return ops[: last + 1], ops[last + 1 :]


def hoist_window_ops(prefix: tuple[Node, ...], suffix: tuple[Node, ...]) -> tuple[tuple[Node, ...], tuple[Node, ...]]:
    """Move the 1D windowing ops (``RandomCrop1D``, ``Pad1D``, ``TokenWindow``, ``TruncatePad1D``) that open ``suffix`` into
    the CPU prefix.

    Ragged series / audio / token columns must be cut to a common length before a fused kernel can stack the batch; the
    per-sample slice is cheap and shrinks the host-to-device copy, so the GPU stage starts from uniform windows.
    """
    from ..transforms.ops import Op
    from ..transforms.text import TokenWindow, TruncatePad1D
    from ..transforms.timeseries import Pad1D, RandomCrop1D

    window = (RandomCrop1D, Pad1D, TokenWindow, TruncatePad1D)
    n = 0
    while n < len(suffix) and isinstance(suffix[n], Op) and isinstance(suffix[n], window):
        n += 1
    return (*prefix, *suffix[:n]), suffix[n:]


def check_prefix_cuda_free(prefix: tuple[Node, ...], workers: int) -> None:
    """Raise when an op that needs CUDA would have to run inside a CPU worker (it precedes a CPU-only op)."""
    if workers <= 0:
        return
    for op in prefix:
        for n in walk(op):
            if n.requires_cuda:
                raise ValueError(
                    f"{n!r} requires CUDA but precedes a CPU-only op, so it would run inside a CPU DataLoader worker "
                    "(workers never create a CUDA context). Use workers=0, or order the pipeline so CUDA ops come "
                    "after every CPU-only op."
                )


def _map_leaves(obj: Any, is_leaf: Callable[[Any], bool], fn: Callable[[Any], Any]) -> Any:
    if is_leaf(obj):
        return fn(obj)
    if isinstance(obj, _Slot):
        return obj
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return dataclasses.replace(
            obj, **{f.name: _map_leaves(getattr(obj, f.name), is_leaf, fn) for f in dataclasses.fields(obj)}
        )
    if isinstance(obj, Mapping):
        return {k: _map_leaves(v, is_leaf, fn) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_map_leaves(v, is_leaf, fn) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_map_leaves(v, is_leaf, fn) for v in obj)
    return obj


def map_tensors(obj: Any, fn: Callable[[Any], Any]) -> Any:
    """Apply ``fn`` to every ``torch.Tensor`` leaf of nested dicts / lists / tuples / dataclasses; others pass through."""
    import torch

    return _map_leaves(obj, lambda x: isinstance(x, torch.Tensor), fn)


def to_device(obj: Any, device: Any) -> Any:
    """Enqueue a non-blocking copy of every tensor leaf onto ``device`` (a no-op for tensors already there)."""
    return map_tensors(obj, lambda t: t.to(device, non_blocking=True))


def _has_cuda_tensor(obj: Any) -> bool:
    found = False

    def _probe(t: Any) -> Any:
        nonlocal found
        found = found or bool(t.is_cuda)
        return t

    map_tensors(obj, _probe)
    return found


def check_worker_stage_cpu(staged: StagedBatch, *, stage: str) -> None:
    """Fail loudly if a CPU worker stage touched CUDA (no-op in the main process, where ``workers=0`` may use it)."""
    import torch

    if torch.utils.data.get_worker_info() is None:
        return
    if torch.cuda.is_initialized() or any(
        _has_cuda_tensor(x)
        for x in (staged.batch, staged.src, staged.extras, staged.buf, staged.piece_start, staged.canvas, staged.views)
    ):
        raise RuntimeError(WORKER_CUDA_MESSAGE.format(stage=stage))


@dataclass
class StagedBatch:
    """What a CPU worker hands the main-process CUDA stage (CPU tensors only, pinned by ``DataLoader(pin_memory=True)``).

    ``kind``:
      * ``"ready"``: ``batch`` is a finished CPU batch; the CUDA stage only copies it to the device.
      * ``"view"``: dataset-backed; ``src`` holds the stacked source tensors, ``params`` the drawn view-stage parameters and
        ``extras`` the collated passthrough columns. The CUDA stage runs the fused views.
      * ``"codec"``: codec-planned; ``plan`` plus the fetched compressed ``buf`` / ``piece_start`` (contiguous uint8 /
        int64 tensors). The CUDA stage runs GPU decode and the views. When the decode-stage entry has a CPU ``prepare``
        half, the worker ran it: ``canvas`` holds its result (offsets as tensors), ``plan`` is ``Plan.slim()`` and
        ``piece_start`` is empty, so the main process unpickles a few KB instead of every unit's arrays. ``views`` is the
        view-stage half of the same idea: every view's launch arrays packed into one buffer
        (:func:`stable_datasets.transforms.kernels.views.prepare_view_launches`), so the main process makes one host-to-device copy
        and no per-view parameter extraction.
      * ``"hybrid"``: codec-planned and decoded on the CPU; ``src["canvas"]`` is the padded pixel canvas after the CPU
        prefix, ``params`` its geometry and the drawn view-stage parameters. The CUDA stage runs the fused view.
    """

    kind: Literal["ready", "view", "codec", "hybrid"]
    index: int = 0
    batch: Any = None
    src: Any = None
    params: Any = None
    extras: Any = None
    plan: Any = None
    buf: Any = None
    piece_start: Any = None
    canvas: Any = None
    views: Any = None

    def pin_memory(self) -> StagedBatch:
        """Hook called by the ``DataLoader`` pin-memory thread."""

        def _pin(t: Any) -> Any:
            return t if t.is_cuda or t.is_pinned() else t.pin_memory()

        for name in ("batch", "src", "extras", "buf", "piece_start", "canvas", "views"):
            setattr(self, name, map_tensors(getattr(self, name), _pin))
        return self


# --------------------------------------------------------------------------------------------------------------
# One shared-memory handoff per batch
# --------------------------------------------------------------------------------------------------------------
COALESCE_BYTES = 1 << 20
_ALIGN = 16


@dataclass(frozen=True)
class _Slot:
    """Where a small tensor sits in a :class:`PackedStaged` buffer."""

    offset: int
    dtype: Any
    shape: tuple[int, ...]


@dataclass
class PackedStaged:
    """A :class:`StagedBatch` whose small tensors travel as ONE shared-memory buffer.

    PyTorch hands every tensor of a worker's batch to the main process through its own shared-memory file descriptor,
    and the receiver fetches each descriptor with a socket round trip to a thread of the sending worker (connect,
    authenticate, ``SCM_RIGHTS``) that has to win the worker's GIL. That costs about half a millisecond per tensor, in
    the one thread (the DataLoader pin-memory thread) that serves every worker, so a batch of a few dozen small tensors
    (per-table-group decode offsets, packed view parameters, ...) stalled the main process for 13 ms no matter how many
    workers or prefetched batches there were. A packed batch has one small-tensor buffer plus its few large tensors,
    so the handoff costs the same for any number of small tensors.

    ``staged`` holds :class:`_Slot` markers where the small tensors were; :meth:`unpack` puts back views of ``buf``.
    """

    staged: StagedBatch
    buf: Any

    def unpack(self) -> StagedBatch:
        import torch

        buf = self.buf

        def _view(slot: _Slot) -> Any:
            n = _numel(slot.shape) * torch.empty((), dtype=slot.dtype).element_size()
            return buf[slot.offset : slot.offset + n].view(slot.dtype).view(slot.shape)

        return _map_leaves(self.staged, lambda x: isinstance(x, _Slot), _view)

    def pin_memory(self) -> StagedBatch:
        """Hook called by the ``DataLoader`` pin-memory thread: pin the one buffer, then hand over the unpacked batch."""
        self.staged.pin_memory()
        if not self.buf.is_pinned():
            self.buf = self.buf.pin_memory()
        return self.unpack()


def _numel(shape: tuple[int, ...]) -> int:
    n = 1
    for d in shape:
        n *= d
    return n


def pack_staged(staged: StagedBatch, *, threshold: int = COALESCE_BYTES) -> StagedBatch | PackedStaged:
    """``staged`` with every CPU tensor under ``threshold`` bytes moved into one buffer (see :class:`PackedStaged`).

    Only worth doing for a batch that crosses a process boundary, so a worker calls it and the main process (or a
    ``workers=0`` loader) never does. Larger tensors stay separate: they would cost a copy into the buffer."""
    import torch

    chunks: list[tuple[int, Any]] = []
    end = 0

    def _slot(t: Any) -> Any:
        nonlocal end
        if (
            t.is_cuda
            or t.requires_grad
            or not t.numel()
            or t.numel() * t.element_size() >= threshold
            or t.layout != torch.strided
        ):
            return t
        t = t.contiguous()
        end = -(-end // _ALIGN) * _ALIGN
        slot = _Slot(end, t.dtype, tuple(t.shape))
        chunks.append((end, t))
        end += t.numel() * t.element_size()
        return slot

    skeleton = map_tensors(staged, _slot)
    if not chunks:
        return staged
    buf = torch.zeros(-(-end // _ALIGN) * _ALIGN, dtype=torch.uint8)
    for off, t in chunks:
        if t.numel():
            buf[off : off + t.numel() * t.element_size()] = t.reshape(-1).view(torch.uint8)
    return PackedStaged(skeleton, buf)


def empty_bytes(n: int, *, pinned: bool) -> Any:
    """An uninitialised ``uint8`` tensor of ``n`` bytes for a fetch to read into, so the bytes need no further copy: shared
    memory when not ``pinned`` (a worker's batch then crosses to the main process by file descriptor), else pinned host
    memory when CUDA is there (the host-to-device copy then needs no staging copy; torch's pinned allocator keeps the
    block for the next batch once the copies out of it are done, so after warm-up this allocates nothing)."""
    import torch

    if pinned:
        return torch.empty(n, dtype=torch.uint8, pin_memory=torch.cuda.is_available())
    storage = torch.UntypedStorage._new_shared(n)
    return torch.empty(0, dtype=torch.uint8).set_(storage, 0, (n,))


def unpack_staged(batch: Any) -> Any:
    """``batch`` as a :class:`StagedBatch` (a no-op unless it is still a :class:`PackedStaged`)."""
    return batch.unpack() if isinstance(batch, PackedStaged) else batch


class _TorchCuda:
    """The ``torch.cuda`` surface :func:`prefetch_cuda` uses (injectable so stream ordering is testable without a GPU)."""

    @staticmethod
    def Stream(device: Any):  # noqa: N802
        import torch

        return torch.cuda.Stream(device=device)

    @staticmethod
    def Event():  # noqa: N802
        import torch

        return torch.cuda.Event()

    @staticmethod
    def stream(stream: Any):
        import torch

        return torch.cuda.stream(stream)

    @staticmethod
    def current_stream(device: Any):
        import torch

        return torch.cuda.current_stream(device)


PIN_AHEAD_MIN_BYTES = 16 * 1024 * 1024
"""Shipped bytes per batch from which :func:`pin_ahead` beats ``DataLoader(pin_memory=True)`` (A6000, 3-way A/B: 1.26x at
32 MB; below 16 MB the DataLoader's own pin thread wins or ties: 1.00x-1.22x for 3-9 MB batches)."""


def pin_ahead(source: Iterator[Any], device: Any, *, threads: int = 3) -> Iterator[Any]:
    """``source``'s batches page-locked by ``threads`` threads in parallel, in order, ``threads`` batches ahead.

    ``DataLoader(pin_memory=True)`` has one thread that receives every worker's batch and copies it into page-locked
    memory, one batch at a time: receiving maps the worker's fresh shared memory (a page fault per 4 KB) and the copy
    reads it, so for a 32 MB batch that thread alone takes about 14 ms and caps the loader near 70 batches per second
    no matter how many workers run. Receiving stays in the caller's thread; the copies release the GIL and overlap.
    """
    from concurrent.futures import ThreadPoolExecutor

    import torch

    dev = torch.device(device)
    if dev.type == "cuda" and dev.index is None:  # set_device needs an index
        dev = torch.device("cuda", torch.cuda.current_device())
    pool = ThreadPoolExecutor(
        threads,
        thread_name_prefix="sds-pin",
        initializer=torch.cuda.set_device if dev.type == "cuda" else None,
        initargs=(dev,) if dev.type == "cuda" else (),
    )
    pending: deque[Any] = deque()
    try:
        for staged in source:
            pending.append(pool.submit(staged.pin_memory))
            if len(pending) >= threads:
                yield pending.popleft().result()
        while pending:
            yield pending.popleft().result()
    finally:
        pool.shutdown(wait=True, cancel_futures=True)


def _record_stream(obj: Any, stream: Any) -> None:
    """Tell PyTorch's caching allocator that ``stream`` also reads every CUDA tensor in ``obj``."""
    if hasattr(obj, "record_stream") and getattr(obj, "is_cuda", False):
        obj.record_stream(stream)
    elif isinstance(obj, Mapping):
        for v in obj.values():
            _record_stream(v, stream)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            _record_stream(v, stream)


def prefetch_cuda(
    source: Iterator[StagedBatch],
    finish: Callable[[StagedBatch], Any],
    device: Any,
    *,
    runtime: Any = None,
    streams: dict[str, Any] | None = None,
    on_done: Callable[[], None] | None = None,
) -> Iterator[Any]:
    """Run ``finish`` (H2D + GPU decode + views) on a dedicated CUDA stream, one batch ahead of the consumer.

    ``streams`` is the owning loader's cache of loader streams (one per device): the stream is created on first use
    and then reused by every later call. The caching allocator keeps a separate block pool per stream, so a fresh
    stream per epoch would never reuse the previous epoch's cached blocks and the reserved pool would grow by the
    epoch's working set every ``iter()``. Without a cache a private stream lives for this call only.

    Batch ``k + 1`` is enqueued on the loader stream before batch ``k`` is yielded, so it runs while the consumer
    computes on the default stream. Before yielding, the consumer's current stream waits on the loader stream and every
    CUDA tensor is ``record_stream``-ed on it, so the caching allocator never reuses their memory early. Host buffers
    stay referenced until the stream's event for them completes (a non-blocking copy may still be reading them).

    ``on_done`` runs once the last batch has been yielded and the consumer asked for more: a check a decoder deferred
    past its final batch. It does not run when the iterator is closed early or an exception is propagating.
    """
    rt = _TorchCuda if runtime is None else runtime
    key = str(device)
    stream = None if streams is None else streams.get(key)
    if stream is None:
        stream = rt.Stream(device)
        if streams is not None:
            streams[key] = stream
    in_flight: deque[tuple[Any, StagedBatch]] = deque()

    def _stage() -> Any:
        staged = next(source, None)
        if staged is None:
            return None
        with rt.stream(stream):
            out = finish(staged)
            done = rt.Event()
            done.record(stream)
        in_flight.append((done, staged))
        return out

    try:
        pending = _stage()
        while pending is not None:
            current = rt.current_stream(device)
            current.wait_stream(stream)
            _record_stream(pending, current)
            upcoming = _stage()
            while in_flight and in_flight[0][0].query():
                in_flight.popleft()
            yield pending
            pending = upcoming
        if on_done is not None:
            on_done()
    finally:
        stream.synchronize()
        in_flight.clear()
