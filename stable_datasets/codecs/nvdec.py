"""``NvdecPool``: NVDEC decoding of whole-MP4 clips (the high-profile video store) on a pool of Python threads.

A single NVDEC decoder is latency bound: one thread that opens a video, decodes its frames and copies them out leaves
the hardware engines idle most of the time. The pool keeps up to ``MAX_THREADS`` (16) clips in flight instead, each
thread with its own CUDA stream and its own torchcodec CUDA decoder, so the engines stay busy and the batch's decode
time is that of the slowest few clips, not their sum.

    pool = get_pool("cuda")                 # one shared pool per device
    pool.decode(jobs)                       # blocks until every job's frames are written into its canvas slice
    close_pools()                           # at ``loader.close()``: threads joined, nothing left running

Pools are shared per device across loaders and restart lazily: ``close_pools()`` (a loader's ``close()``) finishes the
clips in flight and joins the threads, and the next decode makes a new pool.

A job is one clip: the video's MP4 bytes, the display frames wanted, and the canvas slice to write RGB pixels into.
The torch / torchcodec calls sit behind :class:`CudaBackend`, so the pool's scheduling (threads, streams, ordering,
errors, shutdown) is tested without a GPU.
"""

from __future__ import annotations

import contextlib
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any

import numpy as np


MAX_THREADS = 16


def _indexed_cuda_device(device: str) -> str:
    """``cuda`` or ``cuda`` with no index becomes ``cuda:{idx}`` for ``torch.cuda.set_device`` / streams."""
    import torch

    dev = torch.device(device)
    if dev.type != "cuda":
        return str(device)
    if dev.index is not None:
        return f"cuda:{dev.index}"
    if torch.cuda.is_available():
        return f"cuda:{torch.cuda.current_device()}"
    return "cuda:0"


@dataclass(frozen=True)
class NvdecJob:
    """One clip: ``data`` the video's MP4 bytes (uint8), ``frames`` the display frames to decode (in clip order),
    ``out`` the ``(len(frames), >= y1 - y0, >= x1 - x0, 3)`` canvas slice to write them into, ``valid`` the
    ``(h, w)`` of the coded frame that holds picture (the rest is padding), ``turned`` whether the store turned a
    portrait video on its side, ``box`` the ``(y0, x0, y1, x1)`` region to keep, in display coordinates."""

    data: np.ndarray
    frames: np.ndarray
    out: Any
    valid: tuple[int, int]
    turned: bool
    box: tuple[int, int, int, int]


def nvdec_available() -> bool:
    """Whether this process can decode on NVDEC: a CUDA device and a CUDA build of torchcodec."""
    try:
        import torch
    except ImportError:
        return False
    return bool(torch.cuda.is_available()) and _torchcodec_problem() is None


def nvdec_unavailable() -> tuple[str, str] | None:
    """``(what is missing, how to fix it)`` when CUDA is present but NVDEC decoding is not possible; None otherwise
    (no CUDA device at all is the registry's default reason)."""
    try:
        import torch
    except ImportError:
        return None
    return _torchcodec_problem() if torch.cuda.is_available() else None


def _torchcodec_problem() -> tuple[str, str] | None:
    try:
        import torchcodec
    except (ImportError, OSError, RuntimeError):
        return (
            "torchcodec is not installed (or its libraries do not load)",
            "pip install torchcodec built for your CUDA / torch version, or pass device='cpu'",
        )
    if "+cpu" in getattr(torchcodec, "__version__", ""):
        return (
            "this torchcodec is a CPU build, which cannot use NVDEC",
            "install the CUDA build of torchcodec that matches your torch (pip install torchcodec --index-url ...)",
        )
    return None


class CudaBackend:
    """The torch / torchcodec calls of the pool."""

    def init_thread(self, device: str) -> None:
        import torch

        torch.cuda.set_device(torch.device(_indexed_cuda_device(device)))

    def new_stream(self, device: str):
        import torch

        return torch.cuda.Stream(device=torch.device(_indexed_cuda_device(device)))

    def current_stream(self, device: str):
        import torch

        return torch.cuda.current_stream(torch.device(_indexed_cuda_device(device)))

    def use(self, stream):
        import torch

        return torch.cuda.stream(stream)

    def open(self, data: np.ndarray, device: str):
        """A decoder of the MP4 ``data`` on NVDEC; ``.frames(indices)`` is its ``(N, 3, H, W)`` uint8 device tensor."""
        import torch
        from torchcodec.decoders import VideoDecoder

        tensor = torch.from_numpy(data if data.flags.writeable else data.copy())
        try:
            from torchcodec.decoders import set_cuda_backend

            backend = set_cuda_backend("beta")
        except ImportError:
            backend = contextlib.nullcontext()
        with backend:
            decoder = VideoDecoder(tensor, device=_indexed_cuda_device(device), seek_mode="approximate")
        return _Decoder(decoder)


class _Decoder:
    def __init__(self, decoder):
        self.decoder = decoder

    def frames(self, indices):
        return self.decoder.get_frames_at([int(i) for i in indices]).data


class PoolClosed(RuntimeError):
    """The pool was shut down (``close()``) before the batch could be submitted to it."""


class NvdecPool:
    """Decodes clips of whole MP4s on up to ``MAX_THREADS`` threads, each with its own stream and decoder."""

    def __init__(self, device: str = "cuda", threads: int = MAX_THREADS, backend: Any = None):
        self.device = _indexed_cuda_device(str(device))
        self.threads = max(1, min(int(threads), MAX_THREADS))
        self.backend = CudaBackend() if backend is None else backend
        self._local = threading.local()
        self._lock = threading.Lock()
        self._executor: ThreadPoolExecutor | None = None
        self._closed = False

    @property
    def closed(self) -> bool:
        return self._closed

    @property
    def alive_threads(self) -> int:
        """Worker threads that have started and not been joined."""
        ex = self._executor
        return 0 if ex is None else sum(t.is_alive() for t in getattr(ex, "_threads", ()))

    def _pool(self) -> ThreadPoolExecutor:
        with self._lock:
            if self._closed:
                raise PoolClosed("this NvdecPool is closed")
            if self._executor is None:
                self._executor = ThreadPoolExecutor(
                    self.threads, thread_name_prefix="nvdec", initializer=self._init_thread
                )
            return self._executor

    def _init_thread(self) -> None:
        self.backend.init_thread(self.device)
        self._local.stream = self.backend.new_stream(self.device)

    def decode(self, jobs: list[NvdecJob]) -> None:
        """Decode every job and write its frames into ``job.out``; returns once all are on the device.

        The first failure is raised after every job has finished, so no thread still writes into a canvas the caller
        is about to drop."""
        if not jobs:
            return
        main = self.backend.current_stream(self.device)
        futures = [self._pool().submit(self._run, job, main) for job in jobs]
        errors = []
        for future in futures:
            try:
                future.result()
            except BaseException as e:
                errors.append(e)
        if errors:
            raise errors[0]

    def _run(self, job: NvdecJob, main) -> None:
        stream = self._local.stream
        stream.wait_stream(main)
        with self.backend.use(stream):
            x = self.backend.open(job.data, self.device).frames(job.frames)
            h, w = job.valid
            y0, x0, y1, x1 = job.box
            x = x[:, :, :h, :w]
            if job.turned:
                x = x.transpose(2, 3)
            job.out[:, : y1 - y0, : x1 - x0] = x[:, :, y0:y1, x0:x1].permute(0, 2, 3, 1)
        stream.synchronize()

    def close(self) -> None:
        """Join the threads after the clips in flight finish. The pool cannot decode afterwards."""
        with self._lock:
            self._closed = True
            executor, self._executor = self._executor, None
        if executor is not None:
            executor.shutdown(wait=True)


_pools: dict[str, NvdecPool] = {}
_pools_lock = threading.Lock()
BACKEND: Any = None  # tests replace it with a fake CudaBackend


def get_pool(device: str = "cuda") -> NvdecPool:
    """The process's pool for ``device``, created on first use."""
    key = _indexed_cuda_device(str(device))
    with _pools_lock:
        pool = _pools.get(key)
        if pool is None or pool.closed:
            pool = _pools[key] = NvdecPool(key, backend=BACKEND)
        return pool


def active_pools() -> list[NvdecPool]:
    with _pools_lock:
        return [p for p in _pools.values() if not p.closed]


def close_pools() -> None:
    """Shut down every pool of this process; a later decode makes a new one."""
    with _pools_lock:
        pools = list(_pools.values())
        _pools.clear()
    for pool in pools:
        pool.close()
