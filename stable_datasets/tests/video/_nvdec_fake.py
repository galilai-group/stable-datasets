"""A CPU stand-in for the torch / torchcodec calls of ``NvdecPool`` (``CudaBackend``), so the pool's threads, streams,
ordering, errors and shutdown run on a machine without a GPU. Decoding is torchcodec's CPU decoder; what the fake
records (which thread opened which clip, which stream each thread owns) is what the tests assert."""

from __future__ import annotations

import contextlib
import threading

import numpy as np
import torch


class FakeStream:
    def __init__(self):
        self.waited_on = []
        self.synchronized = 0

    def wait_stream(self, other):
        self.waited_on.append(other)

    def synchronize(self):
        self.synchronized += 1


class _CpuDecoder:
    def __init__(self, data):
        from torchcodec.decoders import VideoDecoder

        self.decoder = VideoDecoder(torch.from_numpy(np.array(data)), seek_mode="approximate")

    def frames(self, indices):
        return self.decoder.get_frames_at([int(i) for i in indices]).data


class FakeBackend:
    """``barrier``: a ``threading.Barrier`` every ``open`` waits at (proves clips decode concurrently); ``fail``:
    called with the video's bytes, raises to fail that clip."""

    def __init__(self, barrier: threading.Barrier | None = None, fail=None):
        self.barrier = barrier
        self.fail = fail
        self.lock = threading.Lock()
        self.main = FakeStream()
        self.initialized: list[int] = []
        self.streams: dict[int, FakeStream] = {}
        self.opened: list[tuple[int, FakeStream]] = []
        self.finished = 0
        self._active = threading.local()

    def init_thread(self, device):
        with self.lock:
            self.initialized.append(threading.get_ident())

    def new_stream(self, device):
        stream = FakeStream()
        with self.lock:
            self.streams[threading.get_ident()] = stream
        return stream

    def current_stream(self, device):
        return self.main

    def use(self, stream):
        self._active.stream = stream
        return contextlib.nullcontext()

    def open(self, data, device):
        with self.lock:
            self.opened.append((threading.get_ident(), self._active.stream))
        if self.barrier is not None:
            self.barrier.wait(timeout=20)
        if self.fail is not None:
            self.fail(data)
        decoder = _CpuDecoder(data)
        with self.lock:
            self.finished += 1
        return decoder
