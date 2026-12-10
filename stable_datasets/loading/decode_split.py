"""Dual CPU + GPU decoding of a CUDA ``PlanLoader`` (``cpu_decode_offload=``).

A CUDA loader over a JPEG or H.264 store normally ships every batch's compressed bytes to the main process, where the
GPU decoder (``gpu_jpeg`` / ``gpu_h264``) decodes them on the loader's CUDA stream. That leaves the CPU workers reading
bytes only, and the decoder competes with the training step for the GPU's SMs. ``cpu_decode_offload`` hands some batches to
the CPU workers instead: they decode with the native CPU decoder (libjpeg-turbo MCU decode, PyAV) and ship the decoded
canvas, and the main process runs only the fused views on it (the ``"hybrid"`` stage). Everything stays in one process
with one CUDA stream; workers never touch CUDA, so no NVIDIA MPS is needed.

    ds.loader(64, device="cuda", workers=8, cpu_decode_offload=0.25)     # a fixed quarter of the batches decode on the CPU
    ds.loader(64, device="cuda", workers=8, cpu_decode_offload="auto")   # the share follows the training step

``cpu_decode_offload`` is ``0.0`` (the default: pure GPU decode where a GPU decoder matches), a share in ``(0, 1]`` of the
batches the CPU workers decode, or ``"auto"``.

**A share is deterministic.** Whether batch ``k`` decodes on the CPU is a function of ``(seed, epoch, k)`` only, where
``k`` is the batch's step of the epoch (``samples_consumed // (batch_size * world_size)``): batch ``k`` goes to the CPU
when ``frac(k * phi + phase) < share`` (``phi`` the golden ratio, ``phase`` drawn per epoch), a low-discrepancy sequence
that holds ``share`` of any run of batches to within a batch or two and, unlike a periodic pattern, does not land every
CPU batch on the same worker (batches are dealt to workers round-robin, so a "every fourth batch" pattern with 4 workers
would make one worker decode all of them and stall the ordered stream behind it). It does not depend on ``workers``, on
timing or on where the run was resumed, so the batches, their pixels and ``state_dict`` resume are the same for any
worker count (the CPU and GPU decoders differ in the last bit for H.264, so pixels are identical only for the same
``cpu_decode_offload``).

**``"auto"`` is adaptive** and not reproducible run to run. The same rule decides each batch, with a share the main
process tunes from what it sees, every few batches (:class:`OffloadPacer`): it starts at 0 (GPU decode) and

* raises the share by 0.1 while the *consumer's own step dominates* (the training step takes over half of each batch
  interval, so the GPU decoder is competing with it) and the consumer is *not starved* (it spends under 10% of the
  interval waiting on the workers, so they have spare time);
* halves it when the consumer is starved (the CPU decoders cannot keep up, so more of the work goes back to the GPU);
* otherwise holds it.

A consumer that does nothing between batches (a loader benchmark) never raises it, so ``"auto"`` stays at GPU-only
speed; a consumer whose step is slow and whose workers keep up climbs to ``1.0``. Which batch decodes where depends on
timing (and so do the pixels of H.264 batches at the last bit); the samples and their transform parameters never do.
Tradeoff: ``"auto"`` cannot see the GPU, only the consumer's host-side step time, so it assumes freeing decode work
from the GPU helps whenever the step is long and the workers are idle. Where the step is bound by something else the
offload costs a little (decoded batches use more ``/dev/shm`` and CPU), and an asynchronous training loop that never
blocks the host looks like a fast consumer and keeps GPU-only decode. Use a share when you need bit-identical epochs or
know the best split.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np


CPU, GPU = "cpu", "gpu"


def check_cpu_decode_offload(value) -> float | str:
    """``value`` as ``cpu_decode_offload`` means it: a float in ``[0, 1]`` or ``"auto"``."""
    if isinstance(value, str):
        if value != "auto":
            raise ValueError(f"cpu_decode_offload must be a share in [0, 1] or 'auto', got {value!r}")
        return value
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(f"cpu_decode_offload must be a share in [0, 1] or 'auto', got {value!r}")
    share = float(value)
    if not 0.0 <= share <= 1.0:
        raise ValueError(f"cpu_decode_offload must be a share in [0, 1] or 'auto', got {value!r}")
    return share


_PHI = 0.6180339887498949  # 1 / golden ratio: the step of the low-discrepancy sequence


@dataclass(frozen=True)
class DecodeSplit:
    """How a CUDA codec loader divides batch decoding between CPU workers and the CUDA stream.

    ``share``: the fixed fraction of batches the CPU decodes (``None``: adaptive, ``"auto"``, whose share the
    :class:`OffloadPacer` sets at run time). ``batch_size`` and ``world_size`` turn a batch number and the epoch cursor
    into the batch's step of the epoch.
    """

    share: float | None
    batch_size: int
    world_size: int = 1
    seed: int = 0

    @property
    def adaptive(self) -> bool:
        return self.share is None

    def step(self, b: int, cursor: int) -> int:
        """The epoch step of this rank's batch ``b``, equal on every rank and for every ``workers`` (``cursor`` is the
        epoch samples consumed before the window ``b`` counts from)."""
        return cursor // (self.batch_size * self.world_size) + b

    def point(self, b: int, epoch: int, cursor: int) -> float:
        """Where step ``k`` of the epoch falls in ``[0, 1)``: ``frac(k * phi + phase)``, evenly spread over any run of
        steps (and over any arithmetic progression of them, such as the steps one worker gets)."""
        phase = float(np.random.default_rng([self.seed, epoch, 0xDEC0DE]).random())
        return (self.step(b, cursor) * _PHI + phase) % 1.0

    def cpu(self, b: int, *, epoch: int, cursor: int, share: float | None = None) -> bool:
        """Whether batch ``b`` is decoded by a CPU worker: its point is below the share (the fixed one, or for an
        adaptive split the ``share`` the pacer currently asks for)."""
        want = self.share if self.share is not None else (0.0 if share is None else share)
        if want <= 0.0:
            return False
        if want >= 1.0:
            return True
        return self.point(b, epoch, cursor) < want

    def fixed(self, b: int, epoch: int, cursor: int) -> bool:
        return self.cpu(b, epoch=epoch, cursor=cursor)

    def describe(self) -> str:
        if self.share is None:
            return (
                "cpu_decode_offload='auto' (adaptive, not reproducible run to run): starts on the GPU decoder and "
                "raises the CPU share while the training step dominates and the workers keep up, lowers it when the "
                "consumer waits on them"
            )
        if self.share >= 1.0:
            return "cpu_decode_offload=1.0: every batch is decoded by CPU workers; the CUDA stream only runs the fused views"
        return (
            f"cpu_decode_offload={self.share:g} (deterministic: {self.share:.0%} of the batches, a function of the epoch "
            "step only, decode on CPU workers; the rest on the CUDA stream)"
        )


class OffloadPacer:
    """The share of batches ``cpu_decode_offload="auto"`` sends to the CPU workers, tuned from what the consumer sees.

    Every ``window`` batches it looks at the consumer's time split three ways: ``wait`` blocked on the workers, ``user``
    between batches (its own training step), and the rest (finishing batches on the CUDA stream). The consumer starved
    (``wait`` over ``starved`` of the interval): the workers are the bottleneck, so the share halves. The step dominates
    (``user`` over ``busy``) and the workers have slack: the share rises by ``up``. Otherwise it holds. Increase is
    gated on the step because a consumer with no step is limited by the loader itself, where GPU decode is the fast
    route and offloading to slower CPU decoders would only add head-of-line waits to the ordered batch stream.
    """

    def __init__(
        self, *, window: int = 8, up: float = 0.1, down: float = 0.5, starved: float = 0.1, busy: float = 0.5
    ):
        self.window, self.up, self.down, self.starved, self.busy = window, up, down, starved, busy
        self.share = 0.0
        self.begin()

    def begin(self) -> None:
        """Start timing a fresh iteration (the clock between epochs is not a training step)."""
        self._wait = self._user = 0.0
        self._n = 0
        self._last = time.perf_counter()
        self._handed = self._last

    def timed(self, batches):
        """``batches`` with the time spent blocked in ``next`` counted as the consumer's wait."""
        it = iter(batches)
        while True:
            t0 = time.perf_counter()
            try:
                item = next(it)
            except StopIteration:
                return
            finally:
                self._wait += time.perf_counter() - t0
            yield item

    def handed(self) -> None:
        """A batch is about to go to the consumer."""
        self._handed = time.perf_counter()

    def returned(self) -> float:
        """The consumer asked for the next batch: close this batch's books, and every ``window`` batches adjust the
        share. Returns the share."""
        now = time.perf_counter()
        self._user += now - self._handed
        self._n += 1
        if self._n >= self.window:
            self.update(self._wait, self._user, now - self._last)
            self._wait = self._user = 0.0
            self._n = 0
            self._last = now
        return self.share

    def update(self, wait: float, user: float, interval: float) -> float:
        """One decision from a window of ``interval`` seconds, ``wait`` of them blocked on the workers and ``user`` in
        the consumer's own step."""
        if interval <= 0:
            return self.share
        if wait / interval > self.starved:
            self.share *= self.down
            if self.share < 0.02:
                self.share = 0.0
        elif user / interval > self.busy:
            self.share = min(1.0, self.share + self.up)
        return self.share


@dataclass(frozen=True)
class DecodeCounts:
    """Batches a loader decoded on each device (``cpu``: by a worker; ``gpu``: on the CUDA stream)."""

    cpu: int = 0
    gpu: int = 0

    @property
    def total(self) -> int:
        return self.cpu + self.gpu

    @property
    def cpu_share(self) -> float:
        return self.cpu / self.total if self.total else 0.0

    @property
    def gpu_share(self) -> float:
        return self.gpu / self.total if self.total else 0.0

    def __str__(self) -> str:
        return f"cpu {self.cpu} batch(es) ({self.cpu_share:.1%}), gpu {self.gpu} batch(es) ({self.gpu_share:.1%})"


_BACKENDS = {
    "jpeg-restart": ("libjpeg-turbo MCU decode", "gpu_jpeg (Triton)"),
    "video-jpeg": ("libjpeg-turbo MCU decode", "gpu_jpeg (Triton)"),
    "h264": ("PyAV / libavcodec", "gpu_h264 (Triton)"),
}


def backend_label(codec: str, device: str) -> str | None:
    """The native decoder behind a codec's ``cpu`` or ``cuda`` decode entry, for ``explain()``."""
    labels = _BACKENDS.get(codec)
    return None if labels is None else labels[0 if device == "cpu" else 1]
