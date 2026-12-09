"""Dual CPU + GPU decoding of a CUDA ``PlanLoader`` (``cpu_decode_offload=``).

A CUDA loader over a JPEG or H.264 store normally ships every batch's compressed bytes to the main process, where the
GPU decoder (``gpu_jpeg`` / ``gpu_h264``) decodes them on the loader's CUDA stream. That leaves the CPU workers reading
bytes only, and the decoder competes with the training step for the GPU's SMs. ``cpu_decode_offload`` hands some batches to
the CPU workers instead: they decode with the native CPU decoder (libjpeg-turbo MCU decode, PyAV) and ship the decoded
canvas, and the main process runs only the fused views on it (the ``"hybrid"`` stage). Everything stays in one process
with one CUDA stream; workers never touch CUDA, so no NVIDIA MPS is needed.

    ds.loader(64, device="cuda", workers=8, cpu_decode_offload=0.25)     # a fixed quarter of the batches decode on the CPU
    ds.loader(64, device="cuda", workers=8, cpu_decode_offload="auto")   # CPU while the workers are ahead, GPU when not

``cpu_decode_offload`` is ``0.0`` (the default: pure GPU decode where a GPU decoder matches), a share in ``(0, 1]`` of the
batches the CPU workers decode, or ``"auto"``.

**A share is deterministic.** Whether batch ``k`` decodes on the CPU is a function of ``(seed, epoch, k)`` only, where
``k`` is the batch's step of the epoch (``samples_consumed // (batch_size * world_size)``), spread evenly (Bresenham,
so any ``n`` consecutive batches hold ``n * share`` of them, rounded) with a per-epoch phase. It does not depend on
``workers``, on timing or on where the run was resumed, so the batches, their pixels and ``state_dict`` resume are the
same for any worker count (the CPU and GPU decoders differ in the last bit for H.264, so pixels are identical only for
the same ``cpu_decode_offload``).

**``"auto"`` is adaptive** and not reproducible run to run: a worker decodes on the CPU only when at least
``headroom`` finished batches already wait for the consumer, and otherwise ships compressed bytes to the GPU decoder.
A consumer slower than the loader lets finished batches pile up, so the workers' spare cores decode (and the GPU's SMs
stay free for training); a consumer that outruns the workers drains the queue, so the cheap byte path keeps it fed.
Which batch decodes where depends on timing (and so do the pixels of H.264 batches at the last bit); the samples and
their transform parameters never do. Use a share when you need bit-identical epochs.
"""

from __future__ import annotations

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


@dataclass(frozen=True)
class DecodeSplit:
    """How a CUDA codec loader divides batch decoding between CPU workers and the CUDA stream.

    ``share``: the fixed fraction of batches the CPU decodes (``None``: adaptive, ``"auto"``). ``headroom``: adaptive
    only, how many finished batches must already wait for the consumer before a worker decodes on the CPU.
    ``batch_size`` and ``world_size`` turn a batch number and the epoch cursor into the batch's step of the epoch.
    """

    share: float | None
    batch_size: int
    world_size: int = 1
    headroom: int = 2
    seed: int = 0

    @classmethod
    def auto_headroom(cls, workers: int, prefetch: int) -> int:
        """Queued batches that tell a consumer slower than the workers from one the workers cannot keep up with: a
        loader-bound consumer leaves about one finished batch waiting, a slower one lets up to ``workers * prefetch``
        pile up, so the threshold sits halfway (at least 2)."""
        return max(2, workers * prefetch // 2 + 1)

    @property
    def adaptive(self) -> bool:
        return self.share is None

    def step(self, b: int, cursor: int) -> int:
        """The epoch step of this rank's batch ``b``, equal on every rank and for every ``workers`` (``cursor`` is the
        epoch samples consumed before the window ``b`` counts from)."""
        return cursor // (self.batch_size * self.world_size) + b

    def fixed(self, b: int, epoch: int, cursor: int) -> bool:
        """Whether a share decodes batch ``b`` on the CPU: step ``k`` does when ``floor((k + 1) * share + phase)`` passes
        ``floor(k * share + phase)``, a pattern that holds ``share`` of the batches in any window and depends on the
        epoch only through ``phase`` in ``[0, 1)``."""
        share = float(self.share)
        if share <= 0.0:
            return False
        if share >= 1.0:
            return True
        phase = float(np.random.default_rng([self.seed, epoch, 0xDEC0DE]).random())
        k = self.step(b, cursor)
        return int(np.floor((k + 1) * share + phase)) > int(np.floor(k * share + phase))

    def cpu(self, b: int, *, epoch: int, cursor: int, queued: int = 0) -> bool:
        """Whether batch ``b`` is decoded by the CPU worker: by the fixed pattern, or (adaptive) when ``queued``
        finished batches already wait for the consumer."""
        if self.share is None:
            return queued >= self.headroom
        return self.fixed(b, epoch, cursor)

    def describe(self) -> str:
        if self.share is None:
            return (
                f"cpu_decode_offload='auto' (adaptive, not reproducible run to run): a worker decodes on the CPU when at least "
                f"{self.headroom} finished batches already wait for the consumer, else ships compressed bytes to the "
                "GPU decoder"
            )
        if self.share >= 1.0:
            return "cpu_decode_offload=1.0: every batch is decoded by CPU workers; the CUDA stream only runs the fused views"
        return (
            f"cpu_decode_offload={self.share:g} (deterministic: {self.share:.0%} of the batches, a function of the epoch step "
            "only, decode on CPU workers; the rest on the CUDA stream)"
        )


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
