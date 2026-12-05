"""Multi-worker ``/dev/shm`` headroom: what a ``PlanLoader``'s workers can hold in shared memory, against what is free.

DataLoader workers hand batches to the training process through ``/dev/shm`` (torch's shared-memory IPC), and every
local rank of a node runs its own workers. At most ``local_ranks * workers * prefetch`` batches are in flight, so

    peak = local_ranks * workers * prefetch * batch_bytes

A container that mounts only 64 MB of ``/dev/shm`` (Docker's default) or a node running 8 ranks x 8 workers can run out
of it mid-epoch, which kills a worker with ``SIGBUS``. :func:`estimate_shm` computes the figure and :func:`check_shm`
warns once per configuration, before the workers start, when it approaches the free space.
"""

from __future__ import annotations

import dataclasses
import os
import warnings
from collections.abc import Mapping
from typing import Any


SHM_PATH = "/dev/shm"
WARN_FRACTION = 0.8  # warn once the projected peak exceeds this share of the free shared memory


class ShmHeadroomWarning(UserWarning):
    """The projected ``/dev/shm`` use of a loader's workers approaches or exceeds what is free.

    Reduce ``workers`` or ``prefetch``, or enlarge ``/dev/shm`` (``docker run --shm-size``, a larger tmpfs mount).
    """


def local_ranks() -> int:
    """Ranks of this node sharing its ``/dev/shm``: ``LOCAL_WORLD_SIZE`` (torchrun), else Slurm's tasks per node, else 1."""
    for var in ("LOCAL_WORLD_SIZE", "SLURM_NTASKS_PER_NODE"):
        head = os.environ.get(var, "").split("(")[0].split(",")[0].strip()  # Slurm writes e.g. "8(x2)"
        if head.isdigit() and int(head) > 0:
            return int(head)
    return 1


def shm_free(path: str = SHM_PATH) -> int | None:
    """Free bytes of ``/dev/shm`` (``statvfs``); ``None`` where it is not a shared-memory mount (macOS, Windows)."""
    try:
        st = os.statvfs(path)
    except (AttributeError, OSError):
        return None
    return st.f_bavail * st.f_frsize


def batch_nbytes(obj: Any) -> int:
    """Bytes of the tensors and arrays inside a batch (a tensor, array, mapping, sequence or dataclass of them)."""
    if hasattr(obj, "element_size") and hasattr(obj, "nelement"):  # torch.Tensor, without importing torch
        return int(obj.element_size() * obj.nelement())
    if isinstance(obj, bytes | bytearray | memoryview):
        return len(obj)
    if hasattr(obj, "nbytes"):  # numpy / jax arrays
        return int(obj.nbytes)
    if isinstance(obj, Mapping):
        return sum(batch_nbytes(v) for v in obj.values())
    if isinstance(obj, list | tuple):
        return sum(batch_nbytes(v) for v in obj)
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return sum(batch_nbytes(getattr(obj, f.name)) for f in dataclasses.fields(obj))
    return 0


def _mb(n: float) -> str:
    return f"{n / 2**20:,.0f} MB" if n < 2**30 else f"{n / 2**30:,.1f} GB"


@dataclasses.dataclass(frozen=True)
class ShmEstimate:
    """A loader's projected peak ``/dev/shm`` use (``peak_bytes``) against ``free_bytes`` (``None``: unknown)."""

    local_ranks: int
    workers: int
    prefetch: int
    batch_bytes: int
    free_bytes: int | None = None

    @property
    def batches_in_flight(self) -> int:
        return self.local_ranks * self.workers * self.prefetch

    @property
    def peak_bytes(self) -> int:
        return self.batches_in_flight * self.batch_bytes

    @property
    def fraction(self) -> float | None:
        """``peak_bytes`` as a share of the free shared memory (``None`` when unknown)."""
        if not self.free_bytes:
            return None if self.free_bytes is None else float("inf")
        return self.peak_bytes / self.free_bytes

    @property
    def tight(self) -> bool:
        return self.fraction is not None and self.fraction > WARN_FRACTION

    def advice(self) -> str:
        """What to change so the peak fits: the largest ``workers * prefetch`` per rank, or a bigger ``/dev/shm``."""
        need = _mb(self.peak_bytes / WARN_FRACTION)
        if self.free_bytes is None or not self.batch_bytes:
            return f"enlarge {SHM_PATH} to at least {need}"
        fit = int(WARN_FRACTION * self.free_bytes // (self.local_ranks * self.batch_bytes))
        fix = (
            f"lower num_workers or prefetch_factor so workers * prefetch is at most {fit} per rank "
            f"(now {self.workers * self.prefetch})"
            if fit >= 1
            else "lower num_workers, prefetch_factor or batch_size (even one batch per rank does not fit)"
        )
        return f"{fix}, or enlarge {SHM_PATH} to at least {need} (docker run --shm-size, a larger tmpfs mount)"

    def __str__(self) -> str:
        head = (
            f"{self.local_ranks} rank(s) x {self.workers} worker(s) x prefetch {self.prefetch} x "
            f"{_mb(self.batch_bytes)} batches = {_mb(self.peak_bytes)} peak"
        )
        if self.free_bytes is None:
            return f"{head} in {SHM_PATH} (free space unknown)"
        return f"{head} in {SHM_PATH}, {_mb(self.free_bytes)} free ({self.fraction:.0%})"


def estimate_shm(workers: int, prefetch: int, batch_bytes: int, *, ranks: int | None = None) -> ShmEstimate:
    """The projected ``/dev/shm`` peak of ``workers`` DataLoader workers per rank prefetching ``prefetch`` batches of
    ``batch_bytes`` each, on this node's ``ranks`` (default: :func:`local_ranks`) against what is free now."""
    return ShmEstimate(local_ranks() if ranks is None else int(ranks), workers, prefetch, int(batch_bytes), shm_free())


_warned: set[tuple[int, int, int, int]] = set()


def check_shm(estimate: ShmEstimate | None, *, stacklevel: int = 2) -> bool:
    """Warn (:class:`ShmHeadroomWarning`) when ``estimate`` is tight; once per configuration per process, and only from
    local rank 0 so a node's ranks do not repeat it. Returns whether the estimate is tight."""
    if estimate is None or not estimate.tight:
        return False
    key = (estimate.local_ranks, estimate.workers, estimate.prefetch, estimate.batch_bytes >> 20)
    if key in _warned or os.environ.get("LOCAL_RANK", "0") not in ("", "0"):
        return True
    _warned.add(key)
    warnings.warn(
        f"PlanLoader workers may exhaust shared memory: {estimate}. A full {SHM_PATH} kills a worker with SIGBUS. "
        f"Fix: {estimate.advice()}.",
        ShmHeadroomWarning,
        stacklevel=stacklevel + 1,
    )
    return True
