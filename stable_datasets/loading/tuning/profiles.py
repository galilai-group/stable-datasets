"""Storage profiles: what reading from a place costs, and how to tell which place a path or URL is.

    detect_storage("s3://bucket/imagenet")      # "s3"      (also gs://, az://, http(s)://)
    detect_storage("/lustre/scratch/data")      # "nfs"     (NFS, Lustre, GPFS, Ceph, BeeGFS, CIFS, sshfs mounts)
    detect_storage("/nvme/cache")               # "nvme"    (anything local)
    profile = resolve_profile("auto", path="/mnt/shared/ds")     # a StorageProfile; "nvme" | "nfs" | "s3" force one

A :class:`StorageProfile` is four numbers the planner cost model uses to turn a plan into seconds:
``bytes / bandwidth + reads * latency + work * decode_cost``. The defaults are typical, not measured on your
machine: pass ``StorageProfile(...)`` (or ``PROFILES["s3"].replace(latency=0.08)``) to model yours.
"""

from __future__ import annotations

import math
import os
import re
from collections.abc import Mapping
from dataclasses import dataclass, replace
from urllib.parse import urlparse

from ..plan import COALESCE_GAP


STORAGES = ("nvme", "nfs", "s3")
OBJECT_SCHEMES = frozenset({"s3", "s3a", "gs", "gcs", "az", "abfs", "abfss", "http", "https", "hf"})
SHARED_FILESYSTEMS = frozenset(
    {"nfs", "nfs4", "lustre", "gpfs", "ceph", "cephfs", "beegfs", "cifs", "smb3", "fuse.sshfs", "fuse.lustre"}
)
OBJECT_FUSE_FILESYSTEMS = frozenset({"fuse.s3fs", "fuse.gcsfuse", "fuse.goofys", "fuse.mountpoint-s3", "fuse.rclone"})
ENV_OVERRIDE = "SDS_STORAGE"
MOUNTS = "/proc/mounts"

# The latency x bandwidth product (bytes) of a local disk read: storage units are "x1" at or below it.
_LOCAL_BREAK_EVEN = 250_000.0


def _fmt_bytes(n: int) -> str:
    return f"{n} B" if n < 1024 else f"{n // 1024} KiB"


@dataclass(frozen=True)
class StorageProfile:
    """What reading from one kind of storage costs.

    bandwidth: sustained bytes per second one node reads. latency: seconds each read request costs before its first
    byte. decode_cost: seconds to decode one work unit, the work of one 16 x 16 JPEG MCU; every codec's units are
    weighed in that currency (see :mod:`stable_datasets.loading.tuning.simulator`), so one measured number rescales every
    modality. coalesce_gap: bytes apart two reads of a file may be and still be merged (the planner's ``gap``).
    network: reads cross the network, so they count towards the report's network bytes. granularity: how many times
    larger than on local NVMe a storage unit (volume chunk, slide tile, GOP) should be to amortise ``latency``;
    None derives it from ``bandwidth * latency``.
    """

    name: str
    bandwidth: float
    latency: float
    decode_cost: float = 1.5e-6
    coalesce_gap: int = COALESCE_GAP
    network: bool = False
    granularity: float | None = None

    def __post_init__(self):
        if self.bandwidth <= 0 or self.latency < 0 or self.decode_cost < 0 or self.coalesce_gap < 0:
            raise ValueError(f"a profile needs bandwidth > 0 and latency, decode_cost, coalesce_gap >= 0: {self}")
        if self.granularity is not None and self.granularity <= 0:
            raise ValueError(f"granularity must be positive, got {self.granularity}")

    @property
    def break_even_bytes(self) -> float:
        """Bytes one read can transfer in the time one request's latency costs."""
        return self.bandwidth * self.latency

    @property
    def unit_scale(self) -> float:
        """How many times larger than on local NVMe storage units should be: a power of two from 1 up to 8, growing
        with ``bandwidth * latency`` (``granularity`` when set)."""
        if self.granularity is not None:
            return float(self.granularity)
        ratio = max(self.break_even_bytes / _LOCAL_BREAK_EVEN, 1.0)
        return float(min(2 ** round(math.log2(ratio**0.4)), 8))

    def replace(self, **changes) -> StorageProfile:
        return replace(self, **changes)

    def seconds(self, nbytes: float, reads: float, work: float) -> float:
        """The cost model: ``bytes / bandwidth + reads * latency + work * decode_cost``."""
        return nbytes / self.bandwidth + reads * self.latency + work * self.decode_cost

    def describe(self) -> str:
        return (
            f"{self.name}: {self.bandwidth / 1e6:,.0f} MB/s, {self.latency * 1e3:g} ms/read, "
            f"{self.decode_cost * 1e6:g} us/MCU, coalesce gap {_fmt_bytes(self.coalesce_gap)}, "
            f"unit scale x{self.unit_scale:g}{', network' if self.network else ''}"
        )


PROFILES: Mapping[str, StorageProfile] = {
    "nvme": StorageProfile("nvme", bandwidth=2.5e9, latency=2e-5, coalesce_gap=COALESCE_GAP),
    "nfs": StorageProfile("nfs", bandwidth=6e8, latency=1.5e-3, coalesce_gap=256 * 1024, network=True),
    "s3": StorageProfile("s3", bandwidth=2.5e8, latency=3e-2, coalesce_gap=1024 * 1024, network=True),
}


def _mount_table(text: str) -> list[tuple[str, str, str]]:
    """``(mount point, filesystem type, source)`` of every line of a ``/proc/mounts`` text (octal escapes undone)."""
    rows = []
    for line in text.splitlines():
        parts = line.split()
        if len(parts) >= 3:
            unescape = lambda s: re.sub(r"\\([0-7]{3})", lambda m: chr(int(m.group(1), 8)), s)  # noqa: E731
            rows.append((unescape(parts[1]), parts[2], unescape(parts[0])))
    return rows


def _mount_of(path: str, table: list[tuple[str, str, str]]) -> tuple[str, str, str] | None:
    """The mount holding ``path``: the longest mount point that is a prefix of it, the last one listed on ties."""
    best = None
    for mount in table:
        point = mount[0].rstrip("/") or "/"
        inside = point == "/" or path == point or path.startswith(point + "/")
        if inside and (best is None or len(point) >= len(best[0].rstrip("/") or "/")):
            best = mount
    return best


def detect_storage(path_or_url: str | os.PathLike | None = None, *, mounts: str | None = None) -> str:
    """``"s3"``, ``"nfs"`` or ``"nvme"`` for where ``path_or_url`` lives.

    A URL of an object store (``s3://``, ``gs://``, ``az://``, ``http(s)://``, ...) is ``"s3"``. A path is looked up
    in the Linux mount table: a shared cluster filesystem (NFS, Lustre, GPFS, Ceph, BeeGFS, CIFS, sshfs) is ``"nfs"``,
    an object-store FUSE mount is ``"s3"``, anything else (and any platform without ``/proc/mounts``) is ``"nvme"``.
    ``$SDS_STORAGE`` (``nvme`` | ``nfs`` | ``s3``) overrides the answer for local paths; ``mounts`` is the text of
    a mount table to use instead of ``/proc/mounts`` (for tests).
    """
    text = os.fspath(path_or_url) if path_or_url is not None else os.getcwd()
    scheme = urlparse(text).scheme.lower() if "://" in text else ""
    if scheme in OBJECT_SCHEMES:
        return "s3"
    if scheme and scheme != "file":
        raise ValueError(f"cannot tell what kind of storage {text!r} is; pass storage='nvme' | 'nfs' | 's3'")
    forced = os.environ.get(ENV_OVERRIDE, "").strip().lower()
    if forced:
        if forced not in STORAGES:
            raise ValueError(f"${ENV_OVERRIDE} must be one of {STORAGES}, got {forced!r}")
        return forced
    local = text[len("file://") :] if scheme == "file" else text
    resolved = os.path.realpath(os.path.expanduser(local))
    if mounts is None:
        try:
            with open(MOUNTS, encoding="utf-8", errors="replace") as f:
                mounts = f.read()
        except OSError:
            return "nvme"
    found = _mount_of(resolved, _mount_table(mounts))
    if found is None:
        return "nvme"
    _, fstype, source = found
    fstype = fstype.lower()
    if fstype in OBJECT_FUSE_FILESYSTEMS:
        return "s3"
    if fstype in SHARED_FILESYSTEMS or (fstype.startswith("fuse") and ":" in source and not source.startswith("/")):
        return "nfs"
    return "nvme"


def resolve_profile(storage: str | StorageProfile = "auto", path: str | os.PathLike | None = None) -> StorageProfile:
    """The :class:`StorageProfile` for ``storage``: ``"nvme"``, ``"nfs"`` or ``"s3"``, a profile itself, or ``"auto"``
    (detected from ``path``, default the processed-dataset cache directory)."""
    if isinstance(storage, StorageProfile):
        return storage
    if not isinstance(storage, str):
        raise TypeError(
            f"storage must be 'auto', {', '.join(map(repr, STORAGES))} or a StorageProfile, not {storage!r}"
        )
    name = storage.strip().lower()
    if name == "auto":
        if path is None:
            from ...core.utils import _default_processed_cache_dir

            path = _default_processed_cache_dir()
        name = detect_storage(path)
    if name not in PROFILES:
        raise ValueError(
            f"storage must be 'auto', {', '.join(map(repr, STORAGES))} or a StorageProfile, got {storage!r}"
        )
    return PROFILES[name]
