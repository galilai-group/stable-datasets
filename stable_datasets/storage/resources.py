"""What a long job may take of a node: CPUs within the container's quota, free memory and shared memory, and the
priority it runs at. The container's limits (cgroup v1 or v2) count, not the machine's.
"""

import os
import shutil
import subprocess

from ..core._native import usable_cpus


GB = 1e9
SPARE_CPUS = 2  # never handed to a job, whatever it asks: a node whose job keeps every CPU busy can stop responding


def job_cpus(want=1.0):
    """CPUs a job may keep busy: ``want`` (a fraction of the CPUs the container may use, or a count), leaving
    SPARE_CPUS of them free (at least one for the job)."""
    n = usable_cpus()
    count = want * n if isinstance(want, float) and want <= 1 else min(want, n)
    return max(1, min(int(count), n - SPARE_CPUS))


def gb(n):
    return f"{n / GB:.1f} GB"


# ---------------------------------------------------------------------------------------------------------------
# what the node has
# ---------------------------------------------------------------------------------------------------------------
def _int(path):
    try:
        v = open(path).read().strip()
    except OSError:
        return None
    return None if v in ("max", "") else int(v)


def _stat(path, key):
    try:
        for line in open(path):
            k, v = line.split()[:2]
            if k == key:
                return int(v)
    except OSError:
        pass
    return 0


def memory_available():
    """Bytes this process can still allocate without swapping or the OOM killer: the machine's available memory
    (free + reclaimable page cache), capped by the container's limit minus its usage (page cache it could drop
    not counted as used). Shared memory (/dev/shm) counts as used here."""
    if os.path.exists("/proc/meminfo"):
        avail = _stat("/proc/meminfo", "MemAvailable:") * 1024
    else:  # macOS: free, inactive and purgeable pages
        try:
            vm = subprocess.run(["vm_stat"], capture_output=True, text=True).stdout
            page = int(vm.split("page size of ")[1].split()[0])
            pages = {
                k.strip(): int(v.strip().rstrip("."))
                for k, v in (line.split(":") for line in vm.splitlines()[1:] if ":" in line)
            }
            avail = page * sum(
                pages.get(k, 0) for k in ("Pages free", "Pages inactive", "Pages speculative", "Pages purgeable")
            )
        except (OSError, IndexError, ValueError):
            avail = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") // 2
    for limit, usage, stat, inactive in (
        (
            "/sys/fs/cgroup/memory.max",
            "/sys/fs/cgroup/memory.current",
            "/sys/fs/cgroup/memory.stat",
            "inactive_file",
        ),  # cgroup v2
        (
            "/sys/fs/cgroup/memory/memory.limit_in_bytes",
            "/sys/fs/cgroup/memory/memory.usage_in_bytes",
            "/sys/fs/cgroup/memory/memory.stat",
            "total_inactive_file",
        ),
    ):  # cgroup v1
        lim = _int(limit)
        if lim is None or lim >= 1 << 60:  # v1 writes "no limit" as ~2^63
            continue
        used = (_int(usage) or 0) - _stat(stat, inactive)
        avail = min(avail, max(0, lim - used))
        break
    return avail


def shm_free(path: str = "/dev/shm") -> int | None:
    """Free bytes in /dev/shm (``statvfs``), where torch's shared tensors and the frame index live on Linux (containers
    often mount only 64 MB there); ``None`` where it is not a shared-memory mount (macOS, Windows)."""
    try:
        st = os.statvfs(path)
    except (AttributeError, OSError):
        return None
    return st.f_bavail * st.f_frsize


def limit_malloc_arenas(n=2):
    """Cap glibc's malloc arenas (its default: up to 8 per CPU, one claimed by each new thread) for this process's
    threads from now on. Freed memory stays in each arena, so a build's 18 threads each kept up to ~0.2 GB of
    batch-sized buffers: with --memory 4GB peak memory was 7.0 GB, 5.3 GB with 2 arenas (and 6% faster). Call
    it before starting threads. MALLOC_ARENA_MAX in the environment wins; no-op without glibc."""
    if os.environ.get("MALLOC_ARENA_MAX"):
        return
    try:
        import ctypes

        ctypes.CDLL("libc.so.6").mallopt(-8, n)  # M_ARENA_MAX
    except (OSError, AttributeError):
        pass


def lower_priority(nice=10):
    """Run below interactive work (CPU and, on Linux, I/O priority), so a long batch job keeps the node usable;
    it still gets every idle cycle. Call it before starting threads: Linux keeps both per thread, and new threads
    inherit their creator's."""
    if nice:
        os.nice(nice)
        if shutil.which("ionice"):
            subprocess.run(["ionice", "-c2", "-n7", "-p", str(os.getpid())], capture_output=True)
