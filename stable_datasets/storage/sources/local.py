"""Byte ranges of local files, read with pread from a pool of threads (C loop: storage.sources.preads)."""

from __future__ import annotations

import errno
import mmap
import os
import threading
from collections import OrderedDict
from collections.abc import Sequence

import numpy as np

from .ranges import as_ranges, coalesce


MAX_OPEN_FILES = 256


def default_max_open_files() -> int:
    """A quarter of the process's soft ``RLIMIT_NOFILE`` (the rest is for Lance, sockets, pipes and the other sources
    of the same process), within [8, 256]."""
    try:
        import resource

        soft = resource.getrlimit(resource.RLIMIT_NOFILE)[0]
    except (ImportError, OSError, ValueError):
        return MAX_OPEN_FILES
    return MAX_OPEN_FILES if soft == resource.RLIM_INFINITY else max(8, min(MAX_OPEN_FILES, soft // 4))


class LocalSource:
    """A ByteSource over local (or NFS-mounted) files.

    Each process opens its own descriptors on first use, so a source survives fork and pickling into DataLoader
    workers. At most ``max_open_files`` descriptors are open at once (default: :func:`default_max_open_files`): the
    least recently used are closed to open others, so thousands of fragments or packs read by 64 worker processes
    never exhaust ``RLIMIT_NOFILE``. A single call spanning more files than the cap reads them in groups of at most
    the cap. ``direct=True`` opens the files O_DIRECT: byte-exact reads that bypass the page cache on NFS (local
    filesystems need aligned O_DIRECT reads, which this does not do).

    Calls are serialized by a lock (a descriptor must not be closed under a pread in another thread); each call's
    preads still run in parallel on ``threads`` threads.
    """

    def __init__(
        self,
        files: Sequence[str | os.PathLike],
        *,
        threads: int = 16,
        direct: bool = False,
        max_open_files: int | None = None,
    ):
        self.files = [os.fspath(f) for f in files]
        self.threads = int(threads)
        self.direct = bool(direct)
        if max_open_files is not None and int(max_open_files) < 1:
            raise ValueError(f"max_open_files must be at least 1, got {max_open_files}")
        self._max_open_files = None if max_open_files is None else int(max_open_files)
        self._lock = threading.RLock()
        self._pid = None
        self._cache: OrderedDict[int, int] = OrderedDict()  # file id -> descriptor, least recently used first
        self._preads = None
        self._buf = np.zeros(0, np.uint8)
        self._maps: OrderedDict[int, tuple[mmap.mmap, np.ndarray]] = OrderedDict()  # file id -> (map, its bytes)
        self._maps_pid = None

    @property
    def max_open_files(self) -> int:
        return self._max_open_files or default_max_open_files()

    @property
    def open_files(self) -> int:
        """Descriptors this process holds open for the source right now."""
        return len(self._cache) if self._pid == os.getpid() else 0

    def __getstate__(self):
        return {
            "files": self.files,
            "threads": self.threads,
            "direct": self.direct,
            "max_open_files": self._max_open_files,
        }

    def __setstate__(self, state):
        self.__init__(**state)

    def _start(self):
        if self._pid != os.getpid():
            from .preads import PreadMany

            for fd in self._cache.values():  # inherited through fork: this process's copies, not the parent's
                os.close(fd)
            self._cache.clear()
            self._preads = PreadMany(self.threads)
            self._pid = os.getpid()

    def _open_group(self, fids: np.ndarray) -> np.ndarray:
        """Descriptors of ``fids`` (at most ``max_open_files`` distinct), opening those not cached and closing the least
        recently used descriptors of other files to stay under the cap."""
        flags = os.O_RDONLY | (os.O_DIRECT if self.direct else 0)
        cache, cap = self._cache, self.max_open_files
        keep = set(fids.tolist())
        out = []
        for f in fids.tolist():
            if f not in cache:
                while len(cache) >= cap:
                    self._evict(keep)
                while True:
                    try:
                        cache[f] = os.open(self.files[f], flags)
                        break
                    except OSError as e:
                        if e.errno not in (errno.EMFILE, errno.ENFILE) or not self._evict(keep, strict=False):
                            raise
            cache.move_to_end(f)
            out.append(cache[f])
        return np.array(out, np.int64)

    def _evict(self, keep: set[int], strict: bool = True) -> bool:
        victim = next((f for f in self._cache if f not in keep), None)
        if victim is None:
            if strict:
                raise RuntimeError("LocalSource LRU has nothing to evict")  # unreachable: groups are at most the cap
            return False
        os.close(self._cache.pop(victim))
        return True

    def close(self):
        with self._lock:
            if self._pid == os.getpid():
                for fd in self._cache.values():
                    os.close(fd)
            self._cache.clear()
            self._pid = self._preads = None
            self._maps.clear()
            self._maps_pid = None

    def __del__(self):
        try:
            self.close()
        except Exception:  # interpreter shutdown: modules may already be gone
            pass

    @property
    def max_mapped_files(self) -> int:
        """Files kept memory-mapped at once: half the descriptor cap, because a map holds a descriptor too."""
        return max(1, self.max_open_files // 2)

    def map_ranges(self, fid, offset, size) -> tuple[np.ndarray, list] | None:
        """Where each range lies in a read-only memory map of its file, so a reader can use the bytes in place instead of
        copying them: ``(address of each range's first byte, keepalive)``, or ``None`` when the files cannot be mapped
        (``direct=True``, a file shorter than a range, no ``mmap``): read them with :meth:`read_into` then.

        The maps are cached per process (at most :attr:`max_mapped_files`, least recently used dropped). ``keepalive``
        holds the maps the addresses point into: they stay valid exactly as long as the caller keeps that list, even
        if the cache has dropped them since, and are unmapped when it is released."""
        if self.direct:
            return None
        fid, offset, size = as_ranges(fid, offset, size)
        if not len(fid):
            return np.zeros(0, np.int64), []
        with self._lock:
            if self._maps_pid != os.getpid():  # inherited through fork: map afresh in this process
                self._maps.clear()
                self._maps_pid = os.getpid()
            files = np.unique(fid)
            if len(files) > self.max_mapped_files:
                return None
            base = np.zeros(len(files), np.int64)
            keep = []
            for k, f in enumerate(files.tolist()):
                hit = self._maps.get(f)
                if hit is None:
                    try:
                        fd = os.open(self.files[f], os.O_RDONLY)
                        try:
                            m = mmap.mmap(fd, 0, access=mmap.ACCESS_READ)
                        finally:
                            os.close(fd)
                    except (OSError, ValueError):
                        return None
                    hit = self._maps[f] = (m, np.frombuffer(m, np.uint8))
                    while len(self._maps) > self.max_mapped_files:
                        self._maps.popitem(last=False)
                self._maps.move_to_end(f)
                m, view = hit
                if int((offset + size)[fid == f].max()) > len(view):
                    return None
                base[k] = view.ctypes.data
                keep.append(hit)
        which = np.searchsorted(files, fid)
        addr = base[which] + offset
        if hasattr(mmap, "MADV_WILLNEED"):  # a cold page cache reads exactly these ranges, ahead of the first touch
            page = mmap.PAGESIZE
            for k, o, n in zip(which.tolist(), offset.tolist(), size.tolist()):
                m, start = keep[k][0], o - o % page
                try:
                    m.madvise(mmap.MADV_WILLNEED, start, min(o + n - start, len(m) - start))
                except (OSError, ValueError):
                    break
        return addr, keep

    def read_into(self, fid, offset, size, buf: np.ndarray, dst) -> None:
        """``buf[dst[i] : dst[i] + size[i]]`` = bytes ``[offset[i], offset[i] + size[i])`` of ``files[fid[i]]``:
        one pread per range, placed where the caller says."""
        fid, offset, size = as_ranges(fid, offset, size)
        dst = np.ascontiguousarray(dst, np.int64).reshape(-1)
        if len(dst) != len(fid):
            raise ValueError("read_into needs one destination per range")
        if not len(fid):
            return
        if dst.min() < 0 or int((dst + size).max()) > len(buf):
            raise ValueError("a range falls outside the buffer")
        with self._lock:
            self._start()
            files = np.unique(fid)
            cap = self.max_open_files
            for lo in range(0, len(files), cap):
                group = files[lo : lo + cap]
                sel = slice(None) if len(files) <= cap else np.isin(fid, group)
                fds = self._open_group(group)
                self._preads(fds[np.searchsorted(group, fid[sel])], offset[sel], dst[sel], size[sel], buf)

    def read_ranges(self, fid, offset, size, *, gap: int = 0) -> tuple[np.ndarray, np.ndarray]:
        """The ranges' bytes in one buffer, and where each range starts in it.

        Ranges of one file that lie at most ``gap`` bytes apart are read together (coalesce). The buffer is
        reused by the next call, so copy what must outlive it.
        """
        fid, offset, size = as_ranges(fid, offset, size)
        c = coalesce(fid, offset, size, gap)
        at = np.concatenate(([0], np.cumsum(c.size)))
        if len(self._buf) < at[-1]:
            self._buf = np.empty(int(at[-1]), np.uint8)
        self.read_into(c.fid, c.offset, c.size, self._buf, at[:-1])
        return self._buf[: at[-1]], at[c.read] + c.delta
