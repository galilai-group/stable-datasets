"""``CachedSource``: a node-wide, crash-safe block cache in front of any ``ByteSource``.

    remote = ObjectSource(["s3://bucket/pack.bin"])
    source = CachedSource(remote, "/nvme/sds-cache", cache_limit="500GB")          # auto block_size (<= 4 MiB), shared by every process
    buf, start = source.read_ranges(fid, offset, size)                              # same contract as the upstream

Reads of the same bytes are served from local disk after the first time, by every process of the node (DataLoader
workers, ranks) through one cache directory: no ``/dev/shm`` segments, no daemon, no state in memory shared between
processes. Two modes:

* ``mode="block"`` (default). The unit is a block of ``block_size`` bytes (auto-sized power-of-two up to 4 MiB so at
  least 128 blocks fit within ``cache_limit``) of a file, keyed by ``(file, block index)``. A read fetches only the
  blocks its ranges touch, then serves them from disk. With ``eviction="auto"`` (default), sparse misses that thrash a
  bounded cache bypass block fills and read exact ranges upstream to avoid read amplification.
* ``mode="fragment"``: the unit is a whole file (a Lance fragment, a pack). A read of a file that is not local yet is
  served straight from the upstream, so training never waits for a download, while a background thread copies the whole
  file; once it is local every later read is a hit. Use it for progressive warm-up of 50 GB-1 TB datasets with
  ``prefetch``, and with a locality-aware order (``shuffle="windowed"``) that reads each shard in turn.

Every block is a file ``<dir>/<file key>/<block>.blk`` with one of three states, kept on the cache's own file system:

    REMOTE   no ``.blk`` file
    FILLING  a ``<block>.filling`` file whose ``flock`` is held by the process downloading it
    LOCAL    ``<block>.blk`` (written to a ``.tmp`` file and renamed into place, so it is whole or absent)

* **Downloads happen outside every metadata lock.** A reader that misses takes the block's own ``flock`` (without
  waiting), downloads, renames; a reader that finds the lock held waits for the ``.blk`` to appear, so a block is
  fetched once however many threads and processes want it. No reader holds one lock while waiting for another, so there
  is no deadlock; the kernel drops a ``flock`` when its holder dies, so a ``SIGKILL`` mid-download never wedges a block.
* **One short critical section** (a ``flock`` on ``<dir>/.lock``, held for a rename, never for a download or a read)
  keeps the byte count (``<dir>/.usage``) and, when the budget is full, evicts the least recently *used* blocks (hits
  refresh a block's mtime at most every ``touch_interval`` seconds). ``.blk`` files never exceed ``cache_limit``.
* **Startup rebuilds from disk.** The first process on a node after every other has exited scans the directory, counts
  the live blocks, and deletes the ``.tmp`` / ``.filling`` leftovers of killed processes (other processes skip it);
  a stale lock found later is simply taken over.
* **Owned data only.** ``cache_dir`` must be empty, new, or already a cache (it holds a ``.sds-block-cache`` marker);
  it may not contain a file of the upstream (a local dataset), and only files this class wrote (named ``<n>.blk`` or
  ``full.blk`` inside a directory with its own ``meta.json``) are ever evicted: pointing a cache at a dataset
  directory is refused before anything is written, so eviction can never delete the only copy of data.

Counters are per process (``stats()``, a :class:`~stable_datasets.storage.sources.stats.CacheStats`); ``usage()`` reads the
node-wide size. The source pickles as its arguments and reopens in each process.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import shutil
import threading
import time
import uuid
import weakref
from collections import OrderedDict
from collections.abc import Iterable, Sequence
from concurrent.futures import Future, ThreadPoolExecutor, wait

import numpy as np

from ...core.fallbacks import warn_once
from ._util import MiB, fmt_bytes, forget_runtime_after_fork
from .ranges import as_ranges, coalesce
from .stats import CacheStats


MARKER = ".sds-block-cache"
FORMAT = 1
MIN_BLOCK_SIZE = 4096
DEFAULT_BLOCK_SIZE = 4 * MiB
MIN_CACHE_BLOCKS = 128
READ_THROUGH_GAP = 16 * 1024
EVICTION_POLICIES = ("auto", "lru", "pin")
_MAX_GHOST_KEYS = 65_536
OWNER = "stable_datasets.CachedSource"
FULL = -1  # the unit index of a whole file (fragment mode)

_UNITS = {"": 1, "B": 1, "KB": 10**3, "MB": 10**6, "GB": 10**9, "TB": 10**12, "KIB": 1 << 10, "MIB": MiB}
_UNITS |= {"GIB": 1 << 30, "TIB": 1 << 40, "K": 1 << 10, "M": MiB, "G": 1 << 30, "T": 1 << 40}


def default_block_size(cache_limit: int) -> int:
    """Power-of-two block size in ``[MIN_BLOCK_SIZE, DEFAULT_BLOCK_SIZE]`` that keeps at least
    ``MIN_CACHE_BLOCKS`` blocks in the cache so a bounded cache holds a working set instead of thrashing."""
    target = min(DEFAULT_BLOCK_SIZE, max(MIN_BLOCK_SIZE, int(cache_limit) // MIN_CACHE_BLOCKS))
    return 1 << (target.bit_length() - 1)


def parse_bytes(value: int | float | str) -> int:
    """``"500GB"``, ``"64 GiB"``, ``1e9`` or ``1_000_000`` as a number of bytes (``K``/``M``/``G``/``T`` alone are
    powers of 1024; ``KB``/``MB``/``GB``/``TB`` powers of 1000)."""
    if isinstance(value, str):
        text = value.strip().upper().replace(" ", "")
        digits = text.rstrip("ABGIKMT")
        unit = text[len(digits) :]
        try:
            return int(float(digits) * _UNITS[unit])
        except (KeyError, ValueError):
            raise ValueError(f"cannot read {value!r} as a number of bytes (try '500GB' or '64GiB')") from None
    return int(value)


def _atomic_write(path: str, data: bytes) -> None:
    tmp = f"{path}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp"
    with open(tmp, "wb") as f:
        f.write(data)
    os.replace(tmp, path)


def _unlink(path: str) -> bool:
    try:
        os.unlink(path)
        return True
    except FileNotFoundError:
        return False


class _Counters:
    FIELDS = (
        "hits",
        "misses",
        "coalesced",
        "fills",
        "requested_bytes",
        "cached_bytes",
        "upstream_bytes",
        "passthrough_bytes",
        "evictions",
        "evicted_bytes",
        "fill_seconds",
        "prefetch_blocks",
    )

    def __init__(self):
        self.lock = threading.Lock()
        self.reset()

    def reset(self):
        with self.lock:
            for name in self.FIELDS:
                setattr(self, name, 0.0 if name == "fill_seconds" else 0)

    def add(self, **kw):
        with self.lock:
            for k, v in kw.items():
                setattr(self, k, getattr(self, k) + v)

    def values(self) -> dict:
        with self.lock:
            return {name: getattr(self, name) for name in self.FIELDS}


class _ThrashGuard:
    """Detects when LRU eviction is causing net read amplification (re-fetching recently evicted blocks with sparse
    reads) and temporarily switches misses to exact range read-through, re-probing periodically if locality returns."""

    def __init__(self, cache_limit: int):
        self.cache_limit = max(1, int(cache_limit))
        self.lock = threading.Lock()
        self.ghost: OrderedDict[str, None] = OrderedDict()
        self.bypass = False
        self.ema_fill = 0.0
        self.ema_useful = 0.0
        self.ghost_hits = 0
        self.bypass_bytes = 0

    def record_evicted(self, paths: Iterable[str]) -> None:
        with self.lock:
            for path in paths:
                self.ghost[path] = None
                self.ghost.move_to_end(path)
            while len(self.ghost) > _MAX_GHOST_KEYS:
                self.ghost.popitem(last=False)

    def observe_admit(self, missing_paths: Iterable[str], fill_bytes: int, useful_bytes: int) -> bool:
        """Record an admitting read. Returns True when this read tripped into bypass mode."""
        with self.lock:
            hits = 0
            for p in missing_paths:
                if p in self.ghost:
                    hits += 1
            step = max(fill_bytes, useful_bytes)
            if step > 0:
                decay = 0.5 ** (step / self.cache_limit)
                self.ema_fill = self.ema_fill * decay + fill_bytes
                self.ema_useful = self.ema_useful * decay + useful_bytes
                if hits:
                    self.ghost_hits += hits
                elif self.ema_fill <= 1.5 * max(self.ema_useful, 1.0):
                    self.ghost_hits = 0
            if not self.bypass and self.ghost_hits >= 4 and self.ema_fill > 2.0 * max(self.ema_useful, 1.0):
                self.bypass = True
                self.bypass_bytes = 0
                return True
            return False

    def should_bypass(self, miss_useful: int, miss_block_bytes: int) -> bool:
        with self.lock:
            if not self.bypass:
                return False
            # Dense reads (e.g. sequential whole-block workload) or periodic re-probe resume admission.
            if miss_block_bytes > 0 and miss_useful * 2 >= miss_block_bytes:
                self._resume_locked()
                return False
            if self.bypass_bytes >= 4 * self.cache_limit:
                self._resume_locked()
                return False
            return True

    def record_bypass(self, nbytes: int) -> None:
        with self.lock:
            self.bypass_bytes += int(nbytes)

    def _resume_locked(self) -> None:
        self.bypass = False
        self.ghost.clear()
        self.ghost_hits = 0
        self.ema_fill = 0.0
        self.ema_useful = 0.0
        self.bypass_bytes = 0


_instances: weakref.WeakSet[CachedSource] = weakref.WeakSet()


forget_runtime_after_fork(_instances)


class CachedSource:
    """A ByteSource that keeps what it reads from ``upstream`` in a directory shared by every process of the node.

    Args:
        upstream: any ByteSource (``ObjectSource``, ``LocalSource`` on NFS, ...); its ``files`` are this source's.
        cache_dir: where blocks live: node-local NVMe, or ``/dev/shm`` (a RAM-sized cache). Default
            ``$SDS_BLOCK_CACHE_DIR`` or ``~/.cache/stable_datasets/blocks``. Must be empty, new, or a cache made by this
            class, and must not hold the upstream's files (a ``ValueError`` otherwise; see the module docstring).
        cache_limit: bytes the ``.blk`` files may take (``int`` or ``"500GB"``); least recently used blocks are evicted to
            stay within it. Default: 80% of the free space of the file system (for ``/dev/shm``, of its free memory).
            In-flight downloads add at most one block (or fragment) per downloading thread on top.
        mode: ``"block"`` or ``"fragment"`` (see the module docstring).
        block_size: bytes per block in block mode (``int`` or ``"4MB"``; at least 4096). Default ``None`` picks a
            power-of-two size up to 4 MiB that fits at least 64 blocks in ``cache_limit`` so bounded caches do not
            thrash on oversized blocks.
        eviction: how misses behave once ``cache_limit`` is full (block mode):
            ``"auto"`` (default) uses LRU while blocks earn their keep and falls back to exact range read-through if
            evictions cause net read amplification; ``"lru"`` always caches and evicts LRU blocks; ``"pin"`` fills up to
            ``cache_limit`` without evicting and serves further misses by exact range read-through.
        warm_blocking: fragment mode: wait for a file to be copied before serving its first read from the cache, instead
            of reading the upstream meanwhile.
        prefetch_batches: batches to prefetch ahead (0: none); ``prefetch_bytes``: bytes
            scheduled and not yet local at once; ``prefetch_threads``: background fetch threads per process.
        touch_interval: seconds between recency updates of one hot block (0: every hit; tests of LRU order use 0).
        wait_timeout: seconds a read waits for a block another process is downloading before it reads the upstream itself.
        file_sizes: the files' sizes if the caller knows them (saves the ``HEAD`` per object and process that reads an
            object's size and version; the cache is then keyed by size alone, so an object overwritten with a file of the
            same size is not detected).
        rebuild: ``None``: rebuild from disk when no other process uses the cache (the default); ``True``: always;
            ``False``: never (also what an unpickled source does not skip: it uses ``None``).
    """

    def __init__(
        self,
        upstream,
        cache_dir: str | os.PathLike | None = None,
        *,
        cache_limit: int | str | None = None,
        mode: str = "block",
        block_size: int | str | None = None,
        eviction: str = "auto",
        warm_blocking: bool = False,
        prefetch_batches: int = 2,
        prefetch_bytes: int = 256 * MiB,
        prefetch_threads: int = 4,
        touch_interval: float = 0.5,
        wait_timeout: float = 600.0,
        file_sizes: Sequence[int] | None = None,
        rebuild: bool | None = None,
    ):
        if mode not in ("block", "fragment"):
            raise ValueError(f"mode must be 'block' or 'fragment', got {mode!r}")
        if eviction not in EVICTION_POLICIES:
            raise ValueError(f"eviction must be one of {EVICTION_POLICIES}, got {eviction!r}")
        for name, value in (("prefetch_batches", prefetch_batches), ("prefetch_bytes", prefetch_bytes)):
            if int(value) < 0:
                raise ValueError(f"{name} must be >= 0, got {value}")
        if int(prefetch_threads) < 1:
            raise ValueError(f"prefetch_threads must be at least 1, got {prefetch_threads}")
        self.upstream = upstream
        self.files = list(upstream.files)
        self.mode = mode
        self.eviction = eviction
        self.warm_blocking = bool(warm_blocking)
        self.prefetch_batches, self.prefetch_bytes = int(prefetch_batches), int(prefetch_bytes)
        self.prefetch_threads = int(prefetch_threads)
        self.touch_interval = float(touch_interval)
        self.wait_timeout = float(wait_timeout)
        self._file_sizes = None if file_sizes is None else [int(s) for s in file_sizes]
        if self._file_sizes is not None and len(self._file_sizes) != len(self.files):
            raise ValueError("file_sizes needs one size per file")
        root = (
            cache_dir or os.environ.get("SDS_BLOCK_CACHE_DIR") or os.path.expanduser("~/.cache/stable_datasets/blocks")
        )
        self.cache_dir = os.path.abspath(os.fspath(root))
        self._counters = _Counters()
        self._rebuild_arg = rebuild
        self._init_runtime_state()
        self._claim_directory()
        self.cache_limit = self._resolve_limit(cache_limit)
        if block_size is None:
            resolved_block = default_block_size(self.cache_limit)
        else:
            resolved_block = parse_bytes(block_size)
            if resolved_block < MIN_BLOCK_SIZE:
                raise ValueError(f"block_size must be at least {MIN_BLOCK_SIZE} bytes, got {block_size}")
        self.block_size = resolved_block
        if self.cache_limit < self.unit_size:
            raise ValueError(
                f"cache_limit {fmt_bytes(self.cache_limit)} cannot hold one {'block' if mode == 'block' else 'fragment'} "
                f"({fmt_bytes(self.unit_size)})"
            )
        self._thrash = _ThrashGuard(self.cache_limit)
        self.rebuild_report: dict[str, int] | None = None
        self._open_live_lock()
        _instances.add(self)

    # ---- construction ------------------------------------------------------------------------------------------

    @property
    def unit_size(self) -> int:
        """Bytes of one cached unit: the block size (a fragment is as large as its file; this is the minimum)."""
        return self.block_size

    def _init_runtime_state(self) -> None:
        self._pid = os.getpid()
        self._sizes: dict[int, int] = {}
        self._dirs: dict[int, str] = {}
        self._touched: dict[str, float] = {}
        self._state_lock = threading.Lock()
        self._upstream_lock = threading.Lock()
        self._executor: ThreadPoolExecutor | None = None
        self._pending: dict[tuple[int, int], Future] = {}
        self._pending_bytes = 0
        self._live_fd: int | None = None
        self._ident_cache: dict[int, str] = {}
        self._origin_cache: dict[int, tuple[int | None, str]] = {}

    def _forget_runtime(self) -> None:
        """In a forked child: the parent's threads, pending work and counters do not exist here."""
        self._counters = _Counters()
        fd = self._live_fd
        self._init_runtime_state()
        self._thrash = _ThrashGuard(self.cache_limit)
        self._live_fd = fd  # the same open file description: the node's "a process uses this cache" lock stays held

    def _claim_directory(self) -> None:
        """Create the cache directory, or accept an existing cache, and refuse anything that could hold user data."""
        root = os.path.realpath(self.cache_dir)
        for f in self.files:
            if self._is_local_path(f) and os.path.exists(f):
                path = os.path.realpath(f)
                if path == root or path.startswith(root + os.sep):
                    raise ValueError(
                        f"cache_dir {self.cache_dir!r} contains the dataset file {f!r}: a cache evicts files to stay "
                        "in budget, and this directory holds data that may exist nowhere else. Use another directory"
                    )
        prefix = getattr(getattr(self.upstream, "_store_arg", None), "prefix", None)
        if prefix:
            store_root = os.path.realpath(str(prefix))
            if store_root == root or store_root.startswith(root + os.sep) or root.startswith(store_root + os.sep):
                raise ValueError(
                    f"cache_dir {self.cache_dir!r} overlaps the object store directory {str(prefix)!r}: use a separate "
                    "directory for the cache"
                )
        marker = os.path.join(root, MARKER)
        if os.path.isdir(root) and os.listdir(root) and not os.path.exists(marker):
            raise ValueError(
                f"cache_dir {self.cache_dir!r} is not empty and was not made by CachedSource (no {MARKER} marker): "
                "it may hold user data, and a cache deletes files to stay in budget. Use an empty or new directory"
            )
        os.makedirs(root, exist_ok=True)
        self.cache_dir = root
        if os.path.exists(marker):
            try:
                with open(marker) as f:
                    meta = json.load(f)
            except (OSError, ValueError):
                meta = {}
            if meta.get("owner") != OWNER or meta.get("format") != FORMAT:
                raise ValueError(f"{marker} is not a version {FORMAT} CachedSource marker; not using {root!r}")
        else:
            _atomic_write(marker, json.dumps({"owner": OWNER, "format": FORMAT, "evictable": True}).encode())

    def _resolve_limit(self, cache_limit) -> int:
        if cache_limit is not None:
            limit = parse_bytes(cache_limit)
            if limit <= 0:
                raise ValueError(f"cache_limit must be positive, got {cache_limit!r}")
            return limit
        return int(0.8 * (shutil.disk_usage(self.cache_dir).free + self.usage()))

    def _open_live_lock(self) -> None:
        """Hold a shared lock for as long as this process uses the cache. A process that finds it free knows every
        other user is gone (cleanly or not) and rebuilds the state from disk."""
        fd = os.open(os.path.join(self.cache_dir, ".live"), os.O_CREAT | os.O_RDWR, 0o644)
        alone = False
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            alone = True
        except BlockingIOError:
            pass
        want = self._rebuild_arg
        if want or (want is None and alone):
            self.rebuild()
        fcntl.flock(fd, fcntl.LOCK_SH)
        self._live_fd = fd

    def __getstate__(self):
        return {
            "upstream": self.upstream,
            "cache_dir": self.cache_dir,
            "cache_limit": self.cache_limit,
            "mode": self.mode,
            "block_size": self.block_size,
            "eviction": self.eviction,
            "warm_blocking": self.warm_blocking,
            "prefetch_batches": self.prefetch_batches,
            "prefetch_bytes": self.prefetch_bytes,
            "prefetch_threads": self.prefetch_threads,
            "touch_interval": self.touch_interval,
            "wait_timeout": self.wait_timeout,
            "file_sizes": self._file_sizes,
            "rebuild": None,
        }

    def __setstate__(self, state):
        self.__init__(**state)

    def close(self) -> None:
        """Stop the background threads and let go of the cache (a later read reopens it). Blocks stay on disk."""
        executor, self._executor = self._executor, None
        if executor is not None:
            executor.shutdown(wait=True, cancel_futures=True)
        fd, self._live_fd = self._live_fd, None
        if fd is not None:
            try:
                os.close(fd)
            except OSError:
                pass

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    # ---- on-disk layout ----------------------------------------------------------------------------------------

    def _is_local_path(self, f: str) -> bool:
        """Whether ``f`` names a file on this machine: a path of an upstream with no object store (a key of a store is a
        name inside that store, whatever a file of the same name in the working directory is)."""
        return "://" not in f and getattr(self.upstream, "_store_arg", None) is None

    def _ident(self, fid: int) -> str:
        ident = self._ident_cache.get(fid)
        if ident is None:
            f = self.files[fid]
            if self._is_local_path(f) and os.path.exists(f):
                ident = os.path.realpath(f)
            else:
                store = getattr(self.upstream, "_store_arg", None)  # keys of different stores are different files
                ident = f if store is None else f"{store}|{f}"
            self._ident_cache[fid] = ident
        return ident

    def _origin(self, fid: int) -> tuple[int | None, str]:
        """``(size, version)`` of the origin file, read once per process: a local file's ``(size, mtime_ns)``, an object's
        size and ETag / modification time from one ``HEAD``. The version is part of the cache key, so overwriting a file
        starts a fresh entry instead of serving the old bytes (or the old size). ``file_sizes`` stand in for the
        ``HEAD`` of an object store, which then versions by size alone. When the ``HEAD`` fails (origin unreachable) and
        the cache already holds a version of the file, that version is served, with one warning."""
        got = self._origin_cache.get(fid)
        if got is not None:
            return got
        f = self.files[fid]
        got = (None, "")
        if self._is_local_path(f):
            try:
                st = os.stat(f)
                got = (st.st_size, f"{st.st_size}:{st.st_mtime_ns}")
            except OSError:
                pass
        elif self._file_sizes is not None:
            got = (self._file_sizes[fid], f"{self._file_sizes[fid]}")
        else:
            ask = getattr(self.upstream, "file_version", None)
            if callable(ask):
                try:
                    size, version = ask(fid)
                    got = (int(size), version)
                except Exception as e:
                    got = self._recorded_origin(fid)
                    if got is None:
                        raise
                    warn_once(
                        f"cached-source:origin-unreachable:{self._ident(fid)}",
                        f"cannot reach {f!r} to check its version ({type(e).__name__}: {e}); serving the copy in the cache",
                    )
        self._origin_cache[fid] = got
        return got

    def _recorded_origin(self, fid: int) -> tuple[int, str] | None:
        """``(size, version)`` of the newest cached version of ``files[fid]``, or None when the cache has none."""
        ident, unit = self._ident(fid), (self.block_size if self.mode == "block" else "full")
        best = None
        try:
            entries = list(os.scandir(self.cache_dir))
        except OSError:
            return None
        for entry in entries:
            meta = os.path.join(entry.path, "meta.json")
            try:
                with open(meta) as f:
                    body = json.load(f)
                if body.get("file") != ident or body.get("unit") != unit or "version" not in body:
                    continue
                stamp = body.get("created_ns", os.stat(meta).st_mtime_ns)
                if best is None or stamp > best[0]:
                    best = (stamp, int(body["size"]), body["version"])
            except (OSError, ValueError, KeyError, TypeError):
                continue
        return None if best is None else (best[1], best[2])

    def _dir_key(self, fid: int) -> str:
        unit = self.block_size if self.mode == "block" else "full"
        return hashlib.sha1(f"{self._ident(fid)}\0{unit}\0{self._origin(fid)[1]}".encode()).hexdigest()[:20]

    def _file_dir(self, fid: int) -> str:
        """The directory of a file's units (made, with its ``meta.json``, on first use). Named by the file's identity and
        the unit, so runs that number files differently (or use another block size) never read each other's blocks."""
        d = self._dirs.get(fid)
        if d is not None:
            return d
        unit = self.block_size if self.mode == "block" else "full"
        d = os.path.join(self.cache_dir, self._dir_key(fid))
        meta = os.path.join(d, "meta.json")
        if not os.path.exists(meta):
            size = self.file_size(fid)
            os.makedirs(d, exist_ok=True)
            body = {
                "owner": OWNER,
                "file": self._ident(fid),
                "size": size,
                "unit": unit,
                "version": self._origin(fid)[1],
                "created_ns": time.time_ns(),
                "evictable": True,
            }
            _atomic_write(meta, json.dumps(body).encode())
        self._dirs[fid] = d
        return d

    def _size_from_meta(self, fid: int) -> int | None:
        try:
            with open(os.path.join(self.cache_dir, self._dir_key(fid), "meta.json")) as f:
                return int(json.load(f)["size"])
        except (OSError, ValueError, KeyError):
            return None

    def file_size(self, fid: int) -> int:
        """Size in bytes of ``files[fid]``: given, remembered by the cache, or asked of the upstream once."""
        size = self._sizes.get(fid)
        if size is not None:
            return size
        if self._file_sizes is not None:
            size = self._file_sizes[fid]
        else:
            size = self._origin(fid)[0]
        if size is None:
            size = self._size_from_meta(fid)
        if size is None:
            ask = getattr(self.upstream, "file_size", None)
            size = int(ask(fid)) if callable(ask) else os.path.getsize(self.files[fid])
        self._sizes[fid] = size
        return size

    @staticmethod
    def _name(idx: int) -> str:
        return "full" if idx == FULL else str(idx)

    def _blk(self, fid: int, idx: int) -> str:
        return os.path.join(self._file_dir(fid), f"{self._name(idx)}.blk")

    def _extent(self, fid: int, idx: int) -> tuple[int, int]:
        """``(offset, length)`` of a unit in its file."""
        size = self.file_size(fid)
        if idx == FULL:
            return 0, size
        start = idx * self.block_size
        return start, max(0, min(self.block_size, size - start))

    # ---- locks -------------------------------------------------------------------------------------------------

    def _meta_lock(self):
        return _FileLock(os.path.join(self.cache_dir, ".lock"))

    def _try_claim(self, fid: int, idx: int) -> int | None:
        """The ``flock`` of a unit's ``.filling`` file, or ``None`` when another thread or process holds it (it is
        downloading the unit). The file is checked to be the one on disk, as a holder deletes it when it is done."""
        path = os.path.join(self._file_dir(fid), f"{self._name(idx)}.filling")
        while True:
            fd = os.open(path, os.O_CREAT | os.O_RDWR, 0o644)
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                os.close(fd)
                return None
            try:
                same = os.fstat(fd).st_ino == os.stat(path).st_ino
            except FileNotFoundError:
                same = False
            if same:
                return fd
            os.close(fd)

    def _release(self, fid: int, idx: int, fd: int) -> None:
        try:
            _unlink(os.path.join(self._file_dir(fid), f"{self._name(idx)}.filling"))
        finally:
            os.close(fd)

    def _drop_stale_tmp(self, fid: int, idx: int) -> None:
        """Leftovers of a killed filler of this unit (the caller holds its claim, so no live one exists)."""
        d, prefix = self._file_dir(fid), f"{self._name(idx)}."
        for entry in os.scandir(d):
            if entry.name.startswith(prefix) and entry.name.endswith(".tmp"):
                _unlink(entry.path)

    # ---- usage and eviction ------------------------------------------------------------------------------------

    def _usage_path(self) -> str:
        return os.path.join(self.cache_dir, ".usage")

    def usage(self) -> int:
        """Bytes the ``.blk`` files of the whole node's cache take, as last counted (a few concurrent fills may be
        missing for an instant); :meth:`scan` counts the files."""
        try:
            with open(self._usage_path()) as f:
                return max(0, int(f.read().strip() or 0))
        except (OSError, ValueError):
            return 0

    def _write_usage(self, used: int) -> None:
        with open(self._usage_path(), "w") as f:
            f.write(str(int(used)))

    def _blocks(self):
        """``(path, size, mtime_ns)`` of every unit this class owns on disk: ``.blk`` files in directories with a
        ``meta.json`` of ours. Nothing else in ``cache_dir`` is looked at, counted or removed."""
        with os.scandir(self.cache_dir) as top:
            dirs = [e.path for e in top if e.is_dir(follow_symlinks=False) and len(e.name) == 20]
        for d in dirs:
            try:
                entries = list(os.scandir(d))
            except OSError:
                continue
            if not any(e.name == "meta.json" for e in entries):
                continue
            for e in entries:
                if e.name.endswith(".blk"):
                    try:
                        st = e.stat(follow_symlinks=False)
                    except OSError:
                        continue
                    yield e.path, st.st_size, st.st_mtime_ns

    def scan(self) -> tuple[int, int]:
        """``(blocks, bytes)`` counted from the files on disk."""
        count = total = 0
        for _, size, _ in self._blocks():
            count += 1
            total += size
        return count, total

    def _make_room(self, used: int, need: int, *, evict: bool) -> tuple[int, bool]:
        """With the metadata lock held: free ``need`` bytes within ``cache_limit`` by removing the least recently used
        blocks. Returns the usage afterwards (recounted from disk when it had to look) and whether ``need`` fits."""
        if used + need <= self.cache_limit:
            return used, True
        blocks = sorted(self._blocks(), key=lambda b: b[2])
        used = sum(b[1] for b in blocks)
        if used + need <= self.cache_limit:
            return used, True
        if not evict:
            return used, False
        headroom = self.cache_limit // 50 if self.cache_limit // 50 + need < self.cache_limit else 0
        target = self.cache_limit - need - headroom
        removed = freed = 0
        evicted_paths: list[str] = []
        for path, size, _ in blocks:
            if used <= target:
                break
            if _unlink(path):
                used -= size
                freed += size
                removed += 1
                evicted_paths.append(path)
        if evicted_paths:
            self._thrash.record_evicted(evicted_paths)
        self._counters.add(evictions=removed, evicted_bytes=freed)
        return used, used + need <= self.cache_limit

    def _commit(self, fid: int, idx: int, tmp: str, nbytes: int, *, evict: bool = True) -> bool:
        """Move a fully written ``tmp`` file into place as the unit's ``.blk``, evicting to make room first. The lock is
        held for this and nothing else. False (``tmp`` removed) when the unit does not fit the budget."""
        blk = self._blk(fid, idx)
        if nbytes > self.cache_limit:
            _unlink(tmp)
            return False
        with self._meta_lock():
            used = self.usage()
            used, fits = self._make_room(used, nbytes, evict=evict)
            if not fits:
                self._write_usage(used)
                _unlink(tmp)
                return False
            os.replace(tmp, blk)
            now = time.time_ns()
            os.utime(blk, ns=(now, now))
            self._write_usage(used + nbytes)
        return True

    def _touch(self, path: str) -> None:
        """Mark a block as just used (at most every ``touch_interval`` seconds per block per process)."""
        now = time.monotonic()
        last = self._touched.get(path)
        if last is not None and now - last < self.touch_interval:
            return
        if len(self._touched) > 65536:
            self._touched.clear()
        self._touched[path] = now
        try:
            t = time.time_ns()
            os.utime(path, ns=(t, t))
        except OSError:
            pass

    # ---- crash-safe rebuild ------------------------------------------------------------------------------------

    def rebuild(self) -> dict[str, int]:
        """Recount the live blocks from disk and delete what killed processes left behind: ``.tmp`` files and
        ``.filling`` files whose lock nobody holds, and blocks of the wrong length. Safe while other processes use the
        cache (a lock held means a live download, which is left alone). Returns what it found."""
        report = {"blocks": 0, "bytes": 0, "stale_removed": 0, "corrupt_removed": 0}
        with self._meta_lock():
            with os.scandir(self.cache_dir) as top:
                dirs = [e.path for e in top if e.is_dir(follow_symlinks=False) and len(e.name) == 20]
            for d in dirs:
                meta = os.path.join(d, "meta.json")
                try:
                    with open(meta) as f:
                        body = json.load(f)
                except (OSError, ValueError):
                    continue
                if body.get("owner") != OWNER:
                    continue
                size, unit = body.get("size"), body.get("unit")
                for e in list(os.scandir(d)):
                    name = e.name
                    if name.startswith("meta.json") and name.endswith(".tmp"):
                        if time.time() - e.stat(follow_symlinks=False).st_mtime > 300:
                            report["stale_removed"] += int(_unlink(e.path))
                    elif name.endswith(".tmp"):
                        base = name.split(".", 1)[0]
                        if not self._lock_held(os.path.join(d, f"{base}.filling")):
                            report["stale_removed"] += int(_unlink(e.path))
                    elif name.endswith(".filling"):
                        report["stale_removed"] += int(self._remove_if_unlocked(e.path))
                    elif name.endswith(".blk"):
                        try:
                            length = e.stat(follow_symlinks=False).st_size
                        except OSError:
                            continue
                        if self._valid_length(name, length, size, unit):
                            report["blocks"] += 1
                            report["bytes"] += length
                        else:
                            report["corrupt_removed"] += int(_unlink(e.path))
            self._write_usage(report["bytes"])
        self.rebuild_report = report
        return report

    @staticmethod
    def _remove_if_unlocked(path: str) -> bool:
        """Delete a ``.filling`` file whose lock nobody holds (taking the lock while it does, so a downloader that opened
        the file in the meantime is not left holding a deleted one)."""
        try:
            fd = os.open(path, os.O_RDWR)
        except FileNotFoundError:
            return False
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return False
        else:
            return _unlink(path)
        finally:
            os.close(fd)

    @staticmethod
    def _lock_held(path: str) -> bool:
        """Whether a live process holds the ``flock`` of ``path`` (a missing file: no)."""
        try:
            fd = os.open(path, os.O_RDWR)
        except FileNotFoundError:
            return False
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
        finally:
            os.close(fd)
        return False

    def _valid_length(self, name: str, length: int, size, unit) -> bool:
        if length <= 0 and size != 0:
            return False
        if size is None:
            return True
        if name == "full.blk":
            return length == size
        try:
            idx = int(name[: -len(".blk")])
        except ValueError:
            return False
        bs = unit if isinstance(unit, int) else self.block_size
        return length == max(0, min(bs, size - idx * bs))

    # ---- filling units -----------------------------------------------------------------------------------------

    def _write_tmp(self, fid: int, idx: int, data) -> str:
        tmp = os.path.join(self._file_dir(fid), f"{self._name(idx)}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")
        with open(tmp, "wb") as f:
            f.write(data)
        return tmp

    def _upstream_ranges(self, fid, offset, size, *, gap: int | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Ranges of the upstream in a buffer this call owns. Several threads read through one source (the caller and
        the background fetchers), and a ``ByteSource`` may hand every ``read_ranges`` the same reused buffer
        (``LocalSource`` does), so the bytes are read straight into a private buffer with ``read_into`` when the upstream
        has it, and otherwise under a lock and copied."""
        fid, offset, size = as_ranges(fid, offset, size)
        start = np.concatenate(([0], np.cumsum(size)[:-1])).astype(np.int64)
        kw = {"gap": gap} if gap is not None and hasattr(self.upstream, "coalesce_gap") else {}
        read_into = getattr(self.upstream, "read_into", None)
        if callable(read_into):
            buf = np.empty(int(size.sum()), np.uint8)
            read_into(fid, offset, size, buf, start, **kw)
            return buf, start
        with self._upstream_lock:
            buf, at = self.upstream.read_ranges(fid, offset, size, **kw)
            return np.array(buf, copy=True), np.asarray(at, np.int64)

    def _fetch_blocks(self, keys: list[tuple[int, int]]) -> list[bytes]:
        """One upstream call for every block of ``keys``: adjacent blocks coalesce at ``gap=0`` while skipped blocks
        in between are never fetched and discarded."""
        extents = [self._extent(f, i) for f, i in keys]
        fid = np.array([f for f, _ in keys], np.int64)
        off = np.array([e[0] for e in extents], np.int64)
        size = np.array([e[1] for e in extents], np.int64)
        t0 = time.perf_counter()
        buf, start = self._upstream_ranges(fid, off, size, gap=0)
        out = [bytes(buf[s : s + n]) for s, n in zip(start.tolist(), size.tolist())]
        self._counters.add(fill_seconds=time.perf_counter() - t0, upstream_bytes=int(size.sum()), fills=len(keys))
        return out

    def _fill_fragment(self, fid: int, *, evict: bool) -> bool:
        """Copy a whole file into a ``.tmp`` in chunks (bounded memory), then commit it. The claim is held."""
        size = self.file_size(fid)
        tmp = os.path.join(self._file_dir(fid), f"full.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")
        chunk, parallel = 16 * MiB, 4
        t0 = time.perf_counter()
        try:
            with open(tmp, "wb") as f:
                for lo in range(0, size, chunk * parallel):
                    offs = np.arange(lo, min(size, lo + chunk * parallel), chunk, dtype=np.int64)
                    sizes = np.minimum(chunk, size - offs)
                    buf, start = self._upstream_ranges(np.full(len(offs), fid, np.int64), offs, sizes, gap=0)
                    for s, n in zip(start.tolist(), sizes.tolist()):
                        f.write(memoryview(buf)[s : s + n])
            self._counters.add(fill_seconds=time.perf_counter() - t0, upstream_bytes=size, fills=1)
            return self._commit(fid, FULL, tmp, size, evict=evict)
        except BaseException:
            _unlink(tmp)
            raise

    def _ensure_missing(self, missing: list[tuple[int, int]], *, evict: bool = True) -> dict[tuple[int, int], bytes]:
        """Download and commit units already known to be missing, returning bytes downloaded by this call."""
        fetched: dict[tuple[int, int], bytes] = {}
        if self.mode == "fragment":  # a file bigger than the budget is never copied: reads of it go to the upstream
            too_big = [key for key in missing if self._extent(*key)[1] > self.cache_limit]
            missing = [key for key in missing if key not in too_big]
            self._counters.add(misses=len(too_big))
        if not missing:
            return fetched
        claimed: list[tuple[tuple[int, int], int]] = []
        waiting: list[tuple[int, int]] = []
        for key in missing:
            fd = self._try_claim(*key)
            if fd is None:
                waiting.append(key)
            elif os.path.exists(self._blk(*key)):
                self._release(*key, fd)
                self._counters.add(misses=1, coalesced=1)
            else:
                claimed.append((key, fd))
        try:
            if claimed:
                self._counters.add(misses=len(claimed))
                for key, _ in claimed:
                    self._drop_stale_tmp(*key)
                if self.mode == "fragment":
                    for key, _ in claimed:
                        self._fill_fragment(key[0], evict=evict)
                else:
                    datas = self._fetch_blocks([k for k, _ in claimed])
                    for (key, _), data in zip(claimed, datas):
                        tmp = self._write_tmp(*key, data)
                        self._commit(*key, tmp, len(data), evict=evict)
                        fetched[key] = data
        finally:
            for key, fd in claimed:
                self._release(*key, fd)
        for key in waiting:
            self._counters.add(misses=1)
            data = self._wait_or_fill(key, evict=evict)
            if data is not None:
                fetched[key] = data
        return fetched

    def _ensure(self, keys: list[tuple[int, int]], *, evict: bool = True) -> dict[tuple[int, int], bytes]:
        """Make every unit of ``keys`` LOCAL; returns the bytes of the ones this call downloaded (so the caller need not
        read them back, and still has them if a tiny budget evicts them at once). Missing units are claimed without
        waiting, downloaded in one upstream call, committed, and released; units another thread or process is already
        downloading are waited for afterwards, holding nothing."""
        missing = []
        hits = 0
        for key in keys:
            if os.path.exists(self._blk(*key)):
                hits += 1
            else:
                missing.append(key)
        self._counters.add(hits=hits)
        if not missing:
            return {}
        return self._ensure_missing(missing, evict=evict)

    def _wait_or_fill(self, key: tuple[int, int], *, evict: bool) -> bytes | None:
        """Wait for another downloader of ``key`` to finish (it became LOCAL: ``None``), or take the download over if it
        died or gave up, or read the upstream directly after ``wait_timeout``."""
        deadline = time.monotonic() + self.wait_timeout
        delay = 0.0005
        while True:
            if os.path.exists(self._blk(*key)):
                self._counters.add(coalesced=1)
                return None
            fd = self._try_claim(*key)
            if fd is not None:
                try:
                    if os.path.exists(self._blk(*key)):
                        self._counters.add(coalesced=1)
                        return None
                    self._drop_stale_tmp(*key)
                    if self.mode == "fragment":
                        self._fill_fragment(key[0], evict=evict)
                        return None
                    (data,) = self._fetch_blocks([key])
                    self._commit(*key, self._write_tmp(*key, data), len(data), evict=evict)
                    return data
                finally:
                    self._release(*key, fd)
            if time.monotonic() > deadline:
                if self.mode == "fragment":
                    return None
                (data,) = self._fetch_blocks([key])
                return data
            time.sleep(delay)
            delay = min(delay * 1.5, 0.02)

    # ---- the ByteSource contract -------------------------------------------------------------------------------

    def read_into(self, fid, offset, size, buf: np.ndarray, dst, *, gap: int | None = None) -> None:
        """``buf[dst[i] : dst[i] + size[i]]`` = bytes ``[offset[i], offset[i] + size[i])`` of ``files[fid[i]]``."""
        fid, offset, size = as_ranges(fid, offset, size)
        dst = np.ascontiguousarray(dst, np.int64).reshape(-1)
        if len(dst) != len(fid):
            raise ValueError("read_into needs one destination per range")
        if not len(fid):
            return
        if dst.min() < 0 or int((dst + size).max()) > len(buf):
            raise ValueError("a range falls outside the buffer")
        live = size > 0
        fid, offset, size, dst = fid[live], offset[live], size[live], dst[live]
        if not len(fid):
            return
        for f in np.unique(fid).tolist():
            at = fid == f
            if int((offset[at] + size[at]).max()) > self.file_size(f):
                raise ValueError(f"{self.files[f]}: a range is past the end of the file ({self.file_size(f)} bytes)")
        self._counters.add(requested_bytes=int(size.sum()))
        view = memoryview(buf).cast("B") if buf.dtype != np.uint8 else memoryview(buf)
        if self.mode == "fragment":
            self._read_fragments(fid, offset, size, dst, view, gap=gap)
        else:
            self._read_blocks(fid, offset, size, dst, view, gap=gap)

    def read_ranges(self, fid, offset, size, *, gap: int | None = None) -> tuple[np.ndarray, np.ndarray]:
        """The ranges' bytes in one buffer, and where each range starts in it (as ``LocalSource.read_ranges``). The
        buffer is new on every call."""
        fid, offset, size = as_ranges(fid, offset, size)
        if not len(fid):
            return np.empty(0, np.uint8), np.empty(0, np.int64)
        start = np.concatenate(([0], np.cumsum(size)[:-1])).astype(np.int64)
        buf = np.empty(int(size.sum()), np.uint8)
        self.read_into(fid, offset, size, buf, start, gap=gap)
        return buf, start

    def _pieces(self, fid, offset, size, dst):
        """Split ranges at block boundaries: ``(fid, block, offset in block, length, dst)`` per piece."""
        bs = self.block_size
        first = offset // bs
        count = (offset + size - 1) // bs - first + 1
        r = np.repeat(np.arange(len(fid), dtype=np.int64), count)
        k = np.arange(len(r), dtype=np.int64) - np.repeat(np.cumsum(count) - count, count)
        block = first[r] + k
        lo = np.maximum(offset[r], block * bs)
        hi = np.minimum(offset[r] + size[r], (block + 1) * bs)
        return fid[r], block, lo - block * bs, hi - lo, dst[r] + (lo - offset[r])

    def _read_through_gap(self, gap: int | None) -> int:
        if gap is not None:
            return int(gap)
        return min(int(getattr(self.upstream, "coalesce_gap", READ_THROUGH_GAP)), READ_THROUGH_GAP)

    def _warn_thrash_bypass(self) -> None:
        warn_once(
            f"cached-source:thrash-bypass:{self.cache_dir}",
            f"CachedSource ({fmt_bytes(self.cache_limit)} cache, {fmt_bytes(self.block_size)} blocks) detected "
            "eviction thrashing and is serving misses via exact range read-through to prevent read amplification",
            fix='pass shuffle="windowed" (or "auto") for locality-aware sampling, lower block_size, or raise cache_limit',
            stacklevel=4,
        )

    def _plan_misses(
        self,
        missing: list[tuple[int, tuple[int, int]]],
        miss_useful: int,
    ) -> tuple[list[tuple[int, tuple[int, int]]], list[tuple[int, tuple[int, int]]], bool]:
        """Split missing ``(span_idx, key)`` pairs into ``(admit, bypass, evict)`` per ``self.eviction``."""
        if self.eviction == "lru":
            return missing, [], True
        extents = [self._extent(*k)[1] for _, k in missing]
        miss_block_bytes = sum(extents)
        free = max(0, self.cache_limit - self.usage())
        if self.eviction == "pin":
            admit: list[tuple[int, tuple[int, int]]] = []
            bypass: list[tuple[int, tuple[int, int]]] = []
            rem = free
            for item, nbytes in zip(missing, extents):
                if nbytes <= rem:
                    admit.append(item)
                    rem -= nbytes
                else:
                    bypass.append(item)
            return admit, bypass, False
        # eviction == "auto"
        single_batch_overflow = miss_block_bytes > self.cache_limit and miss_block_bytes > 2 * miss_useful
        if single_batch_overflow or self._thrash.should_bypass(miss_useful, miss_block_bytes):
            admit, bypass, rem = [], [], free
            for item, nbytes in zip(missing, extents):
                if nbytes <= rem:
                    admit.append(item)
                    rem -= nbytes
                else:
                    bypass.append(item)
            if single_batch_overflow and bypass and free == 0:
                self._warn_thrash_bypass()
            return admit, bypass, False
        return missing, [], True

    def _try_read_local(self, key: tuple[int, int], pin, plen, pdst, view) -> bool:
        """Read pieces of a LOCAL unit from disk without triggering an upstream fetch. Returns False on miss/damage."""
        path = self._blk(*key)
        try:
            fd = os.open(path, os.O_RDONLY)
        except FileNotFoundError:
            return False
        try:
            for o, n, d in zip(pin.tolist(), plen.tolist(), pdst.tolist()):
                if os.preadv(fd, [view[d : d + n]], o) != n:
                    _unlink(path)
                    return False
            self._touch(path)
            return True
        finally:
            os.close(fd)

    def _read_blocks(self, fid, offset, size, dst, view, *, gap: int | None = None) -> None:
        pf, pb, pin, plen, pdst = self._pieces(fid, offset, size, dst)
        order = np.lexsort((pb, pf))
        pf, pb, pin, plen, pdst = pf[order], pb[order], pin[order], plen[order], pdst[order]
        new = np.r_[True, (pf[1:] != pf[:-1]) | (pb[1:] != pb[:-1])]
        starts = np.flatnonzero(new)
        stops = np.r_[starts[1:], len(pf)]
        per_group = max(1, (256 * MiB) // self.block_size)  # bounds what one call holds in memory
        for g in range(0, len(starts), per_group):
            span = range(g, min(g + per_group, len(starts)))
            keys = [(int(pf[starts[i]]), int(pb[starts[i]])) for i in span]
            # Pass 1: read all currently resident blocks BEFORE admitting misses, so committing misses never evicts
            # a hit needed by this same call.
            hits = 0
            cached_bytes = 0
            missing: list[tuple[int, tuple[int, int]]] = []
            miss_useful = 0
            for i, key in zip(span, keys):
                sl = slice(starts[i], stops[i])
                n_bytes = int(plen[sl].sum())
                if self._try_read_local(key, pin[sl], plen[sl], pdst[sl], view):
                    hits += 1
                    cached_bytes += n_bytes
                else:
                    missing.append((i, key))
                    miss_useful += n_bytes
            if hits or cached_bytes:
                self._counters.add(hits=hits, cached_bytes=cached_bytes)
            if not missing:
                if self.eviction == "auto" and cached_bytes:
                    self._thrash.observe_admit((), 0, cached_bytes)
                continue
            admit, bypass, evict = self._plan_misses(missing, miss_useful)
            if admit:
                admit_keys = [k for _, k in admit]
                admit_paths = [self._blk(*k) for k in admit_keys]
                fetched = self._ensure_missing(admit_keys, evict=evict)
                fill_bytes = sum(len(d) for d in fetched.values())
                admit_useful = cached_bytes
                for i, key in admit:
                    sl = slice(starts[i], stops[i])
                    admit_useful += int(plen[sl].sum())
                    data = fetched.get(key)
                    if data is not None:
                        mv = memoryview(data)
                        for o, n, d in zip(pin[sl].tolist(), plen[sl].tolist(), pdst[sl].tolist()):
                            view[d : d + n] = mv[o : o + n]
                    else:
                        self._read_local(key, pin[sl], plen[sl], pdst[sl], view, gap=gap)
                if self.eviction == "auto" and evict:
                    if self._thrash.observe_admit(admit_paths, fill_bytes, admit_useful):
                        self._warn_thrash_bypass()
            if bypass:
                self._counters.add(misses=len(bypass))
                rfid, roff, rsize, rdst = [], [], [], []
                for i, key in bypass:
                    sl = slice(starts[i], stops[i])
                    base, _ = self._extent(*key)
                    count = stops[i] - starts[i]
                    rfid.append(np.full(count, key[0], np.int64))
                    roff.append(base + pin[sl])
                    rsize.append(plen[sl])
                    rdst.append(pdst[sl])
                total_bypass = self._read_through_batch(
                    np.concatenate(rfid),
                    np.concatenate(roff),
                    np.concatenate(rsize),
                    np.concatenate(rdst),
                    view,
                    gap=gap,
                )
                if self.eviction == "auto":
                    self._thrash.record_bypass(total_bypass)

    def _read_local(self, key, pin, plen, pdst, view, *, retries: int = 3, gap: int | None = None) -> None:
        """Read pieces of a LOCAL unit from disk. A unit evicted (or damaged) after it was found is fetched again."""
        path = self._blk(*key)
        for attempt in range(retries):
            try:
                fd = os.open(path, os.O_RDONLY)
            except FileNotFoundError:
                data = self._ensure([key], evict=(self.eviction != "pin")).get(key)
                if data is None:
                    continue
                mv = memoryview(data)
                for o, n, d in zip(pin.tolist(), plen.tolist(), pdst.tolist()):
                    view[d : d + n] = mv[o : o + n]
                return
            try:
                ok = True
                for o, n, d in zip(pin.tolist(), plen.tolist(), pdst.tolist()):
                    if os.preadv(fd, [view[d : d + n]], o) != n:
                        ok = False
                        break
                if ok:
                    self._touch(path)
                    return
            finally:
                os.close(fd)
            _unlink(path)  # shorter than its block: not a block this class wrote whole
        start, _ = self._extent(*key)
        fid = np.full(len(pin), key[0], np.int64)
        self._read_through_batch(fid, start + pin, plen, pdst, view, gap=gap)

    def _read_through_batch(self, fid, offset, size, dst, view, *, gap: int | None = None) -> int:
        """Serve exact ranges straight from upstream in one parallel call without caching them."""
        c = coalesce(fid, offset, size, 0)
        eff_gap = self._read_through_gap(gap)
        t0 = time.perf_counter()
        buf, at = self._upstream_ranges(c.fid, c.offset, c.size, gap=eff_gap)
        elapsed = time.perf_counter() - t0
        mv = memoryview(buf)
        for r, delta, n, d in zip(c.read.tolist(), c.delta.tolist(), size.tolist(), dst.tolist()):
            s = int(at[r]) + delta
            view[d : d + n] = mv[s : s + n]
        passthrough = int(size.sum())
        fetched = (
            int(coalesce(c.fid, c.offset, c.size, eff_gap).size.sum())
            if hasattr(self.upstream, "coalesce_gap")
            else int(c.size.sum())
        )
        self._counters.add(passthrough_bytes=passthrough, upstream_bytes=fetched, fill_seconds=elapsed)
        return passthrough

    def _read_fragments(self, fid, offset, size, dst, view, *, gap: int | None = None) -> None:
        cold = []
        evict = self.eviction != "pin"
        for f in np.unique(fid).tolist():
            at = np.flatnonzero(fid == f)
            if os.path.exists(self._blk(f, FULL)):
                self._counters.add(hits=1, cached_bytes=int(size[at].sum()))
                self._read_local((f, FULL), offset[at], size[at], dst[at], view, gap=gap)
            elif self.warm_blocking:
                self._ensure([(f, FULL)], evict=evict)
                self._read_local((f, FULL), offset[at], size[at], dst[at], view, gap=gap)
                self._counters.add(cached_bytes=int(size[at].sum()))
            else:
                self._counters.add(misses=1)
                cold.append(f)
                self._read_through_batch(fid[at], offset[at], size[at], dst[at], view, gap=gap)
        if cold:
            self._schedule([(f, FULL) for f in cold], evict=evict)

    # ---- background fetching -----------------------------------------------------------------------------------

    def _pool(self) -> ThreadPoolExecutor:
        if self._executor is None or self._pid != os.getpid():
            with self._state_lock:
                if self._executor is None or self._pid != os.getpid():
                    self._pid = os.getpid()
                    self._executor = ThreadPoolExecutor(self.prefetch_threads, thread_name_prefix="sds-cache")
        return self._executor

    def _schedule(self, keys: Iterable[tuple[int, int]], *, evict: bool) -> int:
        """Fetch units in the background. Returns how many were scheduled (not LOCAL, not already scheduled, within
        ``prefetch_bytes`` of scheduled work)."""
        limit = self.prefetch_bytes
        pool = self._pool()
        started = 0
        for key in keys:
            if key in self._pending or os.path.exists(self._blk(*key)):
                continue
            nbytes = self._extent(*key)[1]
            if self.mode == "fragment" and nbytes > self.cache_limit:
                continue
            with self._state_lock:
                if self._pending_bytes + nbytes > max(limit, nbytes if not self._pending else 0):
                    break
                self._pending_bytes += nbytes
                fut = self._pending[key] = pool.submit(self._background, key, evict)
            fut.add_done_callback(lambda _f, key=key, nbytes=nbytes: self._done(key, nbytes))
            started += 1
        if started and evict:
            self._counters.add(prefetch_blocks=started)
        return started

    def _background(self, key: tuple[int, int], evict: bool) -> None:
        try:
            self._ensure([key], evict=evict)
        except Exception:
            pass  # the read that wanted it fetches it again, and raises its own error

    def _done(self, key, nbytes) -> None:
        with self._state_lock:
            self._pending.pop(key, None)
            self._pending_bytes = max(0, self._pending_bytes - nbytes)

    def prefetch(self, fid, offset, size, *, gap: int | None = None) -> int:
        """Start fetching the units these ranges touch, in the background; a later read finds them local or waits for them.
        Returns how many were started (units already local or on their way, and those past ``prefetch_bytes``, are
        skipped)."""
        fid, offset, size = as_ranges(fid, offset, size)
        live = size > 0
        fid, offset, size = fid[live], offset[live], size[live]
        if not len(fid) or self.prefetch_bytes == 0:
            return 0
        bypassing = self.mode == "block" and (
            (self.eviction == "pin" and self.usage() >= self.cache_limit)
            or (self.eviction == "auto" and self._thrash.bypass)
        )
        if bypassing:
            up_prefetch = getattr(self.upstream, "prefetch", None)
            if callable(up_prefetch):
                eff_gap = self._read_through_gap(gap)
                return up_prefetch(fid, offset, size, gap=eff_gap)
            return 0
        if self.mode == "fragment":
            keys = [(int(f), FULL) for f in dict.fromkeys(fid.tolist())]
        else:
            pf, pb, _, _, _ = self._pieces(fid, offset, size, np.zeros(len(fid), np.int64))
            keys = [(int(f), int(b)) for f, b in dict.fromkeys(zip(pf.tolist(), pb.tolist()))]
        return self._schedule(keys, evict=(self.eviction != "pin"))

    def prefetch_pending(self) -> int:
        """Units scheduled in the background and not yet local."""
        return len(self._pending)

    def clear_prefetch(self) -> None:
        """Drop the background fetches that have not started (a new epoch, or a loader that was stopped)."""
        for fut in list(self._pending.values()):
            fut.cancel()

    def wait_prefetch(self, timeout: float | None = None) -> bool:
        """Wait until the background fetches finished; False if ``timeout`` seconds passed first."""
        _, not_done = wait(list(self._pending.values()), timeout=timeout)
        return not not_done

    # ---- metrics, description ----------------------------------------------------------------------------------

    def stats(self) -> CacheStats:
        """Counters of this process since the source was made or :meth:`reset_stats`; ``resident_bytes`` is the node's."""
        stats = getattr(self.upstream, "stats", None)
        return CacheStats(
            **self._counters.values(),
            resident_bytes=self.usage(),
            cache_limit=self.cache_limit,
            upstream=stats() if callable(stats) else None,
        )

    def reset_stats(self) -> None:
        self._counters.reset()
        reset = getattr(self.upstream, "reset_stats", None)
        if callable(reset):
            reset()

    def describe(self) -> str:
        unit = f"{fmt_bytes(self.block_size)} blocks" if self.mode == "block" else "whole-file fragments"
        policy = f"eviction={self.eviction}" + (" [bypassing]" if self._thrash.bypass else "")
        inner = getattr(self.upstream, "describe", None)
        below = inner() if callable(inner) else type(self.upstream).__name__
        return (
            f"CachedSource({self.mode} mode, {unit}, {policy}, limit {fmt_bytes(self.cache_limit)} in "
            f"{self.cache_dir}; upstream: {below})"
        )

    def __repr__(self) -> str:
        return self.describe()


class _FileLock:
    """An exclusive ``flock`` on a file, for a critical section (a fresh descriptor each time, so threads exclude each
    other as well as processes)."""

    def __init__(self, path: str):
        self.path = path
        self.fd: int | None = None

    def __enter__(self):
        self.fd = os.open(self.path, os.O_CREAT | os.O_RDWR, 0o644)
        try:
            fcntl.flock(self.fd, fcntl.LOCK_EX)
        except BaseException:
            os.close(self.fd)
            raise
        return self

    def __exit__(self, *exc):
        fd, self.fd = self.fd, None
        if fd is not None:
            os.close(fd)


__all__ = ["CachedSource", "EVICTION_POLICIES", "default_block_size", "parse_bytes"]
