"""``ObjectSource``: a ByteSource over S3, GCS, Azure, plain HTTP or any ``obstore`` store.

    source = ObjectSource(["s3://bucket/pack.bin"])                         # credentials from the environment
    source = ObjectSource(["pack.bin"], store=LocalStore("/data"))          # or any obstore store instance
    buf, start = source.read_ranges(fid, offset, size)                      # same contract as LocalSource

A range read is a ``Range:`` GET, so a crop of one image costs the bytes of its MCU units, not the image. Per call:

* **Coalescing.** Ranges of one object at most ``coalesce_gap`` bytes apart share one request, and a request never
  bridges a gap past ``max_merged_size`` (a contiguous run longer than that is split into requests of about that size,
  fetched in parallel). A wider gap means fewer requests and more wasted bytes; ``stats()`` reports both.
* **Concurrency.** At most ``max_concurrency`` requests are in flight per process, whatever the number of threads or
  batches asking, on one asyncio loop in a background thread (so it also works inside a running event loop).
* **Retries.** Transient errors (timeouts, connection resets, 5xx surfaced as ``obstore`` generic errors) are retried
  ``retries`` times with exponential backoff and jitter; a missing object, a refused credential or a range past the end
  of the object fail at once.
* **Prefetch.** ``prefetch(fid, offset, size)`` starts the requests of a later read, so network latency overlaps decode.
  ``PlanLoader`` calls it for the next ``prefetch_batches`` batches of the worker, planned from the same seeds the
  batches will be drawn with, so the prefetched reads are exactly the ones those batches issue.
* **Processes.** The source pickles as its arguments and starts its event loop, thread and store handles on first use
  in each process (after ``fork`` as well as ``spawn``), so DataLoader workers each get their own.

``ObjectSource`` keeps no cache and knows nothing about what it reads: a block cache (``CachedSource``) wraps it by
calling ``read_ranges`` / ``read_into`` / ``prefetch`` / ``stats`` on it, as ``PlanLoader`` does.
"""

from __future__ import annotations

import asyncio
import os
import pickle
import random
import threading
import time
import weakref
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np

from ._store import is_remote_uri, open_store, split_uri, wrap_store
from .ranges import Coalesced, as_ranges, coalesce, coalesce_capped
from .stats import SourceStats


MiB = 1 << 20


def _fmt(n: int) -> str:
    for unit, size in (("GiB", 1 << 30), ("MiB", MiB), ("KiB", 1 << 10)):
        if n >= size:
            return f"{n / size:g} {unit}"
    return f"{n} B"


# obstore raises these for conditions a retry cannot fix.
_PERMANENT_NAMES = frozenset(
    {
        "NotFoundError",
        "PermissionDeniedError",
        "UnauthenticatedError",
        "NotSupportedError",
        "PreconditionError",
        "AlreadyExistsError",
        "InvalidPathError",
        "UnknownConfigurationKeyError",
        "NotModifiedError",
        "JoinError",
    }
)


def is_transient(exc: BaseException) -> bool:
    """Whether a failed request is worth repeating: timeouts, dropped connections and the generic errors ``obstore``
    raises after its own HTTP retries; not a missing object, a refused credential or a malformed range."""
    if isinstance(exc, asyncio.CancelledError):
        return False
    names = {c.__name__ for c in type(exc).__mro__}
    if names & _PERMANENT_NAMES or isinstance(exc, FileNotFoundError | PermissionError | NotADirectoryError):
        return False
    if isinstance(exc, TimeoutError | asyncio.TimeoutError | ConnectionError):
        return True
    if "GenericError" in names:
        return "Invalid range" not in str(exc)  # a range past the end of the object will not get shorter
    if isinstance(exc, ValueError | TypeError | KeyError | AssertionError | EOFError):
        return False
    return isinstance(exc, OSError)


class _Counters:
    def __init__(self):
        self.lock = threading.Lock()
        self.requests = self.retries = self.useful = self.fetched = 0
        self.prefetch_requests = self.prefetch_hits = 0
        self.io_seconds = 0.0
        self.inflight = 0
        self.t0 = 0.0

    def begin(self):
        with self.lock:
            if self.inflight == 0:
                self.t0 = time.perf_counter()
            self.inflight += 1

    def end(self):
        with self.lock:
            self.inflight -= 1
            if self.inflight == 0:
                self.io_seconds += time.perf_counter() - self.t0

    def add(self, **kw):
        with self.lock:
            for k, v in kw.items():
                setattr(self, k, getattr(self, k) + v)

    def reset(self):
        with self.lock:
            self.requests = self.retries = self.useful = self.fetched = 0
            self.prefetch_requests = self.prefetch_hits = 0
            self.io_seconds = 0.0
            self.t0 = time.perf_counter()

    def snapshot(self) -> SourceStats:
        with self.lock:
            live = time.perf_counter() - self.t0 if self.inflight else 0.0
            return SourceStats(
                requests=self.requests,
                retries=self.retries,
                useful_bytes=self.useful,
                fetched_bytes=self.fetched,
                io_seconds=self.io_seconds + live,
                prefetch_requests=self.prefetch_requests,
                prefetch_hits=self.prefetch_hits,
            )


class _Runtime:
    """What one process needs to talk to the stores: an event loop on its own thread, and per-loop state."""

    def __init__(self, max_concurrency: int):
        self.pid = os.getpid()
        self.loop = asyncio.new_event_loop()
        self.sem = asyncio.Semaphore(max_concurrency)
        self.stores: dict[str, Any] = {}
        self.targets: dict[int, tuple[Any, str, str]] = {}
        self.sizes: dict[int, int] = {}
        self.versions: dict[int, tuple[int, str]] = {}
        # prefetched requests not yet read: [task, bytes, reads still to come]; a request wanted by several upcoming
        # reads (a sample drawn again in a later batch) is made once and kept until the last of them has read it
        self.cache: dict[tuple[int, int, int], list] = {}
        self.cache_bytes = 0
        self.thread = threading.Thread(target=self._main, name="sds-object-source", daemon=True)
        self.thread.start()

    def _main(self):
        asyncio.set_event_loop(self.loop)
        self.loop.run_forever()


_instances: weakref.WeakSet[ObjectSource] = weakref.WeakSet()


def _after_fork_in_child() -> None:
    for src in list(_instances):
        src._forget_runtime()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_after_fork_in_child)


class ObjectSource:
    """A ByteSource over objects in S3, GCS, Azure, HTTP or any ``obstore`` store.

    Args:
        files: the objects, indexed by file id (the ``RecordIndex``'s ``files``): URIs (``s3://bucket/key``,
            ``gs://``, ``az://``, ``http(s)://``), or keys inside ``store``.
        store: one ``obstore`` store (``S3Store``, ``LocalStore``, ``MemoryStore`` ...) every file is a key in, or a URL
            string of one (``"s3://bucket/prefix"``). Without it every file is a URI and each ``scheme://host`` gets its
            own store, made with ``storage_options`` (credentials default to the environment, as in ``obstore``).
        coalesce_gap: ranges of one object closer than this many bytes are one request (default 1 MiB).
        max_merged_size: a request does not bridge a gap past this size, and longer contiguous runs are split into
            parallel requests of about this size (default 16 MiB).
        max_concurrency: requests in flight at once, per process (default 32).
        retries, backoff, backoff_max: transient errors are retried this many times, waiting
            ``backoff * 2**attempt`` seconds (at most ``backoff_max``, with jitter).
        timeout: seconds one attempt may take (``None``: no limit).
        retry_if: ``exc -> bool`` replacing :func:`is_transient`.
        prefetch_batches: how many batches ahead ``PlanLoader`` prefetches in each worker (0: none).
        prefetch_bytes: bytes of prefetched requests held at once; further prefetches are skipped until they are read.
    """

    def __init__(
        self,
        files: Sequence[str | os.PathLike],
        store: Any = None,
        *,
        storage_options: Mapping[str, Any] | None = None,
        coalesce_gap: int = MiB,
        max_merged_size: int = 16 * MiB,
        max_concurrency: int = 32,
        retries: int = 4,
        backoff: float = 0.1,
        backoff_max: float = 5.0,
        timeout: float | None = 60.0,
        retry_if: Callable[[BaseException], bool] | None = None,
        prefetch_batches: int = 2,
        prefetch_bytes: int = 256 * MiB,
    ):
        self.files = [os.fspath(f) for f in files]
        if store is None:
            bad = [f for f in self.files if not (isinstance(f, str) and "://" in f)]
            if bad:
                raise ValueError(
                    f"ObjectSource needs store= for files that are not URIs (s3://, gs://, az://, http(s)://): {bad[0]!r}"
                )
        for name, value, low in (
            ("coalesce_gap", coalesce_gap, 0),
            ("max_merged_size", max_merged_size, 1),
            ("max_concurrency", max_concurrency, 1),
            ("retries", retries, 0),
            ("prefetch_batches", prefetch_batches, 0),
            ("prefetch_bytes", prefetch_bytes, 0),
        ):
            if int(value) < low:
                raise ValueError(f"{name} must be at least {low}, got {value}")
        self._store_arg = store
        self.storage_options = None if storage_options is None else dict(storage_options)
        self.coalesce_gap, self.max_merged_size = int(coalesce_gap), int(max_merged_size)
        self.max_concurrency, self.retries = int(max_concurrency), int(retries)
        self.backoff, self.backoff_max, self.timeout = float(backoff), float(backoff_max), timeout
        self.retry_if = retry_if
        self.prefetch_batches, self.prefetch_bytes = int(prefetch_batches), int(prefetch_bytes)
        self._counters = _Counters()
        self._lock = threading.Lock()
        self._rt: _Runtime | None = None
        _instances.add(self)

    # ---- per-process runtime ----------------------------------------------------------------------------------

    def _forget_runtime(self) -> None:
        """In a forked child: drop the parent's loop, thread and in-flight state (none of it exists here)."""
        self._lock = threading.Lock()
        self._rt = None
        self._counters = _Counters()

    def _runtime(self) -> _Runtime:
        rt = self._rt
        if rt is not None and rt.pid == os.getpid():
            return rt
        with self._lock:
            rt = self._rt
            if rt is None or rt.pid != os.getpid():
                self._rt = rt = _Runtime(self.max_concurrency)
            return rt

    def _run(self, make: Callable[[_Runtime], Any]):
        rt = self._runtime()
        fut = asyncio.run_coroutine_threadsafe(make(rt), rt.loop)
        try:
            return fut.result()
        except BaseException:
            fut.cancel()
            raise

    def close(self) -> None:
        """Stop this process's event loop and drop its store handles (a later read starts them again)."""
        rt, self._rt = self._rt, None
        if rt is None or rt.pid != os.getpid() or not rt.thread.is_alive():
            return

        async def shutdown():
            tasks = [t for t in asyncio.all_tasks() if t is not asyncio.current_task()]
            for t in tasks:
                t.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)

        coro = shutdown()
        try:
            asyncio.run_coroutine_threadsafe(coro, rt.loop).result(timeout=5)
        except Exception:
            coro.close()
        rt.loop.call_soon_threadsafe(rt.loop.stop)
        rt.thread.join(timeout=5)
        if not rt.thread.is_alive():
            rt.loop.close()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    def __getstate__(self):
        if self._store_arg is not None and not isinstance(self._store_arg, str):
            try:
                pickle.dumps(self._store_arg)
            except Exception as e:
                raise TypeError(
                    f"an ObjectSource over {type(self._store_arg).__name__} cannot be sent to another process ({e}); "
                    "an in-memory store lives in one process: use a LocalStore, a cloud store, or pass its URL"
                ) from e
        return {
            "files": self.files,
            "store": self._store_arg,
            "storage_options": self.storage_options,
            "coalesce_gap": self.coalesce_gap,
            "max_merged_size": self.max_merged_size,
            "max_concurrency": self.max_concurrency,
            "retries": self.retries,
            "backoff": self.backoff,
            "backoff_max": self.backoff_max,
            "timeout": self.timeout,
            "retry_if": self.retry_if,
            "prefetch_batches": self.prefetch_batches,
            "prefetch_bytes": self.prefetch_bytes,
        }

    def __setstate__(self, state):
        self.__init__(**state)

    # ---- one request ------------------------------------------------------------------------------------------

    def _target(self, rt: _Runtime, fid: int) -> tuple[Any, str, str]:
        t = rt.targets.get(fid)
        if t is not None:
            return t
        f = self.files[fid]
        if self._store_arg is not None:
            store = rt.stores.get("")
            if store is None:
                arg = self._store_arg
                store = rt.stores[""] = (
                    open_store(arg, self.storage_options) if isinstance(arg, str) else wrap_store(arg)
                )
            key = split_uri(f)[1] if "://" in f else f.lstrip("/")
        else:
            root, key = split_uri(f)
            store = rt.stores.get(root)
            if store is None:
                store = rt.stores[root] = open_store(root, self.storage_options)
        t = rt.targets[fid] = (store, key, f)
        return t

    async def _get(self, rt: _Runtime, fid: int, start: int, length: int):
        store, key, uri = self._target(rt, fid)
        transient = self.retry_if or is_transient
        attempt = 0
        while True:
            try:
                async with rt.sem:
                    self._counters.begin()
                    try:
                        call = store.get_range(key, start, length)
                        data = await (call if self.timeout is None else asyncio.wait_for(call, self.timeout))
                    finally:
                        self._counters.end()
                got = memoryview(data).nbytes
                if got != length:
                    raise ValueError(
                        f"{uri}: bytes {start}..{start + length} are past the end of the object ({got} read)"
                    )
                self._counters.add(requests=1, fetched=length)
                return data
            except asyncio.CancelledError:
                raise
            except Exception as e:
                if attempt >= self.retries or not transient(e):
                    if hasattr(e, "add_note"):
                        e.add_note(f"ObjectSource: {uri} bytes {start}..{start + length}, attempt {attempt + 1}")
                    raise
                self._counters.add(retries=1)
                await asyncio.sleep(min(self.backoff_max, self.backoff * 2**attempt) * (0.5 + random.random() / 2))
                attempt += 1

    async def _request(self, rt: _Runtime, fid: int, start: int, length: int):
        """One request: the prefetched one if there is one and it worked, else a new one."""
        key = (fid, start, length)
        hit = rt.cache.get(key)
        if hit is not None:
            task = hit[0]
            hit[2] -= 1
            if hit[2] <= 0:
                del rt.cache[key]
                rt.cache_bytes -= hit[1]
            try:
                data = await task
                self._counters.add(prefetch_hits=1)
                return data
            except asyncio.CancelledError:
                if not task.cancelled():
                    raise
            except Exception:
                pass
        return await self._get(rt, fid, start, length)

    # ---- planning the requests of a read ----------------------------------------------------------------------

    def _split(self, c: Coalesced) -> tuple[np.ndarray, ...]:
        """The requests that fetch ``c``'s reads: ``(fid, start, length, read, dst)``, ``dst`` the request's offset in
        its read. A read longer than ``max_merged_size`` is split into equal parts of at most that size."""
        parts = np.maximum(1, -(-c.size // self.max_merged_size))
        read = np.repeat(np.arange(len(c.size), dtype=np.int64), parts)
        j = np.arange(len(read), dtype=np.int64) - np.repeat(np.cumsum(parts) - parts, parts)
        each = np.repeat(-(-c.size // parts), parts)
        dst = j * each
        length = np.minimum(each, np.repeat(c.size, parts) - dst)
        keep = length > 0
        read, dst, length = read[keep], dst[keep], length[keep]
        return c.fid[read], c.offset[read] + dst, length, read, dst

    def _reads(self, fid, offset, size, gap) -> tuple[Coalesced, tuple[np.ndarray, ...], int]:
        gap = self.coalesce_gap if gap is None else int(gap)
        c = coalesce_capped(fid, offset, size, gap, self.max_merged_size)
        useful = int(coalesce(fid, offset, size, 0).size.sum())
        return c, self._split(c), useful

    async def _fetch(self, rt: _Runtime, req: tuple[np.ndarray, ...]) -> list:
        tasks = [
            asyncio.ensure_future(self._request(rt, f, s, n))
            for f, s, n in zip(req[0].tolist(), req[1].tolist(), req[2].tolist())
        ]
        try:
            return await asyncio.gather(*tasks)
        except BaseException:
            for t in tasks:
                t.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            raise

    # ---- the ByteSource contract ------------------------------------------------------------------------------

    def read_ranges(self, fid, offset, size, *, gap: int | None = None) -> tuple[np.ndarray, np.ndarray]:
        """The ranges' bytes in one buffer, and where each range starts in it (as ``LocalSource.read_ranges``).

        ``gap`` replaces ``coalesce_gap`` for this call. The buffer is new on every call.
        """
        fid, offset, size = as_ranges(fid, offset, size)
        if not len(fid):
            return np.empty(0, np.uint8), np.empty(0, np.int64)
        c, req, useful = self._reads(fid, offset, size, gap)
        data = self._run(lambda rt: self._fetch(rt, req))
        at = np.concatenate(([0], np.cumsum(c.size)))
        buf = np.empty(int(at[-1]), np.uint8)
        for d, read, dst, n in zip(data, req[3].tolist(), req[4].tolist(), req[2].tolist()):
            a = int(at[read]) + dst
            buf[a : a + n] = np.frombuffer(d, np.uint8)
        self._counters.add(useful=useful)
        return buf, at[c.read] + c.delta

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
        c, req, useful = self._reads(fid, offset, size, gap)
        data = self._run(lambda rt: self._fetch(rt, req))
        whole: dict[int, np.ndarray] = {}
        first = np.searchsorted(req[3], np.arange(len(c.size)), side="left")
        count = np.bincount(req[3], minlength=len(c.size))
        for r in range(len(c.size)):
            if count[r] == 1:
                whole[r] = np.frombuffer(data[first[r]], np.uint8)
            elif count[r] > 1:
                whole[r] = np.concatenate(
                    [np.frombuffer(data[k], np.uint8) for k in range(first[r], first[r] + count[r])]
                )
        for r, delta, n, d in zip(c.read.tolist(), c.delta.tolist(), size.tolist(), dst.tolist()):
            if n:
                buf[d : d + n] = whole[r][delta : delta + n]
        self._counters.add(useful=useful)

    # ---- prefetch ---------------------------------------------------------------------------------------------

    def prefetch(self, fid, offset, size, *, gap: int | None = None) -> int:
        """Start the requests of this read in the background, so a later ``read_ranges`` / ``read_into`` of the same
        ranges finds them done. Returns how many requests it started; those that would take the prefetched bytes past
        ``prefetch_bytes`` are skipped (the read then fetches them itself)."""
        fid, offset, size = as_ranges(fid, offset, size)
        if not len(fid) or self.prefetch_bytes == 0:
            return 0
        _, req, _ = self._reads(fid, offset, size, gap)

        async def start(rt: _Runtime) -> int:
            started = 0
            for f, s, n in zip(req[0].tolist(), req[1].tolist(), req[2].tolist()):
                key = (f, s, n)
                if key in rt.cache:
                    rt.cache[key][2] += 1
                    continue
                if rt.cache_bytes + n > self.prefetch_bytes:
                    break
                task = asyncio.ensure_future(self._get(rt, f, s, n))
                task.add_done_callback(lambda t: t.cancelled() or t.exception())  # the reader sees it, or nobody does
                rt.cache[key] = [task, n, 1]
                rt.cache_bytes += n
                started += 1
            self._counters.add(prefetch_requests=started)
            return started

        return self._run(start)

    def prefetch_pending(self) -> int:
        """Prefetched requests no read has used yet."""
        rt = self._rt
        return len(rt.cache) if rt is not None and rt.pid == os.getpid() else 0

    def clear_prefetch(self) -> None:
        """Cancel the requests prefetched and not read yet (a new epoch, or a loader that was stopped)."""
        rt = self._rt
        if rt is None or rt.pid != os.getpid() or not rt.cache:
            return

        async def clear(rt: _Runtime):
            for task, _, _ in rt.cache.values():
                task.cancel()
            rt.cache.clear()
            rt.cache_bytes = 0

        self._run(clear)

    # ---- size, metrics, description ---------------------------------------------------------------------------

    def file_size(self, fid: int) -> int:
        """Size in bytes of ``files[fid]`` (one HEAD request, remembered)."""

        async def head(rt: _Runtime) -> int:
            if fid not in rt.sizes:
                store, key, _ = self._target(rt, fid)
                rt.sizes[fid] = await store.head(key)
            return rt.sizes[fid]

        return self._run(head)

    def file_version(self, fid: int) -> tuple[int, str]:
        """``(size, version)`` of ``files[fid]`` (one HEAD request, remembered): the version is a token (ETag and
        modification time where the store reports them) that differs when the object was overwritten."""

        async def head(rt: _Runtime) -> tuple[int, str]:
            if fid not in rt.versions:
                store, key, _ = self._target(rt, fid)
                ask = getattr(store, "head_info", None)
                rt.versions[fid] = await ask(key) if ask is not None else (int(await store.head(key)), "")
                rt.sizes[fid] = rt.versions[fid][0]
            return rt.versions[fid]

        return self._run(head)

    def stats(self) -> SourceStats:
        """Request and byte counters of this process since the source was made or :meth:`reset_stats`."""
        return self._counters.snapshot()

    def reset_stats(self) -> None:
        self._counters.reset()

    def describe(self) -> str:
        arg = self._store_arg
        where = "the files' own URIs" if arg is None else arg if isinstance(arg, str) else repr(arg)
        return (
            f"ObjectSource({len(self.files)} object(s) in {where}; coalesce_gap={_fmt(self.coalesce_gap)}, "
            f"max_merged_size={_fmt(self.max_merged_size)}, max_concurrency={self.max_concurrency}, "
            f"retries={self.retries}, prefetch_batches={self.prefetch_batches})"
        )

    def __repr__(self) -> str:
        return self.describe()


__all__ = ["ObjectSource", "is_remote_uri", "is_transient"]
