"""``ObjectSource``: range reads on ``obstore`` (``MemoryStore``, ``LocalStore`` and a local HTTP server) are the bytes
``LocalSource`` reads; coalescing, the concurrency cap, retries, prefetch and the process lifecycle behave as documented."""

# ruff: noqa: E402  (the imports follow the importorskip check)

from __future__ import annotations

import asyncio
import multiprocessing as mp
import pickle
import threading
import time
import warnings

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st


obstore = pytest.importorskip("obstore")
from obstore.exceptions import NotFoundError
from obstore.store import LocalStore, MemoryStore

from stable_datasets.storage.sources import (
    LocalSource,
    ObjectSource,
    SourceStats,
    coalesce,
    coalesce_capped,
    open_source,
)
from stable_datasets.tests.storage.sources.range_server import range_server


SIZES = (300_000, 70_000, 5_000, 1)


@pytest.fixture(scope="module")
def blobs():
    rng = np.random.default_rng(0)
    return [rng.integers(0, 256, n, dtype=np.uint8) for n in SIZES]


@pytest.fixture
def files(tmp_path, blobs):
    paths = []
    for i, blob in enumerate(blobs):
        p = tmp_path / f"f{i}.bin"
        p.write_bytes(blob.tobytes())
        paths.append(str(p))
    return paths


@pytest.fixture
def keys(files):
    return [f"f{i}.bin" for i in range(len(files))]


@pytest.fixture(params=["memory", "local"])
def store(request, tmp_path, files, blobs):
    """The same four objects in a MemoryStore and in a LocalStore."""
    if request.param == "local":
        return LocalStore(str(tmp_path))
    mem = MemoryStore()
    for i, blob in enumerate(blobs):
        obstore.put(mem, f"f{i}.bin", blob.tobytes())
    return mem


def ranges(n: int, seed: int = 1, hi: int = 3, max_size: int = 3_000):
    """``n`` random ranges inside the first ``hi`` objects."""
    rng = np.random.default_rng(seed)
    fid = rng.integers(0, hi, n)
    limit = np.array(SIZES)[fid]
    size = (rng.random(n) * np.minimum(max_size, limit + 1)).astype(np.int64)
    off = (rng.random(n) * (limit - size + 1)).astype(np.int64)
    return fid, off, size


def check_ranges(buf, start, fid, off, size, blobs):
    for i in range(len(fid)):
        assert buf[start[i] : start[i] + size[i]].tobytes() == blobs[fid[i]][off[i] : off[i] + size[i]].tobytes(), i


# ---- coalesce_capped ------------------------------------------------------------------------------------------

_ranges = st.lists(st.tuples(st.integers(0, 3), st.integers(0, 5000), st.integers(0, 700)), min_size=1, max_size=60)


@settings(max_examples=300, deadline=None)
@given(_ranges, st.integers(0, 2000), st.integers(1, 3000))
def test_capped_reads_cover_every_range_and_bridge_gaps_only_within_the_cap(rs, gap, cap):
    fid, off, size = (np.array([r[i] for r in rs], np.int64) for i in range(3))
    c = coalesce_capped(fid, off, size, gap, cap)
    assert (c.fid[c.read] == fid).all() and (c.delta >= 0).all()
    assert (c.offset[c.read] + c.delta == off).all() and (c.delta + size <= c.size[c.read]).all()
    for i in range(len(c.fid)):
        mine = np.flatnonzero(c.read == i)
        lo = hi = int(c.offset[i])
        for k in mine[np.argsort(off[mine], kind="stable")]:
            a, b = int(off[k]), int(off[k] + size[k])
            if a > hi:  # a gap is bridged only while the read stays within the cap
                assert a - hi <= gap and max(hi, b) - lo <= cap
            hi = max(hi, b)
        assert off[mine].min() == c.offset[i] and (off[mine] + size[mine]).max() == c.offset[i] + c.size[i]
    order = np.lexsort((c.offset, c.fid))
    f, a, n = c.fid[order], c.offset[order], c.size[order]
    same = f[1:] == f[:-1]
    assert (a[1:][same] >= (a[:-1] + n[:-1])[same]).all()  # reads of one object do not overlap


@settings(max_examples=100, deadline=None)
@given(_ranges, st.integers(0, 2000))
def test_without_a_cap_it_is_plain_coalesce(rs, gap):
    fid, off, size = (np.array([r[i] for r in rs], np.int64) for i in range(3))
    a, b = coalesce_capped(fid, off, size, gap, None), coalesce(fid, off, size, gap)
    assert a.size.tolist() == b.size.tolist() and a.read.tolist() == b.read.tolist()


def test_the_cap_stops_a_wide_gap_from_being_bridged():
    fid, off, size = [0, 0, 0], [0, 600, 1200], [500, 500, 500]
    assert coalesce_capped(fid, off, size, 200, None).size.tolist() == [1700]
    assert coalesce_capped(fid, off, size, 200, 1100).size.tolist() == [1100, 500]
    assert coalesce_capped(fid, off, size, 200, 400).size.tolist() == [500, 500, 500]


# ---- the ByteSource contract ----------------------------------------------------------------------------------


def test_read_ranges_gives_the_bytes_localsource_reads(store, keys, files, blobs):
    src = ObjectSource(keys, store, coalesce_gap=100, max_merged_size=2_000)
    fid, off, size = ranges(400)
    buf, start = src.read_ranges(fid, off, size)
    check_ranges(buf, start, fid, off, size, blobs)
    buf2, start2 = LocalSource(files).read_ranges(fid, off, size, gap=100)
    for i in range(len(fid)):
        assert buf[start[i] : start[i] + size[i]].tobytes() == buf2[start2[i] : start2[i] + size[i]].tobytes()


def test_read_into_places_every_range_where_asked(store, keys, blobs):
    src = ObjectSource(keys, store, coalesce_gap=1_000, max_merged_size=4_000)
    fid, off, size = ranges(300, seed=2)
    dst = np.cumsum(size) - size
    buf = np.full(int(size.sum()) + 7, 0xAB, np.uint8)
    src.read_into(fid, off, size, buf, dst)
    for i in range(len(fid)):
        assert buf[dst[i] : dst[i] + size[i]].tobytes() == blobs[fid[i]][off[i] : off[i] + size[i]].tobytes()
    assert (buf[int(size.sum()) :] == 0xAB).all()
    with pytest.raises(ValueError, match="outside the buffer"):
        src.read_into([0], [0], [10], np.zeros(5, np.uint8), [0])
    with pytest.raises(ValueError, match="one destination"):
        src.read_into([0, 0], [0, 5], [1, 1], np.zeros(5, np.uint8), [0])


def test_overlapping_duplicate_and_empty_ranges(store, keys, blobs):
    src = ObjectSource(keys, store)
    fid, off, size = [0, 0, 0, 1, 1, 3], [10, 10, 5, 0, 70_000 - 1, 0], [20, 20, 40, 0, 1, 1]
    buf, start = src.read_ranges(fid, off, size)
    check_ranges(buf, start, fid, off, size, blobs)
    assert src.read_ranges([], [], [])[0].size == 0
    assert src.stats().useful_bytes == 40 + 1 + 1


def test_a_range_longer_than_max_merged_size_is_split_into_parallel_requests(store, keys, blobs):
    src = ObjectSource(keys, store, max_merged_size=100_000)
    buf, start = src.read_ranges([0], [1_000], [250_000])
    assert buf[start[0] : start[0] + 250_000].tobytes() == blobs[0][1_000:251_000].tobytes()
    s = src.stats()
    assert s.requests == 3 and s.fetched_bytes == s.useful_bytes == 250_000 and s.wasted_ratio == 0


def test_rejects_bad_arguments(keys, store):
    with pytest.raises(ValueError, match="needs store"):
        ObjectSource(["relative/key"])
    for name in ("coalesce_gap", "max_merged_size", "max_concurrency", "retries", "prefetch_batches"):
        with pytest.raises(ValueError, match=name):
            ObjectSource(keys, store, **{name: -1})
    with pytest.raises(ValueError, match="max_merged_size"):
        ObjectSource(keys, store, max_merged_size=0)
    src = ObjectSource(keys, store)
    with pytest.raises(ValueError, match=">= 0"):
        src.read_ranges([0], [-1], [1])


# ---- coalescing, wasted bytes, request counts -----------------------------------------------------------------


def _ten_ranges():
    return np.zeros(10, np.int64), np.arange(10) * 200, np.full(10, 100)


@pytest.mark.parametrize(
    "gap,requests,fetched",
    [(0, 10, 1000), (99, 10, 1000), (100, 1, 1900), (150, 1, 1900)],
)
def test_coalesce_gap_trades_requests_for_wasted_bytes(store, keys, gap, requests, fetched):
    src = ObjectSource(keys, store, coalesce_gap=gap)
    src.read_ranges(*_ten_ranges())
    s = src.stats()
    assert (s.requests, s.useful_bytes, s.fetched_bytes) == (requests, 1000, fetched)
    assert s.wasted_bytes == fetched - 1000 and s.wasted_ratio == pytest.approx((fetched - 1000) / fetched)


def test_max_merged_size_bounds_the_bytes_one_request_wastes(store, keys):
    src = ObjectSource(keys, store, coalesce_gap=100, max_merged_size=500)
    src.read_ranges(*_ten_ranges())
    s = src.stats()
    assert s.requests == 4  # 100+100+100+100+100 (500 with gaps: 3 ranges = 500), 3 + 3 + 3 + 1
    assert s.fetched_bytes <= 4 * 500 and s.useful_bytes == 1000


def test_per_call_gap_overrides_the_default(store, keys):
    src = ObjectSource(keys, store, coalesce_gap=0)
    src.read_ranges(*_ten_ranges(), gap=100)
    assert src.stats().requests == 1


def test_stats_snapshots_subtract_and_reset(store, keys):
    src = ObjectSource(keys, store)
    before = src.stats()
    assert isinstance(before, SourceStats) and before.requests == 0 and before.wasted_ratio == 0
    src.read_ranges(*_ten_ranges())
    delta = src.stats() - before
    assert delta.requests == src.stats().requests > 0 and delta.io_seconds > 0 and delta.requests_per_sec > 0
    assert "requests=" in str(delta) and "wasted=" in str(delta)
    src.reset_stats()
    assert src.stats().requests == 0 and src.stats().fetched_bytes == 0


# ---- concurrency ----------------------------------------------------------------------------------------------


class Probe:
    """Wraps ``obstore.get_range_async`` to track the requests in flight, failing the first ``fail`` calls."""

    def __init__(self, monkeypatch, delay: float = 0.02, fail: int = 0, error: Exception | None = None):
        self.real = obstore.get_range_async
        self.inflight = self.peak = self.calls = 0
        self.fail, self.error, self.delay = fail, error or ConnectionError("reset by peer"), delay
        self.lock = threading.Lock()
        monkeypatch.setattr(obstore, "get_range_async", self)

    async def __call__(self, store, key, **kw):
        with self.lock:
            self.calls += 1
            self.inflight += 1
            self.peak = max(self.peak, self.inflight)
            failing = self.fail > 0
            self.fail -= failing
        try:
            await asyncio.sleep(self.delay)
            if failing:
                raise self.error
            return await self.real(store, key, **kw)
        finally:
            with self.lock:
                self.inflight -= 1


@pytest.mark.parametrize("cap", [1, 3, 8])
def test_max_concurrency_caps_requests_in_flight(monkeypatch, store, keys, blobs, cap):
    probe = Probe(monkeypatch)
    src = ObjectSource(keys, store, max_concurrency=cap, coalesce_gap=0)
    fid, off, size = np.zeros(40, np.int64), np.arange(40) * 500, np.full(40, 100)
    buf, start = src.read_ranges(fid, off, size)
    check_ranges(buf, start, fid, off, size, blobs)
    assert probe.calls == 40 and probe.peak == cap


def test_the_cap_holds_across_threads_and_prefetch(monkeypatch, store, keys):
    probe = Probe(monkeypatch)
    src = ObjectSource(keys, store, max_concurrency=4, coalesce_gap=0)
    fid, off, size = np.zeros(30, np.int64), np.arange(30) * 500, np.full(30, 100)
    src.prefetch(fid, off + 20_000, size)
    threads = [threading.Thread(target=src.read_ranges, args=(fid, off + 100_000 * (i % 2), size)) for i in range(3)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert probe.peak == 4


# ---- retries --------------------------------------------------------------------------------------------------


def test_transient_errors_are_retried_with_backoff(monkeypatch, store, keys, blobs):
    probe = Probe(monkeypatch, delay=0, fail=3)
    src = ObjectSource(keys, store, retries=4, backoff=0.05, coalesce_gap=0)
    t0 = time.perf_counter()
    buf, start = src.read_ranges([0], [100], [200])
    waited = time.perf_counter() - t0
    assert buf[:200].tobytes() == blobs[0][100:300].tobytes()
    assert probe.calls == 4 and src.stats().retries == 3 and src.stats().requests == 1
    assert waited >= 0.5 * 0.05 * (1 + 2 + 4) * 0.99  # exponential: 0.05, 0.1, 0.2 s, each jittered down to half


def test_retries_are_bounded_and_the_last_error_surfaces(monkeypatch, store, keys):
    probe = Probe(monkeypatch, delay=0, fail=100)
    src = ObjectSource(keys, store, retries=2, backoff=0.001)
    with pytest.raises(ConnectionError, match="reset by peer"):
        src.read_ranges([0], [0], [10])
    assert probe.calls == 3 and src.stats().retries == 2 and src.stats().requests == 0


def test_a_missing_object_fails_at_once_without_retries(monkeypatch, store):
    probe = Probe(monkeypatch, delay=0)
    src = ObjectSource(["nope.bin"], store, retries=5, backoff=0.001)
    with pytest.raises(FileNotFoundError):
        src.read_ranges([0], [0], [10])
    assert probe.calls == 1 and src.stats().retries == 0


@pytest.mark.parametrize("error", [PermissionError("denied"), ValueError("bad range"), NotFoundError("gone")])
def test_permanent_errors_are_not_retried(monkeypatch, store, keys, error):
    probe = Probe(monkeypatch, delay=0, fail=1, error=error)
    src = ObjectSource(keys, store, retries=5, backoff=0.001)
    with pytest.raises(type(error)):
        src.read_ranges([0], [0], [10])
    assert probe.calls == 1


def test_a_range_past_the_end_of_the_object_is_an_error_not_a_short_read(store, keys):
    src = ObjectSource(keys, store, retries=3, backoff=0.001)
    with pytest.raises(Exception, match="past the end|Invalid range"):
        src.read_ranges([3], [0], [5])
    with pytest.raises(Exception, match="past the end|Invalid range"):
        src.read_ranges([0], [SIZES[0] - 5], [10])
    assert src.stats().retries == 0


def test_an_attempt_that_times_out_is_retried(monkeypatch, store, keys, blobs):
    real = obstore.get_range_async
    calls = []

    async def slow_first(store, key, **kw):
        calls.append(1)
        if len(calls) == 1:
            await asyncio.sleep(5)
        return await real(store, key, **kw)

    monkeypatch.setattr(obstore, "get_range_async", slow_first)
    src = ObjectSource(keys, store, timeout=0.1, backoff=0.001)
    buf, _ = src.read_ranges([0], [0], [10])
    assert buf.tobytes() == blobs[0][:10].tobytes() and src.stats().retries == 1


def test_retry_if_replaces_the_classifier(monkeypatch, store, keys):
    probe = Probe(monkeypatch, delay=0, fail=2, error=KeyError("custom"))
    src = ObjectSource(keys, store, backoff=0.001, retry_if=lambda e: isinstance(e, KeyError))
    src.read_ranges([0], [0], [10])
    assert probe.calls == 3


def test_one_failing_request_cancels_the_rest_of_the_read(monkeypatch, store, keys):
    probe = Probe(monkeypatch, delay=0.05, fail=1, error=PermissionError("denied"))
    src = ObjectSource(keys, store, max_concurrency=2, coalesce_gap=0)
    fid, off, size = np.zeros(50, np.int64), np.arange(50) * 500, np.full(50, 10)
    with pytest.raises(PermissionError):
        src.read_ranges(fid, off, size)
    time.sleep(0.2)
    assert probe.calls < 10 and probe.inflight == 0
    buf, _ = src.read_ranges(fid[:2], off[:2], size[:2])  # the source still works
    assert len(buf) == 20


# ---- prefetch -------------------------------------------------------------------------------------------------


def test_prefetched_reads_are_served_without_new_requests(monkeypatch, store, keys, blobs):
    probe = Probe(monkeypatch, delay=0)
    src = ObjectSource(keys, store, coalesce_gap=0)
    fid, off, size = ranges(60, seed=3)
    started = src.prefetch(fid, off, size)
    assert started > 0 and src.stats().prefetch_requests == started
    time.sleep(0.2)
    calls = probe.calls
    buf, start = src.read_ranges(fid, off, size)
    check_ranges(buf, start, fid, off, size, blobs)
    assert probe.calls == calls  # every request of the read was already done
    s = src.stats()
    assert s.prefetch_hits == started and s.wasted_ratio < 1
    buf, start = src.read_ranges(fid, off, size)  # a prefetched request is used once
    assert probe.calls == calls + started


def test_prefetch_overlaps_the_wait_with_other_work(monkeypatch, store, keys):
    Probe(monkeypatch, delay=0.2)
    src = ObjectSource(keys, store, coalesce_gap=0)
    fid, off, size = np.zeros(3, np.int64), np.array([0, 1000, 2000]), np.full(3, 10)
    src.prefetch(fid, off, size)
    time.sleep(0.3)  # "decode": the network fetched meanwhile
    t0 = time.perf_counter()
    src.read_ranges(fid, off, size)
    assert time.perf_counter() - t0 < 0.1
    t0 = time.perf_counter()
    src.read_ranges(fid, off + 5000, size)
    assert time.perf_counter() - t0 >= 0.2


def test_prefetch_respects_its_byte_budget(store, keys):
    src = ObjectSource(keys, store, coalesce_gap=0, prefetch_bytes=1_000)
    fid, off, size = np.zeros(10, np.int64), np.arange(10) * 500, np.full(10, 300)
    assert src.prefetch(fid, off, size) == 3
    assert src.prefetch(fid, off, size) == 0  # already requested; none added
    ObjectSource(keys, store, prefetch_bytes=0).prefetch(fid, off, size) == 0


def test_clear_prefetch_cancels_and_a_later_read_fetches_directly(monkeypatch, store, keys, blobs):
    Probe(monkeypatch, delay=0.05)
    src = ObjectSource(keys, store, coalesce_gap=0)
    fid, off, size = ranges(20, seed=4)
    src.prefetch(fid, off, size)
    src.clear_prefetch()
    buf, start = src.read_ranges(fid, off, size)
    check_ranges(buf, start, fid, off, size, blobs)
    assert src.stats().prefetch_hits == 0


def test_a_failed_prefetch_falls_back_to_a_fresh_request(monkeypatch, store, keys, blobs):
    Probe(monkeypatch, delay=0, fail=1, error=PermissionError("denied"))
    src = ObjectSource(keys, store, coalesce_gap=0)
    src.prefetch([0], [0], [10])
    time.sleep(0.1)
    buf, _ = src.read_ranges([0], [0], [10])
    assert buf.tobytes() == blobs[0][:10].tobytes() and src.stats().prefetch_hits == 0


# ---- processes and threads -------------------------------------------------------------------------------------


def _digest(source, fid, off, size, queue=None):
    buf, start = source.read_ranges(fid, off, size)
    out = b"".join(buf[start[i] : start[i] + size[i]].tobytes() for i in range(len(fid)))
    if queue is None:
        return out
    queue.put(out)


def test_it_pickles_as_its_arguments_and_reads_in_a_new_process(tmp_path, keys, blobs):
    src = ObjectSource(keys, LocalStore(str(tmp_path)), coalesce_gap=7, max_concurrency=5, prefetch_batches=3)
    fid, off, size = ranges(50)
    want = _digest(src, fid, off, size)  # the loop thread now runs in this process
    clone = pickle.loads(pickle.dumps(src))
    assert (clone.coalesce_gap, clone.max_concurrency, clone.prefetch_batches, clone.files) == (7, 5, 3, keys)
    assert clone.stats().requests == 0
    assert _digest(clone, fid, off, size) == want
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    p = ctx.Process(target=_digest, args=(src, fid, off, size, q))
    p.start()
    got = q.get(timeout=60)
    p.join(30)
    assert p.exitcode == 0 and got == want


FORK_SCRIPT = """
import multiprocessing as mp, sys, warnings
warnings.simplefilter("ignore")
from obstore.store import LocalStore
from stable_datasets.storage.sources import ObjectSource

def pieces(src):
    buf, start = src.read_ranges([0, 0], [10, 500], [20, 30])
    return buf[start[0] : start[0] + 20].tobytes() + buf[start[1] : start[1] + 30].tobytes()

def read(src, q):
    try:
        q.put(pieces(src))
    except BaseException as e:
        q.put(repr(e))

root = sys.argv[1]
src = ObjectSource(["a.bin"], LocalStore(root))
ctx = mp.get_context("fork")
q = ctx.Queue()
p = ctx.Process(target=read, args=(src, q))
p.start()
child = q.get(timeout=60)
p.join(30)
parent = pieces(src)
assert child == parent and len(parent) == 50, (child, parent)
q = ctx.Queue()
p = ctx.Process(target=read, args=(src, q))
p.start()
second = q.get(timeout=60)
p.join(30)
print("OK" if "spawn" in second and "forked" in second else "BAD " + second)
"""


def test_a_child_forked_before_any_remote_read_makes_its_own_loop(tmp_path, blobs):
    """In a fresh interpreter, the child of a fork that happened before obstore was used reads normally; once the
    parent has read, a forked child gets a clear error instead of hanging in obstore's dead runtime."""
    import subprocess
    import sys

    (tmp_path / "a.bin").write_bytes(blobs[0].tobytes())
    done = subprocess.run(
        [sys.executable, "-c", FORK_SCRIPT, str(tmp_path)], capture_output=True, text=True, timeout=120
    )
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == "OK", done.stdout


def _read_or_report(source, queue):
    try:
        queue.put(source.read_ranges([0], [0], [4])[0].tobytes())
    except BaseException as e:  # noqa: BLE001
        queue.put(repr(e))


def test_a_forked_child_of_a_process_that_used_obstore_fails_loudly(tmp_path, keys, blobs):
    src = ObjectSource(keys, LocalStore(str(tmp_path)))
    src.read_ranges([0], [0], [4])  # the parent's obstore runtime is running
    ctx = mp.get_context("fork")
    q = ctx.Queue()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)  # fork with threads (the parent's loop thread)
        p = ctx.Process(target=_read_or_report, args=(src, q))
        p.start()
    got = q.get(timeout=60)
    p.join(30)
    assert "does not survive fork" in got and "spawn" in got
    assert src.read_ranges([0], [0], [4])[0].tobytes() == blobs[0][:4].tobytes()  # the parent is untouched


def test_an_in_memory_store_cannot_be_sent_to_another_process(keys):
    src = ObjectSource(keys, MemoryStore())
    with pytest.raises(TypeError, match="cannot be sent to another process"):
        pickle.dumps(src)


def test_a_url_store_pickles(tmp_path, blobs):
    (tmp_path / "x.bin").write_bytes(blobs[1].tobytes())
    src = pickle.loads(pickle.dumps(ObjectSource(["x.bin"], f"file://{tmp_path}")))
    assert src.read_ranges([0], [5], [10])[0].tobytes() == blobs[1][5:15].tobytes()


def test_it_works_inside_a_running_event_loop_and_from_many_threads(store, keys, blobs):
    src = ObjectSource(keys, store, coalesce_gap=50)
    fid, off, size = ranges(80, seed=5)

    async def main():
        buf, start = src.read_ranges(fid, off, size)
        check_ranges(buf, start, fid, off, size, blobs)

    asyncio.run(main())
    errors = []

    def worker(seed):
        try:
            f, o, s = ranges(60, seed=seed)
            buf, start = src.read_ranges(f, o, s)
            check_ranges(buf, start, f, o, s, blobs)
        except BaseException as e:  # noqa: BLE001
            errors.append(e)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(8)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert not errors


def test_close_stops_the_loop_and_a_later_read_starts_it_again(store, keys, blobs):
    src = ObjectSource(keys, store)
    src.read_ranges([0], [0], [10])
    (thread,) = (t for t in threading.enumerate() if t.name == "sds-object-source" and t is src._rt.thread)
    src.close()
    thread.join(5)
    assert not thread.is_alive()
    buf, _ = src.read_ranges([0], [0], [10])
    assert buf.tobytes() == blobs[0][:10].tobytes()
    src.close()


def test_file_size(store, keys):
    src = ObjectSource(keys, store)
    assert [src.file_size(i) for i in range(4)] == list(SIZES)


# ---- URIs: obstore stores made from the files' own locations ----------------------------------------------------


def test_uris_resolve_to_a_store_each(tmp_path, blobs):
    (tmp_path / "a.bin").write_bytes(blobs[0].tobytes())
    (tmp_path / "b.bin").write_bytes(blobs[1].tobytes())
    src = ObjectSource([f"file://{tmp_path}/a.bin", f"file://{tmp_path}/b.bin"])
    fid, off, size = ranges(40, hi=2, seed=6)
    buf, start = src.read_ranges(fid, off, size)
    check_ranges(buf, start, fid, off, size, blobs)


def test_a_store_url_gives_keys_relative_to_its_prefix(tmp_path, blobs):
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "a.bin").write_bytes(blobs[0].tobytes())
    src = ObjectSource(["a.bin"], f"file://{tmp_path}/sub")
    assert src.read_ranges([0], [3], [5])[0].tobytes() == blobs[0][3:8].tobytes()


def test_http_range_requests_hit_a_server_with_the_coalesced_ranges(blobs):
    with range_server({"pack.bin": blobs[0].tobytes()}) as server:
        src = ObjectSource([f"{server.url}/pack.bin"], coalesce_gap=50)
        fid, off, size = [0, 0, 0], [0, 120, 10_000], [100, 100, 40]
        buf, start = src.read_ranges(fid, off, size)
        check_ranges(buf, start, fid, off, size, blobs[:1] * 1)
        assert sorted(server.requests) == ["bytes=0-219", "bytes=10000-10039"]
        s = src.stats()
        assert s.requests == 2 and s.fetched_bytes == 260 and s.useful_bytes == 240
        assert src.file_size(0) == SIZES[0]
        with pytest.raises(FileNotFoundError):
            ObjectSource([f"{server.url}/nope.bin"]).read_ranges([0], [0], [1])


def test_open_source_picks_the_source_by_location(tmp_path, files, keys, store):
    assert isinstance(open_source(files), LocalSource)
    assert isinstance(open_source([f"file://{files[0]}"]), LocalSource)
    assert open_source([f"file://{files[0]}"]).files == [files[0]]
    for uri in ("s3://b/k", "gs://b/k", "az://c/k", "http://h/k", "https://h/k"):
        assert isinstance(open_source([uri]), ObjectSource)
    assert isinstance(open_source(keys, store=store, max_concurrency=2), ObjectSource)
    assert open_source(["s3://b/k"], max_concurrency=2).max_concurrency == 2
    assert open_source(files, threads=3).threads == 3
    with pytest.raises(ValueError, match="mix"):
        open_source(["s3://b/k", files[0]])
    with pytest.raises(ValueError, match="storage_options"):
        open_source(files, storage_options={"region": "x"})


def test_describe_names_the_knobs(store, keys):
    text = ObjectSource(keys, store, coalesce_gap=1 << 20, max_merged_size=8 << 20).describe()
    assert "4 object(s)" in text and "coalesce_gap=1 MiB" in text and "max_merged_size=8 MiB" in text
    assert repr(ObjectSource(["s3://b/k"])).startswith("ObjectSource(1 object(s) in the files' own URIs")
