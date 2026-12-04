"""``CachedSource``: a node-wide immutable block cache in front of any ByteSource.

Invariants: the bytes are the upstream's; a second pass reads nothing from the upstream; a block is fetched once however
many threads and processes want it (H.1: processes racing on uncached blocks); the budget holds under thrash and LRU
order decides what goes; a process killed mid-fill leaves nothing that a restart does not clean; and eviction can never
delete the only copy of local data.
"""

# ruff: noqa: E402  (the imports follow the importorskip check)

from __future__ import annotations

import multiprocessing as mp
import os
import pickle
import threading
import time

import numpy as np
import pytest

from stable_datasets.storage.sources import CachedSource, CacheStats, LocalSource, SourceStats, open_source
from stable_datasets.storage.sources.cached import MARKER, parse_bytes
from stable_datasets.tests.storage.sources import _cache_workers as w


BS = 16384
SIZES = (100_000, 40_000, 3 * BS, 1, 5000)  # blocks: 7, 3, 3 (exact multiple), 1, 1


@pytest.fixture(scope="module")
def blobs():
    rng = np.random.default_rng(0)
    return [rng.integers(0, 256, n, dtype=np.uint8) for n in SIZES]


@pytest.fixture
def files(tmp_path, blobs):
    data = tmp_path / "data"
    data.mkdir()
    paths = []
    for i, blob in enumerate(blobs):
        p = data / f"f{i}.bin"
        p.write_bytes(blob.tobytes())
        paths.append(str(p))
    return paths


@pytest.fixture
def log(tmp_path):
    return str(tmp_path / "upstream.log")


def make(files, tmp_path, log, *, name="cache", delay=0.0, **kw):
    kw.setdefault("block_size", BS)
    kw.setdefault("cache_limit", 1 << 30)
    kw.setdefault("touch_interval", 0)
    return CachedSource(w.LoggedFiles(files, log, delay), str(tmp_path / name), **kw)


def upstream_calls(log):
    return len(w.read_log(log)) if os.path.exists(log) else 0


def ranges(n, seed=1, max_size=40_000):
    rng = np.random.default_rng(seed)
    fid = rng.integers(0, len(SIZES), n)
    limit = np.array(SIZES)[fid]
    size = (rng.random(n) * np.minimum(max_size, limit + 1)).astype(np.int64)
    off = (rng.random(n) * (limit - size + 1)).astype(np.int64)
    return fid, off, size


def check(buf, start, fid, off, size, blobs):
    for i in range(len(fid)):
        assert buf[start[i] : start[i] + size[i]].tobytes() == blobs[fid[i]][off[i] : off[i] + size[i]].tobytes(), i


def blk_files(cache):
    return sorted(
        os.path.join(root, f) for root, _, names in os.walk(cache.cache_dir) for f in names if f.endswith(".blk")
    )


def leftovers(cache):
    return [
        os.path.join(root, f)
        for root, _, names in os.walk(cache.cache_dir)
        for f in names
        if f.endswith((".tmp", ".filling")) and not f.startswith("meta.json")
    ]


# ---- the bytes ----------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("mode", ["block", "fragment"])
@pytest.mark.parametrize("seed", [1, 2, 3])
def test_bytes_are_the_upstreams_whatever_the_ranges(files, blobs, tmp_path, log, mode, seed):
    source = make(files, tmp_path, log, mode=mode, warm_blocking=(mode == "fragment"))
    fid, off, size = ranges(200, seed)
    for _ in range(2):  # cold, then warm
        buf, start = source.read_ranges(fid, off, size)
        check(buf, start, fid, off, size, blobs)


def test_ranges_spanning_blocks_empty_ranges_and_file_ends(files, blobs, tmp_path, log):
    source = make(files, tmp_path, log)
    fid = np.array([0, 0, 1, 2, 2, 3, 4, 0, 1])
    off = np.array([BS - 5, 0, 0, 0, BS, 0, 4999, 99_999, 40_000 - 7])
    size = np.array([10, 100_000, 40_000, 3 * BS, 0, 1, 1, 1, 7])
    buf, start = source.read_ranges(fid, off, size)
    check(buf, start, fid, off, size, blobs)
    assert source.read_ranges([], [], [])[0].size == 0


def test_a_range_past_the_end_of_a_file_raises(files, tmp_path, log):
    source = make(files, tmp_path, log)
    with pytest.raises(ValueError, match="past the end"):
        source.read_ranges([3], [0], [2])


def test_read_into_places_bytes_where_asked(files, blobs, tmp_path, log):
    source = make(files, tmp_path, log)
    fid, off, size = ranges(30, 5, max_size=2000)
    dst = np.concatenate(([0], np.cumsum(size + 3)[:-1]))
    buf = np.full(int((size + 3).sum()), 7, np.uint8)
    source.read_into(fid, off, size, buf, dst)
    for i in range(len(fid)):
        assert buf[dst[i] : dst[i] + size[i]].tobytes() == blobs[fid[i]][off[i] : off[i] + size[i]].tobytes()
        assert (buf[dst[i] + size[i] : dst[i] + size[i] + 3] == 7).all()


def test_it_wraps_a_localsource_and_an_objectsource_transparently(files, blobs, tmp_path):
    obstore = pytest.importorskip("obstore")
    from obstore.store import LocalStore

    from stable_datasets.storage.sources import ObjectSource

    fid, off, size = ranges(150, 9)
    data = tmp_path / "data"
    upstream = ObjectSource([os.path.basename(f) for f in files], LocalStore(str(data)), coalesce_gap=0)
    del obstore
    cached = CachedSource(upstream, str(tmp_path / "oc"), cache_limit=1 << 30, block_size=BS, touch_interval=0)
    assert cached.files == upstream.files
    want = LocalSource(files).read_ranges(fid, off, size)
    got = cached.read_ranges(fid, off, size)
    for i in range(len(fid)):
        assert (
            got[0][got[1][i] : got[1][i] + size[i]].tobytes() == want[0][want[1][i] : want[1][i] + size[i]].tobytes()
        )
    before = upstream.stats().requests
    assert before > 0
    cached.read_ranges(fid, off, size)
    assert upstream.stats().requests == before, "the second pass must not touch the object store"
    cached.close()


# ---- hits, misses and metrics ---------------------------------------------------------------------------------------


def test_a_second_pass_reads_only_local_blocks(files, blobs, tmp_path, log):
    source = make(files, tmp_path, log)
    fid, off, size = ranges(300, 4)
    source.read_ranges(fid, off, size)
    calls = upstream_calls(log)
    assert calls > 0
    first = source.stats()
    buf, start = source.read_ranges(fid, off, size)
    check(buf, start, fid, off, size, blobs)
    assert upstream_calls(log) == calls, "an epoch over cached blocks must not fetch anything upstream"
    delta = source.stats() - first
    assert isinstance(delta, CacheStats)
    assert delta.misses == 0 and delta.fills == 0 and delta.upstream_bytes == 0 and delta.hit_ratio == 1.0
    assert delta.cached_bytes == delta.requested_bytes == int(size.sum())


def test_every_block_is_fetched_once_and_whole(files, tmp_path, log):
    source = make(files, tmp_path, log)
    fid, off, size = ranges(400, 6)
    source.read_ranges(fid, off, size)
    source.read_ranges(fid, off, size)
    seen = [(f, o) for _, f, o, _ in w.read_log(log)]
    assert len(seen) == len(set(seen)) == len(blk_files(source))
    for _, f, o, n in w.read_log(log):
        assert o % BS == 0 and n == min(BS, SIZES[f] - o), "a block is fetched whole, at its aligned offset"


def test_stats_report_hits_misses_bytes_and_the_upstream(files, tmp_path, log):
    source = make(files, tmp_path, log)
    s0 = source.stats()
    assert s0.hit_ratio == 0.0 and s0.upstream is None  # LoggedFiles keeps no stats
    source.read_ranges([0], [0], [10])
    s1 = source.stats()
    assert (s1.misses, s1.hits, s1.fills) == (1, 0, 1) and s1.upstream_bytes == BS and s1.requested_bytes == 10
    source.read_ranges([0], [5], [10])
    s2 = source.stats() - s1
    assert (s2.hits, s2.misses) == (1, 0) and s2.hit_ratio == 1.0
    assert s2.resident_bytes == BS and s2.cache_limit == 1 << 30
    assert "hit ratio" in str(s2) and "evictions=0" in str(s2)
    source.reset_stats()
    assert source.stats().lookups == 0


def test_stats_carry_the_upstream_stats_when_it_keeps_them(files, tmp_path):
    pytest.importorskip("obstore")
    from obstore.store import LocalStore

    from stable_datasets.storage.sources import ObjectSource

    upstream = ObjectSource([os.path.basename(f) for f in files], LocalStore(os.path.dirname(files[0])))
    cached = CachedSource(upstream, str(tmp_path / "c"), cache_limit=1 << 30, block_size=BS)
    before = cached.stats()
    cached.read_ranges([0, 1], [0, 0], [10, 10])
    delta = cached.stats() - before
    assert isinstance(delta.upstream, SourceStats) and delta.upstream.requests >= 1
    assert delta.upstream.fetched_bytes == delta.upstream_bytes
    cached.close()


def test_describe_and_repr_name_the_mode_limit_and_upstream(files, tmp_path, log):
    source = make(files, tmp_path, log, cache_limit="64KiB")
    text = source.describe()
    assert "block mode" in text and "16 KiB blocks" in text and "limit 64 KiB" in text and "LoggedFiles" in text
    assert repr(source) == text


# ---- coalescing ---------------------------------------------------------------------------------------------------


def test_threads_wanting_the_same_missing_blocks_fetch_each_once(files, blobs, tmp_path, log):
    source = make(files, tmp_path, log, delay=0.05)
    fid, off, size = ranges(60, 11)
    errors, barrier = [], threading.Barrier(8)

    def run():
        try:
            barrier.wait()
            buf, start = source.read_ranges(fid, off, size)
            check(buf, start, fid, off, size, blobs)
        except BaseException as e:
            errors.append(e)

    threads = [threading.Thread(target=run) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(60)
    assert not any(t.is_alive() for t in threads), "deadlock"
    assert not errors, errors
    seen = [(f, o) for _, f, o, _ in w.read_log(log)]
    assert len(seen) == len(set(seen)), "a block was fetched twice"
    assert source.stats().coalesced > 0, "the threads must have waited on each other's fills"


# ---- upstreams that reuse their buffer --------------------------------------------------------------------------------


class SharedBufferFiles:
    """A ByteSource with only ``read_ranges``, whose one buffer is reused by every call (as ``LocalSource``'s is), and
    that pauses between filling it and returning, so a second thread's call overwrites it unless the cache is careful."""

    def __init__(self, files):
        self.files = list(files)
        self.buf = np.zeros(0, np.uint8)

    def read_ranges(self, fid, offset, size, *, gap=0):
        fid, offset, size = (np.asarray(x, np.int64).reshape(-1) for x in (fid, offset, size))
        start = np.concatenate(([0], np.cumsum(size)[:-1])).astype(np.int64)
        self.buf = np.empty(int(size.sum()), np.uint8) if len(self.buf) < size.sum() else self.buf
        for f, o, n, s in zip(fid.tolist(), offset.tolist(), size.tolist(), start.tolist()):
            with open(self.files[f], "rb") as fh:
                fh.seek(o)
                self.buf[s : s + n] = np.frombuffer(fh.read(n), np.uint8)
        time.sleep(0.002)
        return self.buf[: int(size.sum())], start


def hammer(source, blobs, threads=8, rounds=25):
    errors = []
    barrier = threading.Barrier(threads)

    def run(seed):
        try:
            barrier.wait()
            for k in range(rounds):
                fid, off, size = ranges(12, seed * 1000 + k)
                buf, start = source.read_ranges(fid, off, size)
                check(buf, start, fid, off, size, blobs)
                source.prefetch(*ranges(12, seed * 1000 + k + 500))
        except BaseException as e:
            errors.append(e)

    ts = [threading.Thread(target=run, args=(i,)) for i in range(threads)]
    for t in ts:
        t.start()
    for t in ts:
        t.join(120)
    assert not any(t.is_alive() for t in ts), "deadlock"
    source.wait_prefetch(60)
    assert not errors, errors[0]


def test_threads_and_background_fetches_do_not_share_an_upstream_buffer_that_is_reused(files, blobs, tmp_path):
    hammer(CachedSource(SharedBufferFiles(files), str(tmp_path / "c"), cache_limit=1 << 30, block_size=BS), blobs)


def test_a_localsource_upstream_is_safe_under_concurrent_reads_and_prefetch(files, blobs, tmp_path):
    hammer(CachedSource(LocalSource(files), str(tmp_path / "c"), cache_limit=1 << 30, block_size=BS), blobs)


def test_the_same_holds_through_a_thrashing_cache_and_in_fragment_mode(files, blobs, tmp_path):
    hammer(CachedSource(LocalSource(files), str(tmp_path / "t"), cache_limit=3 * BS, block_size=BS), blobs)
    hammer(CachedSource(SharedBufferFiles(files), str(tmp_path / "f"), mode="fragment", block_size=BS), blobs)


# ---- on-disk state machine ---------------------------------------------------------------------------------------


def test_a_block_is_filling_while_it_downloads_then_local(files, tmp_path, log):
    source = make(files, tmp_path, log)
    entered, release = threading.Event(), threading.Event()
    real = source.upstream.read_ranges

    def slow(*a, **k):
        entered.set()
        assert release.wait(30)
        return real(*a, **k)

    source.upstream.read_ranges = slow
    done = []
    t = threading.Thread(target=lambda: done.append(source.read_ranges([0], [0], [4])))
    t.start()
    assert entered.wait(30)
    d = source._file_dir(0)
    assert os.path.exists(os.path.join(d, "0.filling")), "FILLING: the claim exists"
    assert source._lock_held(os.path.join(d, "0.filling")), "and a live process holds its lock"
    assert not os.path.exists(os.path.join(d, "0.blk")), "and the block is not LOCAL yet"
    release.set()
    t.join(30)
    assert os.path.exists(os.path.join(d, "0.blk")) and not leftovers(source), "LOCAL: no claim, no temp file left"


def test_downloads_run_outside_the_metadata_lock(files, tmp_path, log):
    """While one thread is inside a (slow) download, another can commit, evict-count and read: the metadata lock is
    free during a download."""
    source = make(files, tmp_path, log)
    entered, release = threading.Event(), threading.Event()
    real = source.upstream.read_ranges

    def slow(fid, *a, **k):
        if int(np.asarray(fid)[0]) == 0:
            entered.set()
            assert release.wait(30)
        return real(fid, *a, **k)

    source.upstream.read_ranges = slow
    t = threading.Thread(target=lambda: source.read_ranges([0], [0], [4]))
    t.start()
    assert entered.wait(30)
    start = time.monotonic()
    source.read_ranges([1], [0], [4])  # fills, commits (metadata lock) and reads while file 0 downloads
    source.read_ranges([1], [0], [4])
    assert time.monotonic() - start < 5
    with source._meta_lock():  # and the lock itself is free
        pass
    release.set()
    t.join(30)


def test_block_names_follow_the_file_not_its_number(files, blobs, tmp_path, log):
    a = make(files, tmp_path, log, name="shared")
    fid, off, size = ranges(100, 3)
    a.read_ranges(fid, off, size)
    calls = upstream_calls(log)
    order = list(reversed(range(len(files))))  # the same files numbered the other way round
    b = CachedSource(
        w.LoggedFiles([files[i] for i in order], log), str(tmp_path / "shared"), cache_limit=1 << 30, block_size=BS
    )
    renumbered = np.array([order.index(int(f)) for f in fid])
    buf, start = b.read_ranges(renumbered, off, size)
    check(buf, start, fid, off, size, blobs)
    assert upstream_calls(log) == calls, "another run's blocks are found by file identity"
    assert b.stats().hit_ratio == 1.0


def test_another_block_size_is_another_cache_not_a_wrong_hit(files, blobs, tmp_path, log):
    a = make(files, tmp_path, log, name="shared", block_size=BS)
    a.read_ranges([0], [0], [100])
    b = make(files, tmp_path, log, name="shared", block_size=2 * BS)
    buf, start = b.read_ranges([0], [0], [2 * BS])
    assert buf.tobytes() == blobs[0][: 2 * BS].tobytes()
    assert b.stats().misses == 1


# ---- budget, LRU, thrash ------------------------------------------------------------------------------------------


def test_thrash_stays_within_budget_and_returns_identical_bytes(files, blobs, tmp_path, log):
    limit = 4 * BS  # 14 blocks of data through a cache that holds 4
    source = make(files, tmp_path, log, cache_limit=limit)
    total_blocks = sum(-(-s // BS) for s in SIZES)
    assert total_blocks * BS > 3 * limit
    for seed in range(8):
        fid, off, size = ranges(60, seed)
        buf, start = source.read_ranges(fid, off, size)
        check(buf, start, fid, off, size, blobs)
        count, nbytes = source.scan()
        assert nbytes <= limit and source.usage() == nbytes, (nbytes, limit, source.usage())
    stats = source.stats()
    assert stats.evictions > 0 and stats.evicted_bytes > 0 and stats.misses > stats.fills // 2
    assert stats.resident_bytes <= limit


def test_a_full_pass_over_data_bigger_than_the_cache_is_correct_and_fully_evicting(files, blobs, tmp_path, log):
    source = make(files, tmp_path, log, cache_limit=3 * BS)
    fid, off, _ = w.every_block(files, BS)
    size = np.minimum(BS, np.array(SIZES)[fid] - off)
    buf, start = source.read_ranges(fid, off, size)
    check(buf, start, fid, off, size, blobs)
    assert source.scan()[1] <= 3 * BS
    buf, start = source.read_ranges(fid, off, size)  # nothing fits twice: still correct
    check(buf, start, fid, off, size, blobs)


def test_the_least_recently_used_block_is_the_one_evicted(files, tmp_path, log):
    source = make(files, tmp_path, log, cache_limit=4 * BS + 5000)  # four blocks, and slack for the eviction headroom

    def read(b):
        source.read_ranges([0], [b * BS], [1])

    def local():
        return {os.path.basename(p) for p in blk_files(source)}

    for b in (0, 1, 2, 3):
        read(b)
    read(0)  # block 0 is now the most recently used, 1 the least
    read(4)  # needs room: evicts block 1
    assert local() == {"0.blk", "2.blk", "3.blk", "4.blk"}, local()
    read(5)  # evicts block 2 (3 and 0 and 4 are newer)
    assert local() == {"0.blk", "3.blk", "4.blk", "5.blk"}, local()


def test_hits_refresh_recency_only_every_touch_interval(files, tmp_path, log):
    def mtimes(source, interval):
        for _ in range(2):  # the fill, then the first hit (which is touched)
            source.read_ranges([0], [0], [1])
        path = blk_files(source)[0]
        first = os.stat(path).st_mtime_ns
        time.sleep(0.01)
        source.read_ranges([0], [0], [1])
        return first, os.stat(path).st_mtime_ns

    first, now = mtimes(make(files, tmp_path, log, touch_interval=3600), 3600)
    assert now == first, "a hot block is not touched on every read"
    first, now = mtimes(make(files, tmp_path, log, name="fast", touch_interval=0), 0)
    assert now > first


def test_a_cache_limit_smaller_than_a_block_is_refused(files, tmp_path, log):
    with pytest.raises(ValueError, match="cannot hold one block"):
        make(files, tmp_path, log, cache_limit=BS - 1)


def test_cache_limit_defaults_to_most_of_the_free_space_and_parses_units(files, tmp_path, log):
    source = make(files, tmp_path, log, cache_limit=None)
    assert source.cache_limit > 100 * BS
    assert parse_bytes("500GB") == 500 * 10**9 and parse_bytes("64GiB") == 64 << 30 and parse_bytes(1e6) == 10**6
    assert parse_bytes("8 MiB") == 8 << 20 and parse_bytes("2G") == 2 << 30
    with pytest.raises(ValueError, match="cannot read"):
        parse_bytes("lots")
    with pytest.raises(ValueError, match="positive"):
        make(files, tmp_path, log, cache_limit=0)


def test_block_size_is_validated(files, tmp_path, log):
    with pytest.raises(ValueError, match="block_size"):
        make(files, tmp_path, log, block_size=100)
    with pytest.raises(ValueError, match="mode"):
        make(files, tmp_path, log, mode="whole")


# ---- fragment (warm) mode -------------------------------------------------------------------------------------------


def test_fragment_mode_serves_the_first_read_upstream_then_warms_in_the_background(files, blobs, tmp_path, log):
    source = make(files, tmp_path, log, mode="fragment")
    fid, off, size = np.array([0, 1]), np.array([5, 7]), np.array([100, 100])
    buf, start = source.read_ranges(fid, off, size)
    check(buf, start, fid, off, size, blobs)
    assert source.wait_prefetch(30)
    assert {os.path.basename(p) for p in blk_files(source)} == {"full.blk"}
    assert len(blk_files(source)) == 2, "each file is one whole local fragment"
    for p in blk_files(source):
        assert os.path.getsize(p) in SIZES
    calls = upstream_calls(log)
    buf, start = source.read_ranges(fid, off, size)
    check(buf, start, fid, off, size, blobs)
    assert upstream_calls(log) == calls, "a warm fragment is read locally"
    s = source.stats()
    assert s.hits >= 2 and s.passthrough_bytes == 200


def test_fragment_mode_blocking_waits_for_the_copy(files, blobs, tmp_path, log):
    source = make(files, tmp_path, log, mode="fragment", warm_blocking=True)
    buf, start = source.read_ranges([0], [10], [50])
    assert buf.tobytes() == blobs[0][10:60].tobytes()
    assert os.path.exists(os.path.join(source._file_dir(0), "full.blk"))
    assert source.stats().passthrough_bytes == 0


def test_warm_copies_files_up_to_the_budget_and_never_evicts(files, blobs, tmp_path, log):
    limit = sum(SIZES[:2]) + 1000  # file 0 and 1 fit; the 3 * BS file does not on top of them
    source = make(files, tmp_path, log, mode="fragment", cache_limit=limit)
    source.warm()
    local = blk_files(source)
    assert source.stats().evictions == 0 and source.scan()[1] <= limit
    assert 2 <= len(local) < len(files), "warming stops at the budget"
    kept = {p: os.path.getsize(p) for p in local}
    source.warm()
    assert {p: os.path.getsize(p) for p in blk_files(source)} == kept, "a second warm-up changes nothing"
    buf, start = source.read_ranges(np.arange(len(files)), np.zeros(len(files), np.int64), np.minimum(SIZES, 50))
    check(buf, start, np.arange(len(files)), np.zeros(len(files), np.int64), np.minimum(SIZES, 50), blobs)


def test_a_file_bigger_than_the_budget_is_never_copied(files, blobs, tmp_path, log):
    source = make(files, tmp_path, log, mode="fragment", cache_limit=20_000)
    calls = []
    real = source.upstream.read_ranges
    source.upstream.read_ranges = lambda f, o, s, **k: (calls.append(int(np.asarray(s).sum())), real(f, o, s, **k))[1]
    for _ in range(3):
        buf, _ = source.read_ranges([0], [0], [100])
        assert buf.tobytes() == blobs[0][:100].tobytes()
    source.wait_prefetch(30)
    assert not blk_files(source) and sum(calls) == 300, "only the bytes asked for, never the 100 KB file"


def test_block_mode_warm_fills_every_block_of_the_files(files, tmp_path, log):
    source = make(files, tmp_path, log)
    assert source.warm([1]) == 3
    calls = upstream_calls(log)
    source.read_ranges([1], [0], [SIZES[1]])
    assert upstream_calls(log) == calls


# ---- prefetch -----------------------------------------------------------------------------------------------------


def test_prefetch_fetches_in_the_background_and_the_read_finds_it_local(files, blobs, tmp_path, log):
    source = make(files, tmp_path, log)
    fid, off, size = ranges(40, 8)
    started = source.prefetch(fid, off, size)
    assert started > 0 and source.prefetch(fid, off, size) <= started
    assert source.wait_prefetch(30)
    deadline = time.monotonic() + 10
    while source.prefetch_pending() and time.monotonic() < deadline:
        time.sleep(0.01)
    assert source.prefetch_pending() == 0
    calls = upstream_calls(log)
    buf, start = source.read_ranges(fid, off, size)
    check(buf, start, fid, off, size, blobs)
    assert upstream_calls(log) == calls
    assert source.prefetch(fid, off, size) == 0, "nothing left to fetch"
    source.clear_prefetch()


def test_prefetch_respects_its_byte_budget(files, tmp_path, log):
    source = make(files, tmp_path, log, prefetch_bytes=2 * BS, delay=0.2)
    fid = np.zeros(7, np.int64)
    off = np.arange(7) * BS
    assert source.prefetch(fid, off, np.ones(7, np.int64)) < 7
    source.clear_prefetch()
    source.wait_prefetch(30)
    assert CachedSource(w.LoggedFiles(files, log), str(tmp_path / "x"), prefetch_bytes=0).prefetch(fid, off, off) == 0


# ---- crash safety --------------------------------------------------------------------------------------------------


def spawn(target, *args):
    p = mp.get_context("spawn").Process(target=target, args=args)
    p.start()
    return p


@pytest.mark.parametrize("die_at", ["write", "download"])
def test_a_process_killed_mid_fill_leaves_nothing_a_restart_does_not_clean(files, blobs, tmp_path, log, die_at):
    cache = str(tmp_path / "crash")
    ready = str(tmp_path / "ready")
    p = spawn(w.killed_filler, files, cache, log, BS, die_at, ready)
    p.join(60)
    assert p.exitcode not in (None, 0), "the filler must have died"
    probe = CachedSource(w.LoggedFiles(files, log), cache, cache_limit=1 << 30, block_size=BS, rebuild=False)
    stale = leftovers(probe)
    assert any(f.endswith(".filling") for f in stale), stale
    assert die_at != "write" or any(f.endswith(".tmp") for f in stale), stale
    probe.close()

    restarted = CachedSource(w.LoggedFiles(files, log), cache, cache_limit=1 << 30, block_size=BS)
    report = restarted.rebuild_report
    assert report is not None and report["stale_removed"] >= len(stale), (report, stale)
    assert not leftovers(restarted), "restart removes every leftover of the killed process"
    assert restarted.usage() == restarted.scan()[1]
    fid, off, size = ranges(80, 2)
    buf, start = restarted.read_ranges(fid, off, size)
    check(buf, start, fid, off, size, blobs)
    assert restarted.stats().misses > 0


def test_restart_rebuilds_the_live_blocks_from_disk_and_drops_damaged_ones(files, blobs, tmp_path, log):
    cache = str(tmp_path / "rebuild")
    first = CachedSource(w.LoggedFiles(files, log), cache, cache_limit=1 << 30, block_size=BS)
    fid, off, size = ranges(150, 1)
    first.read_ranges(fid, off, size)
    want = first.scan()
    first.close()
    del first
    victim = blk_files(CachedSource(w.LoggedFiles(files, log), cache, block_size=BS, rebuild=False))[0]
    with open(victim, "r+b") as f:
        f.truncate(os.path.getsize(victim) - 1)  # a block shorter than it should be
    with open(os.path.join(cache, ".usage"), "w") as f:
        f.write("12345")  # and a counter nobody can trust
    again = CachedSource(w.LoggedFiles(files, log), cache, cache_limit=1 << 30, block_size=BS)
    report = again.rebuild_report
    assert report["corrupt_removed"] == 1 and report["blocks"] == want[0] - 1
    assert again.usage() == again.scan()[1] == report["bytes"] and not os.path.exists(victim)
    calls = upstream_calls(log)
    buf, start = again.read_ranges(fid, off, size)
    check(buf, start, fid, off, size, blobs)
    assert upstream_calls(log) - calls == 1, "only the damaged block is fetched again"


def test_a_stale_lock_is_taken_over_even_when_another_process_keeps_the_cache_open(files, blobs, tmp_path, log):
    cache = str(tmp_path / "lazy")
    alive = CachedSource(w.LoggedFiles(files, log), cache, cache_limit=1 << 30, block_size=BS)  # holds the live lock
    p = spawn(w.killed_filler, files, cache, log, BS, "write", str(tmp_path / "ready"))
    p.join(60)
    assert p.exitcode not in (None, 0)
    other = CachedSource(w.LoggedFiles(files, log), cache, cache_limit=1 << 30, block_size=BS)
    assert other.rebuild_report is None, "another process is live: no rebuild at start"
    assert leftovers(other)
    buf, start = other.read_ranges([0], [0], [10])  # the dead block is simply filled by the next reader
    assert buf.tobytes() == blobs[0][:10].tobytes()
    assert not leftovers(other), "the reader that took the block over cleaned the dead filler's temp file and claim"
    assert other.rebuild()["stale_removed"] == 0  # an explicit rebuild is safe with live users
    alive.close()


def test_a_waiter_takes_over_when_the_downloading_process_is_killed(files, blobs, tmp_path, log):
    cache = str(tmp_path / "takeover")
    hang = str(tmp_path / "hang")
    p = spawn(w.hold_download, files, cache, log, BS, hang)
    deadline = time.monotonic() + 60
    while not os.path.exists(hang) and time.monotonic() < deadline:
        time.sleep(0.01)
    assert os.path.exists(hang), "the child never reached its download"
    source = CachedSource(w.LoggedFiles(files, log), cache, cache_limit=1 << 30, block_size=BS)
    out = []
    t = threading.Thread(target=lambda: out.append(source.read_ranges([0], [0], [50])))
    t.start()
    time.sleep(0.3)
    assert t.is_alive(), "the reader must wait while the block is being downloaded"
    p.kill()
    p.join(30)
    t.join(60)
    assert not t.is_alive(), "the kernel drops the dead process's lock: the waiter proceeds"
    assert out[0][0].tobytes() == blobs[0][:50].tobytes()


def test_a_reader_stops_waiting_for_a_hung_downloader_after_the_timeout(files, blobs, tmp_path, log):
    cache = str(tmp_path / "hung")
    hang = str(tmp_path / "hang")
    p = spawn(w.hold_download, files, cache, log, BS, hang)
    try:
        deadline = time.monotonic() + 60
        while not os.path.exists(hang) and time.monotonic() < deadline:
            time.sleep(0.01)
        source = CachedSource(w.LoggedFiles(files, log), cache, cache_limit=1 << 30, block_size=BS, wait_timeout=0.3)
        buf, _ = source.read_ranges([0], [0], [50])
        assert buf.tobytes() == blobs[0][:50].tobytes(), "after the timeout the reader reads the upstream itself"
    finally:
        p.kill()
        p.join(30)


# ---- owned data ---------------------------------------------------------------------------------------------------


def test_a_cache_dir_that_holds_the_dataset_is_refused_before_anything_is_written(files, blobs, tmp_path, log):
    data_dir = os.path.dirname(files[0])
    before = {f: open(f, "rb").read() for f in files}
    for bad in (data_dir, str(tmp_path)):  # the dataset's own directory, and one above it
        listing = sorted(os.listdir(bad))
        with pytest.raises(ValueError, match="contains the dataset file"):
            CachedSource(w.LoggedFiles(files, log), bad, cache_limit=1 << 30, block_size=BS)
        assert sorted(os.listdir(bad)) == listing and not os.path.exists(os.path.join(bad, MARKER))
    assert {f: open(f, "rb").read() for f in files} == before


def test_a_non_empty_directory_that_is_not_a_cache_is_refused(files, tmp_path, log):
    other = tmp_path / "notes"
    other.mkdir()
    (other / "thesis.tex").write_text("irreplaceable")
    with pytest.raises(ValueError, match="not empty and was not made by CachedSource"):
        CachedSource(w.LoggedFiles(files, log), str(other), cache_limit=1 << 30, block_size=BS)
    assert os.listdir(other) == ["thesis.tex"]


def test_an_existing_empty_directory_and_an_existing_cache_are_accepted(files, tmp_path, log):
    empty = tmp_path / "empty"
    empty.mkdir()
    make(files, tmp_path, log, name="empty")
    assert os.path.exists(empty / MARKER)
    make(files, tmp_path, log, name="empty")


def test_an_object_store_directory_is_refused_as_a_cache(tmp_path):
    pytest.importorskip("obstore")
    from obstore.store import LocalStore

    from stable_datasets.storage.sources import ObjectSource

    bucket = tmp_path / "bucket"
    bucket.mkdir()
    (bucket / "pack.bin").write_bytes(b"x" * 100)
    source = ObjectSource(["pack.bin"], LocalStore(str(bucket)))
    with pytest.raises(ValueError, match="overlaps the object store directory"):
        CachedSource(source, str(bucket), cache_limit=1 << 30, block_size=BS)
    assert (bucket / "pack.bin").read_bytes() == b"x" * 100


def test_eviction_never_deletes_local_dataset_files_or_foreign_files(files, blobs, tmp_path, log):
    """The cache sits *inside* the dataset's directory tree and next to unrelated files; a thrash that evicts every
    block leaves all of them alone."""
    data_dir = os.path.dirname(files[0])
    cache_dir = os.path.join(data_dir, "cache")
    before = {f: open(f, "rb").read() for f in files}
    source = CachedSource(w.LoggedFiles(files, log), cache_dir, cache_limit=2 * BS, block_size=BS, touch_interval=0)
    foreign = os.path.join(cache_dir, "0.blk")  # looks like a block, but sits outside a directory this class made
    decoy_dir = os.path.join(cache_dir, "d" * 20)
    os.makedirs(decoy_dir)
    decoy = os.path.join(decoy_dir, "0.blk")  # looks like one inside a directory with no meta.json
    note = os.path.join(cache_dir, "README.txt")
    for path in (foreign, decoy, note):
        with open(path, "wb") as f:
            f.write(b"not a cache block")
    for seed in range(6):
        fid, off, size = ranges(80, seed)
        buf, start = source.read_ranges(fid, off, size)
        check(buf, start, fid, off, size, blobs)
    assert source.stats().evictions > 0
    for path in (foreign, decoy, note):
        assert open(path, "rb").read() == b"not a cache block", f"eviction touched {path}"
    assert {f: open(f, "rb").read() for f in files} == before, "a local dataset file was changed or deleted"
    assert source.scan()[1] <= 2 * BS


def test_only_files_with_the_owners_meta_are_counted_or_evicted(files, tmp_path, log):
    source = make(files, tmp_path, log, cache_limit=3 * BS)
    source.read_ranges([0], [0], [1])
    for d in os.listdir(source.cache_dir):
        meta = os.path.join(source.cache_dir, d, "meta.json")
        if os.path.exists(meta):
            os.replace(meta, meta + ".bak")  # the directory is no longer recognisably ours
    assert source.scan() == (0, 0) and source.rebuild()["blocks"] == 0


# ---- processes -----------------------------------------------------------------------------------------------------


def test_pickling_gives_a_source_over_the_same_cache(files, blobs, tmp_path, log):
    source = make(files, tmp_path, log)
    source.read_ranges([0], [0], [100])
    clone = pickle.loads(pickle.dumps(source))
    assert clone.cache_dir == source.cache_dir and clone.cache_limit == source.cache_limit and clone.mode == "block"
    calls = upstream_calls(log)
    buf, _ = clone.read_ranges([0], [0], [100])
    assert buf.tobytes() == blobs[0][:100].tobytes() and upstream_calls(log) == calls


def test_spawned_workers_read_through_the_shared_cache(files, blobs, tmp_path, log):
    source = make(files, tmp_path, log)
    fid, off, size = ranges(50, 5)
    with mp.get_context("spawn").Pool(3) as pool:
        results = pool.starmap(w.read_batches, [(source, fid, off, size)] * 3)
    for r in results:
        for i, got in enumerate(r):
            assert got == blobs[fid[i]][off[i] : off[i] + size[i]].tobytes()
    seen = [(f, o) for _, f, o, _ in w.read_log(log)]
    assert len(seen) == len(set(seen)), "three workers, one fetch per block"


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs fork")
@pytest.mark.filterwarnings("ignore:This process .* is multi-threaded:DeprecationWarning")
def test_a_forked_child_gets_fresh_threads_and_counters(files, blobs, tmp_path, log):
    source = make(files, tmp_path, log)
    source.prefetch([0], [0], [1])
    source.wait_prefetch(30)
    source.read_ranges([0], [0], [10])
    r, wfd = os.pipe()
    pid = os.fork()
    if pid == 0:
        try:
            ok = source.stats().lookups == 0
            buf, _ = source.read_ranges([1], [0], [20])
            ok = ok and buf.tobytes() == blobs[1][:20].tobytes()
            os.write(wfd, b"1" if ok else b"0")
        finally:
            os._exit(0)
    os.waitpid(pid, 0)
    assert os.read(r, 1) == b"1"


def test_open_source_still_returns_the_plain_sources(files):
    assert isinstance(open_source(files), LocalSource)


# ---- H.1: processes racing on uncached blocks -----------------------------------------------------------------------


def run_race(files, tmp_path, log, procs, limit, delay):
    ctx = mp.get_context("spawn")
    queue = ctx.Queue()
    cache = str(tmp_path / "race")
    ps = [
        ctx.Process(target=w.race_worker, args=(files, cache, log, seed, BS, limit, delay, queue))
        for seed in range(procs)
    ]
    for p in ps:
        p.start()
    results = []
    deadline = time.monotonic() + 240
    while len(results) < procs and time.monotonic() < deadline:
        try:
            results.append(queue.get(timeout=1))
        except Exception:
            if not any(p.is_alive() for p in ps):
                break
    for p in ps:
        p.join(30)
    stuck = [p for p in ps if p.is_alive()]
    for p in stuck:
        p.kill()
    assert not stuck, "deadlock: processes still running after the deadline"
    assert len(results) == procs, results
    return results, cache


@pytest.mark.parametrize("procs", [8, 16])
def test_processes_racing_on_uncached_blocks_fetch_each_block_exactly_once(files, tmp_path, log, procs):
    results, cache = run_race(files, tmp_path, log, procs, limit=1 << 30, delay=0.03)
    assert all(bad == 0 for _, bad, _ in results), f"corrupt bytes: {results}"
    seen = [(f, o) for _, f, o, _ in w.read_log(log)]
    total_blocks = sum(-(-s // BS) for s in SIZES)
    assert len(seen) == total_blocks == len(set(seen)), (
        f"{len(seen)} upstream fetches for {total_blocks} blocks: duplicate fills"
    )
    assert sum(fills for _, _, fills in results) == total_blocks
    c = CachedSource(w.LoggedFiles(files, log), cache, cache_limit=1 << 30, block_size=BS, rebuild=True)
    assert c.rebuild_report["stale_removed"] == 0 and c.rebuild_report["blocks"] == total_blocks
    assert not leftovers(c) and c.usage() == c.scan()[1]


def test_processes_racing_through_a_cache_smaller_than_the_data_stay_intact_and_in_budget(files, tmp_path, log):
    limit = 5 * BS
    results, cache = run_race(files, tmp_path, log, procs=8, limit=limit, delay=0.0)
    assert all(bad == 0 for _, bad, _ in results), f"corrupt bytes: {results}"
    c = CachedSource(w.LoggedFiles(files, log), cache, cache_limit=limit, block_size=BS, rebuild=False)
    assert c.scan()[1] <= limit and c.usage() == c.scan()[1] and not leftovers(c), (c.scan(), c.usage())


# ---- a cache never serves another file's (or an older version's) bytes -------------------------------------------------


def _read_all(cache, fid, n):
    buf, start = cache.read_ranges(np.array([fid]), np.array([0]), np.array([n]))
    return buf[start[0] : start[0] + n].tobytes()


def _rewrite(path, data):
    before = os.stat(path)
    with open(path, "wb") as f:
        f.write(data)
    os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns + 5_000_000_000))


def _object_cached(directory, name, cache, **kw):
    from obstore.store import LocalStore

    from stable_datasets.storage.sources import ObjectSource

    upstream = ObjectSource([name], LocalStore(str(directory)))
    return CachedSource(upstream, str(cache), cache_limit=1 << 30, block_size=BS, touch_interval=0, **kw)


def test_the_same_key_in_two_stores_and_a_file_in_the_working_directory_are_three_files(tmp_path, monkeypatch):
    pytest.importorskip("obstore")
    cwd, a, b = (tmp_path / n for n in ("cwd", "a", "b"))
    for d, fill in ((cwd, b"c"), (a, b"a"), (b, b"b")):
        d.mkdir()
        (d / "x.bin").write_bytes(fill * 1000)
    monkeypatch.chdir(cwd)
    shared = tmp_path / "cache"
    first = _object_cached(a, "x.bin", shared)
    second = _object_cached(b, "x.bin", shared)
    assert _read_all(first, 0, 1000) == b"a" * 1000
    assert _read_all(second, 0, 1000) == b"b" * 1000
    assert _read_all(first, 0, 1000) == b"a" * 1000
    first.close()
    second.close()


def test_a_cache_dir_next_to_a_working_directory_file_of_a_store_key_is_not_refused(tmp_path, monkeypatch):
    pytest.importorskip("obstore")
    store = tmp_path / "store"
    store.mkdir()
    (store / "x.bin").write_bytes(b"s" * 100)
    work = tmp_path / "work"
    (work / "cache").mkdir(parents=True)
    (work / "x.bin").write_bytes(b"w")
    monkeypatch.chdir(work)
    cached = _object_cached(store, "x.bin", work / "cache")
    assert _read_all(cached, 0, 100) == b"s" * 100
    cached.close()


@pytest.mark.parametrize("origin", ["local", "object"])
@pytest.mark.parametrize("grown", [False, True])
def test_an_overwritten_origin_file_is_not_served_from_the_old_cached_bytes(tmp_path, origin, grown):
    if origin == "object":
        pytest.importorskip("obstore")
    data = tmp_path / "data"
    data.mkdir()
    path = data / "f.bin"
    old = bytes(range(256)) * 40
    new = (bytes(255 - b for b in old) + (b"more" * 5000 if grown else b""))[: len(old) + (20000 if grown else 0)]
    path.write_bytes(old)
    shared = tmp_path / "cache"

    def open_cache():
        if origin == "object":
            return _object_cached(data, "f.bin", shared)
        return CachedSource(
            LocalSource([str(path)]), str(shared), cache_limit=1 << 30, block_size=BS, touch_interval=0
        )

    cached = open_cache()
    assert _read_all(cached, 0, len(old)) == old
    cached.close()
    _rewrite(path, new)
    cached = open_cache()
    assert cached.file_size(0) == len(new)
    assert _read_all(cached, 0, len(new)) == new
    cached.close()


def _unreachable(cached):
    def refuse(fid):
        raise ConnectionError("origin unreachable")

    cached.upstream.file_version = refuse
    return cached


def test_a_warm_cache_serves_an_object_while_its_origin_is_unreachable(tmp_path):
    pytest.importorskip("obstore")
    data = tmp_path / "data"
    data.mkdir()
    blob = bytes(range(256)) * 200
    (data / "f.bin").write_bytes(blob)
    shared = tmp_path / "cache"
    warm = _object_cached(data, "f.bin", shared)
    assert _read_all(warm, 0, len(blob)) == blob
    warm.close()

    offline = _unreachable(_object_cached(data, "f.bin", shared))
    with pytest.warns(Warning, match="serving the copy in the cache"):
        assert offline.file_size(0) == len(blob)
    assert _read_all(offline, 0, len(blob)) == blob
    offline.close()


def test_a_cold_cache_still_raises_when_the_origin_is_unreachable(tmp_path):
    pytest.importorskip("obstore")
    data = tmp_path / "data"
    data.mkdir()
    (data / "f.bin").write_bytes(b"x" * 1000)
    offline = _unreachable(_object_cached(data, "f.bin", tmp_path / "cache"))
    with pytest.raises(ConnectionError):
        offline.file_size(0)
    offline.close()


def test_an_overwritten_object_is_served_as_its_newest_cached_version_while_offline(tmp_path):
    pytest.importorskip("obstore")
    data = tmp_path / "data"
    data.mkdir()
    path = data / "f.bin"
    shared = tmp_path / "cache"
    old, new = b"o" * 3000, b"n" * 5000
    path.write_bytes(old)
    cached = _object_cached(data, "f.bin", shared)
    assert _read_all(cached, 0, len(old)) == old
    cached.close()
    _rewrite(path, new)
    cached = _object_cached(data, "f.bin", shared)
    assert _read_all(cached, 0, len(new)) == new
    cached.close()
    offline = _unreachable(_object_cached(data, "f.bin", shared))
    with pytest.warns(Warning):
        assert _read_all(offline, 0, len(new)) == new
    offline.close()
