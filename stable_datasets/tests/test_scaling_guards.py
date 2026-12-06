"""Multi-worker scaling guards ``/dev/shm`` headroom warning, ``LocalSource`` open-descriptor
cap, ``RecordIndex`` physical-memory sharing (``Pss`` vs ``Rss``), and 8-rank x 8-worker (64-process) CPU stress.

Everything runs on CPU in a few seconds to a minute: real spawned DataLoader workers at 2 ranks x 2 workers (a spawned
worker is ~300 MB, so 64 of them do not fit a CI box), and 64 lightweight forked processes (numpy only) for the
descriptor / index parts of the 8 x 8 node.
"""

from __future__ import annotations

import gc
import multiprocessing as mp
import os
import pickle
import queue
import resource
import sys
import threading
import time
import warnings
from contextlib import nullcontext

import numpy as np
import pytest

from stable_datasets import PerformanceWarning
from stable_datasets.core.fallbacks import active_fallbacks, warn_once
from stable_datasets.loading import Records, ShmHeadroomWarning, estimate_shm, scaling
from stable_datasets.storage.record_index import RecordIndex
from stable_datasets.storage.sources import LocalSource, preads
from stable_datasets.storage.sources.local import default_max_open_files
from stable_datasets.tests.scenarios import _support as S


pytestmark = pytest.mark.skipif(
    not sys.platform.startswith("linux") or not os.path.isdir("/dev/shm"), reason="needs Linux /dev/shm and /proc"
)

FILE_BYTES = 4096
RANGE_BYTES = 64


@pytest.fixture(autouse=True)
def _fresh_warning_registry():
    scaling._warned.clear()
    yield
    scaling._warned.clear()


def _pattern(fid: int, offset: int, size: int) -> np.ndarray:
    return ((np.arange(offset, offset + size) + 31 * fid) % 251).astype(np.uint8)


def _make_files(root, n: int) -> list[str]:
    paths = []
    for i in range(n):
        path = root / f"pack_{i:04d}.bin"
        path.write_bytes(_pattern(i, 0, FILE_BYTES).tobytes())
        paths.append(str(path))
    return paths


def _open_fds() -> int:
    return len(os.listdir("/proc/self/fd"))


def _check_ranges(src: LocalSource, rng: np.random.Generator, n: int) -> None:
    fid = rng.integers(0, len(src.files), n)
    off = rng.integers(0, FILE_BYTES - RANGE_BYTES, n)
    buf, start = src.read_ranges(fid, off, np.full(n, RANGE_BYTES))
    for i in range(n):
        got = buf[start[i] : start[i] + RANGE_BYTES]
        assert np.array_equal(got, _pattern(int(fid[i]), int(off[i]), RANGE_BYTES)), f"range {i} of file {fid[i]}"


def _smaps(pid: str = "self") -> dict[str, int]:
    """``Rss`` / ``Pss`` / ``Pss_File`` of a process in bytes, from ``/proc/<pid>/smaps_rollup``."""
    out = {}
    with open(f"/proc/{pid}/smaps_rollup") as f:
        for line in f:
            key, _, rest = line.partition(":")
            if key in ("Rss", "Pss", "Pss_File", "Pss_Anon"):
                out[key] = int(rest.split()[0]) * 1024
    return out


def _shm_held() -> int:
    """Bytes of ``/dev/shm`` files (live or already unlinked) held open by this process and its worker children.

    ``/dev/shm`` is shared by everything on the node, and on a multi-tenant host other users' segments move its
    ``used`` figure by hundreds of MB within seconds, so the guards count only what the test's own processes hold.
    """
    pids = [os.getpid(), *(p.pid for p in mp.active_children())]
    held = {}
    for pid in pids:
        try:
            fds = os.listdir(f"/proc/{pid}/fd")
        except OSError:  # the process exited
            continue
        for fd in fds:
            try:
                if not os.readlink(f"/proc/{pid}/fd/{fd}").startswith("/dev/shm/"):
                    continue
                st = os.stat(f"/proc/{pid}/fd/{fd}")
            except OSError:  # the descriptor closed meanwhile
                continue
            held[(st.st_dev, st.st_ino)] = st.st_blocks * 512
    return sum(held.values())


def _shm_leftovers(pids) -> list[str]:
    """Torch shared-memory segments (``torch_<pid>_*``) still named in ``/dev/shm`` for processes of the test."""
    return sorted(n for n in os.listdir("/dev/shm") if any(n.startswith(f"torch_{pid}_") for pid in pids))


def test_local_source_open_descriptors_stay_under_the_cap(tmp_path):
    files = _make_files(tmp_path, 200)
    base = _open_fds()
    src = LocalSource(files, max_open_files=16)
    rng = np.random.default_rng(0)
    peak = 0
    for _ in range(20):
        _check_ranges(src, rng, 50)  # ~44 distinct files per call: three groups of at most 16
        peak = max(peak, _open_fds() - base)
        assert src.open_files <= 16
    assert 0 < peak <= 16
    src.close()
    assert _open_fds() == base and src.open_files == 0


def test_local_source_evicts_the_least_recently_used_file(tmp_path):
    files = _make_files(tmp_path, 6)
    src = LocalSource(files, max_open_files=3)
    for fid in (0, 1, 2, 0, 3):  # 0 is touched again, so 1 is the least recently used when 3 arrives
        src.read_ranges([fid], [0], [8])
    assert list(src._cache) == [2, 0, 3]
    src.close()


def test_local_source_cap_is_configurable_and_follows_the_limit():
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    assert LocalSource([], max_open_files=7).max_open_files == 7
    with pytest.raises(ValueError, match="at least 1"):
        LocalSource([], max_open_files=0)
    try:
        resource.setrlimit(resource.RLIMIT_NOFILE, (64, hard))
        assert default_max_open_files() == 16
    finally:
        resource.setrlimit(resource.RLIMIT_NOFILE, (soft, hard))
    assert pickle.loads(pickle.dumps(LocalSource(["a"], max_open_files=5))).max_open_files == 5


def _tight_limit_child(files, extra, q):
    """Runs in a child: tighten ``RLIMIT_NOFILE`` to ``extra`` descriptors above what it inherited, then read."""
    try:
        base = _open_fds()
        resource.setrlimit(resource.RLIMIT_NOFILE, (base + extra, resource.getrlimit(resource.RLIMIT_NOFILE)[1]))
        src = LocalSource(files)  # default cap: a quarter of the limit
        rng = np.random.default_rng(1)
        peak = 0
        for _ in range(30):
            _check_ranges(src, rng, 120)
            peak = max(peak, _open_fds() - base)
        uncapped = LocalSource(files, max_open_files=10_000)
        try:
            _check_ranges(uncapped, rng, 400)
            failure = None
        except OSError as e:
            failure = e.errno
        q.put(("ok", peak, src.max_open_files, failure))
    except BaseException as e:  # reported to the parent instead of a bare exit code
        q.put(("error", repr(e)))


def test_flat_open_descriptors_under_a_tight_rlimit_across_many_files(tmp_path):
    files = _make_files(tmp_path, 500)
    ctx = mp.get_context("fork")
    q = ctx.Queue()
    p = ctx.Process(target=_tight_limit_child, args=(files, 60, q))
    p.start()
    try:
        result = q.get(timeout=60)
    finally:
        p.join(30)
        if p.is_alive():
            p.kill()
    assert result[0] == "ok", result
    _, peak, cap, uncapped_errno = result
    assert 8 <= cap <= 60  # a quarter of the tightened soft limit, within [8, 256]
    assert peak <= cap + 2, f"{peak} descriptors open above the baseline with a cap of {cap}"
    assert uncapped_errno is not None, "an uncapped source should have run out of descriptors (EMFILE)"
    assert p.exitcode == 0


def test_warning_fires_under_low_headroom_with_remediation_and_is_deduplicated(monkeypatch):
    monkeypatch.setattr(scaling, "shm_free", lambda path="/dev/shm": 64 << 20)  # Docker's default /dev/shm
    est = estimate_shm(8, 2, 8 << 20, ranks=8)  # 1 GB of in-flight batches
    assert est.peak_bytes == 8 * 8 * 2 * (8 << 20) and est.tight and est.fraction > 1
    with pytest.warns(ShmHeadroomWarning) as rec:
        assert scaling.check_shm(est)
    msg = str(rec[0].message)
    assert "8 rank(s) x 8 worker(s) x prefetch 2" in msg and "1.0 GB peak" in msg
    assert "num_workers" in msg and "prefetch_factor" in msg and "/dev/shm" in msg and "--shm-size" in msg
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert scaling.check_shm(est)  # same configuration: still tight, no second warning
    with pytest.warns(ShmHeadroomWarning):
        scaling.check_shm(estimate_shm(4, 2, 8 << 20, ranks=8))  # another configuration warns again


def test_warning_is_silent_with_ample_headroom_and_off_local_rank_zero(monkeypatch):
    monkeypatch.setattr(scaling, "shm_free", lambda path="/dev/shm": 64 << 30)
    ample = estimate_shm(8, 2, 8 << 20, ranks=8)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert not ample.tight and not scaling.check_shm(ample) and not scaling.check_shm(None)
        monkeypatch.setattr(scaling, "shm_free", lambda path="/dev/shm": 1 << 20)
        monkeypatch.setenv("LOCAL_RANK", "3")
        assert scaling.check_shm(estimate_shm(2, 2, 8 << 20, ranks=8))


def test_local_ranks_from_the_launcher_environment(monkeypatch):
    for var in ("LOCAL_WORLD_SIZE", "SLURM_NTASKS_PER_NODE"):
        monkeypatch.delenv(var, raising=False)
    assert scaling.local_ranks() == 1
    monkeypatch.setenv("SLURM_NTASKS_PER_NODE", "4(x2)")
    assert scaling.local_ranks() == 4
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "8")
    assert scaling.local_ranks() == 8


@pytest.fixture(scope="module")
def image_ds(tmp_path_factory):
    return S.image_dataset(tmp_path_factory.mktemp("scaling_images"), n=400, size=96)


def test_loader_startup_warns_once_on_low_headroom_and_explain_shows_it(image_ds, monkeypatch):
    monkeypatch.delenv("LOCAL_RANK", raising=False)
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "8")
    monkeypatch.setattr(scaling, "shm_free", lambda path="/dev/shm": 2 << 20)
    loader = image_ds.loader(32, workers=2, prefetch=2, warn_fusion_breaks=False)
    est = loader.shm_estimate()
    assert est.local_ranks == 8 and est.workers == 2 and est.prefetch == 2
    assert est.batch_bytes >= 32 * 96 * 96 * 3  # the images alone
    assert est.peak_bytes == 8 * 2 * 2 * est.batch_bytes
    text = str(loader.explain())
    assert "shared memory:" in text and "to fit:" in text
    with pytest.warns(ShmHeadroomWarning, match="num_workers"):
        loader._build_data_loader()  # what iter() runs before the workers spawn
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        image_ds.loader(32, workers=2, prefetch=2, warn_fusion_breaks=False)._build_data_loader()


def test_loader_startup_is_silent_with_ample_headroom_or_without_workers(image_ds, monkeypatch):
    monkeypatch.setattr(scaling, "shm_free", lambda path="/dev/shm": 1 << 40)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        quiet = image_ds.loader(32, workers=2, warn_fusion_breaks=False)
        quiet._build_data_loader()
        assert not quiet.shm_estimate().tight and "to fit:" not in str(quiet.explain())
        monkeypatch.setattr(scaling, "shm_free", lambda path="/dev/shm": 1 << 10)
        inline = image_ds.loader(32, workers=0, warn_fusion_breaks=False)
        inline._build_data_loader()
        assert inline.shm_estimate() is None and "shared memory:" not in str(inline.explain())


def _write_index(root, rows: int) -> RecordIndex:
    fid = np.zeros(rows, np.int64)
    pos = np.arange(rows, dtype=np.int64) * 3
    RecordIndex.write(
        root, ["blob"], {"fid": fid, "pos": pos}, ragged=("seg", np.arange(rows + 1), np.zeros(rows, np.uint16))
    )
    return RecordIndex(root)


def test_record_index_maps_read_only_shared_pages(tmp_path):
    idx = _write_index(str(tmp_path / "idx"), 1000)
    with open("/proc/self/maps") as f:
        maps = [line.split() for line in f if str(tmp_path) in line]
    assert {m[1] for m in maps} == {"r--s"}, "index files must be read-only MAP_SHARED mappings"
    assert {os.path.basename(m[5]) for m in maps} >= {"fid.npy", "pos.npy", "seg.bin"}
    assert not idx.pos.flags.writeable
    assert idx.lookup([5])["pos"].tolist() == [15]


def test_record_index_and_records_pickle_by_path_not_by_value(tmp_path):
    idx = _write_index(str(tmp_path / "idx"), 100_000)
    records = Records.from_index(idx, (), {"dtype": "u1"})
    for obj in (idx, records):
        blob = pickle.dumps(obj)
        assert len(blob) < 10_000, "a pickle of an index must not carry its columns"
    twin = pickle.loads(pickle.dumps(idx))
    assert np.array_equal(twin.pos, idx.pos) and isinstance(twin.pos, np.memmap)
    again = pickle.loads(pickle.dumps(records))
    assert np.array_equal(again.pos, records.pos) and again.static == {"dtype": "u1"} and len(again) == len(records)
    assert not np.shares_memory(again.pos, records.pos) and np.array_equal(again.pos, np.arange(100_000) * 3)


def _share_child(blob, barrier, q):
    try:
        before = _smaps()
        index = pickle.loads(blob)
        for name in ("fid", "pos"):
            int(np.asarray(index.columns[name])[::512].sum())  # touch every 4 KiB page
        barrier.wait(60)
        shared = _smaps()
        private = np.array(index.columns["pos"])  # a private (anonymous) copy: what a by-value pickle would cost
        private.sum()
        barrier.wait(60)
        copied = _smaps()
        q.put(
            (
                "ok",
                {k: shared[k] - before[k] for k in ("Rss", "Pss")},
                {k: copied[k] - shared[k] for k in ("Rss", "Pss")},
            )
        )
        barrier.wait(60)  # stay alive until every process has measured
    except BaseException as e:
        q.put(("error", repr(e)))


def test_record_index_physical_memory_is_shared_across_processes(tmp_path):
    rows, procs = 4_000_000, 4
    idx = _write_index(str(tmp_path / "idx"), rows)
    mapped = 2 * rows * 8  # fid and pos
    ctx = mp.get_context("spawn")
    barrier, q = ctx.Barrier(procs), ctx.Queue()
    blob = pickle.dumps(idx)
    ps = [ctx.Process(target=_share_child, args=(blob, barrier, q)) for _ in range(procs)]
    for p in ps:
        p.start()
    try:
        results = [q.get(timeout=120) for _ in ps]
    finally:
        for p in ps:
            p.join(30)
            if p.is_alive():
                p.kill()
    assert [r[0] for r in results] == ["ok"] * procs, results
    for _, shared, copied in results:
        assert shared["Rss"] >= 0.9 * mapped, "every process maps (and here touches) the whole index"
        assert shared["Pss"] <= 0.5 * shared["Rss"], (
            f"Pss {shared['Pss']} vs Rss {shared['Rss']}: pages are not shared"
        )
        assert copied["Pss"] >= 0.9 * copied["Rss"] >= 0.9 * rows * 8, "control: a private copy costs full Pss"
    assert all(p.exitcode == 0 for p in ps)


def _node_worker(files, root, extra, rank, worker, rounds, barrier, q):
    """One of the node's rank x worker processes: read a Lance-pack-like set of files and the shared index."""
    try:
        idx = RecordIndex(root)  # holds one descriptor per mapped column for its lifetime (CPython's mmap dups it)
        base = _open_fds()
        resource.setrlimit(resource.RLIMIT_NOFILE, (2 * base + extra, resource.getrlimit(resource.RLIMIT_NOFILE)[1]))
        src = LocalSource(files)  # default cap: a quarter of the soft limit, which is under what is left of it
        rng = np.random.default_rng(rank * 1000 + worker)
        peak = 0
        for r in range(rounds):
            _check_ranges(src, rng, 60)
            rows = rng.integers(0, len(idx), 32)
            assert np.array_equal(idx.lookup(rows)["pos"], rows * 3)
            peak = max(peak, _open_fds() - base)
            if r == rounds // 2:
                barrier.wait(120)  # every one of the node's processes is alive and mid-read at once
        src.close()
        q.put((rank, worker, "ok", peak, src.max_open_files, _open_fds() - base))
    except BaseException as e:
        barrier.abort()  # the others fail at once instead of waiting for this process
        q.put((rank, worker, "error", repr(e)))


def test_node_scale_stress_bounded_descriptors_clean_teardown(tmp_path, ranks=8, workers=8):
    n_proc = ranks * workers
    files = _make_files(tmp_path, 300)
    idx_root = str(tmp_path / "idx")
    _write_index(idx_root, 200_000)
    ctx = mp.get_context("fork")
    barrier, q = ctx.Barrier(n_proc), ctx.Queue()
    shm_before, fds_before = _shm_held(), _open_fds()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)  # fork of a multi-threaded pytest: children use numpy only
        procs = [
            ctx.Process(target=_node_worker, args=(files, idx_root, 64, r, w, 6, barrier, q))
            for r in range(ranks)
            for w in range(workers)
        ]
        for p in procs:
            p.start()
    results = []
    try:
        deadline = time.monotonic() + 180
        while len(results) < n_proc and time.monotonic() < deadline:
            try:
                results.append(q.get(timeout=5))
            except queue.Empty:
                if not any(p.is_alive() for p in procs):
                    break
    finally:
        for p in procs:
            p.join(30)
            if p.is_alive():
                p.kill()
    assert len(results) == n_proc, f"{len(results)}/{n_proc} processes finished"
    assert [r for r in results if r[2] != "ok"] == []
    for _, _, _, peak, cap, left in results:
        assert peak <= cap + 2, f"{peak} descriptors above the baseline with a cap of {cap}"
        assert left == 0, "close() left descriptors open"
    assert all(p.exitcode == 0 for p in procs), [p.exitcode for p in procs]
    pids = [p.pid for p in procs]
    for p in procs:
        p.close()  # releases its sentinel descriptor
    assert mp.active_children() == [] and _open_fds() <= fds_before
    assert abs(_shm_held() - shm_before) < (4 << 20), "the stress leaked /dev/shm"
    assert _shm_leftovers(pids) == [], "the stress left shared-memory segments behind"

    big = estimate_shm(workers, 2, 160 << 20, ranks=ranks)  # 256x3x224x224 float32 batches
    assert big.batches_in_flight == n_proc * 2 and big.peak_bytes == n_proc * 2 * (160 << 20)


def _consume(loader, delay: float) -> int:
    n = 0
    for batch in loader:
        n += len(batch["id"])
        time.sleep(delay)
    return n


def test_two_ranks_two_workers_real_loaders_keep_dev_shm_inside_the_estimate(image_ds, monkeypatch):
    """Two concurrent rank loaders with two spawned workers each: peak ``/dev/shm`` stays under the estimate."""
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "2")
    monkeypatch.setattr(scaling, "shm_free", lambda path="/dev/shm": 1 << 40)
    S.assert_no_children()
    shm0, fds0 = _shm_held(), _open_fds()
    loaders = [
        image_ds.loader(16, workers=2, prefetch=1, shuffle=True, rank=r, world_size=2, warn_fusion_breaks=False)
        for r in range(2)
    ]
    est = loaders[0].shm_estimate()
    assert est.local_ranks == 2 and est.batches_in_flight == 4
    peak, stop, worker_pids = [0], threading.Event(), set()

    def sample():
        while not stop.is_set():
            peak[0] = max(peak[0], _shm_held() - shm0)
            worker_pids.update(p.pid for p in mp.active_children())
            time.sleep(0.005)

    sampler = threading.Thread(target=sample, daemon=True)
    sampler.start()
    try:
        counts = []
        threads = [threading.Thread(target=lambda lo=lo: counts.append(_consume(lo, 0.02))) for lo in loaders]
        for t in threads:
            t.start()
        for t in threads:
            t.join(120)
            assert not t.is_alive(), "a rank's loader hung"
    finally:
        stop.set()
        sampler.join(5)
        for lo in loaders:
            lo.close()
    hold = 2 * est.batch_bytes  # the batch each rank's consumer holds is no longer counted by its DataLoader
    assert sorted(counts) == [200, 200]
    assert 0 < peak[0] <= est.peak_bytes + hold + (1 << 18), (
        f"/dev/shm peaked at {peak[0]} B, estimate {est.peak_bytes} B"
    )
    deadline = time.monotonic() + 15
    while (S.live_children() or _shm_held() - shm0 > (1 << 20)) and time.monotonic() < deadline:
        time.sleep(0.1)
    S.assert_no_children()
    assert _shm_held() - shm0 <= (1 << 20), "worker shared memory was not released"
    assert _shm_leftovers(worker_pids) == [], "worker shared-memory segments were left in /dev/shm"
    loaders.clear()  # a loader keeps its last received batches (and their shared-memory descriptors) until collected
    gc.collect()
    assert _open_fds() <= fds0 + 2


@pytest.fixture
def no_c_pread(monkeypatch):
    """``PreadMany`` cannot build its C helper, as on a node with no compiler."""

    def refuse():
        raise OSError("no C compiler for pread_many.c")

    monkeypatch.setattr(preads, "_lib", refuse)


def test_tight_fd_cap_across_many_files_through_the_preadv_pool(tmp_path, no_c_pread, monkeypatch):
    files = _make_files(tmp_path, 120)
    calls, tids, lock = [], set(), threading.Lock()
    real = os.preadv

    def spy(fd, bufs, offset):
        with lock:
            calls.append(fd)
            tids.add(threading.get_ident())
        return real(fd, bufs, offset)

    monkeypatch.setattr(os, "preadv", spy)
    base = _open_fds()
    src = LocalSource(files, threads=4, max_open_files=5)
    rng = np.random.default_rng(3)
    peak = 0
    for i in range(10):
        with pytest.warns(PerformanceWarning, match="os.pread thread pool") if i == 0 else nullcontext():
            _check_ranges(src, rng, 80)
        assert src.open_files <= 5
        peak = max(peak, _open_fds() - base)
    assert src._preads.lib is None and 0 < peak <= 5
    assert len(calls) >= 10 * 80 // 2 and len(tids) > 1
    assert list(active_fallbacks()) == ["native:pread_many"]
    src.close()
    assert _open_fds() == base


def test_explain_shows_shared_memory_and_active_fallbacks_together(image_ds, monkeypatch):
    monkeypatch.delenv("LOCAL_RANK", raising=False)
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "4")
    monkeypatch.setattr(scaling, "shm_free", lambda path="/dev/shm": 1 << 20)
    loader = image_ds.loader(16, workers=2, prefetch=2, warn_fusion_breaks=False)
    clean = loader.explain()
    assert clean.shm is not None and clean.fallbacks == () and "fallbacks" not in str(clean)
    with pytest.warns(PerformanceWarning):
        warn_once("fast:demo.gpu_view", "FAST path 'demo.gpu_view' is unavailable", fix="pip install triton")
    report = loader.explain()
    text = str(report)
    assert report.shm.tight and "to fit:" in text and [k for k, _ in report.fallbacks] == ["fast:demo.gpu_view"]
    assert text.index("shared memory:") < text.index("fallbacks (1)")
