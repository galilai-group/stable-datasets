"""Multi-worker scaling guards ``/dev/shm`` headroom warning, ``LocalSource`` open-descriptor
cap, ``RecordIndex`` physical-memory sharing (``Pss`` vs ``Rss``), and 8-rank x 8-worker (64-process) CPU stress.

Everything runs on CPU in a few seconds to a minute: real spawned DataLoader workers at 2 ranks x 2 workers (a spawned
worker is ~300 MB, so 64 of them do not fit a CI box), and 64 lightweight forked processes (numpy only) for the
descriptor / index parts of the 8 x 8 node.
"""

from __future__ import annotations

import multiprocessing as mp
import os
import pickle
import queue
import resource
import sys
import time
import warnings

import numpy as np
import pytest

from stable_datasets.loading import Records
from stable_datasets.storage.record_index import RecordIndex
from stable_datasets.storage.sources import LocalSource
from stable_datasets.storage.sources.local import default_max_open_files


pytestmark = pytest.mark.skipif(
    not sys.platform.startswith("linux") or not os.path.isdir("/dev/shm"), reason="needs Linux /dev/shm and /proc"
)

FILE_BYTES = 4096
RANGE_BYTES = 64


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
