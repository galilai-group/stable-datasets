import multiprocessing as mp
import pickle

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from stable_datasets.storage.sources import ByteSource, LocalSource, coalesce


ranges = st.lists(st.tuples(st.integers(0, 3), st.integers(0, 5000), st.integers(0, 700)), min_size=0, max_size=60)


@settings(max_examples=300, deadline=None)
@given(ranges, st.integers(0, 2000))
def test_coalesced_reads_cover_every_range(rs, gap):
    fid, off, size = (np.array([r[i] for r in rs], np.int64) for i in range(3))
    c = coalesce(fid, off, size, gap)
    assert len(c.read) == len(rs)
    if not rs:
        assert len(c.fid) == 0
        return
    # each range lies inside its read, in the same file
    assert (c.fid[c.read] == fid).all()
    assert (c.delta >= 0).all()
    assert (c.offset[c.read] + c.delta == off).all()
    assert (c.delta + size <= c.size[c.read]).all()
    # reads of one file are disjoint and more than gap apart, so no read could be merged further
    order = np.lexsort((c.offset, c.fid))
    f, a, n = c.fid[order], c.offset[order], c.size[order]
    same = f[1:] == f[:-1]
    assert (a[1:][same] > (a[:-1] + n[:-1])[same] + gap).all()
    # every read starts at a range and ends at one
    for i in range(len(c.fid)):
        mine = c.read == i
        assert off[mine].min() == c.offset[i]
        assert (off[mine] + size[mine]).max() == c.offset[i] + c.size[i]


def test_coalesce_merges_touching_and_near_ranges():
    c = coalesce([0, 0, 0, 1], [0, 10, 25, 10], [10, 5, 5, 5])
    assert c.fid.tolist() == [0, 0, 1] and c.offset.tolist() == [0, 25, 10] and c.size.tolist() == [15, 5, 5]
    c = coalesce([0, 0, 0, 1], [0, 10, 25, 10], [10, 5, 5, 5], gap=10)
    assert c.size.tolist() == [30, 5]


def test_coalesce_rejects_bad_ranges():
    with pytest.raises(ValueError, match="unequal"):
        coalesce([0, 1], [0], [1])
    with pytest.raises(ValueError, match=">= 0"):
        coalesce([0], [-1], [1])


@pytest.fixture
def files(tmp_path):
    rng = np.random.default_rng(0)
    data = [rng.integers(0, 256, n, dtype=np.uint8) for n in (10_000, 3_000, 1)]
    paths = []
    for i, d in enumerate(data):
        p = tmp_path / f"f{i}.bin"
        p.write_bytes(d.tobytes())
        paths.append(p)
    return paths, data


def _expected(data, fid, off, size):
    return [data[f][o : o + n].tobytes() for f, o, n in zip(fid, off, size)]


@pytest.mark.parametrize("gap", [0, 100, 1 << 20])
def test_read_ranges_returns_each_range(files, gap):
    paths, data = files
    rng = np.random.default_rng(1)
    fid = rng.integers(0, 2, 200)
    size = rng.integers(0, 300, 200)
    off = np.array([rng.integers(0, len(data[f]) - n + 1) for f, n in zip(fid, size)])
    source = LocalSource(paths, threads=4)
    assert isinstance(source, ByteSource)
    buf, start = source.read_ranges(fid, off, size, gap=gap)
    got = [buf[s : s + n].tobytes() for s, n in zip(start, size)]
    assert got == _expected(data, fid, off, size)
    if gap == 1 << 20:
        assert len(buf) == len(data[0]) or len(buf) <= len(data[0]) + len(data[1])


def test_read_into_places_ranges(files):
    paths, data = files
    source = LocalSource(paths)
    buf = np.zeros(64, np.uint8)
    source.read_into([1, 0, 2], [5, 100, 0], [8, 8, 1], buf, [0, 20, 40])
    assert buf[0:8].tobytes() == data[1][5:13].tobytes()
    assert buf[20:28].tobytes() == data[0][100:108].tobytes()
    assert buf[40] == data[2][0]
    with pytest.raises(ValueError, match="outside the buffer"):
        source.read_into([0], [0], [8], buf, [60])
    source.read_ranges([], [], [])


def test_reading_past_the_end_fails(files):
    paths, _ = files
    with pytest.raises(OSError, match="ended early"):
        LocalSource(paths).read_ranges([2], [0], [5])


def _child_read(source, q):
    buf, start = source.read_ranges([0], [10], [4])
    q.put(buf[start[0] : start[0] + 4].tobytes())


def test_survives_pickle_and_fork(files):
    paths, data = files
    source = LocalSource(paths)
    source.read_ranges([0], [0], [4])  # opens descriptors in this process
    clone = pickle.loads(pickle.dumps(source))
    assert clone.read_ranges([1], [0], [3])[0].tobytes() == data[1][:3].tobytes()
    q = mp.get_context("fork").Queue()
    p = mp.get_context("fork").Process(target=_child_read, args=(source, q))
    p.start()
    p.join(30)
    assert p.exitcode == 0
    assert q.get(timeout=5) == data[0][10:14].tobytes()
    source.close()


def _files(tmp_path, n=4, size=20_000):
    rng = np.random.default_rng(0)
    paths, data = [], []
    for i in range(n):
        d = rng.integers(0, 256, size, dtype=np.uint8)
        p = tmp_path / f"f{i}.bin"
        p.write_bytes(d.tobytes())
        paths.append(str(p))
        data.append(d)
    return paths, data


def _bytes_at(addr, n):
    import ctypes

    return np.frombuffer(ctypes.string_at(int(addr), int(n)), np.uint8)


@settings(max_examples=40, deadline=None)
@given(ranges)
def test_mapped_ranges_hold_the_files_bytes(tmp_path_factory, rs):
    paths, data = _files(tmp_path_factory.mktemp("m"))
    src = LocalSource(paths)
    fid, off, size = (np.array([r[i] for r in rs], np.int64) for i in range(3))
    got = src.map_ranges(fid, off, size)
    assert got is not None
    addr, keep = got
    for f, o, n, a in zip(fid, off, size, addr):
        assert (_bytes_at(a, n) == data[f][o : o + n]).all()
    del keep
    src.close()


def test_mapped_ranges_stay_valid_after_the_cache_drops_their_files(tmp_path):
    paths, data = _files(tmp_path, n=4)
    src = LocalSource(paths, max_open_files=4)  # at most 2 files mapped at once
    assert src.max_mapped_files == 2
    addr, keep = src.map_ranges([0, 1], [10, 20], [100, 100])
    for f in (2, 3, 2, 3):  # evicts files 0 and 1 from the cache
        assert src.map_ranges([f], [0], [10]) is not None
    assert len(src._maps) == 2
    assert (_bytes_at(addr[0], 100) == data[0][10:110]).all()
    assert (_bytes_at(addr[1], 100) == data[1][20:120]).all()
    src.close()
    assert (_bytes_at(addr[0], 100) == data[0][10:110]).all(), "the keepalive outlives close()"


def test_files_that_cannot_be_mapped_are_read_instead(tmp_path):
    paths, _ = _files(tmp_path, n=3)
    src = LocalSource(paths, max_open_files=2)  # one mapped file at most
    assert src.map_ranges([0, 1], [0, 0], [10, 10]) is None, "more files than the cap"
    assert src.map_ranges([0], [19_995], [10]) is None, "a range past the end of the file"
    assert LocalSource(paths, direct=True).map_ranges([0], [0], [10]) is None
    assert LocalSource(paths).map_ranges([], [], []) is not None
    assert len(src._maps) <= 1


def test_a_mapped_source_survives_pickling_and_forks_its_own_maps(tmp_path):
    paths, data = _files(tmp_path, n=2)
    src = LocalSource(paths)
    src.map_ranges([0], [0], [10])
    clone = pickle.loads(pickle.dumps(src))
    assert len(clone._maps) == 0
    addr, keep = clone.map_ranges([1], [5], [50])
    assert (_bytes_at(addr[0], 50) == data[1][5:55]).all()


def test_a_source_dropped_without_close_gives_its_descriptors_back(tmp_path):
    import gc
    import os

    def held():
        return sum(
            os.path.realpath(f"/proc/self/fd/{fd}").startswith(str(tmp_path)) for fd in os.listdir("/proc/self/fd")
        )

    paths, _ = _files(tmp_path, n=3)
    src = LocalSource(paths)
    out = np.zeros(30, np.uint8)
    src.read_into([0, 1, 2], [0, 0, 0], [10, 10, 10], out, [0, 10, 20])
    assert held() == 3
    del src
    gc.collect()
    assert held() == 0
