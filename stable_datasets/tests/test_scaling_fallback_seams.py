"""Seams between the scaling guards (bounded descriptors, ``/dev/shm`` headroom) and the zero-compile fallbacks.

The LRU descriptor cap of ``LocalSource`` has to hold when reads go through the ``os.preadv`` thread pool instead of the
C helper, and ``PlanLoader.explain()`` has to show the ``shared memory:`` line and the active ``fallbacks`` together.
"""

from __future__ import annotations

import os
import sys
import threading
from contextlib import nullcontext

import numpy as np
import pytest

from stable_datasets import PerformanceWarning
from stable_datasets.core.fallbacks import active_fallbacks
from stable_datasets.loading import scaling
from stable_datasets.storage.sources import LocalSource, preads
from stable_datasets.tests.scenarios import _support as S


pytestmark = pytest.mark.skipif(not sys.platform.startswith("linux"), reason="needs Linux /proc")

FILE_BYTES = 4096


def _pattern(fid: int, offset: int, size: int) -> np.ndarray:
    return ((np.arange(offset, offset + size) + 31 * fid) % 251).astype(np.uint8)


def _make_files(root, n: int) -> list[str]:
    paths = []
    for i in range(n):
        path = root / f"pack_{i:04d}.bin"
        path.write_bytes(_pattern(i, 0, FILE_BYTES).tobytes())
        paths.append(str(path))
    return paths


@pytest.fixture
def no_c_pread(monkeypatch):
    """``PreadMany`` cannot build its C helper, as on a node with no compiler."""

    def refuse():
        raise OSError("no C compiler for pread_many.c")

    monkeypatch.setattr(preads, "_lib", refuse)


@pytest.fixture(autouse=True)
def _fresh_scaling_warnings():
    scaling._warned.clear()
    yield
    scaling._warned.clear()


def _open_fds() -> int:
    return len(os.listdir("/proc/self/fd"))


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
    for _ in range(10):
        n = 80
        fid = rng.integers(0, len(files), n)
        off = rng.integers(0, FILE_BYTES - 64, n)
        with pytest.warns(PerformanceWarning, match="os.pread thread pool") if _ == 0 else nullcontext():
            buf, at = src.read_ranges(fid, off, np.full(n, 64))
        for i in range(n):
            np.testing.assert_array_equal(buf[at[i] : at[i] + 64], _pattern(int(fid[i]), int(off[i]), 64))
        assert src.open_files <= 5
        peak = max(peak, _open_fds() - base)
    assert src._preads.lib is None
    assert 0 < peak <= 5
    assert len(calls) >= 10 * 80 // 2 and len(tids) > 1
    assert list(active_fallbacks()) == ["native:pread_many"]
    src.close()
    assert _open_fds() == base


def test_tight_fd_cap_with_short_reads_through_the_preadv_pool(tmp_path, no_c_pread, monkeypatch):
    files = _make_files(tmp_path, 30)
    real = os.preadv

    def dribble(fd, bufs, offset):
        return real(fd, [memoryview(bufs[0])[:7]], offset)

    monkeypatch.setattr(os, "preadv", dribble)
    src = LocalSource(files, threads=3, max_open_files=2)
    fid = np.arange(30)
    off = np.full(30, 100)
    with pytest.warns(PerformanceWarning):
        buf, at = src.read_ranges(fid, off, np.full(30, 50))
    for i in range(30):
        np.testing.assert_array_equal(buf[at[i] : at[i] + 50], _pattern(i, 100, 50))
    assert src.open_files <= 2
    src.close()


def test_pickled_source_keeps_its_cap_and_uses_the_fallback_pool(tmp_path, no_c_pread):
    import pickle

    files = _make_files(tmp_path, 12)
    src = pickle.loads(pickle.dumps(LocalSource(files, threads=2, max_open_files=3)))
    assert src.max_open_files == 3
    with pytest.warns(PerformanceWarning):
        buf, at = src.read_ranges(np.arange(12), np.zeros(12, np.int64), np.full(12, 16))
    for i in range(12):
        np.testing.assert_array_equal(buf[at[i] : at[i] + 16], _pattern(i, 0, 16))
    assert src.open_files <= 3
    src.close()


def test_explain_shows_shared_memory_and_active_fallbacks_together(tmp_path, no_c_pread, monkeypatch):
    ds = S.image_dataset(tmp_path, n=64, size=32)
    monkeypatch.delenv("LOCAL_RANK", raising=False)
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "4")
    monkeypatch.setattr(scaling, "shm_free", lambda path="/dev/shm": 1 << 20)
    loader = ds.loader(16, workers=2, prefetch=2, warn_fusion_breaks=False)

    clean = loader.explain()
    assert clean.shm is not None and "shared memory:" in str(clean)
    assert clean.fallbacks == () and "fallbacks" not in str(clean)

    from stable_datasets.core.fallbacks import warn_once

    with pytest.warns(PerformanceWarning):
        warn_once("fast:demo.gpu_view", "FAST path 'demo.gpu_view' is unavailable", fix="pip install triton")
    report = loader.explain()
    text = str(report)
    assert report.shm is not None and report.shm.tight and "to fit:" in text
    assert [k for k, _ in report.fallbacks] == ["fast:demo.gpu_view"]
    assert text.index("shared memory:") < text.index("fallbacks (1)")
    assert "- [fast:demo.gpu_view]" in text
    assert report.shm.peak_bytes == 4 * 2 * 2 * report.shm.batch_bytes


def test_explain_lists_the_pread_fallback_next_to_shared_memory(tmp_path, no_c_pread, monkeypatch):
    files = _make_files(tmp_path, 3)
    monkeypatch.setattr(scaling, "shm_free", lambda path="/dev/shm": 1 << 40)
    src = LocalSource(files, max_open_files=1)
    with pytest.warns(PerformanceWarning):
        src.read_ranges([0, 1, 2], [0, 0, 0], [8, 8, 8])
    ds = S.image_dataset(tmp_path / "ds", n=32, size=32)
    text = str(ds.loader(8, workers=2, prefetch=2, warn_fusion_breaks=False).explain())
    assert "shared memory:" in text
    assert "fallbacks (1)" in text and "[native:pread_many]" in text
    src.close()
