"""``Mp4Store(read="pread")`` owns the file descriptors it opens: closing, leaving the ``with`` block, dropping the store
or failing to open it releases them. The lance dataset and frame index are stood in for, so no video is needed."""

from __future__ import annotations

import gc
import os
import sys
import types

import numpy as np
import pyarrow as pa
import pytest

from stable_datasets.storage import _frame_store, _mp4_store, lance_files


def _open_fds() -> int:
    return len(os.listdir("/proc/self/fd"))


@pytest.fixture
def fake_store(tmp_path, monkeypatch):
    if not os.path.isdir("/proc/self/fd"):
        pytest.skip("counts descriptors through /proc")
    files = []
    for i in range(3):
        p = tmp_path / f"{i}.lance"
        p.write_bytes(b"x" * 64)
        files.append(str(p))

    schema = pa.schema([("frames", pa.int64()), ("fps", pa.float64())])

    class Dataset:
        def __init__(self, path):
            self.schema = schema

        def to_table(self, columns):
            return pa.table({"frames": [8, 8], "fps": [30.0, 30.0]})

        def get_fragments(self):
            return []

    class Frames:
        def __init__(self, path, index=False, column=None):
            self.bufs = [np.zeros(64, np.uint8)] * len(files)
            self.index = {"fid": np.zeros(2, np.int64), "pos": np.zeros(2, np.int64), "size": np.full(2, 64)}

    monkeypatch.setitem(sys.modules, "lance", types.SimpleNamespace(dataset=Dataset))
    monkeypatch.setattr(_frame_store, "FrameStore", Frames)
    monkeypatch.setattr(lance_files, "blob_files", lambda path, frags: (list(files), None, None))
    monkeypatch.setattr(_mp4_store, "video_format", lambda s: {"keyint": 4})
    return files


def test_close_releases_the_descriptors_and_is_idempotent(fake_store):
    before = _open_fds()
    store = _mp4_store.Mp4Store("ignored", read="pread")
    assert _open_fds() == before + len(fake_store)
    store.close()
    store.close()
    assert _open_fds() == before and store.fds is None


def test_the_with_block_closes_the_store(fake_store):
    before = _open_fds()
    with _mp4_store.Mp4Store("ignored", read="pread") as store:
        assert len(store.fds) == len(fake_store)
    assert _open_fds() == before


def test_a_dropped_store_does_not_leak_descriptors(fake_store):
    gc.collect()
    before = _open_fds()
    for _ in range(10):
        _mp4_store.Mp4Store("ignored", read="pread")
    gc.collect()
    assert _open_fds() == before


def test_a_failed_open_closes_the_descriptors_it_had_taken(fake_store, monkeypatch, tmp_path):
    files = [*fake_store[:2], str(tmp_path / "missing.lance")]
    monkeypatch.setattr(lance_files, "blob_files", lambda path, frags: (files, None, None))
    gc.collect()
    before = _open_fds()
    with pytest.raises(FileNotFoundError):
        _mp4_store.Mp4Store("ignored", read="pread")
    gc.collect()
    assert _open_fds() == before


def test_mmap_reads_open_no_descriptors(fake_store):
    before = _open_fds()
    store = _mp4_store.Mp4Store("ignored", read="mmap")
    assert store.fds is None and _open_fds() == before
    store.close()
