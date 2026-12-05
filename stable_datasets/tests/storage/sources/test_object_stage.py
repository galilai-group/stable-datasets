"""Staging a dataset on an object store: fragments and packs first, the commit marker last, then read back."""

# ruff: noqa: E402  (the imports follow the importorskip check)

from __future__ import annotations

import asyncio

import numpy as np
import pytest


obstore = pytest.importorskip("obstore")
from obstore.store import LocalStore, MemoryStore

from stable_datasets.storage.record_index import RecordIndex
from stable_datasets.storage.sources import ObjectSource, Staged, stage_files, stage_tree
from stable_datasets.storage.sources.stage import fetch_files, head_sizes


@pytest.fixture
def local(tmp_path):
    root = tmp_path / "bucket"
    root.mkdir()
    return LocalStore(str(root)), root


@pytest.fixture(params=["memory", "local"])
def store(request, local):
    return MemoryStore() if request.param == "memory" else local[0]


def listing(store) -> dict[str, bytes]:
    out = {}
    for batch in obstore.list(store):
        for item in batch:
            out[item["path"]] = bytes(obstore.get(store, item["path"]).bytes())
    return out


class PutLog:
    """Records the order objects are written in (and which fail)."""

    def __init__(self, monkeypatch, fail: dict[str, int] | None = None):
        self.order: list[str] = []
        self.fail = dict(fail or {})
        self.real = obstore.put_async
        monkeypatch.setattr(obstore, "put_async", self)

    async def __call__(self, store, key, data, **kw):
        if self.fail.get(key, 0) > 0:
            self.fail[key] -= 1
            raise ConnectionError("reset")
        await self.real(store, key, data, **kw)
        self.order.append(key)


def test_stage_files_uploads_to_a_prefix_and_reports_what_it_wrote(store, tmp_path):
    a, b = tmp_path / "a.bin", tmp_path / "b.bin"
    a.write_bytes(b"A" * 1000)
    b.write_bytes(b"B" * 300)
    staged = stage_files([a, b], "ds/v1", store=store)
    assert isinstance(staged, Staged) and staged.bytes == 1300 and staged.mb_per_sec > 0
    assert staged.files == {"a.bin": "ds/v1/a.bin", "b.bin": "ds/v1/b.bin"}
    assert listing(store) == {"ds/v1/a.bin": b"A" * 1000, "ds/v1/b.bin": b"B" * 300}
    assert "staged 2 object(s)" in str(staged)


def test_names_bytes_and_a_uri_destination(local, tmp_path):
    store, root = local
    f = tmp_path / "x.bin"
    f.write_bytes(b"xyz")
    staged = stage_files({"sub/renamed.bin": f, "meta.txt": b"hello"}, "s3://bucket/ds", store=store)
    assert staged.files["meta.txt"] == "s3://bucket/ds/meta.txt"
    assert (root / "ds" / "sub" / "renamed.bin").read_bytes() == b"xyz"  # a URI's path is the key prefix
    assert (root / "ds" / "meta.txt").read_bytes() == b"hello"
    stage_files([f], "other", store=store, names=["y.bin"])
    assert (root / "other" / "y.bin").read_bytes() == b"xyz"


def test_a_file_url_destination_needs_no_store(tmp_path):
    f = tmp_path / "x.bin"
    f.write_bytes(b"xyz")
    staged = stage_files([f], f"file://{tmp_path}/out")
    assert (tmp_path / "out" / "x.bin").read_bytes() == b"xyz" and staged.files["x.bin"].startswith("file://")


def test_commit_marker_is_written_last(monkeypatch, store, tmp_path):
    log = PutLog(monkeypatch)
    items = {f"frag{i}.bin": bytes([i]) * 64 for i in range(12)}
    items["meta.json"] = b"{}"
    stage_files(items, "ds", store=store, commit_last=("meta.json",), max_concurrency=4)
    assert log.order[-1] == "ds/meta.json" and sorted(log.order[:-1]) == sorted(f"ds/frag{i}.bin" for i in range(12))


def test_stage_tree_commits_lance_manifests_after_their_data(monkeypatch, local, tmp_path):
    store, root = local
    ds = tmp_path / "train.lance"
    for rel in ("data/a.lance", "data/b.lance", "_transactions/1.txn", "_versions/1.manifest", "_versions/2.manifest"):
        (ds / rel).parent.mkdir(parents=True, exist_ok=True)
        (ds / rel).write_bytes(rel.encode())
    log = PutLog(monkeypatch)
    staged = stage_tree(ds, "gs://bucket/train.lance", store=store)
    assert set(staged.files) == {
        "data/a.lance",
        "data/b.lance",
        "_transactions/1.txn",
        "_versions/1.manifest",
        "_versions/2.manifest",
    }
    assert [k.rsplit("/", 1)[-1] for k in log.order[-2:]] == ["1.manifest", "2.manifest"]
    assert set(log.order[:-2]) == {
        "train.lance/data/a.lance",
        "train.lance/data/b.lance",
        "train.lance/_transactions/1.txn",
    }
    assert (root / "train.lance" / "_versions" / "2.manifest").read_bytes() == b"_versions/2.manifest"


def test_transient_upload_errors_are_retried(monkeypatch, store):
    log = PutLog(monkeypatch, fail={"ds/a.bin": 2})
    stage_files({"a.bin": b"abc"}, "ds", store=store, backoff=0.001)
    assert log.order == ["ds/a.bin"] and listing(store) == {"ds/a.bin": b"abc"}
    PutLog(monkeypatch, fail={"ds2/a.bin": 10})
    with pytest.raises(ConnectionError):
        stage_files({"a.bin": b"abc"}, "ds2", store=store, retries=2, backoff=0.001)


def test_a_store_that_kept_fewer_bytes_than_sent_fails_verification(monkeypatch, store):
    from stable_datasets.storage.sources._store import ObStore

    async def lying_head(self, key):
        return 1

    monkeypatch.setattr(ObStore, "head", lying_head)
    with pytest.raises(OSError, match="uploaded 3 bytes but the store has 1"):
        stage_files({"a.bin": b"abc"}, "ds", store=store)
    stage_files({"a.bin": b"abc"}, "ds", store=store, verify=False)


def test_large_files_upload_as_multipart(local, tmp_path):
    store, root = local
    data = np.random.default_rng(0).integers(0, 256, 3_000_000, dtype=np.uint8).tobytes()
    big = tmp_path / "big.bin"
    big.write_bytes(data)
    stage_files([big], "ds", store=store, chunk_size=256 * 1024, max_concurrency=4)
    assert (root / "ds" / "big.bin").read_bytes() == data


def test_bad_inputs(store, tmp_path):
    with pytest.raises(FileNotFoundError, match="is not a file"):
        stage_files([tmp_path / "missing.bin"], "ds", store=store)
    f = tmp_path / "x.bin"
    f.write_bytes(b"x")
    g = tmp_path / "sub"
    g.mkdir()
    (g / "x.bin").write_bytes(b"y")
    with pytest.raises(ValueError, match="same name"):
        stage_files([f, g / "x.bin"], "ds", store=store)
    with pytest.raises(ValueError, match="one name per file"):
        stage_files([f], "ds", store=store, names=["a", "b"])
    with pytest.raises(ValueError, match="not a URI"):
        stage_files([f], "no-scheme")
    with pytest.raises(NotADirectoryError):
        stage_tree(f, "ds", store=store)


def test_it_stages_from_inside_a_running_event_loop(store, tmp_path):
    async def main():
        stage_files({"a.bin": b"abc"}, "ds", store=store)

    asyncio.run(main())
    assert listing(store) == {"ds/a.bin": b"abc"}


def test_fetch_files_and_head_sizes(store, tmp_path):
    stage_files({"a.bin": b"abcd", "d/b.bin": b"xy"}, "ds", store=store)
    assert head_sizes("ds", ["a.bin", "d/b.bin"], store=store) == [4, 2]
    fetch_files("ds", ["a.bin", "d/b.bin"], tmp_path / "out", store=store)
    assert (tmp_path / "out" / "a.bin").read_bytes() == b"abcd" and (
        tmp_path / "out" / "d" / "b.bin"
    ).read_bytes() == b"xy"


# ---- a RecordIndex staged with its files ----------------------------------------------------------------------------


@pytest.fixture
def index(tmp_path, monkeypatch):
    monkeypatch.setenv("SDS_INDEX_DIR", str(tmp_path / "indexes"))
    rng = np.random.default_rng(3)
    pack = tmp_path / "pack.bin"
    pack.write_bytes(rng.integers(0, 256, 5000, dtype=np.uint8).tobytes())
    n = 40
    size = rng.integers(20, 100, n)
    columns = {"fid": np.zeros(n, np.int64), "pos": np.concatenate(([0], np.cumsum(size)[:-1])), "size": size}
    seg = rng.integers(0, 60000, 3 * n).astype(np.uint16)
    RecordIndex.write(str(tmp_path / "idx"), [str(pack)], columns, ragged=("seg", np.arange(n + 1) * 3, seg), note="x")
    return RecordIndex(str(tmp_path / "idx")), pack


def test_an_index_is_staged_with_its_files_and_read_back(store, index, tmp_path):
    idx, pack = index
    staged = idx.upload("ds/v1", store=store)
    names = set(staged.files)
    assert "pack.bin" in names and "_index/meta.json" in names and "_index/seg.bin" in names
    objects = listing(store)
    assert objects["ds/v1/pack.bin"] == pack.read_bytes()
    back = RecordIndex.open_remote("ds/v1", store=store)
    assert back.files == ["ds/v1/pack.bin"] and len(back) == len(idx) and back.meta["note"] == "x"
    for name in ("fid", "pos", "size"):
        np.testing.assert_array_equal(back.columns[name], idx.columns[name])
    np.testing.assert_array_equal(back.ragged, idx.ragged)
    np.testing.assert_array_equal(back.ragged_off, idx.ragged_off)
    src = ObjectSource(back.files, store)
    pos, size = int(back.columns["pos"][7]), int(back.columns["size"][7])
    buf, start = src.read_ranges([0], [pos], [size])
    assert buf[start[0] : start[0] + size].tobytes() == pack.read_bytes()[pos : pos + size]
    assert RecordIndex.open_remote("ds/v1", store=store).root == back.root  # downloaded once per node


def test_the_index_commit_marker_is_last_and_a_partial_stage_is_invisible(monkeypatch, store, index):
    idx, _ = index
    log = PutLog(monkeypatch)
    idx.upload("ds", store=store)
    assert log.order[-1] == "ds/_index/meta.json"
    store2 = MemoryStore()
    with pytest.raises(FileNotFoundError):
        RecordIndex.open_remote("ds", store=store2)  # nothing staged: no marker, no index


def test_restaging_makes_a_new_index_and_removes_the_old_one(store, index, tmp_path):
    idx, pack = index
    idx.upload("ds", store=store)
    first = RecordIndex.open_remote("ds", store=store)
    idx.upload("ds", store=store)
    second = RecordIndex.open_remote("ds", store=store)
    assert second.root != first.root
    import os

    assert not os.path.exists(first.root) and os.path.exists(second.root)


def test_upload_the_index_alone_and_check_names(store, index):
    idx, _ = index
    staged = idx.upload("ds", store=store, data=False, names=["elsewhere.bin"])
    assert "elsewhere.bin" not in staged.files and "pack.bin" not in listing(store)
    assert RecordIndex.open_remote("ds", store=store).files == ["ds/elsewhere.bin"]
    with pytest.raises(ValueError, match="distinct names"):
        idx.upload("ds", store=store, names=["a", "b"])


def test_a_staged_index_of_another_format_is_refused(store, index):
    import json

    idx, _ = index
    idx.upload("ds", store=store)
    meta = json.loads(bytes(obstore.get(store, "ds/_index/meta.json").bytes()))
    meta["version"] = 99
    obstore.put(store, "ds/_index/meta.json", json.dumps(meta).encode())
    with pytest.raises(ValueError, match="format 99"):
        RecordIndex.open_remote("ds", store=store)
