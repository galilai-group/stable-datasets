"""``stream_shards`` over WebDataset ``.tar`` shards: local files, ``obstore`` stores and a local HTTP Range server.
Behaviour shared with Parquet shards is in ``test_shard_stream_contract.py``."""

from __future__ import annotations

import io
import tarfile

import pytest
import torch
from obstore.store import LocalStore, MemoryStore
from PIL import UnidentifiedImageError

import stable_datasets.transforms as T
from stable_datasets import stream_shards
from stable_datasets.core.quarantine import CorruptRatioExceeded
from stable_datasets.loading import TarShardStream
from stable_datasets.storage.sources.webdataset import TarFormatError
from stable_datasets.tests._shards import labels, make_tar_shards, png
from stable_datasets.tests.storage.sources.range_server import range_server


FIELDS = {"image": "png", "label": "cls"}
N_SHARDS, PER = 4, 9
TOTAL = N_SHARDS * PER


@pytest.fixture
def shard_dir(tmp_path):
    make_tar_shards(tmp_path / "shards", N_SHARDS, PER)
    return tmp_path / "shards"


def stream(path, batch=4, **kw):
    kw.setdefault("fields", FIELDS)
    return stream_shards(str(path), batch, **kw)


def _write_tar(path, members):
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tf:
        for name, data in members:
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tf.addfile(info, io.BytesIO(data))
    path.write_bytes(buf.getvalue())


def test_inputs_fields_and_unused_members(shard_dir, tmp_path):
    s = stream(shard_dir / "train-*.tar")
    assert isinstance(s, TarShardStream)
    batches = list(s)
    assert labels(batches) == list(range(TOTAL)) and [len(b["label"]) for b in batches] == [4] * 9
    assert batches[0]["image"].shape == (4, 3, 16, 16) and batches[0]["label"].dtype == torch.int64
    expect = list(range(TOTAL))
    assert labels(stream(shard_dir)) == labels(stream(shard_dir / "train-{000..003}.tar")) == expect
    files = sorted(str(p) for p in shard_dir.glob("*.tar"))
    assert labels(stream_shards(files, 5, fields=FIELDS)) == expect

    batch = next(iter(stream_shards(str(shard_dir), 3, fields=None)))
    assert set(batch) >= {"png", "cls"} and batch["cls"].tolist() == [0, 1, 2]

    make_tar_shards(tmp_path / "extra", 2, 4, extra=True)
    fields = {**FIELDS, "text": "txt", "key": "__key__"}
    s = stream_shards(str(tmp_path / "extra"), 4, fields=fields, drop_last=False)
    assert next(iter(s))["label"].tolist() == [0, 1, 2, 3] and s.stored_features["text"].dtype == "string"


def test_windowed_is_a_seeded_permutation_of_shards_and_replays_by_epoch(shard_dir):
    a = labels(stream(shard_dir, shuffle="windowed", seed=3))
    c = labels(stream(shard_dir, shuffle="windowed", seed=4))
    assert a == labels(stream(shard_dir, shuffle="windowed", seed=3)) and a != c
    assert sorted(a) == sorted(c) == list(range(TOTAL))
    shards = [a[i : i + PER] for i in range(0, TOTAL, PER)]
    assert all(chunk == sorted(chunk) for chunk in shards), "a shard's samples stay in file order"
    assert {chunk[0] // PER for chunk in shards} == set(range(N_SHARDS))

    s = stream(shard_dir, shuffle="windowed", seed=1)
    labels(s)
    assert labels(s) == labels(stream(shard_dir, shuffle="windowed", seed=1, epoch=1))


@pytest.mark.parametrize("suffix", [".tar.gz", ".tar.zst"])
def test_compressed_tars_read_and_resume_by_skipping_served_samples(tmp_path, suffix):
    make_tar_shards(tmp_path, 3, 9, suffix=suffix)
    full = labels(stream(tmp_path, batch=4))
    assert full == list(range(27))
    head = stream(tmp_path, batch=4)
    it = iter(head)
    seen = [next(it) for _ in range(3)]
    state = head.state_dict()
    it.close()
    assert state["position"]["offset"] == 0 and state["position"]["sample"] == 3
    tail = stream(tmp_path, batch=4)
    tail.load_state_dict(state)
    assert labels(seen) + labels(tail) == full


def test_obstore_stores_and_object_store_urls(shard_dir):
    store = LocalStore(prefix=str(shard_dir))
    expect = list(range(TOTAL))
    keys = [f"train-{i:03d}.tar" for i in range(N_SHARDS)]
    assert labels(stream_shards(keys, 4, fields=FIELDS, store=store)) == expect
    assert labels(stream_shards("train-{000..003}.tar", 4, fields=FIELDS, store=store)) == expect
    assert labels(stream_shards("", 4, fields=FIELDS, store=store)) == expect
    assert labels(stream_shards(f"file://{shard_dir}/train-{{000..003}}.tar", 4, fields=FIELDS)) == expect

    memory = MemoryStore()
    for p in shard_dir.glob("*.tar"):
        memory.put(p.name, p.read_bytes())
    s = stream_shards("train-{000..003}.tar", 6, fields=FIELDS, store=memory, shuffle="windowed", seed=2)
    assert sorted(labels(s)) == expect and s.stats().requests > 0


def test_http_range_server_reads_ranges_not_whole_shards(tmp_path):
    make_tar_shards(tmp_path, 3, 40, size=32)
    files = {p.name: p.read_bytes() for p in tmp_path.glob("*.tar")}
    total = sum(len(v) for v in files.values())
    with range_server(files) as srv:
        urls = [f"{srv.url}/train-{i:03d}.tar" for i in range(3)]
        s = stream_shards(urls, 4, fields=FIELDS, chunk_size=4096, prefetch=0)
        assert next(iter(s))["label"].tolist() == [0, 1, 2, 3]
        assert all(h is not None and h.startswith("bytes=") for h in srv.requests)
        assert 0 < s.stats().fetched_bytes < total / 10
        assert s.total_bytes() == total
        assert labels(stream_shards(urls, 7, fields=FIELDS, chunk_size=4096)) == list(range(120))


def test_resume_records_a_byte_offset_and_reads_less(shard_dir):
    total = sum(p.stat().st_size for p in shard_dir.glob("*.tar"))
    head = stream(shard_dir, batch=4, chunk_size=2048, prefetch=0)
    it = iter(head)
    for _ in range(4):
        next(it)
    state = head.state_dict()
    it.close()
    assert state["position"]["sample"] == 16 - PER and state["position"]["shard"] == 1
    assert state["position"]["offset"] > 0
    tail = stream(shard_dir, batch=4, chunk_size=2048, prefetch=0)
    tail.load_state_dict(state)
    assert labels(tail) == list(range(16, TOTAL))
    assert tail.stats().fetched_bytes < total * (TOTAL - 16) / TOTAL + 2 * 2048 * N_SHARDS


def test_state_dict_roundtrips_through_repeated_resumes(shard_dir):
    full = labels(stream(shard_dir, batch=4, shuffle="windowed", seed=1))
    out: list[int] = []
    state = None
    while len(out) < len(full):
        s = stream(shard_dir, batch=4, shuffle="windowed", seed=1)
        if state:
            s.load_state_dict(state)
        it = iter(s)
        out += labels([next(it)])
        state = s.state_dict()
        it.close()
    assert out == full


def test_load_state_dict_rejects_other_shard_lists_and_layouts(shard_dir):
    s = stream(shard_dir, shuffle="windowed", seed=1)
    it = iter(s)
    next(it)
    state = s.state_dict()
    it.close()
    with pytest.raises(ValueError, match="different list of shards"):
        stream(shard_dir / "train-00[01].tar", shuffle="windowed", seed=1).load_state_dict(state)
    with pytest.raises(ValueError, match="per rank"):
        stream(shard_dir, shuffle="windowed", seed=1, rank=0, world_size=2).load_state_dict(state)


def test_more_ranks_than_shards_is_refused(tmp_path):
    make_tar_shards(tmp_path, 2, 5)
    with pytest.raises(ValueError, match="at least one shard per rank"):
        labels(stream(tmp_path, rank=0, world_size=4))


def test_a_truncated_tar_follows_the_error_policy(tmp_path):
    d = tmp_path / "damaged"
    make_tar_shards(d, 4, 9)
    p = d / "train-001.tar"
    raw = p.read_bytes()
    p.write_bytes(raw[: len(raw) * 6 // 10])
    with pytest.raises(TarFormatError):
        labels(stream(d, verify=False))
    got = labels(stream(d, on_error="skip", verify=False))
    assert set(range(9)) <= set(got) and set(range(18, 36)) <= set(got)
    assert len(got) < TOTAL and len(set(got)) == len(got)

    q = tmp_path / "q"
    s = stream(d, on_error="quarantine", quarantine_dir=q, verify=False)
    assert len(labels(s)) < TOTAL
    report = s.quarantine_report()
    assert report.total >= 1 and report.permanent >= 1
    assert (q / "quarantine.jsonl").exists()


def test_undecodable_images_and_missing_members_follow_the_error_policy(tmp_path):
    d = tmp_path / "bad"
    make_tar_shards(d, 2, 10)
    garbage = [
        (f"{i:06d}.{ext}", data) for i in range(20, 40) for ext, data in (("png", b"garbage"), ("cls", b"%d" % i))
    ]
    _write_tar(d / "train-002.tar", garbage)
    with pytest.raises(UnidentifiedImageError):
        labels(stream(d, batch=5))
    assert labels(stream(d, batch=5, on_error="skip")) == list(range(20))
    with pytest.raises(CorruptRatioExceeded):
        labels(stream(d, batch=5, on_error="skip", max_corrupt_ratio=0.1))
    assert labels(stream(d, batch=5, on_error="skip", max_corrupt_ratio=0.9)) == list(range(20))

    gaps = tmp_path / "gaps"
    gaps.mkdir()
    members = [
        (f"{i:06d}.{ext}", data)
        for i in range(6)
        for ext, data in (("png", png(i)), *([("cls", b"%d" % i)] if i % 2 == 0 else []))
    ]
    _write_tar(gaps / "a.tar", members)
    with pytest.raises(KeyError):
        labels(stream(gaps, batch=3))
    assert labels(stream(gaps, batch=3, on_error="skip")) == [0, 2, 4]


def test_threaded_decode_and_no_prefetch_agree_and_the_stream_closes(shard_dir):
    with stream(shard_dir, batch=4, decode_threads=3, prefetch=3) as s:
        a = labels(s)
    s.close()
    assert a == labels(stream(shard_dir, batch=4, decode_threads=0, prefetch=0)) == list(range(TOTAL))


def test_jax_backend(shard_dir):
    jax = pytest.importorskip("jax")
    s = stream(shard_dir, batch=4, backend="jax", transforms=T.Compose(T.RandomResizedCrop(12), T.Normalize()))
    batch = next(iter(s))
    assert isinstance(batch["image"], jax.Array) and batch["image"].shape == (4, 12, 12, 3)
    assert [int(x) for x in batch["label"]] == [0, 1, 2, 3]
