"""``stream_shards`` over HuggingFace-style Parquet shards: footers give the sizes, row groups are the unit of reading.
Behaviour shared with ``.tar`` shards is in ``test_shard_stream_contract.py``."""

from __future__ import annotations

import io

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
from obstore.store import LocalStore, MemoryStore
from PIL import UnidentifiedImageError

from stable_datasets import stream_shards
from stable_datasets.core.quarantine import CorruptRatioExceeded
from stable_datasets.loading import ParquetShardStream
from stable_datasets.loading.locality import windowed_epoch_order
from stable_datasets.tests._shards import labels, make_parquet_shards, parquet_bytes, png
from stable_datasets.tests.storage.sources.range_server import range_server


N_SHARDS, PER, RG = 3, 12, 5
TOTAL = N_SHARDS * PER


@pytest.fixture
def pq_dir(tmp_path):
    make_parquet_shards(tmp_path / "pq", N_SHARDS, PER, row_group_size=RG)
    return tmp_path / "pq"


def stream(path, batch=4, **kw):
    return stream_shards(str(path), batch, **kw)


def test_inputs_columns_and_features(pq_dir):
    s = stream(pq_dir)
    assert isinstance(s, ParquetShardStream) and s.num_samples == TOTAL
    batches = list(s)
    assert labels(batches) == list(range(TOTAL))
    assert batches[0]["image"].shape == (4, 3, 16, 16) and batches[0]["image"].dtype == torch.float32
    assert type(s.stored_features["image"]).__name__ == "Image"
    assert s.stored_features["label"].dtype == "int64" and s.stored_features["text"].dtype == "string"

    expect = list(range(TOTAL))
    assert labels(stream(pq_dir / "train-*.parquet")) == labels(stream(pq_dir / "train-{000..002}.parquet")) == expect
    files = sorted(str(p) for p in pq_dir.glob("*.parquet"))
    assert labels(stream_shards(files, 7, format="parquet")) == expect

    narrow = stream(pq_dir, columns=["label", "id"])
    assert list(narrow.stored_features) == ["label", "id"] and set(next(iter(narrow))) == {"label", "id"}
    with pytest.raises((KeyError, ValueError), match="nope"):
        stream(pq_dir, columns=["nope"])
    with pytest.raises(ValueError):
        stream_shards(str(pq_dir), 4, format="parquet", fields={"image": "jpg"})


def test_windowed_order_is_the_epoch_sampler_order(pq_dir):
    kw = {"batch": 6, "shuffle": "windowed", "seed": 5, "num_streams": 2, "window": 2}
    got = labels(stream(pq_dir, **kw))
    assert got == labels(stream(pq_dir, **kw)) and got != list(range(TOTAL))
    order = windowed_epoch_order([RG, RG, 2] * N_SHARDS, 5, 0, num_streams=2, window=2)
    assert got == [int(x) for x in order] and sorted(got) == list(range(TOTAL))


def test_row_group_cache_is_bounded(pq_dir):
    s = stream(pq_dir, batch=4, shuffle="windowed", seed=0, cache_row_groups=2)
    with pytest.warns(UserWarning, match="read again"):
        assert sorted(labels(s)) == list(range(TOTAL))


def test_obstore_stores(pq_dir):
    store = LocalStore(prefix=str(pq_dir))
    expect = list(range(TOTAL))
    assert labels(stream_shards("", 5, store=store, format="parquet")) == expect
    keys = [f"train-{i:03d}.parquet" for i in range(N_SHARDS)]
    assert labels(stream_shards(keys, 5, store=store)) == expect
    windowed = stream_shards("train-{000..002}.parquet", 5, store=store, shuffle="windowed", seed=3)
    assert sorted(labels(windowed)) == expect

    memory = MemoryStore()
    for p in pq_dir.glob("*.parquet"):
        memory.put(p.name, p.read_bytes())
    assert sorted(labels(stream_shards("train-{000..002}.parquet", 5, store=memory))) == expect


def test_http_range_server_never_downloads_whole_shards():
    data = {
        f"train-{i}.parquet": parquet_bytes(range(i * 100, i * 100 + 100), row_group_size=10, size=64)
        for i in range(3)
    }
    total = sum(len(v) for v in data.values())
    with range_server(data) as srv:
        urls = [f"{srv.url}/{name}" for name in data]
        s = stream_shards(urls, 4, prefetch=0, cache_row_groups=2)
        assert s.num_samples == 300
        opened = s.stats().fetched_bytes
        assert 0 < opened < total / 4, "opening reads footers only"
        assert next(iter(s))["label"].tolist() == [0, 1, 2, 3]
        assert s.stats().fetched_bytes < total / 2
        assert all(h is not None and h.startswith("bytes=") for h in srv.requests)
        assert labels(stream_shards(urls, 9)) == list(range(300))

    single = {"a.parquet": parquet_bytes(range(200), row_group_size=20, size=64)}
    with range_server(single) as srv:
        s = stream_shards([f"{srv.url}/a.parquet"], 4)
        assert s.num_samples == 200 and s.stats().fetched_bytes < len(single["a.parquet"]) / 4


def test_resume_survives_a_new_batch_size_and_world_size(pq_dir):
    kw = {"shuffle": "windowed", "seed": 2}
    full = labels(stream(pq_dir, batch=4, **kw))
    head = stream(pq_dir, batch=4, **kw)
    it = iter(head)
    seen = [next(it) for _ in range(3)]
    state = head.state_dict()
    it.close()
    tail = stream(pq_dir, batch=6, **kw)
    tail.load_state_dict(state)
    assert labels(seen) + labels(tail) == full
    # the same global cursor, dealt to two ranks, covers what is left
    r0 = stream(pq_dir, batch=3, rank=0, world_size=2, **kw)
    r1 = stream(pq_dir, batch=3, rank=1, world_size=2, **kw)
    r0.load_state_dict({**state, "world_size": 2, "rank": 0})
    r1.load_state_dict({**state, "world_size": 2, "rank": 1})
    assert sorted(labels(r0) + labels(r1)) == sorted(full[12:])


def test_resume_rejects_a_different_order_and_drop_last_makes_ranks_equal(pq_dir):
    s = stream(pq_dir, shuffle="windowed", seed=1)
    it = iter(s)
    next(it)
    state = s.state_dict()
    it.close()
    with pytest.raises(ValueError):
        stream(pq_dir, shuffle="windowed", seed=1, window=2, num_streams=1).load_state_dict(state)

    counts = [
        len(labels(stream(pq_dir, batch=2, rank=r, world_size=4, drop_last=True, shuffle="windowed", seed=0)))
        for r in range(4)
    ]
    assert len(set(counts)) == 1


def _corrupt_group(tmp_path):
    """Three shards of 20 rows in 4 row groups of 5; the data pages of shard 1's second row group are overwritten."""
    d = tmp_path / "bad"
    make_parquet_shards(d, 3, 20, row_group_size=5, size=24)
    p = d / "train-001.parquet"
    raw = bytearray(p.read_bytes())
    col = pq.ParquetFile(p).metadata.row_group(1).column(0)
    start = col.dictionary_page_offset or col.data_page_offset
    raw[start + 40 : start + 400] = b"\x07" * 360
    p.write_bytes(bytes(raw))
    return d


def test_corrupt_row_group_follows_the_error_policy(tmp_path):
    d = _corrupt_group(tmp_path)
    with pytest.raises(OSError):
        labels(stream(d, batch=5))
    got = labels(stream(d, batch=5, on_error="skip"))
    assert len(got) < 60 and len(set(got)) == len(got)
    assert set(range(20)) <= set(got) and set(range(40, 60)) <= set(got)

    q = tmp_path / "q"
    s = stream(d, batch=5, on_error="quarantine", quarantine_dir=q)
    assert len(labels(s)) < 60
    assert s.quarantine_report().total >= 1 and (q / "quarantine.jsonl").exists()
    with pytest.raises(CorruptRatioExceeded):
        labels(stream(d, batch=5, on_error="skip", max_corrupt_ratio=0.0))
    assert len(labels(stream(d, batch=5, on_error="skip", max_corrupt_ratio=0.9))) == len(got)


def test_undecodable_cells_follow_the_error_policy_and_a_bad_footer_always_raises(tmp_path):
    d = tmp_path / "cells"
    d.mkdir()
    ids = list(range(12))
    bad = {3, 7}
    image = pa.array(
        [{"bytes": b"garbage" if i in bad else png(i), "path": None} for i in ids],
        type=pa.struct([("bytes", pa.binary()), ("path", pa.string())]),
    )
    buf = io.BytesIO()
    pq.write_table(pa.table({"image": image, "label": pa.array(ids, pa.int64())}), buf, row_group_size=4)
    (d / "a.parquet").write_bytes(buf.getvalue())
    with pytest.raises(UnidentifiedImageError):
        labels(stream(d, batch=4))
    assert labels(stream(d, batch=4, on_error="skip")) == [i for i in ids if i not in bad]

    junk = tmp_path / "junk"
    junk.mkdir()
    (junk / "a.parquet").write_bytes(b"this is not parquet")
    with pytest.raises(pa.lib.ArrowInvalid):
        stream(junk, on_error="skip")
