"""``stream_shards`` over HuggingFace-style Parquet shards: footers give the sizes, row groups are the unit of reading."""

from __future__ import annotations

import hashlib
import json

import pytest
import torch
from obstore.store import LocalStore, MemoryStore

import stable_datasets.transforms as T
from stable_datasets import stream_shards, write_lance
from stable_datasets.core.quarantine import CorruptRatioExceeded
from stable_datasets.loading import ParquetShardStream, PlanLoader
from stable_datasets.loading.locality import windowed_epoch_order
from stable_datasets.storage.sources.shards import ShardIntegrityError, ShardSpec
from stable_datasets.tests._shards import labels, make_parquet_shards, parquet_bytes
from stable_datasets.tests.loading.test_cuda_stages import fake_cuda  # noqa: F401
from stable_datasets.tests.storage.sources.range_server import range_server


N_SHARDS, PER, RG = 3, 12, 5
TOTAL = N_SHARDS * PER


@pytest.fixture
def pq_dir(tmp_path):
    make_parquet_shards(tmp_path / "pq", N_SHARDS, PER, row_group_size=RG)
    return tmp_path / "pq"


def stream(path, batch=4, **kw):
    return stream_shards(str(path), batch, **kw)


# ---- reading --------------------------------------------------------------------------------------------------------


def test_local_directory_sequential(pq_dir):
    s = stream(pq_dir)
    assert isinstance(s, ParquetShardStream)
    assert s.num_samples == TOTAL
    batches = list(s)
    assert labels(batches) == list(range(TOTAL))
    assert batches[0]["image"].shape == (4, 3, 16, 16) and batches[0]["image"].dtype == torch.float32
    assert set(batches[0]) == {"image", "label", "id", "text"} or set(batches[0]) >= {"image", "label"}


def test_columns_select_what_is_read(pq_dir):
    s = stream(pq_dir, columns=["label", "id"])
    assert list(s.stored_features) == ["label", "id"]
    assert set(next(iter(s))) == {"label", "id"}


def test_unknown_column_is_refused(pq_dir):
    with pytest.raises((KeyError, ValueError), match="nope"):
        stream(pq_dir, columns=["nope"])


def test_features_come_from_the_arrow_schema(pq_dir):
    s = stream(pq_dir)
    assert type(s.stored_features["image"]).__name__ == "Image"
    assert s.stored_features["label"].dtype == "int64"
    assert s.stored_features["text"].dtype == "string"


def test_glob_list_and_brace_inputs(pq_dir):
    expect = list(range(TOTAL))
    assert labels(stream(pq_dir / "train-*.parquet")) == expect
    assert labels(stream(pq_dir / "train-{000..002}.parquet")) == expect
    files = sorted(str(p) for p in pq_dir.glob("*.parquet"))
    assert labels(stream_shards(files, 7, format="parquet")) == expect


def test_windowed_order_is_the_epoch_sampler_order(pq_dir):
    s = stream(pq_dir, batch=6, shuffle="windowed", seed=5, num_streams=2, window=2)
    got = labels(s)
    assert sorted(got) == list(range(TOTAL))
    assert got != list(range(TOTAL))
    again = labels(stream(pq_dir, batch=6, shuffle="windowed", seed=5, num_streams=2, window=2))
    assert got == again
    sizes = [RG, RG, 2] * N_SHARDS
    order = windowed_epoch_order(sizes, 5, 0, num_streams=2, window=2)
    assert sorted(int(x) for x in order) == list(range(TOTAL))
    assert got == [int(x) for x in order]


def test_set_epoch_reshuffles(pq_dir):
    s = stream(pq_dir, shuffle="windowed", seed=1)
    e0 = labels(s)
    s.set_epoch(1)
    e1 = labels(s)
    assert e0 != e1 and sorted(e0) == sorted(e1) == list(range(TOTAL))
    assert labels(stream(pq_dir, shuffle="windowed", seed=1, epoch=1)) == e1


def test_row_group_cache_is_bounded(pq_dir):
    s = stream(pq_dir, batch=4, shuffle="windowed", seed=0, cache_row_groups=2)
    with pytest.warns(UserWarning, match="read again"):
        assert sorted(labels(s)) == list(range(TOTAL))


def test_drop_last(pq_dir):
    assert len(labels(stream(pq_dir, batch=5, drop_last=True))) == 35
    assert len(labels(stream(pq_dir, batch=5))) == TOTAL


# ---- stores ---------------------------------------------------------------------------------------------------------


def test_obstore_local_store(pq_dir):
    store = LocalStore(prefix=str(pq_dir))
    expect = list(range(TOTAL))
    assert labels(stream_shards("", 5, store=store, format="parquet")) == expect
    keys = [f"train-{i:03d}.parquet" for i in range(N_SHARDS)]
    assert labels(stream_shards(keys, 5, store=store)) == expect
    assert (
        sorted(labels(stream_shards("train-{000..002}.parquet", 5, store=store, shuffle="windowed", seed=3))) == expect
    )


def test_obstore_memory_store(pq_dir):
    store = MemoryStore()
    for p in pq_dir.glob("*.parquet"):
        store.put(p.name, p.read_bytes())
    assert sorted(labels(stream_shards("train-{000..002}.parquet", 5, store=store))) == list(range(TOTAL))


def test_http_range_server_never_downloads_whole_shards(tmp_path):
    data = {
        f"train-{i}.parquet": parquet_bytes(range(i * 100, i * 100 + 100), row_group_size=10, size=64)
        for i in range(3)
    }
    total = sum(len(v) for v in data.values())
    with range_server(data) as srv:
        urls = [f"{srv.url}/{name}" for name in data]
        s = stream_shards(urls, 4, prefetch=0, cache_row_groups=2)
        assert s.num_samples == 300
        assert all(h is not None and h.startswith("bytes=") for h in srv.requests)
        opened = s.stats().fetched_bytes
        assert 0 < opened < total / 4
        first = next(iter(s))
        assert first["label"].tolist() == [0, 1, 2, 3]
        assert s.stats().fetched_bytes < total / 2
        assert all(h is not None and h.startswith("bytes=") for h in srv.requests)
        assert labels(stream_shards(urls, 9)) == list(range(300))


def test_footer_only_open_reads_no_data_pages(tmp_path):
    data = {"a.parquet": parquet_bytes(range(200), row_group_size=20, size=64)}
    with range_server(data) as srv:
        s = stream_shards([f"{srv.url}/a.parquet"], 4)
        assert s.num_samples == 200
        assert s.stats().fetched_bytes < len(data["a.parquet"]) / 4


# ---- resume ---------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("shuffle", [False, "windowed"])
@pytest.mark.parametrize("batch", [3, 4, 7])
@pytest.mark.parametrize("stop", [1, 2, 5])
def test_mid_row_group_resume_is_exact(pq_dir, shuffle, batch, stop):
    kw = {"shuffle": shuffle, "seed": 8, "num_streams": 2, "window": 2}
    full = list(stream(pq_dir, batch=batch, **kw))
    head = stream(pq_dir, batch=batch, **kw)
    it = iter(head)
    seen = [next(it) for _ in range(stop)]
    state = json.loads(json.dumps(head.state_dict()))
    it.close()
    assert state["samples_consumed"] == stop * batch
    tail = stream(pq_dir, batch=batch, **kw)
    tail.load_state_dict(state)
    rest = list(tail)
    assert labels(seen) + labels(rest) == labels(full)
    assert all(torch.equal(a["image"], b["image"]) for a, b in zip(seen + rest, full))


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
    left = labels(r0) + labels(r1)
    assert sorted(left) == sorted(full[12:])


def test_finished_epoch_state_continues_with_the_next_epoch(pq_dir):
    s = stream(pq_dir, shuffle="windowed", seed=1)
    labels(s)
    state = s.state_dict()
    other = stream(pq_dir, shuffle="windowed", seed=1)
    other.load_state_dict(state)
    assert labels(other) == labels(stream(pq_dir, shuffle="windowed", seed=1, epoch=1))
    assert other.epoch == 1


def test_resume_rejects_a_different_order(pq_dir):
    s = stream(pq_dir, shuffle="windowed", seed=1)
    it = iter(s)
    next(it)
    state = s.state_dict()
    it.close()
    with pytest.raises(ValueError):
        stream(pq_dir, shuffle="windowed", seed=2).load_state_dict(state)
    with pytest.raises(ValueError):
        stream(pq_dir, shuffle="windowed", seed=1, window=2, num_streams=1).load_state_dict(state)
    with pytest.raises(ValueError):
        stream(pq_dir, shuffle=False, seed=1).load_state_dict(state)


# ---- DDP ------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("shuffle", [False, "windowed"])
@pytest.mark.parametrize("world", [2, 3, 4])
def test_ranks_partition_the_epoch(pq_dir, shuffle, world):
    per_rank = [
        labels(stream(pq_dir, batch=4, shuffle=shuffle, seed=3, rank=r, world_size=world)) for r in range(world)
    ]
    flat = [x for chunk in per_rank for x in chunk]
    assert sorted(flat) == list(range(TOTAL))
    for a in range(world):
        for b in range(a + 1, world):
            assert not set(per_rank[a]) & set(per_rank[b])


def test_rank_resume(pq_dir):
    kw = {"batch": 3, "shuffle": "windowed", "seed": 4, "rank": 1, "world_size": 3}
    full = labels(stream(pq_dir, **kw))
    head = stream(pq_dir, **kw)
    it = iter(head)
    seen = [next(it) for _ in range(2)]
    state = head.state_dict()
    it.close()
    tail = stream(pq_dir, **kw)
    tail.load_state_dict(state)
    assert labels(seen) + labels(tail) == full


def test_drop_last_makes_ranks_equal(pq_dir):
    counts = [
        len(labels(stream(pq_dir, batch=2, rank=r, world_size=4, drop_last=True, shuffle="windowed", seed=0)))
        for r in range(4)
    ]
    assert len(set(counts)) == 1


# ---- integrity ------------------------------------------------------------------------------------------------------


def test_size_and_hash_checks(pq_dir):
    shards = sorted(pq_dir.glob("*.parquet"))
    good = [
        ShardSpec(str(p), size=p.stat().st_size, sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in shards
    ]
    assert labels(stream_shards(good, 5)) == list(range(TOTAL))
    with pytest.raises(ShardIntegrityError, match="size"):
        labels(stream_shards([ShardSpec(str(p), size=1) for p in shards], 5))
    with pytest.raises(ShardIntegrityError):
        labels(stream_shards([ShardSpec(str(p), sha256="1" * 64) for p in shards], 5))
    assert labels(stream_shards([ShardSpec(str(p), size=1) for p in shards], 5, verify=False)) == list(range(TOTAL))


def test_etag_on_a_store(pq_dir):
    store = LocalStore(prefix=str(pq_dir))
    etag = stream_shards(["train-000.parquet"], 5, store=store).shards[0].etag()
    assert labels(stream_shards([ShardSpec("train-000.parquet", etag=etag)], 5, store=store)) == list(range(PER))
    with pytest.raises(ShardIntegrityError, match="ETag"):
        stream_shards([ShardSpec("train-000.parquet", etag="stale")], 5, store=store)


# ---- errors ---------------------------------------------------------------------------------------------------------


def _corrupt_group(tmp_path):
    """Three shards of 20 rows in 4 row groups of 5; the data pages of shard 1's second row group are overwritten."""
    d = tmp_path / "bad"
    make_parquet_shards(d, 3, 20, row_group_size=5, size=24)
    p = d / "train-001.parquet"
    raw = bytearray(p.read_bytes())
    import pyarrow.parquet as pq

    meta = pq.ParquetFile(p).metadata.row_group(1)
    col = meta.column(0)
    start = col.dictionary_page_offset or col.data_page_offset
    raw[start + 40 : start + 400] = b"\x07" * 360
    p.write_bytes(bytes(raw))
    return d


def test_corrupt_row_group_raises_then_skips(tmp_path):
    d = _corrupt_group(tmp_path)
    with pytest.raises(Exception):
        labels(stream(d, batch=5))
    got = labels(stream(d, batch=5, on_error="skip"))
    assert set(got) < set(range(60))
    assert len(got) < 60 and len(set(got)) == len(got)
    assert set(range(20)) <= set(got) and set(range(40, 60)) <= set(got)


def test_quarantine_and_ratio(tmp_path):
    d = _corrupt_group(tmp_path)
    q = tmp_path / "q"
    s = stream(d, batch=5, on_error="quarantine", quarantine_dir=q)
    got = labels(s)
    assert len(got) < 60
    assert s.quarantine_report().total >= 1
    assert (q / "quarantine.jsonl").exists()
    with pytest.raises(CorruptRatioExceeded):
        labels(stream(d, batch=5, on_error="skip", max_corrupt_ratio=0.0))
    assert len(labels(stream(d, batch=5, on_error="skip", max_corrupt_ratio=0.9))) == len(got)


def test_undecodable_cell_is_an_error_policy_case(tmp_path):
    import io

    import pyarrow as pa
    import pyarrow.parquet as pq

    d = tmp_path / "cells"
    d.mkdir()
    ids = list(range(12))
    bad = {3, 7}
    image = pa.array(
        [{"bytes": b"garbage" if i in bad else parquet_image(i), "path": None} for i in ids],
        type=pa.struct([("bytes", pa.binary()), ("path", pa.string())]),
    )
    buf = io.BytesIO()
    pq.write_table(pa.table({"image": image, "label": pa.array(ids, pa.int64())}), buf, row_group_size=4)
    (d / "a.parquet").write_bytes(buf.getvalue())
    with pytest.raises(Exception):
        labels(stream(d, batch=4))
    assert labels(stream(d, batch=4, on_error="skip")) == [i for i in ids if i not in bad]


def parquet_image(i):
    from stable_datasets.tests._shards import png

    return png(i)


def test_unreadable_footer_is_always_an_error(tmp_path):
    d = tmp_path / "junk"
    d.mkdir()
    (d / "a.parquet").write_bytes(b"this is not parquet")
    with pytest.raises(Exception):
        stream(d)


# ---- transforms and the pipeline ------------------------------------------------------------------------------------


def _tf():
    return T.Compose(T.RandomResizedCrop(12, scale=(0.4, 1.0)), T.Flip(p=0.5), T.Normalize())


def test_transforms_and_explain(pq_dir):
    s = stream(pq_dir, batch=4, transforms=_tf(), seed=1, columns=["image", "label"])
    batches = list(s)
    assert batches[0]["image"].shape == (4, 3, 12, 12)
    text = repr(s.explain())
    assert "RandomResizedCrop" in text and "shard-stream" in text


def test_augmentation_is_batch_size_independent_and_resumes(pq_dir):
    kw = {"transforms": _tf(), "seed": 4, "shuffle": "windowed", "columns": ["image", "label"]}

    def by_label(batches):
        return {int(lab): img for b in batches for lab, img in zip(b["label"], b["image"])}

    a = by_label(stream(pq_dir, batch=4, **kw))
    b = by_label(stream(pq_dir, batch=7, **kw))
    assert a.keys() == b.keys()
    assert all(torch.equal(a[k], b[k]) for k in a)
    head = stream(pq_dir, batch=4, **kw)
    it = iter(head)
    seen = [next(it) for _ in range(4)]
    state = head.state_dict()
    it.close()
    tail = stream(pq_dir, batch=4, **kw)
    tail.load_state_dict(state)
    resumed = by_label(seen + list(tail))
    assert resumed.keys() == a.keys() and all(torch.equal(resumed[k], a[k]) for k in a)


def test_matches_plan_loader_over_the_same_rows(pq_dir, tmp_path):
    s = stream(pq_dir, batch=6, transforms=T.Normalize(), columns=["image", "label"])
    ds = write_lance(s.take(TOTAL), tmp_path / "lance")
    got = list(stream(pq_dir, batch=6, transforms=T.Normalize(), columns=["image", "label"]))
    want = list(PlanLoader.from_dataset(ds, 6, transforms=T.Normalize(), workers=0))
    assert len(got) == len(want)
    for g, w in zip(got, want):
        assert torch.equal(g["label"], w["label"]) and torch.allclose(g["image"], w["image"])


def test_fake_cuda_path_matches_cpu_and_resumes(pq_dir, fake_cuda):  # noqa: F811
    kw = {
        "batch": 4,
        "transforms": T.Compose(T.RandomResizedCrop(12), T.Normalize()),
        "seed": 1,
        "columns": ["image", "label"],
    }
    cpu = list(stream(pq_dir, device="cpu", **kw))
    s = stream(pq_dir, device="cuda", **kw)
    assert s._cuda
    gpu = list(s)
    assert labels(gpu) == labels(cpu)
    head = stream(pq_dir, device="cuda", **kw)
    it = iter(head)
    seen = [next(it) for _ in range(3)]
    state = head.state_dict()
    it.close()
    tail = stream(pq_dir, device="cuda", **kw)
    tail.load_state_dict(state)
    assert labels(seen) + labels(tail) == labels(cpu)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")
def test_real_cuda_batches(pq_dir):
    batches = list(stream(pq_dir, batch=4, device="cuda", transforms=_tf(), columns=["image", "label"]))
    assert batches[0]["image"].is_cuda and batches[0]["image"].shape == (4, 3, 12, 12)


# ---- boundary and take ----------------------------------------------------------------------------------------------


def test_iterable_only_boundary(pq_dir):
    s = stream(pq_dir)
    for name in ("materialize", "to_map_style", "__getitem__"):
        assert not hasattr(s, name), name
    with pytest.raises(ValueError, match="windowed"):
        stream(pq_dir, shuffle=True)
    with pytest.raises(ValueError, match="windowed"):
        stream(pq_dir, shuffle="uniform")
    with pytest.raises(ValueError):
        stream_shards(str(pq_dir), 4, format="parquet", fields={"image": "jpg"})


def test_take_and_write_lance_round_trip(pq_dir, tmp_path):
    from stable_datasets import StableDataset

    s = stream(pq_dir, batch=4, shuffle="windowed", seed=9, columns=["image", "label", "text"])
    rows = list(s.take(17))
    assert len(rows) == 17
    ds = write_lance(s.take(17), tmp_path / "piece")
    assert isinstance(ds, StableDataset) and len(ds) == 17
    assert [int(ds[i]["label"]) for i in range(17)] == [r["label"] for r in rows]
    assert [ds[i]["text"] for i in range(17)] == [f"sample {r['label']}" for r in rows]
    assert ds[0]["image"].size == (16, 16)
    assert sorted(r["label"] for r in s.take(TOTAL)) == list(range(TOTAL))
