"""``stream_shards`` over WebDataset ``.tar`` shards: local files, ``obstore`` stores and a local HTTP Range server."""

from __future__ import annotations

import gzip
import io
import json
import tarfile

import pytest
import torch
from obstore.store import LocalStore, MemoryStore

import stable_datasets.transforms as T
from stable_datasets import stream_shards, write_lance
from stable_datasets.core.quarantine import CorruptRatioExceeded
from stable_datasets.loading import PlanLoader, TarShardStream
from stable_datasets.storage.sources.shards import ShardIntegrityError, ShardSpec
from stable_datasets.storage.sources.webdataset import TarFormatError
from stable_datasets.tests._shards import labels, make_tar_shards, png, tar_bytes
from stable_datasets.tests.loading.test_cuda_stages import fake_cuda  # noqa: F401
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


def collect(s):
    return labels(s)


# ---- reading --------------------------------------------------------------------------------------------------------


def test_local_glob_sequential_order(shard_dir):
    s = stream(shard_dir / "train-*.tar")
    assert isinstance(s, TarShardStream)
    batches = list(s)
    assert labels(batches) == list(range(TOTAL))
    assert batches[0]["image"].shape == (4, 3, 16, 16)
    assert batches[0]["image"].dtype == torch.float32
    assert batches[0]["label"].dtype == torch.int64
    assert [len(b["label"]) for b in batches] == [4] * 9


def test_directory_brace_and_list_inputs_agree(shard_dir):
    expect = list(range(TOTAL))
    assert collect(stream(shard_dir)) == expect
    assert collect(stream(shard_dir / "train-{000..003}.tar")) == expect
    files = sorted(str(p) for p in shard_dir.glob("*.tar"))
    assert collect(stream_shards(files, 5, fields=FIELDS)) == expect


def test_default_fields_are_the_members_of_the_first_sample(shard_dir):
    s = stream_shards(str(shard_dir), 3, fields=None)
    batch = next(iter(s))
    assert set(batch) >= {"png", "cls"}
    assert batch["cls"].tolist() == [0, 1, 2]


def test_key_and_unused_members(tmp_path):
    make_tar_shards(tmp_path, 2, 4, extra=True)
    s = stream_shards(
        str(tmp_path), 4, fields={"image": "png", "label": "cls", "text": "txt", "key": "__key__"}, drop_last=False
    )
    batch = next(iter(s))
    assert batch["label"].tolist() == [0, 1, 2, 3]
    assert s.stored_features["text"].dtype == "string"


def test_windowed_is_a_seeded_permutation_of_shards(shard_dir):
    a = collect(stream(shard_dir, shuffle="windowed", seed=3))
    b = collect(stream(shard_dir, shuffle="windowed", seed=3))
    c = collect(stream(shard_dir, shuffle="windowed", seed=4))
    assert a == b
    assert sorted(a) == list(range(TOTAL))
    assert sorted(c) == list(range(TOTAL))
    assert a != list(range(TOTAL)) or c != list(range(TOTAL))
    shards = [a[i : i + PER] for i in range(0, TOTAL, PER)]
    for chunk in shards:  # a shard's samples stay in file order
        assert chunk == sorted(chunk)
    assert {c[0] // PER for c in shards} == set(range(N_SHARDS))


def test_set_epoch_changes_the_order(shard_dir):
    s = stream(shard_dir, shuffle="windowed", seed=0, num_streams=1, window=1)
    e0 = collect(s)
    s.set_epoch(1)
    e1 = collect(s)
    assert sorted(e0) == sorted(e1) == list(range(TOTAL))
    again = stream(shard_dir, shuffle="windowed", seed=0, epoch=1, num_streams=1, window=1)
    assert collect(again) == e1


def test_second_iteration_replays_the_epoch(shard_dir):
    s = stream(shard_dir, shuffle="windowed", seed=1)
    first = collect(s)
    assert sorted(first) == list(range(TOTAL))
    assert collect(s) == collect(stream(shard_dir, shuffle="windowed", seed=1, epoch=1))


def test_drop_last(shard_dir):
    s = stream(shard_dir, batch=5, drop_last=True)
    assert collect(s) == list(range(35))
    assert collect(stream(shard_dir, batch=5, drop_last=False)) == list(range(TOTAL))


def test_compressed_tars(tmp_path):
    expect = list(range(18))
    for suffix in (".tar.gz", ".tar.zst"):
        d = tmp_path / suffix.strip(".").replace(".", "_")
        make_tar_shards(d, 2, 9, suffix=suffix)
        assert collect(stream(d, batch=4)) == expect


# ---- stores ---------------------------------------------------------------------------------------------------------


def test_obstore_local_store_keys_prefix_and_pattern(shard_dir):
    store = LocalStore(prefix=str(shard_dir))
    expect = list(range(TOTAL))
    keys = [f"train-{i:03d}.tar" for i in range(N_SHARDS)]
    assert collect(stream_shards(keys, 4, fields=FIELDS, store=store)) == expect
    assert collect(stream_shards("train-{000..003}.tar", 4, fields=FIELDS, store=store)) == expect
    assert collect(stream_shards("", 4, fields=FIELDS, store=store)) == expect


def test_obstore_memory_store(shard_dir):
    store = MemoryStore()
    for p in shard_dir.glob("*.tar"):
        store.put(p.name, p.read_bytes())
    s = stream_shards("train-{000..003}.tar", 6, fields=FIELDS, store=store, shuffle="windowed", seed=2)
    assert sorted(collect(s)) == list(range(TOTAL))
    assert s.stats().requests > 0


def test_http_range_server_reads_ranges_not_whole_shards(tmp_path):
    make_tar_shards(tmp_path, 3, 40, size=32)
    files = {p.name: p.read_bytes() for p in tmp_path.glob("*.tar")}
    total = sum(len(v) for v in files.values())
    with range_server(files) as srv:
        urls = [f"{srv.url}/train-{i:03d}.tar" for i in range(3)]
        s = stream_shards(urls, 4, fields=FIELDS, chunk_size=4096, prefetch=0)
        first = next(iter(s))
        assert first["label"].tolist() == [0, 1, 2, 3]
        assert all(h is not None and h.startswith("bytes=") for h in srv.requests)
        assert 0 < s.stats().fetched_bytes < total / 10
        assert s.total_bytes() == total
        assert collect(stream_shards(urls, 7, fields=FIELDS, chunk_size=4096)) == list(range(120))


def test_object_store_url_is_a_store(shard_dir):
    s = stream_shards(f"file://{shard_dir}/train-{{000..003}}.tar", 4, fields=FIELDS)
    assert collect(s) == list(range(TOTAL))


# ---- resume ---------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("shuffle", [False, "windowed"])
@pytest.mark.parametrize("batch", [4, 5])
@pytest.mark.parametrize("stop", [1, 2, 3, 5])
def test_mid_shard_resume_is_exact(shard_dir, shuffle, batch, stop):
    full = list(stream(shard_dir, batch=batch, shuffle=shuffle, seed=7))
    head = stream(shard_dir, batch=batch, shuffle=shuffle, seed=7)
    it = iter(head)
    seen = [next(it) for _ in range(stop)]
    state = json.loads(json.dumps(head.state_dict()))
    it.close()
    assert state["samples_consumed"] == sum(len(b["label"]) for b in seen)
    tail = stream(shard_dir, batch=batch, shuffle=shuffle, seed=7)
    tail.load_state_dict(state)
    rest = list(tail)
    assert labels(seen) + labels(rest) == labels(full)
    assert len(seen) + len(rest) == len(full)
    assert all(torch.equal(a["image"], b["image"]) for a, b in zip(seen + rest, full))


def test_resume_records_a_byte_offset_and_reads_less(shard_dir):
    total = sum(p.stat().st_size for p in shard_dir.glob("*.tar"))
    head = stream(shard_dir, batch=4, chunk_size=2048, prefetch=0)
    it = iter(head)
    for _ in range(4):
        next(it)
    state = head.state_dict()
    it.close()
    assert state["position"]["sample"] == 16 - PER
    assert state["position"]["shard"] == 1
    assert state["position"]["offset"] > 0
    tail = stream(shard_dir, batch=4, chunk_size=2048, prefetch=0)
    tail.load_state_dict(state)
    assert labels(tail) == list(range(16, TOTAL))
    assert tail.stats().fetched_bytes < total * (TOTAL - 16) / TOTAL + 2 * 2048 * N_SHARDS


@pytest.mark.parametrize("suffix", [".tar.gz", ".tar.zst"])
def test_resume_in_compressed_tars_skips_served_samples(tmp_path, suffix):
    make_tar_shards(tmp_path, 3, 9, suffix=suffix)
    full = labels(stream(tmp_path, batch=4))
    head = stream(tmp_path, batch=4)
    it = iter(head)
    seen = [next(it) for _ in range(3)]
    state = head.state_dict()
    it.close()
    assert state["position"]["offset"] == 0 and state["position"]["sample"] == 3
    tail = stream(tmp_path, batch=4)
    tail.load_state_dict(state)
    assert labels(seen) + labels(tail) == full


def test_state_of_a_finished_epoch_starts_the_next_one(shard_dir):
    s = stream(shard_dir, shuffle="windowed", seed=5)
    e0 = collect(s)
    state = s.state_dict()
    assert state["epoch"] == 0
    other = stream(shard_dir, shuffle="windowed", seed=5)
    other.load_state_dict(state)
    e1 = collect(other)
    assert other.epoch == 1
    expect = collect(stream(shard_dir, shuffle="windowed", seed=5, epoch=1))
    assert e1 == expect
    assert sorted(e0) == sorted(e1)


def test_state_dict_roundtrips_through_a_second_resume(shard_dir):
    full = collect(stream(shard_dir, batch=4, shuffle="windowed", seed=1))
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


def test_load_state_dict_rejects_other_streams(shard_dir):
    s = stream(shard_dir, shuffle="windowed", seed=1)
    it = iter(s)
    next(it)
    state = s.state_dict()
    it.close()
    with pytest.raises(ValueError, match="seed"):
        stream(shard_dir, shuffle="windowed", seed=2).load_state_dict(state)
    with pytest.raises(ValueError, match="shuffle"):
        stream(shard_dir, shuffle=False, seed=1).load_state_dict(state)
    with pytest.raises(ValueError, match="different list of shards"):
        stream(shard_dir / "train-00[01].tar", shuffle="windowed", seed=1).load_state_dict(state)
    with pytest.raises(ValueError, match="version"):
        stream(shard_dir, shuffle="windowed", seed=1).load_state_dict({**state, "version": 99})
    with pytest.raises(ValueError, match="per rank"):
        stream(shard_dir, shuffle="windowed", seed=1, rank=0, world_size=2).load_state_dict(state)
    with pytest.raises(TypeError):
        stream(shard_dir).load_state_dict([1, 2])


# ---- DDP ------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("shuffle", [False, "windowed"])
@pytest.mark.parametrize("world", [2, 3])
def test_ranks_read_disjoint_shards_that_cover_the_dataset(shard_dir, shuffle, world):
    per_rank = [
        collect(stream(shard_dir, batch=3, shuffle=shuffle, seed=9, rank=r, world_size=world)) for r in range(world)
    ]
    flat = [x for ranks in per_rank for x in ranks]
    assert sorted(flat) == list(range(TOTAL))
    for a in range(world):
        for b in range(a + 1, world):
            assert not set(per_rank[a]) & set(per_rank[b])
    assert collect(stream(shard_dir, batch=3, shuffle=shuffle, seed=9, rank=1, world_size=world)) == per_rank[1]


def test_rank_state_resume(shard_dir):
    kw = {"batch": 3, "shuffle": "windowed", "seed": 4, "rank": 1, "world_size": 2}
    full = collect(stream(shard_dir, **kw))
    head = stream(shard_dir, **kw)
    it = iter(head)
    seen = [next(it) for _ in range(4)]
    state = head.state_dict()
    it.close()
    tail = stream(shard_dir, **kw)
    tail.load_state_dict(state)
    assert labels(seen) + labels(tail) == full
    assert state["rank"] == 1 and state["world_size"] == 2


def test_more_ranks_than_shards_is_refused(tmp_path):
    make_tar_shards(tmp_path, 2, 5)
    with pytest.raises(ValueError, match="at least one shard per rank"):
        collect(stream(tmp_path, rank=0, world_size=4))


# ---- integrity ------------------------------------------------------------------------------------------------------


def test_size_etag_and_sha256_are_verified(shard_dir):
    import hashlib

    shards = sorted(shard_dir.glob("*.tar"))
    good = [
        ShardSpec(str(p), size=p.stat().st_size, sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in shards
    ]
    assert collect(stream_shards(good, 4, fields=FIELDS)) == list(range(TOTAL))
    wrong_size = [ShardSpec(str(p), size=p.stat().st_size + 1) for p in shards]
    with pytest.raises(ShardIntegrityError, match="size"):
        collect(stream_shards(wrong_size, 4, fields=FIELDS))
    wrong_hash = [ShardSpec(str(p), sha256="0" * 64) for p in shards]
    with pytest.raises(ShardIntegrityError, match="sha256|SHA"):
        collect(stream_shards(wrong_hash, 4, fields=FIELDS))
    verified_off = stream_shards(wrong_size, 4, fields=FIELDS, verify=False)
    assert collect(verified_off) == list(range(TOTAL))


def test_sha256_is_checked_while_streaming_and_resume_restarts_the_shard(shard_dir):
    import hashlib

    shards = sorted(shard_dir.glob("*.tar"))
    specs = [ShardSpec(str(p), sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in shards]
    head = stream_shards(specs, 4, fields=FIELDS)
    it = iter(head)
    seen = [next(it) for _ in range(3)]
    state = head.state_dict()
    it.close()
    tail = stream_shards(specs, 4, fields=FIELDS)
    tail.load_state_dict(state)
    assert labels(seen) + labels(tail) == list(range(TOTAL))


def test_etag_mismatch_on_a_store(shard_dir):
    store = LocalStore(prefix=str(shard_dir))
    shard = stream_shards(["train-000.tar"], 4, fields=FIELDS, store=store).shards[0]
    etag = shard.etag()
    ok = stream_shards([ShardSpec("train-000.tar", etag=etag)], 4, fields=FIELDS, store=store)
    assert collect(ok) == list(range(PER))
    with pytest.raises(ShardIntegrityError, match="ETag"):
        collect(stream_shards([ShardSpec("train-000.tar", etag="not-the-etag")], 4, fields=FIELDS, store=store))


def test_verify_method_checks_all_shards(shard_dir):
    shards = sorted(shard_dir.glob("*.tar"))
    specs = [ShardSpec(str(p), size=p.stat().st_size) for p in shards[:-1]] + [ShardSpec(str(shards[-1]), size=1)]
    with pytest.raises(ShardIntegrityError):
        stream_shards(specs, 4, fields=FIELDS, verify=False).verify()


# ---- errors ---------------------------------------------------------------------------------------------------------


def _damaged_dir(tmp_path):
    """Four shards of 9 samples; shard 1 is cut in the middle of its sixth sample."""
    d = tmp_path / "damaged"
    make_tar_shards(d, 4, 9)
    p = d / "train-001.tar"
    raw = p.read_bytes()
    p.write_bytes(raw[: len(raw) * 6 // 10])
    return d


def test_truncated_tar_raises_by_default(tmp_path):
    with pytest.raises(TarFormatError):
        collect(stream(_damaged_dir(tmp_path), verify=False))


def test_on_error_skip_keeps_the_good_samples(tmp_path):
    d = _damaged_dir(tmp_path)
    got = collect(stream(d, on_error="skip", verify=False))
    assert set(range(9)) <= set(got) and set(range(18, 36)) <= set(got)
    assert len(got) < TOTAL
    assert len(set(got)) == len(got)


def test_on_error_quarantine_writes_a_report(tmp_path):
    d = _damaged_dir(tmp_path)
    q = tmp_path / "q"
    s = stream(d, on_error="quarantine", quarantine_dir=q, verify=False)
    got = collect(s)
    assert len(got) < TOTAL
    report = s.quarantine_report()
    assert report.total >= 1 and report.permanent >= 1
    assert (q / "quarantine.jsonl").exists()


def test_max_corrupt_ratio_stops_the_stream(tmp_path):
    d = tmp_path / "bad"
    make_tar_shards(d, 2, 10)
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tf:
        for i in range(20, 40):
            for ext, data in (("png", b"garbage"), ("cls", str(i).encode())):
                info = tarfile.TarInfo(f"{i:06d}.{ext}")
                info.size = len(data)
                tf.addfile(info, io.BytesIO(data))
    (d / "train-002.tar").write_bytes(buf.getvalue())
    with pytest.raises(Exception):
        collect(stream(d, batch=5))
    got = collect(stream(d, batch=5, on_error="skip"))
    assert got == list(range(20))
    with pytest.raises(CorruptRatioExceeded):
        collect(stream(d, batch=5, on_error="skip", max_corrupt_ratio=0.1))
    assert collect(stream(d, batch=5, on_error="skip", max_corrupt_ratio=0.9)) == list(range(20))


def test_missing_label_member_is_an_error_policy_case(tmp_path):
    d = tmp_path / "gaps"
    d.mkdir()
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tf:
        for i in range(6):
            members = [("png", png(i))] + ([("cls", str(i).encode())] if i % 2 == 0 else [])
            for ext, data in members:
                info = tarfile.TarInfo(f"{i:06d}.{ext}")
                info.size = len(data)
                tf.addfile(info, io.BytesIO(data))
    (d / "a.tar").write_bytes(buf.getvalue())
    with pytest.raises(Exception):
        collect(stream(d, batch=3))
    assert collect(stream(d, batch=3, on_error="skip")) == [0, 2, 4]


# ---- transforms and the loader pipeline ----------------------------------------------------------------------------


def _tf():
    return T.Compose(T.RandomResizedCrop(12, scale=(0.4, 1.0)), T.Flip(p=0.5), T.Normalize())


def test_transforms_run_through_the_loader_pipeline(shard_dir):
    s = stream(shard_dir, batch=4, transforms=_tf(), seed=1)
    batches = list(s)
    assert batches[0]["image"].shape == (4, 3, 12, 12)
    assert batches[0]["image"].dtype == torch.float32
    assert labels(batches) == list(range(TOTAL))
    report = s.explain()
    text = repr(report)
    assert "RandomResizedCrop" in text and "shard-stream" in text
    assert report.sampler.startswith("ShardOrder(tar")


def test_augmentation_is_deterministic_and_resumes_exactly(shard_dir):
    kw = {"batch": 4, "transforms": _tf(), "seed": 11, "shuffle": "windowed"}
    a = list(stream(shard_dir, **kw))
    b = list(stream(shard_dir, **kw))
    assert all(torch.equal(x["image"], y["image"]) for x, y in zip(a, b))
    head = stream(shard_dir, **kw)
    it = iter(head)
    seen = [next(it) for _ in range(3)]
    state = head.state_dict()
    it.close()
    tail = stream(shard_dir, **kw)
    tail.load_state_dict(state)
    resumed = seen + list(tail)
    assert len(resumed) == len(a)
    assert all(torch.equal(x["image"], y["image"]) for x, y in zip(resumed, a))
    other = list(stream(shard_dir, **{**kw, "seed": 12}))
    assert not all(torch.equal(x["image"], y["image"]) for x, y in zip(a, other))


def test_matches_plan_loader_over_the_same_samples(shard_dir, tmp_path):
    s = stream(shard_dir, batch=6, transforms=T.Normalize())
    ds = write_lance(s.take(TOTAL), tmp_path / "lance")
    got = list(stream(shard_dir, batch=6, transforms=T.Normalize()))
    want = list(PlanLoader.from_dataset(ds, 6, transforms=T.Normalize(), workers=0))
    assert len(got) == len(want)
    for g, w in zip(got, want):
        assert torch.equal(g["label"], w["label"])
        assert torch.allclose(g["image"], w["image"])


def test_threaded_decode_and_no_prefetch_agree(shard_dir):
    a = labels(stream(shard_dir, batch=4, decode_threads=3, prefetch=3))
    b = labels(stream(shard_dir, batch=4, decode_threads=0, prefetch=0))
    assert a == b == list(range(TOTAL))


def test_fake_cuda_path_matches_cpu_and_resumes(shard_dir, fake_cuda):  # noqa: F811
    kw = {"batch": 4, "transforms": T.Compose(T.RandomResizedCrop(12), T.Flip(p=0.5), T.Normalize()), "seed": 3}
    cpu = list(stream(shard_dir, device="cpu", **kw))
    gpu_stream = stream(shard_dir, device="cuda", **kw)
    assert gpu_stream._cuda
    gpu = list(gpu_stream)
    assert labels(gpu) == labels(cpu)
    assert all(g["image"].shape == c["image"].shape for g, c in zip(gpu, cpu))
    head = stream(shard_dir, device="cuda", **kw)
    it = iter(head)
    seen = [next(it) for _ in range(2)]
    state = head.state_dict()
    assert state["samples_consumed"] == 8
    it.close()
    tail = stream(shard_dir, device="cuda", **kw)
    tail.load_state_dict(state)
    assert labels(seen) + labels(tail) == list(range(TOTAL))


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")
def test_real_cuda_batches(shard_dir):
    s = stream(shard_dir, batch=4, device="cuda", transforms=_tf(), seed=0)
    batches = list(s)
    assert batches[0]["image"].is_cuda and batches[0]["image"].shape == (4, 3, 12, 12)
    assert labels([{"label": b["label"].cpu()} for b in batches]) == list(range(TOTAL))


# ---- the iterable-only boundary and take(N) -------------------------------------------------------------------------


def test_streams_are_iterable_only(shard_dir):
    s = stream(shard_dir)
    for name in ("materialize", "to_map_style", "__getitem__", "__len__"):
        assert not hasattr(s, name), name
    with pytest.raises(TypeError):
        len(s)
    with pytest.raises(TypeError):
        s[0]
    assert s.num_samples is None
    with pytest.raises(ValueError, match="windowed"):
        stream(shard_dir, shuffle=True)
    with pytest.raises(ValueError, match="windowed"):
        stream(shard_dir, shuffle="uniform")
    assert not hasattr(s.take(3), "materialize") and not hasattr(s.take(3), "to_map_style")


def test_take_is_bounded_raw_and_does_not_move_the_stream(shard_dir):
    s = stream(shard_dir, batch=4, shuffle="windowed", seed=2)
    taken = s.take(11)
    rows = list(taken)
    assert len(rows) == 11
    assert [r["label"] for r in rows] == collect(stream(shard_dir, batch=1, shuffle="windowed", seed=2))[:11]
    assert isinstance(rows[0]["image"], bytes) and rows[0]["image"].startswith(b"\x89PNG")
    assert set(taken.features) == {"image", "label"}
    assert list(taken) == rows
    assert len(collect(s)) == TOTAL
    assert len(list(s.take(0))) == 0
    assert len(list(s.take(10_000))) == TOTAL
    with pytest.raises(ValueError):
        s.take(-1)


def test_write_lance_roundtrip_of_a_stream_piece(shard_dir, tmp_path):
    from stable_datasets import StableDataset

    s = stream(shard_dir, batch=4, shuffle="windowed", seed=6)
    expected = list(s.take(14))
    ds = write_lance(s.take(14), tmp_path / "piece")
    assert isinstance(ds, StableDataset) and len(ds) == 14
    rows = [ds[i] for i in range(14)]
    assert [int(r["label"]) for r in rows] == [r["label"] for r in expected]
    assert rows[0]["image"].size == (16, 16)
    again = StableDataset.load(tmp_path / "piece") if hasattr(StableDataset, "load") else None
    if again is not None:
        assert len(again) == 14
    loader = PlanLoader.from_dataset(ds, 5, workers=0)
    assert sum(len(b["label"]) for b in loader) == 14


def test_a_stream_is_a_context_manager_and_closes(shard_dir):
    with stream(shard_dir) as s:
        it = iter(s)
        next(it)
    s.close()


def test_tar_helpers_emit_expected_bytes():
    assert gzip.decompress(gzip.compress(tar_bytes([0]))) == tar_bytes([0])


def test_jax_backend(shard_dir):
    jax = pytest.importorskip("jax")
    s = stream(shard_dir, batch=4, backend="jax", transforms=T.Compose(T.RandomResizedCrop(12), T.Normalize()))
    batch = next(iter(s))
    assert isinstance(batch["image"], jax.Array) and batch["image"].shape == (4, 12, 12, 3)
    assert [int(x) for x in batch["label"]] == [0, 1, 2, 3]
