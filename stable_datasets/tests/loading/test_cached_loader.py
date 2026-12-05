"""``PlanLoader`` over a ``CachedSource`` with the locality-aware sampler: bit-identical batches, an epoch-2 that never
leaves the node, ``explain(analyze=True)`` that reports the cache, and exact elastic resume through ``state_dict``."""

# ruff: noqa: E402  (the imports follow the importorskip checks)

from __future__ import annotations

import warnings

import numpy as np
import pytest


pytest.importorskip("numba")
torch = pytest.importorskip("torch")

import stable_datasets.transforms as T
from stable_datasets import PerformanceWarning
from stable_datasets.codecs import RestartJpeg
from stable_datasets.core.fallbacks import active_fallbacks
from stable_datasets.loading import EpochSampler, PlanLoader, Planner, ShardLayout
from stable_datasets.loading.locality import layout_from_records
from stable_datasets.storage.sources import CachedSource, CacheStats, LocalSource
from stable_datasets.tests.loading.test_cuda_stages import _image_ds, _jpeg_planner


N = 48
BLOCK = 4096


def _tf():
    return T.Compose(T.CenterCrop(32), T.Normalize())  # the whole 32x32 image: every byte of a record is read


@pytest.fixture(scope="module")
def store(tmp_path_factory):
    records, local = _jpeg_planner(tmp_path_factory.mktemp("cached_jpegs"), n=N, size=32)
    return records, local


@pytest.fixture
def cached(store, tmp_path):
    records, local = store

    def make(limit="1GiB", upstream=None, **kw):
        kw.setdefault("block_size", BLOCK)
        kw.setdefault("touch_interval", 0)
        return CachedSource(upstream or LocalSource(records.files), str(tmp_path / "cache"), cache_limit=limit, **kw)

    return make


def layout_of(records, blocks_per_shard=4):
    return layout_from_records(records, np.arange(len(records)), blocks_per_shard * BLOCK)


def make_loader(
    records, source, bs=4, *, shuffle="uniform", rank=0, world=1, per_node=1, drop_last=False, seed=21, **kw
):
    sampler = EpochSampler(
        N,
        shuffle=shuffle,
        seed=seed,
        rank=rank,
        world_size=world,
        ranks_per_node=per_node,
        drop_last=drop_last,
        shards=layout_of(records) if shuffle == "windowed" else None,
        num_streams=kw.pop("num_streams", None),
    )
    planner = Planner(RestartJpeg(), records, _tf(), sampler=sampler)
    return PlanLoader(planner, source, bs, seed=seed, drop_last=drop_last, warn_fusion_breaks=False, **kw)


def flat(batches, key="record"):
    return torch.cat([b[key] for b in batches]).tolist() if batches else []


def take(loader, k):
    out, it = [], iter(loader)
    for _ in range(k):
        out.append(next(it))
    it.close()
    return out


def settle(source):
    assert source.wait_prefetch(60)


# ---- identical bytes, and a second epoch that stays on the node -----------------------------------------------------


@pytest.mark.parametrize("shuffle", ["uniform", "windowed"])
def test_batches_over_a_cache_equal_batches_over_the_source(store, cached, shuffle):
    records, local = store
    want = list(make_loader(records, local, shuffle=shuffle))
    source = cached()
    got = list(make_loader(records, source, shuffle=shuffle))
    assert len(got) == len(want) == N // 4
    for a, b in zip(got, want):
        assert torch.equal(a["record"], b["record"]) and torch.equal(a["image"], b["image"])
    assert shuffle != "windowed" or flat(got) != sorted(flat(got))


def test_the_second_epoch_reads_only_local_blocks(store, cached):
    records, _ = store
    source = cached()
    loader = make_loader(records, source, shuffle="windowed")
    first = list(loader)
    settle(source)
    assert source.stats().misses > 0
    before = source.stats()
    loader.set_epoch(1)
    second = list(loader)
    settle(source)
    delta = source.stats() - before
    assert isinstance(delta, CacheStats)
    assert delta.misses == 0 and delta.fills == 0 and delta.upstream_bytes == 0 and delta.hit_ratio == 1.0
    assert delta.cached_bytes == delta.requested_bytes > 0
    assert sorted(flat(first)) == sorted(flat(second)) == list(range(N))
    assert flat(first) != flat(second), "another epoch is another order"


def test_an_object_store_upstream_is_asked_once_per_block_over_two_epochs(store, cached, tmp_path):
    pytest.importorskip("obstore")
    from obstore.store import LocalStore

    from stable_datasets.storage.sources import ObjectSource

    records, local = store
    bucket = tmp_path / "bucket"
    bucket.mkdir()
    (bucket / "pack.bin").write_bytes(open(records.files[0], "rb").read())
    upstream = ObjectSource(["pack.bin"], LocalStore(str(bucket)), coalesce_gap=0)
    source = cached(upstream=upstream)
    want = list(make_loader(records, local, shuffle="windowed"))
    loader = make_loader(records, source, shuffle="windowed")
    got = list(loader)
    for a, b in zip(got, want):
        assert torch.equal(a["image"], b["image"])
    settle(source)
    requests = upstream.stats().requests
    assert 0 < requests <= -(-source.file_size(0) // BLOCK)
    loader.set_epoch(1)
    list(loader)
    settle(source)
    assert upstream.stats().requests == requests, "epoch 2 made no request to the object store"
    assert source.stats().hit_ratio > 0.5


def test_explain_analyze_reports_the_cache_and_the_upstream(store, cached, tmp_path):
    pytest.importorskip("obstore")
    from obstore.store import LocalStore

    from stable_datasets.storage.sources import ObjectSource

    records, _ = store
    bucket = tmp_path / "bucket"
    bucket.mkdir()
    (bucket / "pack.bin").write_bytes(open(records.files[0], "rb").read())
    source = cached(upstream=ObjectSource(["pack.bin"], LocalStore(str(bucket))))
    loader = make_loader(records, source, shuffle="windowed")
    report = loader.explain(analyze=True, batches=4)
    text = str(report)
    assert isinstance(report.analyze.remote, CacheStats)
    assert "cache (" in text and "upstream (" in text and "hit ratio" in text
    assert "windowed" in repr(loader._epoch_sampler)
    cold = report.analyze.remote
    assert cold.misses > 0 and cold.upstream is not None and cold.upstream.requests > 0
    warm = make_loader(records, source, shuffle="windowed").explain(analyze=True, batches=4)
    assert warm.analyze.remote.hit_ratio >= cold.hit_ratio


def test_the_cache_stats_see_the_source_of_a_plain_loader_too(store):
    records, local = store
    report = make_loader(records, local).explain(analyze=True, batches=2)
    assert not isinstance(report.analyze.remote, CacheStats)
    assert "cache (" not in str(report)


def test_workers_in_spawned_processes_share_one_cache_directory(store, cached):
    records, local = store
    source = cached()
    want = list(make_loader(records, local, shuffle="windowed"))
    got = list(make_loader(records, source, shuffle="windowed", workers=2))
    assert len(got) == len(want)
    for a, b in zip(got, want):
        assert torch.equal(a["record"], b["record"]) and torch.equal(a["image"], b["image"])
    count, nbytes = source.scan()
    assert count > 0 and nbytes <= -(-source.file_size(0) // BLOCK) * BLOCK, "one copy of each block"
    assert not [f for f in source.rebuild().items() if f[0] == "stale_removed" and f[1]]


def test_a_cache_smaller_than_the_data_stays_within_budget_and_correct(store, cached):
    records, local = store
    source = cached(limit=6 * BLOCK)
    want = list(make_loader(records, local, shuffle="windowed"))
    loader = make_loader(records, source, shuffle="windowed")
    for epoch in range(2):
        loader.set_epoch(epoch)
        got = list(loader)
        settle(source)
        assert source.scan()[1] <= 6 * BLOCK
        if epoch == 0:
            for a, b in zip(got, want):
                assert torch.equal(a["image"], b["image"])
    assert source.stats().evictions > 0


# ---- elastic resume through state_dict --------------------------------------------------------------------------------


def reference(records, local, shuffle, bs=3):
    ref = {}
    for b in make_loader(records, local, bs, shuffle=shuffle):
        for j, r in enumerate(b["record"]):
            ref[int(r)] = b["image"][j]
    return ref


@pytest.mark.parametrize("shuffle", ["uniform", "windowed"])
@pytest.mark.parametrize("old,new", [((2, 1), (4, 2)), ((4, 2), (2, 1)), ((2, 2), (6, 3)), ((4, 1), (1, 1))])
def test_loader_state_resumes_the_epoch_exactly_across_world_sizes(store, cached, shuffle, old, new):
    records, local = store
    source = cached()
    ref = reference(records, local, shuffle)
    seen, state = [], None
    for rank in range(old[0]):
        loader = make_loader(records, source, 2, shuffle=shuffle, rank=rank, world=old[0], per_node=old[1])
        seen += flat(take(loader, 2))
        state = loader.state_dict()
    assert state["samples_consumed"] == 2 * 2 * old[0] and state["world_size"] == old[0]
    assert state["order"] == loader._epoch_sampler.order_key and state["order"].startswith(shuffle)
    rest = []
    for rank in range(new[0]):
        loader = make_loader(records, source, 3, shuffle=shuffle, rank=rank, world=new[0], per_node=new[1])
        loader.load_state_dict(state)
        for b in loader:
            rest += b["record"].tolist()
            for j, r in enumerate(b["record"]):
                assert torch.equal(b["image"][j], ref[int(r)]), f"record {int(r)} was augmented differently"
    total = seen + rest
    assert len(total) == len(set(total)), "a sample was read twice"
    assert sorted(total) == list(range(N)), "a sample was dropped"


@pytest.mark.parametrize("shuffle", ["uniform", "windowed"])
def test_a_resumed_epoch_is_bitwise_the_uninterrupted_one(store, cached, shuffle):
    records, local = store
    source = cached()
    full = list(make_loader(records, source, 4, shuffle=shuffle, rank=1, world=4, per_node=2))
    first = make_loader(records, source, 4, shuffle=shuffle, rank=1, world=4, per_node=2)
    head = take(first, 1)
    state = first.state_dict()
    resumed = make_loader(records, source, 4, shuffle=shuffle, rank=1, world=4, per_node=2)
    resumed.load_state_dict(state)
    tail = list(resumed)
    got = head + tail
    assert len(got) == len(full)
    for a, b in zip(got, full):
        assert torch.equal(a["record"], b["record"]) and torch.equal(a["image"], b["image"])


def test_a_state_saved_under_another_order_is_refused(store, cached):
    records, _ = store
    source = cached()
    uniform = make_loader(records, source, 4, shuffle="uniform")
    take(uniform, 2)
    state = uniform.state_dict()
    windowed = make_loader(records, source, 4, shuffle="windowed")
    with pytest.raises(ValueError, match="order"):
        windowed.load_state_dict(state)
    other_streams = make_loader(records, source, 4, shuffle="windowed", num_streams=2)
    saved = make_loader(records, source, 4, shuffle="windowed", num_streams=4)
    take(saved, 1)
    with pytest.raises(ValueError, match="order"):
        other_streams.load_state_dict(saved.state_dict())
    same = make_loader(records, source, 4, shuffle="windowed", num_streams=4)
    same.load_state_dict(saved.state_dict())
    assert same.state_dict()["samples_consumed"] == saved.state_dict()["samples_consumed"]


def test_a_state_from_before_the_order_was_recorded_still_loads(store, cached):
    records, _ = store
    loader = make_loader(records, cached(), 4, shuffle="uniform")
    take(loader, 2)
    state = loader.state_dict()
    state.pop("order")
    again = make_loader(records, cached(), 4, shuffle="uniform")
    again.load_state_dict(state)
    assert again.state_dict()["samples_consumed"] == 8


# ---- ds.loader(shuffle=...) over a dataset ----------------------------------------------------------------------------


@pytest.fixture(scope="module")
def image_ds(tmp_path_factory):
    return _image_ds(tmp_path_factory.mktemp("windowed_images"), n=40, size=24)


def ds_loader(ds, bs=4, **kw):
    kw.setdefault("transforms", T.Compose(T.CenterCrop(16), T.Normalize()))
    kw.setdefault("seed", 5)
    kw.setdefault("warn_fusion_breaks", False)
    return ds.loader(bs, **kw)


def ids(batches):
    return torch.cat([b["id"] for b in batches]).tolist()


def test_ds_loader_windowed_covers_the_epoch_once_and_differs_from_uniform(image_ds):
    options = {"shard_rows": 5, "num_streams": 4, "window": 2}
    windowed = ids(ds_loader(image_ds, shuffle="windowed", shuffle_options=options))
    uniform = ids(ds_loader(image_ds, shuffle="uniform"))
    assert sorted(windowed) == sorted(uniform) == list(range(40))
    assert windowed != uniform
    assert windowed == ids(ds_loader(image_ds, shuffle="windowed", shuffle_options=options)), "deterministic"


@pytest.mark.parametrize("old,new", [((2, 1), (4, 2)), ((4, 2), (2, 1))])
def test_ds_loader_windowed_resumes_across_world_sizes(image_ds, old, new):
    options = lambda per_node: {"shard_rows": 5, "num_streams": 4, "ranks_per_node": per_node}  # noqa: E731
    seen, state = [], None
    for rank in range(old[0]):
        loader = ds_loader(
            image_ds, 2, shuffle="windowed", shuffle_options=options(old[1]), rank=rank, world_size=old[0]
        )
        seen += ids(take(loader, 2))
        state = loader.state_dict()
    rest = []
    for rank in range(new[0]):
        loader = ds_loader(
            image_ds, 3, shuffle="windowed", shuffle_options=options(new[1]), rank=rank, world_size=new[0]
        )
        loader.load_state_dict(state)
        rest += ids(list(loader))
    assert len(seen + rest) == len(set(seen + rest)) and sorted(seen + rest) == list(range(40))


def test_ds_loader_auto_is_uniform_when_nothing_caches_and_shuffle_true_is_silent(image_ds):
    with warnings.catch_warnings():
        warnings.simplefilter("error", PerformanceWarning)
        auto = ids(ds_loader(image_ds, shuffle="auto"))
        true = ids(ds_loader(image_ds, shuffle=True))
        uniform = ids(ds_loader(image_ds, shuffle="uniform"))
    assert auto == true == uniform
    assert "shuffle:uniform-exceeds-cache" not in active_fallbacks()


def test_ds_loader_refuses_an_unknown_shuffle(image_ds):
    with pytest.raises(ValueError, match="shuffle must be"):
        ds_loader(image_ds, shuffle="shuffled")


# ---- the warning, end to end ------------------------------------------------------------------------------------------


def warned(fn):
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        fn()
    return [str(w.message) for w in rec if issubclass(w.category, PerformanceWarning)]


def test_shuffle_true_over_a_small_cache_warns_once_through_the_loader_and_shows_in_explain(store, cached):
    records, _ = store
    source = cached(limit=6 * BLOCK)
    dataset_bytes = source.file_size(0)
    assert dataset_bytes > source.cache_limit
    from stable_datasets.loading import coerce_sampler

    def build(shuffle):
        return coerce_sampler(
            None,
            num_samples=N,
            shuffle=shuffle,
            seed=1,
            source=source,
            dataset_bytes=dataset_bytes,
            shards=layout_of(records),
        )

    messages = warned(lambda: build(True))
    assert len(messages) == 1 and "cache holds" in messages[0] and 'shuffle="windowed"' in messages[0]
    assert warned(lambda: build(True)) == [], "once per process"
    assert "shuffle:uniform-exceeds-cache" in active_fallbacks()
    from stable_datasets.core.fallbacks import reset_fallbacks

    reset_fallbacks()
    assert warned(lambda: build("uniform")) == []
    assert build("uniform").order == "uniform"
    assert warned(lambda: build("auto")) == [] and build("auto").order == "windowed"
    big = cached(limit="1GiB")
    assert (
        coerce_sampler(None, num_samples=N, shuffle="auto", source=big, dataset_bytes=dataset_bytes).order == "uniform"
    )
    assert (
        warned(lambda: coerce_sampler(None, num_samples=N, shuffle=True, source=big, dataset_bytes=dataset_bytes))
        == []
    )


def test_a_layout_of_the_wrong_size_is_refused_by_the_loader(store, cached):
    records, _ = store
    with pytest.raises(ValueError, match="rows"):
        EpochSampler(N + 1, shuffle="windowed", shards=layout_of(records))
    assert isinstance(layout_of(records), ShardLayout) and layout_of(records).num_rows == N


# ---- the public loaders coalesce the reads of a crop -----------------------------------------------------------------


def _read_calls(loader) -> int:
    return loader.explain(analyze=True, batches=2).analyze.read_calls


def test_pack_loader_and_dataset_loader_coalesce_reads_by_default(tmp_path, monkeypatch):
    from stable_datasets.storage import ResizedImageStorage
    from stable_datasets.storage.packed import pack_loader
    from stable_datasets.tests.storage.test_resized_storage import build

    monkeypatch.setenv("SDS_INDEX_DIR", str(tmp_path / "indexes"))
    ds = build(tmp_path / "ds", ResizedImageStorage(max_side=128), size=(128, 96), n=16)
    tf = T.Compose(T.RandomResizedCrop(24, scale=(0.1, 0.4)), T.Normalize())
    cached = pack_loader(ds, "image", 8, transforms=tf, seed=3, cache_dir=str(tmp_path / "cache"))
    plain = ds.loader(8, transforms=tf, seed=3)
    off = ds.loader(8, transforms=tf, seed=3)
    off.planner.gap = 0
    assert isinstance(cached.source, CachedSource)
    assert cached.planner.gap == plain.planner.gap == 16 and off.planner.gap == 0
    wide = _read_calls(off)
    assert _read_calls(plain) * 3 < wide
    assert _read_calls(cached) * 3 < wide
    assert flat(list(plain)) == flat(list(off))
