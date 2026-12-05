"""Locality-aware epoch order: ``windowed_epoch_order`` and ``EpochSampler(shuffle="windowed")``.

What must hold: the order is a permutation, the same on every rank whatever the world size, so a global
``samples_consumed`` cursor resumes exactly across world-size changes (the elastic-resume contract of ``EpochSampler``);
and the ranks of one node together touch about ``1 / nodes`` of the shards, the same ones every epoch, so a node-local
``CachedSource`` smaller than the dataset serves the second epoch from disk where a uniform order thrashes it.
"""

from __future__ import annotations

import os
import pickle
import warnings

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from stable_datasets import PerformanceWarning
from stable_datasets.core.fallbacks import active_fallbacks, reset_fallbacks
from stable_datasets.loading import (
    EpochSampler,
    ShardLayout,
    coerce_sampler,
    locality,
    rank_slot,
    resolve_shuffle,
    windowed_epoch_order,
)
from stable_datasets.storage.sources import CachedSource, LocalSource
from stable_datasets.tests.storage.sources import _cache_workers as w


# ---- the order ----------------------------------------------------------------------------------------------------

sizes_st = st.lists(st.integers(0, 40), min_size=1, max_size=40).filter(lambda s: sum(s) > 0)


@settings(max_examples=150, deadline=None)
@given(
    sizes=sizes_st,
    seed=st.integers(0, 2**31),
    epoch=st.integers(0, 50),
    streams=st.none() | st.integers(1, 12),
    window=st.integers(1, 6),
)
def test_the_order_is_a_permutation_fixed_by_its_arguments(sizes, seed, epoch, streams, window):
    order = windowed_epoch_order(sizes, seed, epoch, num_streams=streams, window=window)
    n = sum(sizes)
    assert order.dtype == np.int64 and order.shape == (n,)
    assert np.array_equal(np.sort(order), np.arange(n))
    assert np.array_equal(order, windowed_epoch_order(sizes, seed, epoch, num_streams=streams, window=window))


@settings(max_examples=60, deadline=None)
@given(sizes=sizes_st, seed=st.integers(0, 1000), streams=st.integers(1, 8), window=st.integers(1, 5))
def test_a_stream_always_covers_the_same_items_whatever_the_epoch(sizes, seed, streams, window):
    """Position ``p`` belongs to stream ``p % streams``: which items a stream holds is fixed by the seed, so a node that
    reads the same streams every epoch reads the same shards (and its cache stays warm)."""
    a = windowed_epoch_order(sizes, seed, 0, num_streams=streams, window=window)
    for epoch in (1, 7):
        b = windowed_epoch_order(sizes, seed, epoch, num_streams=streams, window=window)
        for c in range(min(streams, len(a))):
            assert set(a[c::streams].tolist()) == set(b[c::streams].tolist())


def test_epochs_and_seeds_reorder_it():
    sizes = [25] * 16
    a = windowed_epoch_order(sizes, 0, 0)
    assert not np.array_equal(a, windowed_epoch_order(sizes, 0, 1))
    assert not np.array_equal(a, windowed_epoch_order(sizes, 1, 0))
    assert not np.array_equal(a, np.arange(sum(sizes)))


def test_degenerate_inputs():
    assert windowed_epoch_order([], 0, 0).size == 0
    assert windowed_epoch_order([0, 0], 0, 0).size == 0
    assert np.array_equal(np.sort(windowed_epoch_order([5], 0, 0)), np.arange(5))
    assert np.array_equal(np.sort(windowed_epoch_order([1, 1, 1], 0, 0, num_streams=50)), np.arange(3))
    with pytest.raises(ValueError, match="window"):
        windowed_epoch_order([3], 0, 0, window=0)
    with pytest.raises(ValueError, match="num_streams"):
        windowed_epoch_order([3], 0, 0, num_streams=0)
    with pytest.raises(ValueError, match="shard sizes"):
        windowed_epoch_order([3, -1], 0, 0)


def shard_of(sizes):
    return np.repeat(np.arange(len(sizes)), sizes)


@pytest.mark.parametrize("window", [1, 2, 4])
def test_each_stream_has_at_most_window_shards_in_flight(window):
    sizes = [30] * 64
    streams = 4
    order = windowed_epoch_order(sizes, 3, 2, num_streams=streams, window=window)
    shard = shard_of(sizes)[order]
    for c in range(streams):
        seq = shard[c::streams]
        first, last = {}, {}
        for t, s in enumerate(seq.tolist()):
            first.setdefault(s, t)
            last[s] = t
        events = sorted(
            [(first[s], 1) for s in first] + [(last[s] + 1, -1) for s in first], key=lambda e: (e[0], e[1])
        )
        open_, peak = 0, 0
        for _, d in events:
            open_ += d
            peak = max(peak, open_)
        assert peak <= window, f"stream {c} had {peak} shards in flight (window {window})"


def test_window_one_reads_each_shard_through_before_the_next():
    sizes = [20] * 24
    order = windowed_epoch_order(sizes, 0, 0, num_streams=4, window=1)
    for c in range(4):
        seq = shard_of(sizes)[order][c::4]
        changes = int((np.diff(seq) != 0).sum())
        assert changes <= len(set(seq.tolist())), "a shard was left and come back to"


def test_the_order_does_not_know_the_world_size():
    sizes = [13, 7, 21, 9, 30, 11, 17, 3]
    ref = EpochSampler(sum(sizes), shuffle="windowed", shards=ShardLayout.from_sizes(sizes), seed=5).epoch_order(
        sum(sizes)
    )
    for world, per_node in [(2, 1), (4, 2), (8, 4), (8, 1), (6, 3)]:
        for rank in range(world):
            s = EpochSampler(
                sum(sizes),
                shuffle="windowed",
                shards=ShardLayout.from_sizes(sizes),
                seed=5,
                rank=rank,
                world_size=world,
                ranks_per_node=per_node,
            )
            assert np.array_equal(s.epoch_order(sum(sizes)), ref)


# ---- dealing ranks: the partition and the nodes ---------------------------------------------------------------------


@pytest.mark.parametrize("world,per_node", [(1, 1), (2, 1), (2, 2), (8, 2), (8, 4), (12, 3), (6, 2)])
def test_rank_slot_is_a_bijection_and_keeps_nodes_on_one_residue(world, per_node):
    slots = [rank_slot(r, world, per_node) for r in range(world)]
    assert sorted(slots) == list(range(world))
    nodes = world // per_node
    for node in range(nodes):
        assert len({rank_slot(node * per_node + k, world, per_node) % nodes for k in range(per_node)}) == 1


@pytest.mark.parametrize("order", ["uniform", "windowed"])
@pytest.mark.parametrize("drop_last", [False, True])
@pytest.mark.parametrize("world,per_node", [(1, 1), (3, 1), (4, 2), (8, 4), (6, 3)])
@pytest.mark.parametrize("n", [96, 101])
def test_ranks_partition_the_epoch_exactly_once(order, drop_last, world, per_node, n):
    shards = ShardLayout.from_sizes([n // 8] * 7 + [n - 7 * (n // 8)])
    seen = []
    for rank in range(world):
        s = EpochSampler(
            n, shuffle=order, shards=shards, rank=rank, world_size=world, ranks_per_node=per_node, drop_last=drop_last
        )
        rows = s.epoch_rows(n)
        assert len(rows) == s.shard_size(n)
        seen.extend(rows.tolist())
    assert len(seen) == len(set(seen))
    if drop_last:
        assert len(seen) == (n // world) * world
    else:
        assert sorted(seen) == list(range(n))


# ---- elastic resume: the cursor is a position in one order ----------------------------------------------------------


def consumed_then_rest(order, n, shards, old, new, steps, bs_old, bs_new, drop_last=False):
    """Ranks of world ``old`` each take ``steps`` batches; the new world resumes from the global cursor."""
    (w_old, g_old), (w_new, g_new) = old, new
    cursor = steps * bs_old * w_old
    before = []
    for rank in range(w_old):
        s = EpochSampler(
            n,
            shuffle=order,
            shards=shards,
            seed=3,
            rank=rank,
            world_size=w_old,
            ranks_per_node=g_old,
            drop_last=drop_last,
        )
        before.extend(s.epoch_rows(n)[: steps * bs_old].tolist())
    after = []
    for rank in range(w_new):
        s = EpochSampler(
            n,
            shuffle=order,
            shards=shards,
            seed=3,
            rank=rank,
            world_size=w_new,
            ranks_per_node=g_new,
            drop_last=drop_last,
        )
        after.extend(s.epoch_rows(n, cursor).tolist())
    return before, after, cursor


@pytest.mark.parametrize("order", ["uniform", "windowed"])
@pytest.mark.parametrize(
    "old,new",
    [
        ((2, 1), (4, 1)),
        ((4, 2), (2, 1)),
        ((4, 2), (8, 4)),
        ((8, 4), (2, 2)),
        ((2, 2), (6, 3)),
        ((4, 1), (4, 1)),
        ((3, 1), (5, 5)),
    ],
)
@pytest.mark.parametrize("bs_old,bs_new", [(2, 2), (3, 5)])
def test_resume_across_world_sizes_covers_the_epoch_exactly_once(order, old, new, bs_old, bs_new):
    n = 211
    shards = ShardLayout.from_sizes([17, 30, 5, 41, 22, 19, 33, 44])
    assert shards.num_rows == n
    before, after, _ = consumed_then_rest(order, n, shards, old, new, steps=3, bs_old=bs_old, bs_new=bs_new)
    total = before + after
    assert len(total) == len(set(total)), "a sample was read twice"
    assert sorted(total) == list(range(n)), "a sample was dropped"


@pytest.mark.parametrize("order", ["uniform", "windowed"])
@pytest.mark.parametrize("old,new", [((2, 1), (4, 2)), ((4, 2), (2, 1))])
def test_resume_with_drop_last_drops_only_the_unfillable_tail(order, old, new):
    n = 211
    shards = ShardLayout.from_sizes([17, 30, 5, 41, 22, 19, 33, 44])
    before, after, cursor = consumed_then_rest(order, n, shards, old, new, steps=2, bs_old=3, bs_new=2, drop_last=True)
    assert len(after) == ((n - cursor) // new[0]) * new[0]
    total = before + after
    assert len(total) == len(set(total))
    ref = EpochSampler(n, shuffle=order, shards=shards, seed=3).epoch_order(n)
    assert set(total) <= set(range(n)) and set(before) == set(ref[:cursor].tolist())
    assert set(after) <= set(ref[cursor:].tolist())


@pytest.mark.parametrize("order", ["uniform", "windowed"])
def test_a_same_world_resume_continues_each_ranks_own_stream(order):
    """Same world size: the cursor is a multiple of the world, so every rank takes up exactly where it stopped."""
    n, world, per_node = 200, 4, 2
    shards = ShardLayout.from_sizes([25] * 8)
    for rank in range(world):
        kw = {
            "shuffle": order,
            "shards": shards,
            "seed": 1,
            "rank": rank,
            "world_size": world,
            "ranks_per_node": per_node,
        }
        full = EpochSampler(n, **kw).epoch_rows(n)
        steps = 7
        resumed = EpochSampler(n, **kw).epoch_rows(n, steps * world)
        assert np.array_equal(resumed, full[steps:])
        pos = EpochSampler(n, **kw).epoch_positions(n, steps * world)
        assert np.array_equal(pos, steps * world + EpochSampler(n, **kw).slot + world * np.arange(len(resumed)))


@settings(max_examples=60, deadline=None)
@given(
    sizes=sizes_st,
    seed=st.integers(0, 100),
    old=st.sampled_from([(1, 1), (2, 1), (4, 2), (3, 3), (6, 2), (8, 4)]),
    new=st.sampled_from([(1, 1), (2, 2), (4, 1), (5, 5), (8, 2), (12, 4)]),
    steps=st.integers(0, 5),
    bs=st.integers(1, 4),
    streams=st.none() | st.integers(1, 9),
    window=st.integers(1, 4),
)
def test_elastic_resume_is_exact_for_any_layout(sizes, seed, old, new, steps, bs, streams, window):
    n = sum(sizes)
    shards = ShardLayout.from_sizes(sizes)
    cursor = min(steps * bs * old[0], n)
    consumed = []
    for rank in range(old[0]):
        s = EpochSampler(
            n,
            shuffle="windowed",
            shards=shards,
            seed=seed,
            rank=rank,
            world_size=old[0],
            ranks_per_node=old[1],
            num_streams=streams,
            window=window,
        )
        consumed.extend(s.epoch_rows(n)[: max(0, min(steps * bs, s.shard_size(n)))].tolist())
    rest = []
    for rank in range(new[0]):
        s = EpochSampler(
            n,
            shuffle="windowed",
            shards=shards,
            seed=seed,
            rank=rank,
            world_size=new[0],
            ranks_per_node=new[1],
            num_streams=streams,
            window=window,
        )
        rest.extend(s.epoch_rows(n, cursor).tolist())
    if steps * bs * old[0] <= n:
        assert sorted(consumed + rest) == list(range(n))


def test_shuffle_in_a_layout_with_scattered_rows_maps_ids_back_to_rows():
    shard_ids = np.array([2, 0, 1, 0, 2, 1, 0, 2, 1, 0])
    layout = ShardLayout.from_ids(shard_ids)
    assert layout.num_shards == 3 and layout.num_rows == 10 and layout.row_of_id is not None
    assert np.array_equal(layout.shard_of_row(), np.unique(shard_ids, return_inverse=True)[1])
    s = EpochSampler(10, shuffle="windowed", shards=layout, num_streams=1, window=1, seed=0)
    order = s.epoch_order(10)
    assert sorted(order.tolist()) == list(range(10))
    runs = shard_ids[order]
    assert (np.diff(runs) != 0).sum() <= 2, "window=1, one stream: each shard is read through in one go"


# ---- locality: how much of the dataset a node touches -----------------------------------------------------------------


def node_footprints(order, sizes, nodes, per_node, epoch=0, seed=0, **kw):
    n = int(sum(sizes))
    shard = shard_of(sizes)
    world = nodes * per_node
    seen = []
    for node in range(nodes):
        shards = set()
        for k in range(per_node):
            s = EpochSampler(
                n,
                shuffle=order,
                shards=ShardLayout.from_sizes(sizes),
                seed=seed,
                epoch=epoch,
                rank=node * per_node + k,
                world_size=world,
                ranks_per_node=per_node,
                **kw,
            )
            shards |= set(shard[s.epoch_rows(n)].tolist())
        seen.append(shards)
    return seen


@pytest.mark.parametrize("nodes,per_node", [(2, 4), (4, 2), (4, 8), (8, 1)])
def test_a_node_touches_about_one_nth_of_the_shards_and_the_same_ones_every_epoch(nodes, per_node):
    sizes = [32] * 128
    first = node_footprints("windowed", sizes, nodes, per_node, epoch=0)
    for epoch in (1, 2):
        again = node_footprints("windowed", sizes, nodes, per_node, epoch=epoch)
        assert again == first, "a node must keep the shards it cached"
    for shards in first:
        assert len(shards) <= 1.35 * len(sizes) / nodes, (len(shards), len(sizes) / nodes)
    assert set().union(*first) == set(range(len(sizes)))


def test_a_uniform_order_makes_every_node_touch_everything():
    sizes = [32] * 128
    for shards in node_footprints("uniform", sizes, 4, 2):
        assert len(shards) >= 0.95 * len(sizes)


def test_locality_survives_uneven_shards_and_streams_that_nodes_divide():
    rng = np.random.default_rng(0)
    sizes = rng.integers(5, 80, 100).tolist()
    for shards in node_footprints("windowed", sizes, 4, 2, num_streams=16, window=3):
        assert len(shards) <= 1.4 * len(sizes) / 4


# ---- a 4-node run with real caches ----------------------------------------------------------------------------------

SHARDS, ROWS, ROW_BYTES, BS = 32, 16, 4096, 16384  # a shard is one file of 64 KiB = 4 blocks; 2 MiB in all


@pytest.fixture(scope="module")
def bucket(tmp_path_factory):
    d = tmp_path_factory.mktemp("bucket")
    rng = np.random.default_rng(0)
    blobs, files = [], []
    for s in range(SHARDS):
        blob = rng.integers(0, 256, ROWS * ROW_BYTES, dtype=np.uint8).tobytes()
        p = d / f"shard{s:02d}.bin"
        p.write_bytes(blob)
        blobs.append(blob)
        files.append(str(p))
    return files, blobs, tmp_path_factory.mktemp("logs")


def run_epochs(bucket, tmp_path, order, *, nodes=4, per_node=2, limit, epochs=2, seed=0):
    """Each node has its own ``CachedSource`` (its own local disk); each rank reads its rows of every epoch through it.
    Returns per epoch the nodes' stats deltas, and the bytes of every row against the bucket."""
    files, blobs, logs = bucket
    world, n = nodes * per_node, SHARDS * ROWS
    caches = [
        CachedSource(
            w.LoggedFiles(files, str(logs / f"{order}-{limit}-{i}.log")),
            str(tmp_path / f"{order}-node{i}"),
            cache_limit=limit,
            block_size=BS,
            touch_interval=0,
        )
        for i in range(nodes)
    ]
    layout = ShardLayout.from_sizes([ROWS] * SHARDS)
    per_epoch = []
    for epoch in range(epochs):
        before = [c.stats() for c in caches]
        for rank in range(world):
            s = EpochSampler(
                n,
                shuffle=order,
                shards=layout,
                seed=seed,
                epoch=epoch,
                rank=rank,
                world_size=world,
                ranks_per_node=per_node,
            )
            rows = s.epoch_rows(n)
            buf, start = caches[rank // per_node].read_ranges(
                rows // ROWS, (rows % ROWS) * ROW_BYTES, np.full(len(rows), ROW_BYTES)
            )
            for k, row in enumerate(rows.tolist()):
                lo = (row % ROWS) * ROW_BYTES
                assert buf[start[k] : start[k] + ROW_BYTES].tobytes() == blobs[row // ROWS][lo : lo + ROW_BYTES]
        per_epoch.append([c.stats() - b for c, b in zip(caches, before)])
    return caches, per_epoch


def test_windowed_keeps_a_node_to_its_share_so_the_second_epoch_is_all_local(bucket, tmp_path):
    dataset = SHARDS * ROWS * ROW_BYTES
    limit = int(1.3 * dataset / 4)  # 1/4 of the dataset plus slack: far below the dataset
    caches, (first, second) = run_epochs(bucket, tmp_path, "windowed", limit=limit)
    for node, (a, b) in enumerate(zip(first, second)):
        assert a.upstream_bytes <= limit, f"node {node} fetched {a.upstream_bytes} B > its cache {limit} B"
        assert b.misses == 0 and b.fills == 0 and b.upstream_bytes == 0, f"node {node} went upstream in epoch 2: {b}"
        assert b.hit_ratio == 1.0 and b.evictions == 0
    assert sum(c.scan()[1] for c in caches) <= 4 * limit
    log_bytes = sum(a.upstream_bytes for a in first)
    assert log_bytes <= 1.3 * dataset, "together the nodes fetched about one copy of the dataset"


def test_uniform_thrashes_a_cache_smaller_than_the_dataset(bucket, tmp_path):
    dataset = SHARDS * ROWS * ROW_BYTES
    limit = int(1.3 * dataset / 4)
    caches, (first, second) = run_epochs(bucket, tmp_path, "uniform", limit=limit)
    for node, b in enumerate(second):
        assert b.hit_ratio < 0.6, f"node {node}: uniform order over a too-small cache hit {b.hit_ratio:.0%}"
        assert b.evictions > 0
    assert sum(b.upstream_bytes for b in second) > 2 * dataset / 2, "uniform re-reads most of the dataset each epoch"
    assert sum(c.scan()[1] for c in caches) <= 4 * limit


def test_windowed_beats_uniform_on_upstream_traffic_at_the_same_cache(bucket, tmp_path):
    limit = int(1.3 * SHARDS * ROWS * ROW_BYTES / 4)
    _, (_, windowed) = run_epochs(bucket, tmp_path, "windowed", limit=limit, epochs=2)
    _, (_, uniform) = run_epochs(bucket, tmp_path, "uniform", limit=limit, epochs=2)
    assert sum(b.upstream_bytes for b in windowed) == 0
    assert sum(b.upstream_bytes for b in uniform) > 0


def test_a_cache_big_enough_for_everything_never_refetches_under_either_order(bucket, tmp_path):
    dataset = SHARDS * ROWS * ROW_BYTES
    blocks = dataset // BS
    for order in ("uniform", "windowed"):
        _, (first, second) = run_epochs(bucket, tmp_path, order, limit=2 * dataset)
        for a, b in zip(first, second):
            assert a.evictions == b.evictions == 0
            assert a.fills + b.fills <= blocks, "a block was fetched twice"
        if order == "windowed":
            assert all(b.upstream_bytes == 0 and b.hit_ratio == 1.0 for b in second)


# ---- resolving the argument, and the warning --------------------------------------------------------------------------


@pytest.fixture
def small_cache(tmp_path):
    files = []
    for i in range(4):
        p = tmp_path / "ds" / f"f{i}.bin"
        p.parent.mkdir(exist_ok=True)
        p.write_bytes(b"x" * 20000)
        files.append(str(p))
    cache = CachedSource(LocalSource(files), str(tmp_path / "cache"), cache_limit=40000, block_size=4096)
    return cache, 80000, files


def perf_warnings(fn):
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        out = fn()
    return out, [str(x.message) for x in rec if issubclass(x.category, PerformanceWarning)]


def test_shuffle_true_over_a_cache_smaller_than_the_data_warns_once_and_is_uniform(small_cache):
    cache, size, _ = small_cache
    mode, warned = perf_warnings(lambda: resolve_shuffle(True, source=cache, dataset_bytes=size))
    assert mode == "uniform" and len(warned) == 1
    assert (
        'shuffle="windowed"' in warned[0]
        and "uniform" in warned[0]
        and "80.0 KB" in warned[0]
        and "40.0 KB" in warned[0]
    )
    assert "shuffle:uniform-exceeds-cache" in active_fallbacks()
    _, again = perf_warnings(lambda: resolve_shuffle(True, source=cache, dataset_bytes=size))
    assert again == [], "one warning per process"


def test_shuffle_uniform_is_the_same_order_and_silent(small_cache):
    cache, size, _ = small_cache
    mode, warned = perf_warnings(lambda: resolve_shuffle("uniform", source=cache, dataset_bytes=size))
    assert mode == "uniform" and warned == [] and not active_fallbacks()


def test_shuffle_auto_picks_windowed_only_when_the_data_does_not_fit(small_cache):
    cache, size, _ = small_cache
    assert perf_warnings(lambda: resolve_shuffle("auto", source=cache, dataset_bytes=size)) == ("windowed", [])
    assert perf_warnings(lambda: resolve_shuffle("auto", source=cache, dataset_bytes=39999)) == ("uniform", [])
    assert perf_warnings(lambda: resolve_shuffle("auto", source=cache, dataset_bytes=None)) == ("uniform", [])
    assert perf_warnings(lambda: resolve_shuffle("auto", source=None, dataset_bytes=size)) == ("uniform", [])


def test_shuffle_true_is_silent_when_the_data_fits_or_nothing_caches(small_cache):
    cache, _, files = small_cache
    assert perf_warnings(lambda: resolve_shuffle(True, source=cache, dataset_bytes=39999)) == ("uniform", [])
    assert perf_warnings(lambda: resolve_shuffle(True, source=cache, dataset_bytes=lambda: None)) == ("uniform", [])
    assert perf_warnings(lambda: resolve_shuffle(True, source=LocalSource(files), dataset_bytes=10**12)) == (
        "uniform",
        [],
    )
    assert perf_warnings(lambda: resolve_shuffle(True)) == ("uniform", [])


def test_the_size_is_only_asked_for_when_the_source_caches(small_cache):
    cache, _, files = small_cache
    asked = []

    def size():
        asked.append(1)
        return 10**9

    resolve_shuffle(True, source=LocalSource(files), dataset_bytes=size)
    resolve_shuffle("uniform", source=cache, dataset_bytes=size)
    resolve_shuffle(False, source=cache, dataset_bytes=size)
    assert not asked
    perf_warnings(lambda: resolve_shuffle(True, source=cache, dataset_bytes=size))
    assert asked


def test_false_is_sequential_and_garbage_is_refused():
    assert resolve_shuffle(False) == "sequential" and resolve_shuffle(None) == "sequential"
    assert resolve_shuffle("windowed") == "windowed"
    with pytest.raises(ValueError, match="shuffle must be"):
        resolve_shuffle("shuffled")


def test_a_shared_filesystem_read_by_several_nodes_that_cannot_hold_it_warns(small_cache, monkeypatch):
    _, _, files = small_cache
    monkeypatch.setattr(locality, "filesystem_type", lambda path: "nfs4")
    monkeypatch.setattr(locality, "node_ram", lambda: 50_000)
    src = LocalSource(files)

    def call(shuffle, **kw):
        return perf_warnings(
            lambda: resolve_shuffle(
                shuffle, source=src, **{"dataset_bytes": 80_000, "world_size": 8, "ranks_per_node": 4, **kw}
            )
        )

    mode, warned = call(True)
    assert mode == "uniform" and len(warned) == 1 and "shared file system" in warned[0] and "2 nodes" in warned[0]
    assert call("auto") == ("windowed", [])
    assert call("uniform") == ("uniform", [])
    for quiet in ({"world_size": 4}, {"dataset_bytes": 40_000}, {"ranks_per_node": None}):
        reset_fallbacks()
        assert call(True, **quiet) == ("uniform", []), quiet


def test_a_local_filesystem_never_warns_about_page_cache(small_cache, monkeypatch):
    _, _, files = small_cache
    monkeypatch.setattr(locality, "filesystem_type", lambda path: "ext4")
    monkeypatch.setattr(locality, "node_ram", lambda: 10)
    out = perf_warnings(
        lambda: resolve_shuffle(True, source=LocalSource(files), dataset_bytes=10**12, world_size=8, ranks_per_node=2)
    )
    assert out == ("uniform", [])


def test_the_filesystem_and_ram_probes_work_on_this_machine(tmp_path):
    kind = locality.filesystem_type(str(tmp_path))
    assert kind is None or isinstance(kind, str)
    assert locality.node_ram() >= 0
    (tmp_path / "a").write_bytes(b"1234")
    (tmp_path / "d").mkdir()
    (tmp_path / "d" / "b").write_bytes(b"12")
    assert locality.directory_bytes(str(tmp_path)) == 6


@pytest.mark.parametrize("name,value,want", [("LOCAL_WORLD_SIZE", "4", 4), ("SLURM_NTASKS_PER_NODE", "2(x3)", 2)])
def test_ranks_per_node_come_from_the_launcher(monkeypatch, name, value, want):
    for other in ("LOCAL_WORLD_SIZE", "SLURM_NTASKS_PER_NODE"):
        monkeypatch.delenv(other, raising=False)
    monkeypatch.setenv(name, value)
    assert locality.detect_ranks_per_node(8) == want
    if want == 4:
        assert locality.detect_ranks_per_node(6) is None, "4 does not divide 6"
    s = EpochSampler(80, shuffle="windowed", shards=ShardLayout.from_sizes([10] * 8), rank=0, world_size=8)
    assert s.ranks_per_node == want


# ---- the sampler's interface -------------------------------------------------------------------------------------------


def test_coerce_sampler_resolves_the_shuffle_against_the_source(small_cache):
    cache, size, _ = small_cache
    layout = ShardLayout.from_sizes([200] * 400)
    common = {"num_samples": layout.num_rows, "shards": layout, "source": cache, "dataset_bytes": size, "seed": 1}
    (auto, warned) = perf_warnings(lambda: coerce_sampler(None, shuffle="auto", **common))
    assert auto.order == "windowed" and auto.shuffle and warned == []
    (uni, warned) = perf_warnings(lambda: coerce_sampler(None, shuffle=True, **common))
    assert uni.order == "uniform" and len(warned) == 1
    assert coerce_sampler(None, shuffle="uniform", **common).order == "uniform"
    assert coerce_sampler(None, shuffle=False, **common).order == "sequential"
    assert coerce_sampler("epoch", shuffle="windowed", **common).order == "windowed"
    assert coerce_sampler("sequential", **common).order == "sequential"


def test_a_layout_may_be_given_as_a_function_called_only_for_a_windowed_order(small_cache):
    cache, _, _ = small_cache
    calls = []

    def layout():
        calls.append(1)
        return ShardLayout.from_sizes([10] * 4)

    coerce_sampler(None, num_samples=40, shuffle=True, shards=layout)
    coerce_sampler(None, num_samples=40, shuffle="uniform", shards=layout)
    assert not calls
    assert coerce_sampler(None, num_samples=40, shuffle="windowed", shards=layout).order == "windowed"
    assert calls == [1]


def test_auto_without_a_layout_falls_back_to_uniform(small_cache):
    cache, size, _ = small_cache
    s = coerce_sampler(None, num_samples=40, shuffle="auto", source=cache, dataset_bytes=size)
    assert s.order == "uniform"


def test_the_sampler_refuses_what_it_cannot_order():
    layout = ShardLayout.from_sizes([10] * 4)
    with pytest.raises(ValueError, match="needs the shards"):
        EpochSampler(40, shuffle="windowed")
    with pytest.raises(ValueError, match="rows, num_samples is"):
        EpochSampler(41, shuffle="windowed", shards=layout)
    with pytest.raises(ValueError, match="auto"):
        EpochSampler(40, shuffle="auto", shards=layout)
    with pytest.raises(ValueError, match="ranks_per_node"):
        EpochSampler(40, shuffle="windowed", shards=layout, rank=0, world_size=4, ranks_per_node=3)
    with pytest.raises(ValueError, match="window"):
        EpochSampler(40, shuffle="windowed", shards=layout, window=0)
    s = EpochSampler(shuffle="windowed", shards=layout)
    with pytest.raises(ValueError, match="cannot order"):
        s.epoch_order(41)


def test_epoch_sampler_flags_stay_what_they_were():
    assert EpochSampler(10, shuffle=False).shuffle is False and EpochSampler(10, shuffle=False).order == "sequential"
    assert EpochSampler(10, shuffle=True).order == "uniform" and EpochSampler(10, shuffle="uniform").shuffle is True
    uniform = EpochSampler(50, shuffle=True, seed=3, epoch=2).epoch_order(50)
    assert np.array_equal(uniform, np.random.default_rng(np.random.SeedSequence([3, 2])).permutation(50))


def test_a_windowed_sampler_pickles_and_repeats_its_order():
    layout = ShardLayout.from_ids(np.arange(60) % 6)
    s = EpochSampler(
        60, shuffle="windowed", shards=layout, seed=4, epoch=3, rank=1, world_size=4, ranks_per_node=2, window=2
    )
    t = pickle.loads(pickle.dumps(s))
    assert t.order == "windowed" and t.order_key == s.order_key and t.slot == s.slot == rank_slot(1, 4, 2)
    assert np.array_equal(t.epoch_rows(60, 8), s.epoch_rows(60, 8))
    assert "windowed" in repr(s)


def test_the_order_key_names_what_a_saved_cursor_points_into():
    a = ShardLayout.from_sizes([10] * 6)
    keys = {
        EpochSampler(60, shuffle="windowed", shards=a).order_key,
        EpochSampler(60, shuffle="windowed", shards=a, window=2).order_key,
        EpochSampler(60, shuffle="windowed", shards=a, num_streams=2).order_key,
        EpochSampler(60, shuffle="windowed", shards=ShardLayout.from_sizes([20, 10, 10, 10, 5, 5])).order_key,
        EpochSampler(60, shuffle=True).order_key,
        EpochSampler(60, shuffle=False).order_key,
    }
    assert len(keys) == 6
    same = EpochSampler(60, shuffle="windowed", shards=a, rank=0, world_size=2, ranks_per_node=1).order_key
    assert same == EpochSampler(60, shuffle="windowed", shards=a, rank=1, world_size=6, ranks_per_node=3).order_key


def test_the_same_layout_gives_the_same_order_in_a_fresh_process(tmp_path):
    import subprocess
    import sys

    code = (
        "import numpy as np; from stable_datasets.loading import windowed_epoch_order as f;"
        "print(f([13,7,21,9,30,11,17,3],5,2).tolist())"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True, cwd=os.getcwd())
    assert out.stdout.strip() == str(windowed_epoch_order([13, 7, 21, 9, 30, 11, 17, 3], 5, 2).tolist())
