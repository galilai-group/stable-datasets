"""Tests for EpochSampler: without-replacement (seed, epoch) shuffling, DDP sharding, len/set_epoch, flat memory."""

from __future__ import annotations

import gc
import pickle
import tracemalloc

import numpy as np
import pytest

from stable_datasets.loading import (
    ClassBalanced,
    EpochSampler,
    SamplingIndex,
    Uniform,
    Weighted,
    coerce_sampler,
)


def test_epoch_sampler_without_replacement_and_epoch_change():
    s = EpochSampler(50, shuffle=True, seed=42, epoch=0)
    assert len(s) == 50

    ep0_a = list(s)
    ep0_b = list(s)
    assert ep0_a == ep0_b
    assert sorted(ep0_a) == list(range(50))
    assert ep0_a != list(range(50))

    s.set_epoch(1)
    ep1 = list(s)
    assert sorted(ep1) == list(range(50))
    assert ep1 != ep0_a

    # Deterministic across instances
    s2 = EpochSampler(50, shuffle=True, seed=42, epoch=1)
    assert list(s2) == ep1


def test_epoch_sampler_sequential_mode():
    s = EpochSampler(12, shuffle=False, seed=99)
    assert list(s) == list(range(12))
    s.set_epoch(5)
    assert list(s) == list(range(12))


@pytest.mark.parametrize("world_size", [1, 2, 4])
@pytest.mark.parametrize("n", [40, 37, 3, 1])
def test_ddp_exact_once_per_epoch_coverage(world_size, n):
    for epoch in (0, 1, 2):
        per_rank = []
        for rank in range(world_size):
            s = EpochSampler(n, shuffle=True, seed=7, epoch=epoch, rank=rank, world_size=world_size, drop_last=False)
            rows = list(s)
            assert len(rows) == len(s) == s.shard_size(n)
            per_rank.append(rows)

        all_seen = [idx for rows in per_rank for idx in rows]
        # Exact once-per-epoch coverage: no duplicates, no omissions.
        assert len(all_seen) == n
        assert set(all_seen) == set(range(n))
        # Balanced shards: differ by at most 1.
        lengths = [len(rows) for rows in per_rank]
        assert max(lengths) - min(lengths) <= 1


@pytest.mark.parametrize("world_size", [1, 2, 4])
def test_ddp_drop_last_keeps_equal_batch_counts_across_ranks(world_size):
    n = 39
    batch_size = 4
    samplers = [
        EpochSampler(n, shuffle=True, seed=11, epoch=0, rank=r, world_size=world_size, drop_last=True)
        for r in range(world_size)
    ]
    batch_counts = [s.num_batches(n, batch_size) for s in samplers]
    assert len(set(batch_counts)) == 1
    seen = []
    for s in samplers:
        nb = s.num_batches(n, batch_size)
        for b in range(nb):
            rows = s.batch_rows(n, batch_size, b)
            assert len(rows) == batch_size
            seen.extend(rows.tolist())
    assert len(seen) == len(set(seen))
    assert len(seen) == world_size * batch_counts[0] * batch_size


def test_epoch_sampler_unbound_len_and_pickle_freezes_rank():
    unbound = EpochSampler(shuffle=True, seed=5, rank=1, world_size=4)
    with pytest.raises(TypeError):
        len(unbound)
    with pytest.raises(TypeError):
        list(unbound)

    assert unbound.shard_size(20) == 5
    rows_before = unbound.epoch_rows(20).copy()
    restored = pickle.loads(pickle.dumps(unbound))
    assert restored.rank == 1
    assert restored.world_size == 4
    assert restored._cache_rows is None
    np.testing.assert_array_equal(restored.epoch_rows(20), rows_before)


def test_coerce_sampler_variants():
    assert isinstance(coerce_sampler(None, num_samples=10), EpochSampler)
    assert coerce_sampler("epoch", num_samples=10).shuffle is True
    assert coerce_sampler("sequential", num_samples=10).shuffle is False
    assert isinstance(coerce_sampler("uniform"), Uniform)
    assert isinstance(coerce_sampler("weighted"), Weighted)
    assert isinstance(coerce_sampler("class_balanced"), ClassBalanced)
    custom = Uniform()
    assert coerce_sampler(custom) is custom
    with pytest.raises(ValueError, match="Unknown sampler"):
        coerce_sampler("not_a_sampler")
    with pytest.raises(TypeError):
        coerce_sampler(123)  # type: ignore[arg-type]


def test_epoch_sampler_draw_interface():
    idx = SamplingIndex.whole(10)
    s = EpochSampler(10, shuffle=True, seed=3)
    got = s.draw(np.random.default_rng(0), idx, 6)
    assert len(got) == 6
    assert len(set(got.tolist())) == 6
    np.testing.assert_array_equal(got, s.epoch_rows(10)[:6])


def test_epoch_sampler_flat_memory_across_epochs():
    # Single-slot cache replaces the prior epoch array instead of accumulating.
    n = 50_000
    s = EpochSampler(n, shuffle=True, seed=0)
    s.epoch_rows(n)  # warm up
    gc.collect()
    tracemalloc.start()
    try:
        base_cur, _ = tracemalloc.get_traced_memory()
        for ep in range(1, 30):
            s.set_epoch(ep)
            rows = s.epoch_rows(n)
            assert len(rows) == n
            del rows
        gc.collect()
        end_cur, _ = tracemalloc.get_traced_memory()
        # 50k int64 is ~400 KB; 30 epochs must NOT retain ~12 MB.
        assert (end_cur - base_cur) < 1_500_000
    finally:
        tracemalloc.stop()
