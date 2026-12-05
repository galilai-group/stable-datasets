"""Elastic exact-step preemption resume: ``PlanLoader.state_dict()`` / ``load_state_dict()``.

Every resume test compares against an uninterrupted run of the same loader: a run stopped after ``k`` batches, saved
with ``state_dict()`` and continued by a *new* loader after ``load_state_dict()`` must yield exactly the remaining
batches, bit for bit, even when ``num_workers``, ``batch_size`` or the number of ranks changed in between.
"""

from __future__ import annotations

import json
import pickle

import numpy as np
import pytest
import torch

import stable_datasets.transforms as T
from stable_datasets.codecs import RestartJpeg
from stable_datasets.loading import EpochSampler, PlanLoader, Planner, Uniform
from stable_datasets.loading._rng import CounterRng, SampleRngs, UnsupportedRngCall, merge_params
from stable_datasets.tests.loading.test_cuda_stages import _fused_tf, _image_ds, _jpeg_planner, fake_cuda  # noqa: F401
from stable_datasets.transforms.kernels import registry


N_IMAGES = 30
N_JPEGS = 18


def _tf():
    return T.Compose(
        T.RandomResizedCrop(16, scale=(0.3, 1.0)),
        T.Flip(p=0.5),
        T.ColorJitter(0.3, 0.3, 0.3, p=0.8),
        T.Normalize(),
    )


def _equal(a, b) -> bool:
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(_equal(a[k], b[k]) for k in a)
    if isinstance(a, torch.Tensor):
        return a.dtype == b.dtype and torch.equal(a, b)
    return a == b


def _assert_same(got, want):
    assert len(got) == len(want)
    for i, (a, b) in enumerate(zip(got, want)):
        assert _equal(a, b), f"batch {i} differs"


def _take(loader, k):
    """The first ``k`` batches of an iteration; the iterator is dropped (preemption) like a killed job would."""
    out = []
    it = iter(loader)
    for _ in range(k):
        out.append(next(it))
    it.close()
    return out


def _flat(batches, key="id"):
    return torch.cat([b[key] for b in batches]).tolist() if batches else []


def _ds_loader(ds, bs=4, **kw):
    kw.setdefault("transforms", _tf())
    kw.setdefault("shuffle", True)
    kw.setdefault("seed", 17)
    kw.setdefault("warn_fusion_breaks", False)
    return ds.loader(bs, **kw)


@pytest.fixture(scope="module")
def image_ds(tmp_path_factory):
    return _image_ds(tmp_path_factory.mktemp("resume_images"), n=N_IMAGES, size=24)


@pytest.fixture(scope="module")
def jpeg_records(tmp_path_factory):
    return _jpeg_planner(tmp_path_factory.mktemp("resume_jpegs"), n=N_JPEGS)


def _planner_loader(jpeg_records, bs=4, *, rank=0, world_size=1, shuffle=True, drop_last=False, seed=55, **kw):
    records, source = jpeg_records
    sampler = EpochSampler(N_JPEGS, shuffle=shuffle, seed=seed, rank=rank, world_size=world_size, drop_last=drop_last)
    tf = T.Compose(T.RandomResizedCrop(24, scale=(0.25, 0.75)), T.Flip(p=0.5), T.Normalize())
    planner = Planner(RestartJpeg(), records, tf, sampler=sampler)
    return PlanLoader(planner, source, bs, seed=seed, drop_last=drop_last, **kw)


# --------------------------------------------------------------------------------------------------------------
# EpochSampler: O(1) cursor, elastic sharding
# --------------------------------------------------------------------------------------------------------------
def _remaining_perm(n, seed, epoch, shuffle, cursor, world_size, drop_last):
    perm = np.random.default_rng(np.random.SeedSequence([seed, epoch])).permutation(n) if shuffle else np.arange(n)
    rest = perm[cursor:]
    if drop_last:
        rest = rest[: (len(rest) // world_size) * world_size]
    return rest


@pytest.mark.parametrize("shuffle", [True, False])
@pytest.mark.parametrize("drop_last", [True, False])
@pytest.mark.parametrize("world_size", [1, 2, 3, 4])
@pytest.mark.parametrize("n,cursor", [(37, 0), (37, 9), (37, 36), (37, 37), (40, 16), (3, 1), (1, 1)])
def test_sampler_cursor_deals_exactly_the_remaining_permutation(n, cursor, world_size, drop_last, shuffle):
    want = _remaining_perm(n, 5, 2, shuffle, cursor, world_size, drop_last)
    shards = []
    for rank in range(world_size):
        s = EpochSampler(n, shuffle=shuffle, seed=5, epoch=2, rank=rank, world_size=world_size, drop_last=drop_last)
        rows = s.epoch_rows(n, cursor)
        assert len(rows) == s.shard_size(n, cursor)
        np.testing.assert_array_equal(rows, want[rank::world_size])
        shards.append(rows)
    got = np.concatenate(shards)
    assert len(set(got.tolist())) == len(got)
    if not drop_last:
        assert sorted(got.tolist()) == sorted(want.tolist())


@pytest.mark.parametrize("shuffle", [True, False])
def test_sampler_positions_index_the_epoch_permutation(shuffle):
    n, world_size, cursor, bs = 41, 3, 7, 4
    perm = _remaining_perm(n, 9, 1, shuffle, 0, 1, False)
    for rank in range(world_size):
        s = EpochSampler(n, shuffle=shuffle, seed=9, epoch=1, rank=rank, world_size=world_size)
        pos = s.epoch_positions(n, cursor)
        np.testing.assert_array_equal(perm[pos], s.epoch_rows(n, cursor))
        assert (pos >= cursor).all()
        for b in range(s.num_batches(n, bs, cursor=cursor)):
            bp = s.batch_positions(n, bs, b, cursor=cursor)
            np.testing.assert_array_equal(perm[bp], s.batch_rows(n, bs, b, cursor=cursor))
            np.testing.assert_array_equal(bp, pos[b * bs : (b + 1) * bs])


@pytest.mark.parametrize("drop_last", [False, True])
@pytest.mark.parametrize("old_world,new_world", [(4, 2), (2, 4), (1, 3), (3, 1), (4, 4)])
@pytest.mark.parametrize("old_bs,new_bs", [(2, 2), (3, 5), (4, 1)])
def test_sampler_elastic_world_and_batch_size_cover_epoch_exactly_once(
    old_world, new_world, old_bs, new_bs, drop_last
):
    n, seed, epoch = 101, 3, 4
    old = [
        EpochSampler(n, shuffle=True, seed=seed, epoch=epoch, rank=r, world_size=old_world, drop_last=drop_last)
        for r in range(old_world)
    ]
    steps = 3
    consumed = []
    for s in old:
        rows = [s.batch_rows(n, old_bs, b) for b in range(steps)]
        assert all(len(r) == old_bs for r in rows)
        consumed.append(np.concatenate(rows))
    cursor = steps * old_bs * old_world  # lockstep ranks: the global prefix of the permutation
    seen = np.concatenate(consumed).tolist()
    new = [
        EpochSampler(n, shuffle=True, seed=seed, epoch=epoch, rank=r, world_size=new_world, drop_last=drop_last)
        for r in range(new_world)
    ]
    rest = []
    for s in new:
        for b in range(s.num_batches(n, new_bs, drop_last=False, cursor=cursor)):
            rest.extend(s.batch_rows(n, new_bs, b, drop_last=False, cursor=cursor).tolist())
    total = seen + rest
    assert len(total) == len(set(total)), "duplicate samples"
    if drop_last:
        assert n - len(total) < new_world, "dropped more than the ragged tail"
    else:
        assert sorted(total) == list(range(n)), "dropped samples"


def test_sampler_cursor_is_not_state_and_rejects_negative():
    s = EpochSampler(20, shuffle=True, seed=1)
    full = s.epoch_rows(20).copy()
    np.testing.assert_array_equal(s.epoch_rows(20, 5), full[5:])
    np.testing.assert_array_equal(s.epoch_rows(20), full)
    with pytest.raises(ValueError):
        s.epoch_rows(20, -1)


def test_sampler_cursor_skip_reads_no_skipped_item_on_a_large_index():
    n = 5_000_000
    s = EpochSampler(n, shuffle=True, seed=0, rank=1, world_size=4)
    cursor = n - 1000
    rows = s.epoch_rows(n, cursor)
    assert len(rows) == s.shard_size(n, cursor) == 250
    assert s.num_batches(n, 64, cursor=cursor) == 4


# --------------------------------------------------------------------------------------------------------------
# Stateless per-sample RNG
# --------------------------------------------------------------------------------------------------------------
def _tree_equal(a, b):
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(_tree_equal(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(_tree_equal(x, y) for x, y in zip(a, b))
    if isinstance(a, np.ndarray):
        return a.shape == b.shape and np.array_equal(a, b)
    return a == b


PIPELINES = {
    "compose": lambda: T.Compose(T.RandomResizedCrop(16), T.Flip(p=0.5), T.ColorJitter(0.4, 0.4, 0.4), T.Normalize()),
    "multiview": lambda: T.MultiView(
        {"a": T.Compose(T.RandomResizedCrop(16), T.Flip()), "b": T.Compose(T.RandomResizedCrop(8), T.ColorJitter())}
    ),
    "random_apply": lambda: T.Compose(T.RandomApply(T.GaussianBlur(5), p=0.5), T.RandomCrop(12)),
    "patch_mask": lambda: T.Compose(T.RandomResizedCrop(16), T.PatchMask(patch_size=4, keep_ratio=0.5)),
}


@pytest.mark.parametrize("name", list(PIPELINES))
def test_sample_rng_params_do_not_depend_on_batch_composition(name):
    tf = PIPELINES[name]()
    shapes = np.array([[24, 24], [31, 40], [24, 24], [50, 33], [24, 24], [28, 28]], dtype=np.int64)
    pos = np.array([11, 4, 90, 7, 23, 56])
    whole = SampleRngs(3, 2, pos).draw(tf.draw, shapes)
    for lo, hi in [(0, 1), (0, 3), (2, 6), (5, 6)]:
        part = SampleRngs(3, 2, pos[lo:hi]).draw(tf.draw, shapes[lo:hi])
        assert _tree_equal(_slice(whole, lo, hi, len(pos)), part), (name, lo, hi)
    again = SampleRngs(3, 2, pos).draw(tf.draw, shapes)
    assert _tree_equal(whole, again)
    other_epoch = SampleRngs(3, 3, pos).draw(tf.draw, shapes)
    assert not _tree_equal(whole, other_epoch)


def _slice(tree, lo, hi, n):
    if isinstance(tree, dict):
        return {k: _slice(v, lo, hi, n) for k, v in tree.items()}
    if isinstance(tree, (list, tuple)):
        return type(tree)(_slice(v, lo, hi, n) for v in tree)
    if isinstance(tree, np.ndarray) and tree.ndim and tree.shape[0] == n:
        return tree[lo:hi]
    return tree


def _mv_224_96():
    def view(size, scale, blur_p):
        return T.Compose(T.RandomResizedCrop(size, scale=scale), T.Flip(p=0.5), T.ColorJitter(0.4, 0.4, 0.2, 0.1, p=0.8),
                         T.GaussianBlur(9, p=blur_p), T.Normalize())  # fmt: skip

    views = {f"g{i}": view(224, (0.4, 1.0), 1.0 if i == 0 else 0.1) for i in range(2)}
    views.update({f"l{i}": view(96, (0.05, 0.4), 0.5) for i in range(6)})
    return T.MultiView(views)


FOUR_OP = lambda: T.Compose(T.RandomResizedCrop(224), T.Flip(p=0.5), T.ColorJitter(0.4, 0.4, 0.4, 0.1), T.Normalize())  # noqa: E731


@pytest.mark.parametrize("pipeline", [FOUR_OP, _mv_224_96], ids=["four_op", "multiview_2x224_6x96"])
def test_params_of_a_sample_are_identical_at_batch_size_16_and_64(pipeline):
    tf = pipeline()
    rng = np.random.default_rng(0)
    pos = rng.permutation(1000)[:64]
    shapes = rng.integers(200, 500, (64, 2)).astype(np.int64)
    if isinstance(tf, T.MultiView):
        shapes = {"image": shapes}
    big = SampleRngs(5, 3, pos).draw(tf.draw, shapes)
    for lo in range(0, 64, 16):
        sl = slice(lo, lo + 16)
        small_shapes = {k: v[sl] for k, v in shapes.items()} if isinstance(shapes, dict) else shapes[sl]
        small = SampleRngs(5, 3, pos[sl]).draw(tf.draw, small_shapes)
        assert _tree_equal(_slice(big, lo, lo + 16, 64), small), lo
    one = SampleRngs(5, 3, pos[40:41]).draw(
        tf.draw, {k: v[40:41] for k, v in shapes.items()} if isinstance(shapes, dict) else shapes[40:41]
    )
    assert _tree_equal(_slice(big, 40, 41, 64), one)


def test_planner_plans_give_each_position_the_same_params_at_any_batch_size(jpeg_records):
    records, _ = jpeg_records
    tf = T.Compose(T.RandomResizedCrop(24, scale=(0.25, 0.75)), T.Flip(p=0.5), T.Normalize())
    planner = Planner(RestartJpeg(), records, tf, sampler=EpochSampler(N_JPEGS, shuffle=False))
    rows = np.arange(N_JPEGS)
    big = planner.plan(None, N_JPEGS, rows=rows, draw_rngs=SampleRngs(1, 0, rows))
    small = planner.plan(None, 6, rows=rows[6:12], draw_rngs=SampleRngs(1, 0, rows[6:12]))
    assert _tree_equal(_slice(big.params, 6, 12, N_JPEGS), small.params)
    np.testing.assert_array_equal(big.boxes[6:12], small.boxes)


def test_counter_rng_values_depend_only_on_position_call_and_column():
    pos = np.array([3, 17, 9, 3])
    a = CounterRng(1, 2, pos)
    first, second = a.random(4), a.random((4, 3))
    assert first[0] == first[3] and (second[0] == second[3]).all()
    b = CounterRng(1, 2, pos[::-1])
    np.testing.assert_array_equal(b.random(4), first[::-1])
    assert not np.array_equal(first, second[:, 0]), "call counter must decorrelate calls"
    assert len({*second[1].tolist()}) == 3, "columns of one call must differ"
    assert not np.array_equal(first, CounterRng(2, 2, pos).random(4))
    assert not np.array_equal(first, CounterRng(1, 3, pos).random(4))


def test_counter_rng_methods_are_well_formed_and_roughly_uniform_and_normal():
    r = CounterRng(0, 0, np.arange(40_000))
    u = r.random(40_000)
    assert u.dtype == np.float64 and 0 <= u.min() and u.max() < 1
    assert abs(u.mean() - 0.5) < 0.01 and abs(u.std() - 12**-0.5) < 0.01
    assert abs(np.corrcoef(u, r.random(40_000))[0, 1]) < 0.02
    x = r.uniform(-2.0, 6.0, 40_000)
    assert x.min() >= -2 and x.max() < 6 and abs(x.mean() - 2) < 0.1
    k = r.integers(0, 7, size=(40_000, 2), dtype=np.int32)
    assert (
        k.dtype == np.int32 and k.min() == 0 and k.max() == 6 and abs(np.bincount(k[:, 0]).std() / 40_000 * 7) < 0.05
    )
    big = r.integers(0, np.iinfo(np.int64).max, size=40_000, dtype=np.int64)
    assert (big >= 0).all() and len(np.unique(big)) == 40_000
    z = r.standard_normal(40_000)
    assert abs(z.mean()) < 0.03 and abs(z.std() - 1) < 0.03
    c = r.choice(3, size=40_000, p=[0.5, 0.25, 0.25])
    assert abs((c == 0).mean() - 0.5) < 0.02
    assert r.random(40_000, dtype=np.float32).dtype == np.float32


def test_counter_rng_rejects_draws_that_are_not_per_sample():
    r = CounterRng(0, 0, np.arange(4))
    for bad in (lambda: r.random(), lambda: r.random(3), lambda: r.permutation(4), lambda: r.shuffle([1]),
                lambda: r.choice(4, size=4, replace=False)):  # fmt: skip
        with pytest.raises(UnsupportedRngCall):
            bad()


class _PermutingOp(T.Op):
    """A custom op whose ``draw`` uses an RNG method the counter RNG lacks (forces the per-sample fallback)."""

    def draw(self, rng, shapes):
        return {"order": np.stack([rng.permutation(5) for _ in range(len(shapes))]), "u": rng.random(len(shapes))}

    def apply(self, x, params, i, origin=None, *, key=None, interpolation=None):
        return x


def test_unsupported_rng_methods_fall_back_per_sample_and_stay_batch_invariant():
    tf = T.Compose(T.RandomResizedCrop(16), _PermutingOp(), T.Flip())
    shapes = np.full((12, 2), 40, dtype=np.int64)
    pos = np.arange(100, 112)
    big = SampleRngs(1, 1, pos).draw(tf.draw, shapes)
    small = SampleRngs(1, 1, pos[4:8]).draw(tf.draw, shapes[4:8])
    assert _tree_equal(_slice(big, 4, 8, 12), small)


def test_draw_is_vectorized_and_fast():
    import time

    tf = FOUR_OP()
    shapes = np.full((256, 2), 300, dtype=np.int64)
    pos = np.arange(256)
    SampleRngs(0, 0, pos).draw(tf.draw, shapes)
    t0 = time.perf_counter()
    for _ in range(20):
        SampleRngs(0, 0, pos).draw(tf.draw, shapes)
    per_batch_ms = (time.perf_counter() - t0) / 20 * 1e3
    assert per_batch_ms < 5.0, f"per-sample draw regressed to {per_batch_ms:.1f} ms per 256-sample batch"


def test_merge_params_keeps_batch_constants_and_concatenates_batch_leaves():
    def draw(rng, shapes):
        k = len(shapes)
        return {"x": rng.random(k), "grid": np.array([2, 2]), "inner": [{"y": rng.integers(0, 9, (k, 2))}], "n": 4}

    shapes = np.full((5, 2), 8)
    out = SampleRngs(0, 0, np.arange(5)).draw(draw, shapes)
    assert out["x"].shape == (5,) and out["grid"].tolist() == [2, 2] and out["inner"][0]["y"].shape == (5, 2)
    assert out["n"] == 4
    assert merge_params([{"a": np.zeros(1)}] * 2, {"a": np.zeros(2)}, {"a": np.zeros(3)})["a"].shape == (2,)


def test_per_sample_rng_is_a_function_of_seed_epoch_position_only():
    a = SampleRngs(1, 2, [5]).generator(0).random(4)
    b = SampleRngs(1, 2, [9, 5]).generator(1).random(4)
    np.testing.assert_array_equal(a, b)
    assert not np.array_equal(a, SampleRngs(1, 3, [5]).generator(0).random(4))
    assert not np.array_equal(a, SampleRngs(2, 2, [5]).generator(0).random(4))


# --------------------------------------------------------------------------------------------------------------
# state_dict contract
# --------------------------------------------------------------------------------------------------------------
def test_state_dict_is_plain_json_and_pickle_safe(image_ds):
    loader = _ds_loader(image_ds, 4, epoch=3)
    _take(loader, 2)
    state = loader.state_dict()
    assert state["version"] == 1 and state["epoch"] == 3 and state["samples_consumed"] == 8
    assert state["seed"] == 17 and state["world_size"] == 1 and state["batch_size"] == 4
    assert all(type(v) in (int, bool, type(None), str) for v in state.values())
    assert json.loads(json.dumps(state)) == state
    assert pickle.loads(pickle.dumps(state)) == state
    fresh = _ds_loader(image_ds, 4)
    fresh.load_state_dict(json.loads(json.dumps(state)))
    assert fresh.state_dict()["samples_consumed"] == 8 and fresh.epoch == 3


def test_fresh_loader_state_and_untouched_roundtrip(image_ds):
    loader = _ds_loader(image_ds, 4)
    assert loader.state_dict()["samples_consumed"] == 0 and loader.state_dict()["epoch"] == 0
    other = _ds_loader(image_ds, 4)
    state = loader.state_dict()
    other.load_state_dict(state)
    assert other.state_dict() == state
    _assert_same(list(other), list(loader))


def test_load_state_dict_validates_the_state(image_ds):
    loader = _ds_loader(image_ds, 4)
    _take(loader, 1)
    good = loader.state_dict()
    target = _ds_loader(image_ds, 4)
    for bad in (
        {**good, "version": 99},
        {**good, "seed": 18},
        {**good, "num_samples": N_IMAGES + 1},
        {**good, "shuffle": False},
        {**good, "sampler_seed": 99},
        {"version": 1, "epoch": 0},
        {**good, "samples_consumed": -1},
    ):
        with pytest.raises(ValueError):
            target.load_state_dict(bad)
    with pytest.raises(TypeError):
        target.load_state_dict([1, 2])
    target.load_state_dict(good)


def test_state_counts_samples_by_the_batches_returned_so_far(image_ds):
    loader = _ds_loader(image_ds, 4)
    it = iter(loader)
    assert loader.state_dict()["samples_consumed"] == 0
    for k in range(1, 9):
        next(it)
        assert loader.state_dict()["samples_consumed"] == min(4 * k, N_IMAGES)
    assert [*it] == []
    assert loader.state_dict()["samples_consumed"] == N_IMAGES


# --------------------------------------------------------------------------------------------------------------
# Exact resume: dataset path
# --------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize(
    "workers_before,workers_after", [(0, 0), (2, 2), (2, 0), (0, 2), (2, 4)], ids=lambda w: f"w{w}"
)
@pytest.mark.parametrize("stop_after", [1, 3])
def test_dataset_midepoch_resume_is_bit_exact(image_ds, workers_before, workers_after, stop_after):
    ref = list(_ds_loader(image_ds, 4))
    assert len(ref) == 8
    first = _ds_loader(image_ds, 4, workers=workers_before)
    head = _take(first, stop_after)
    state = first.state_dict()
    first.close()
    assert state["samples_consumed"] == 4 * stop_after
    _assert_same(head, ref[:stop_after])

    resumed = _ds_loader(image_ds, 4, workers=workers_after)
    resumed.load_state_dict(state)
    assert len(resumed) == len(ref) - stop_after
    tail = list(resumed)
    resumed.close()
    _assert_same(tail, ref[stop_after:])


@pytest.mark.parametrize("shuffle", [False, True])
@pytest.mark.parametrize("workers", [0, 2])
@pytest.mark.parametrize("stop_after", [1, 3])
def test_resume_does_not_apply_start_a_second_time(image_ds, shuffle, workers, stop_after):
    kw = {"start": 2, "batches": 5, "shuffle": shuffle}
    ref = list(_ds_loader(image_ds, 2, **kw))
    assert len(ref) == 5
    first = _ds_loader(image_ds, 2, workers=workers, **kw)
    head = _take(first, stop_after)
    state = first.state_dict()
    first.close()
    assert state["samples_consumed"] == 2 * (2 + stop_after), "the saved cursor is absolute, start included"
    _assert_same(head, ref[:stop_after])

    resumed = _ds_loader(image_ds, 2, workers=workers, **kw)
    resumed.load_state_dict(state)
    tail = _take(resumed, len(ref) - stop_after)
    resumed.close()
    _assert_same(tail, ref[stop_after:])
    if not shuffle:
        assert _flat(ref)[:2] == [4, 5] and _flat(tail)[:2] == _flat(ref[stop_after:])[:2]


def test_resume_applies_start_again_on_the_next_epoch(image_ds):
    kw = {"start": 2, "shuffle": False}
    ref0 = list(_ds_loader(image_ds, 2, **kw))
    first = _ds_loader(image_ds, 2, **kw)
    _take(first, 1)
    second = _ds_loader(image_ds, 2, **kw)
    second.load_state_dict(first.state_dict())
    assert _flat(list(second)) == _flat(ref0)[2:]
    assert second.state_dict()["epoch"] == 0
    again = list(second)
    assert second.state_dict()["epoch"] == 1 and _flat(again)[:2] == [4, 5], "a fresh epoch skips start batches again"


def test_planner_uniform_sampler_resume_does_not_apply_start_twice(jpeg_records):
    records, source = jpeg_records
    tf = T.Compose(T.RandomResizedCrop(24, scale=(0.25, 0.75)), T.Flip(p=0.5), T.Normalize())

    def make():
        return PlanLoader(
            Planner(RestartJpeg(), records, tf, sampler=Uniform()), source, 4, seed=8, start=2, batches=5
        )  # fmt: skip

    ref = list(make())
    assert len(ref) == 5
    a = make()
    _take(a, 2)
    b = make()
    b.load_state_dict(a.state_dict())
    assert len(b) == 3
    tail = list(b)
    assert len(tail) == 3
    for got, want in zip(tail, ref[2:]):
        assert torch.equal(got["record"], want["record"]) and torch.equal(got["image"], want["image"])


@pytest.mark.parametrize("drop_last", [False, True])
@pytest.mark.parametrize("shuffle", [True, False])
def test_dataset_resume_over_drop_last_and_shuffle(image_ds, drop_last, shuffle):
    kw = {"drop_last": drop_last, "shuffle": shuffle}
    ref = list(_ds_loader(image_ds, 4, **kw))
    a = _ds_loader(image_ds, 4, **kw)
    head = _take(a, 2)
    b = _ds_loader(image_ds, 4, **kw)
    b.load_state_dict(a.state_dict())
    _assert_same(head + list(b), ref)
    assert len(ref) == (N_IMAGES // 4 if drop_last else -(-N_IMAGES // 4))


def test_dataset_resume_with_a_changed_batch_size_keeps_every_sample_and_its_augmentation(image_ds):
    ref = {int(i): b["image"][j] for b in _ds_loader(image_ds, 5) for j, i in enumerate(b["id"])}
    ref_order = _flat(list(_ds_loader(image_ds, 5)))
    a = _ds_loader(image_ds, 5)
    head = _take(a, 2)
    state = a.state_dict()
    assert state["samples_consumed"] == 10
    b = _ds_loader(image_ds, 3)
    b.load_state_dict(state)
    tail = list(b)
    assert _flat(head) + _flat(tail) == ref_order
    assert sorted(_flat(head) + _flat(tail)) == list(range(N_IMAGES))
    for batch in tail:
        for j, i in enumerate(batch["id"]):
            assert torch.equal(batch["image"][j], ref[int(i)]), f"sample {int(i)} augmented differently"


@pytest.mark.parametrize("old_world,new_world", [(4, 2), (2, 4), (3, 1), (1, 3)])
@pytest.mark.parametrize("old_bs,new_bs", [(2, 2), (3, 2)])
def test_dataset_elastic_world_size_resume_covers_the_epoch_exactly(image_ds, old_world, new_world, old_bs, new_bs):
    ref = {}
    for b in _ds_loader(image_ds, 5):
        for j, i in enumerate(b["id"]):
            ref[int(i)] = b["image"][j]
    steps = 2
    seen, states = [], []
    for rank in range(old_world):
        loader = _ds_loader(image_ds, old_bs, rank=rank, world_size=old_world)
        head = _take(loader, steps)
        seen += _flat(head)
        states.append(loader.state_dict())
    assert all(s == {**states[0], "rank": s["rank"]} for s in states)
    assert states[0]["samples_consumed"] == steps * old_bs * old_world and states[0]["world_size"] == old_world

    rest, per_rank_lens = [], []
    for rank in range(new_world):
        loader = _ds_loader(image_ds, new_bs, rank=rank, world_size=new_world)
        loader.load_state_dict(states[rank % old_world])
        batches = list(loader)
        per_rank_lens.append(sum(len(b["id"]) for b in batches))
        rest += _flat(batches)
        for b in batches:
            for j, i in enumerate(b["id"]):
                assert torch.equal(b["image"][j], ref[int(i)]), f"sample {int(i)} augmented differently"
    assert max(per_rank_lens) - min(per_rank_lens) <= 1
    total = seen + rest
    assert len(total) == len(set(total)), "duplicate samples"
    assert sorted(total) == list(range(N_IMAGES)), "dropped samples"


def test_dataset_elastic_resume_without_batch_drop_on_a_ragged_tail(image_ds):
    seen = []
    state = None
    for rank in range(4):
        loader = _ds_loader(image_ds, 2, rank=rank, world_size=4)
        seen += _flat(_take(loader, 3))
        state = loader.state_dict()
    rest = []
    for rank in range(3):
        loader = _ds_loader(image_ds, 4, rank=rank, world_size=3)
        loader.load_state_dict(state)
        rest += _flat(list(loader))
    assert sorted(seen + rest) == list(range(N_IMAGES))


def test_multiple_preemptions_in_one_epoch(image_ds):
    ref = list(_ds_loader(image_ds, 4))
    got = []
    state = None
    for stop, workers in [(2, 0), (2, 2), (1, 0), (None, 0)]:
        loader = _ds_loader(image_ds, 4, workers=workers)
        if state is not None:
            loader.load_state_dict(state)
            loader.set_epoch(0)
        if stop is None:
            got += list(loader)
        else:
            got += _take(loader, stop)
            state = loader.state_dict()
        loader.close()
    assert state["samples_consumed"] == 20
    _assert_same(got, ref)


def test_set_epoch_same_epoch_after_load_state_dict_preserves_progress(image_ds):
    a = _ds_loader(image_ds, 4, epoch=2)
    head = _take(a, 3)
    state = a.state_dict()
    assert state["epoch"] == 2 and state["samples_consumed"] == 12

    b = _ds_loader(image_ds, 4)
    b.load_state_dict(state)
    b.set_epoch(2)
    b.set_epoch(2)
    assert b.state_dict() == state
    ref = list(_ds_loader(image_ds, 4, epoch=2))
    _assert_same(head + list(b), ref)

    c = _ds_loader(image_ds, 4)
    c.load_state_dict(state)
    c.set_epoch(3)
    assert c.state_dict()["epoch"] == 3 and c.state_dict()["samples_consumed"] == 0
    _assert_same(list(c), list(_ds_loader(image_ds, 4, epoch=3)))


@pytest.mark.parametrize("workers", [0, 2])
def test_resumed_epoch_rolls_over_cleanly_into_the_next_epoch(image_ds, workers):
    ref0 = list(_ds_loader(image_ds, 4, epoch=0))
    ref1 = list(_ds_loader(image_ds, 4, epoch=1))
    a = _ds_loader(image_ds, 4)
    _take(a, 5)
    state = a.state_dict()

    b = _ds_loader(image_ds, 4, workers=workers)
    b.load_state_dict(state)
    b.set_epoch(0)
    tail = list(b)
    _assert_same(tail, ref0[5:])
    assert b.state_dict()["epoch"] == 0 and b.state_dict()["samples_consumed"] == N_IMAGES

    nxt = list(b)
    assert b.state_dict()["epoch"] == 1 and b.state_dict()["samples_consumed"] == N_IMAGES
    _assert_same(nxt, ref1)
    b.close()


def test_state_saved_at_the_end_of_an_epoch_resumes_in_the_next(image_ds):
    done = _ds_loader(image_ds, 4)
    list(done)
    state = done.state_dict()
    assert state["epoch"] == 0 and state["samples_consumed"] == N_IMAGES
    resumed = _ds_loader(image_ds, 4)
    resumed.load_state_dict(state)
    resumed.set_epoch(0)
    assert len(resumed) == 8
    _assert_same(list(resumed), list(_ds_loader(image_ds, 4, epoch=1)))


def test_fresh_loader_keeps_repeating_its_epoch_without_set_epoch(image_ds):
    loader = _ds_loader(image_ds, 4)
    first = list(loader)
    _assert_same(list(loader), first)
    assert loader.state_dict()["epoch"] == 0


def test_close_and_reiterate_after_resume(image_ds):
    ref = list(_ds_loader(image_ds, 4))
    a = _ds_loader(image_ds, 4)
    _take(a, 2)
    loader = _ds_loader(image_ds, 4, workers=2)
    loader.load_state_dict(a.state_dict())
    it = iter(loader)
    next(it)
    it.close()
    loader.close()
    _assert_same(list(loader), ref[2:])
    loader.close()


def test_uniform_sampler_resumes_at_a_batch_boundary(image_ds):
    kw = {"sampler": "uniform", "batches": 6}
    ref = list(_ds_loader(image_ds, 4, **kw))
    a = _ds_loader(image_ds, 4, **kw)
    head = _take(a, 2)
    state = a.state_dict()
    assert state["samples_consumed"] == 8
    b = _ds_loader(image_ds, 4, **kw)
    b.load_state_dict(state)
    assert len(b) == 4
    _assert_same(head + list(b), ref)
    with pytest.raises(ValueError):
        b.load_state_dict({**state, "samples_consumed": 7})


def test_batches_window_run_does_not_mark_the_epoch_complete(image_ds):
    loader = _ds_loader(image_ds, 4, batches=2)
    list(loader)
    assert loader.state_dict()["samples_consumed"] == 8
    again = _ds_loader(image_ds, 4)
    again.load_state_dict(loader.state_dict())
    assert len(again) == 6


# --------------------------------------------------------------------------------------------------------------
# Exact resume: planner / FAST path
# --------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("workers_before,workers_after", [(0, 0), (2, 2), (2, 0), (2, 4)], ids=lambda w: f"w{w}")
def test_planner_midepoch_resume_is_bit_exact(jpeg_records, workers_before, workers_after):
    ref = list(_planner_loader(jpeg_records, 4))
    assert len(ref) == 5
    first = _planner_loader(jpeg_records, 4, workers=workers_before)
    head = _take(first, 2)
    state = first.state_dict()
    first.close()
    assert state["samples_consumed"] == 8
    _assert_same(head, ref[:2])

    resumed = _planner_loader(jpeg_records, 4, workers=workers_after)
    resumed.load_state_dict(state)
    tail = list(resumed)
    resumed.close()
    assert [int(b["batch"]) for b in tail] == [0, 1, 2]
    for got, want in zip(tail, ref[2:]):
        assert torch.equal(got["record"], want["record"]) and torch.equal(got["image"], want["image"])


@pytest.mark.parametrize("drop_last", [False, True])
def test_planner_resume_with_changed_batch_size_keeps_each_samples_augmentation(jpeg_records, drop_last):
    ref = {}
    for b in _planner_loader(jpeg_records, 3, drop_last=False):
        for j, r in enumerate(b["record"]):
            ref[int(r)] = b["image"][j]
    a = _planner_loader(jpeg_records, 3, drop_last=drop_last)
    head = _take(a, 2)
    b = _planner_loader(jpeg_records, 5, drop_last=drop_last)
    b.load_state_dict(a.state_dict())
    tail = list(b)
    got = _flat(head, "record") + _flat(tail, "record")
    assert len(got) == len(set(got))
    assert len(got) == (16 if drop_last else N_JPEGS)
    for batch in tail:
        for j, r in enumerate(batch["record"]):
            assert torch.equal(batch["image"][j], ref[int(r)])


@pytest.mark.parametrize("old_world,new_world", [(4, 2), (2, 4)])
def test_planner_elastic_world_size_resume_covers_the_epoch_exactly(jpeg_records, old_world, new_world):
    ref = {}
    for b in _planner_loader(jpeg_records, 3):
        for j, r in enumerate(b["record"]):
            ref[int(r)] = b["image"][j]
    seen, state = [], None
    for rank in range(old_world):
        loader = _planner_loader(jpeg_records, 2, rank=rank, world_size=old_world)
        seen += _flat(_take(loader, 1), "record")
        state = loader.state_dict()
    rest = []
    for rank in range(new_world):
        loader = _planner_loader(jpeg_records, 3, rank=rank, world_size=new_world)
        loader.load_state_dict(state)
        for b in loader:
            rest += b["record"].tolist()
            for j, r in enumerate(b["record"]):
                assert torch.equal(b["image"][j], ref[int(r)])
    total = seen + rest
    assert len(total) == len(set(total))
    assert sorted(total) == list(range(N_JPEGS))


def test_planner_rollover_and_idempotent_set_epoch(jpeg_records):
    ref0 = list(_planner_loader(jpeg_records, 4, epoch=0))
    ref1 = list(_planner_loader(jpeg_records, 4, epoch=1))
    a = _planner_loader(jpeg_records, 4)
    _take(a, 3)
    b = _planner_loader(jpeg_records, 4)
    b.load_state_dict(a.state_dict())
    b.set_epoch(0)
    assert b.state_dict()["samples_consumed"] == 12
    tail = list(b)
    assert [int(x["batch"]) for x in tail] == [0, 1]
    for got, want in zip(tail, ref0[3:]):
        assert torch.equal(got["image"], want["image"])
    nxt = list(b)
    assert b.state_dict()["epoch"] == 1
    for got, want in zip(nxt, ref1):
        assert torch.equal(got["image"], want["image"])
    b.set_epoch(5)
    assert b.state_dict()["epoch"] == 5 and b.state_dict()["samples_consumed"] == 0


def test_planner_uniform_sampler_resume(jpeg_records):
    records, source = jpeg_records
    tf = T.Compose(T.RandomResizedCrop(24, scale=(0.25, 0.75)), T.Flip(p=0.5), T.Normalize())

    def make():
        return PlanLoader(Planner(RestartJpeg(), records, tf, sampler=Uniform()), source, 4, seed=8, batches=5)

    ref = list(make())
    a = make()
    _take(a, 2)
    b = make()
    b.load_state_dict(a.state_dict())
    tail = list(b)
    assert len(tail) == 3
    for got, want in zip(tail, ref[2:]):
        assert torch.equal(got["record"], want["record"]) and torch.equal(got["image"], want["image"])


# --------------------------------------------------------------------------------------------------------------
# CUDA prefetch (mocked): prefetched-but-unyielded batches are never counted
# --------------------------------------------------------------------------------------------------------------
def _cuda_ds_loader(ds, bs=4, **kw):
    kw.setdefault("transforms", _fused_tf())
    return _ds_loader(ds, bs, device="cuda", pin_memory=False, **kw)


def test_cuda_prefetch_runs_ahead_but_state_counts_only_yielded_batches(image_ds, fake_cuda, monkeypatch):  # noqa: F811
    loader = _cuda_ds_loader(image_ds, 4)
    finished = []
    real = loader._finish_staged
    monkeypatch.setattr(
        loader, "_finish_staged", lambda staged, device: finished.append(staged.index) or real(staged, device)
    )
    it = iter(loader)
    next(it)
    assert len(finished) == 2, "the stream stages batch k + 1 before batch k is returned"
    assert loader.state_dict()["samples_consumed"] == 4
    next(it)
    next(it)
    assert len(finished) == 4 and loader.state_dict()["samples_consumed"] == 12
    it.close()
    assert loader.state_dict()["samples_consumed"] == 12


@pytest.mark.parametrize("workers", [0, 2])
def test_cuda_dataset_resume_matches_uninterrupted_run(image_ds, fake_cuda, workers):  # noqa: F811
    ref = list(_cuda_ds_loader(image_ds, 4))
    a = _cuda_ds_loader(image_ds, 4, workers=workers)
    head = _take(a, 3)
    state = a.state_dict()
    a.close()
    assert state["samples_consumed"] == 12
    b = _cuda_ds_loader(image_ds, 4, workers=2 - workers)
    b.load_state_dict(state)
    tail = list(b)
    b.close()
    _assert_same(head + tail, ref)


@pytest.mark.parametrize("workers", [0, 2])
def test_cuda_planner_resume_matches_uninterrupted_run(jpeg_records, fake_cuda, workers):  # noqa: F811
    ref = list(_planner_loader(jpeg_records, 4, device="cuda", pin_memory=False))
    a = _planner_loader(jpeg_records, 4, device="cuda", pin_memory=False, workers=workers)
    _take(a, 2)
    state = a.state_dict()
    a.close()
    assert state["samples_consumed"] == 8
    b = _planner_loader(jpeg_records, 4, device="cuda", pin_memory=False, workers=2 - workers)
    b.load_state_dict(state)
    tail = list(b)
    b.close()
    assert len(tail) == 3
    for got, want in zip(tail, ref[2:]):
        assert torch.equal(got["record"], want["record"]) and torch.allclose(got["image"], want["image"], atol=1e-5)


def test_cuda_hybrid_codec_stage_resume_matches_uninterrupted_run(jpeg_records, fake_cuda, monkeypatch):  # noqa: F811
    for key in [k for k in registry.FAST if k[0] == "decode" and k[3] == "cuda"]:
        monkeypatch.delitem(registry.FAST, key)
    ref = list(_planner_loader(jpeg_records, 4, device="cuda", pin_memory=False, workers=2))
    a = _planner_loader(jpeg_records, 4, device="cuda", pin_memory=False, workers=2)
    assert a.codec_stage == "hybrid"
    _take(a, 2)
    state = a.state_dict()
    a.close()
    b = _planner_loader(jpeg_records, 4, device="cuda", pin_memory=False, workers=0)
    b.load_state_dict(state)
    tail = list(b)
    assert len(tail) == 3
    for got, want in zip(tail, ref[2:]):
        assert torch.equal(got["record"], want["record"]) and torch.allclose(got["image"], want["image"], atol=1e-5)


def test_worker_prefetch_queue_is_not_counted_as_consumed(image_ds):
    loader = _ds_loader(image_ds, 2, workers=2, prefetch=4)
    it = iter(loader)
    next(it)
    import time

    time.sleep(2.0)  # let the workers fill their prefetch queues well past the one batch the caller holds
    assert loader.state_dict()["samples_consumed"] == 2
    next(it)
    assert loader.state_dict()["samples_consumed"] == 4
    state = loader.state_dict()
    it.close()
    loader.close()
    ref = list(_ds_loader(image_ds, 2))
    resumed = _ds_loader(image_ds, 2)
    resumed.load_state_dict(state)
    _assert_same(list(resumed), ref[2:])
