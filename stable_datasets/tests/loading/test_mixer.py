"""``DatasetMixer``: Hydra-friendly validation, the three batching modes, per-source pipelines, heterogeneous sources,
exact (elastic) resume and ``explain()``."""

# ruff: noqa: E402  (the imports follow the importorskip checks)

from __future__ import annotations

import itertools
import json
import pickle
from collections import Counter

import numpy as np
import pytest


pytest.importorskip("numba")
torch = pytest.importorskip("torch")

from stable_datasets.loading import DatasetMixer, EpochSampler, MixedLoader
from stable_datasets.loading.mixing import _apportion, _child_seed
from stable_datasets.tests.loading import _mixer_support as support
from stable_datasets.tests.loading._mixer_support import Stream, view_tf
from stable_datasets.tests.loading.test_cuda_stages import _jpeg_planner, fake_cuda  # noqa: F401


MODES = ["random", "stratified", "per_source"]
LK = {"warn_fusion_breaks": False}


# ---- fixtures and helpers -------------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def ds_a(tmp_path_factory):
    return support.lance_dataset(tmp_path_factory.mktemp("mix_a"), n=128, id0=0, seed=1)


@pytest.fixture(scope="module")
def ds_b(tmp_path_factory):
    return support.lance_dataset(tmp_path_factory.mktemp("mix_b"), n=96, id0=1000, seed=2)


@pytest.fixture(scope="module")
def odd(tmp_path_factory):
    """Sizes no batch or world size divides: every wrap of a source drops a ragged tail."""
    return (
        support.lance_dataset(tmp_path_factory.mktemp("mix_odd_a"), n=50, id0=0, seed=3),
        support.lance_dataset(tmp_path_factory.mktemp("mix_odd_b"), n=37, id0=1000, seed=4),
    )


@pytest.fixture(scope="module")
def jpegs(tmp_path_factory):
    return _jpeg_planner(tmp_path_factory.mktemp("mix_jpegs"), n=48, size=32)


def mixer_of(ds_a, ds_b, **kw):
    return DatasetMixer({"a": ds_a, "b": ds_b}, **kw)


def make(mixer, bs=4, **kw):
    kw.setdefault("transforms", view_tf())
    kw.setdefault("loader_kwargs", LK)
    return mixer.loader(bs, **kw)


def equal(a, b) -> bool:
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(equal(a[k], b[k]) for k in a)
    if isinstance(a, torch.Tensor):
        return a.dtype == b.dtype and torch.equal(a, b)
    return a == b


def assert_same(got, want):
    assert len(got) == len(want)
    for i, (x, y) in enumerate(zip(got, want)):
        assert equal(x, y), f"batch {i} differs"


def take(loader, k):
    out, it = [], iter(loader)
    for _ in range(k):
        out.append(next(it))
    it.close()
    return out


def ids(batches, key="id"):
    return torch.cat([b[key] for b in batches]).tolist() if batches else []


def source_of(batch_ids):
    return ["a" if i < 1000 else "b" for i in batch_ids]


def child_order(n, seed, name, epoch=0):
    sampler = EpochSampler(n, shuffle=True, seed=_child_seed(seed, name), epoch=epoch, rank=0, world_size=1)
    return sampler.epoch_order(n)


# ---- construction and validation (what Hydra instantiate and CLI overrides hit) -------------------------------------------


def test_default_weights_are_uniform(ds_a, ds_b):
    m = mixer_of(ds_a, ds_b)
    assert m.probabilities == {"a": 0.5, "b": 0.5}
    assert m.counts is None and len(m) == 2 and "a=0.5" in repr(m)


def test_weights_are_relative_and_counts_are_samples(ds_a, ds_b):
    assert mixer_of(ds_a, ds_b, weights={"a": 3, "b": 1}).probabilities == {"a": 0.75, "b": 0.25}
    m = mixer_of(ds_a, ds_b, counts={"a": 96, "b": 32})
    assert m.probabilities == {"a": 0.75, "b": 0.25} and m.counts == {"a": 96, "b": 32}


@pytest.mark.parametrize(
    "kwargs, error, text",
    [
        ({"weights": {"a": 1, "b": 1}, "counts": {"a": 1, "b": 1}}, ValueError, "weights or counts"),
        ({"weights": {"a": 1, "c": 1}}, ValueError, r"\['c'\] are not datasets"),
        ({"weights": {"a": 1}}, ValueError, r"no value for \['b'\]"),
        ({"weights": {"a": 1, "b": 0}}, ValueError, "positive and finite"),
        ({"weights": {"a": 1, "b": -2.0}}, ValueError, "positive and finite"),
        ({"weights": {"a": 1, "b": float("nan")}}, ValueError, "positive and finite"),
        ({"weights": {"a": 1, "b": float("inf")}}, ValueError, "positive and finite"),
        ({"weights": {"a": 1, "b": "0.5"}}, TypeError, "must be a number"),
        ({"weights": {"a": 1, "b": True}}, TypeError, "must be a number"),
        ({"weights": [1, 1]}, TypeError, "must be a mapping"),
        ({"counts": {"a": 4, "b": 2.5}}, ValueError, "whole number"),
        ({"counts": {"a": 4, "b": 0}}, ValueError, "positive and finite"),
        ({"counts": {"a": 4, "z": 2}}, ValueError, r"\['z'\] are not datasets"),
    ],
)
def test_bad_weights_and_counts_are_refused(ds_a, ds_b, kwargs, error, text):
    with pytest.raises(error, match=text):
        mixer_of(ds_a, ds_b, **kwargs)


def test_bad_datasets_are_refused(ds_a):
    with pytest.raises(ValueError, match="empty"):
        DatasetMixer({})
    with pytest.raises(TypeError, match="mapping"):
        DatasetMixer([ds_a])  # type: ignore[arg-type]


def test_cli_style_override_dicts(ds_a, ds_b):
    base = {"a": 0.5, "b": 0.5}
    assert mixer_of(ds_a, ds_b, weights={**base, "a": 0.7, "b": 0.3}).probabilities["a"] == pytest.approx(0.7)
    with pytest.raises(ValueError, match="'c'"):
        mixer_of(ds_a, ds_b, weights={**base, "c": 0.7})
    with pytest.raises(ValueError, match="positive"):
        mixer_of(ds_a, ds_b, weights={**base, "a": -0.1})


def test_loader_argument_validation(ds_a, ds_b):
    m = mixer_of(ds_a, ds_b)
    with pytest.raises(ValueError, match="batching"):
        m.loader(4, batching="shuffled")
    with pytest.raises(ValueError, match="batch_size"):
        m.loader(0)
    with pytest.raises(ValueError, match="rank"):
        m.loader(4, rank=2, world_size=2)
    with pytest.raises(ValueError, match="set by the mixer"):
        m.loader(4, loader_kwargs={"rank": 1})
    with pytest.raises(ValueError, match="source_kwargs names"):
        m.loader(4, source_kwargs={"zzz": {}})
    with pytest.raises(ValueError, match="epoch_size"):
        m.loader(4, epoch_size=0)
    with pytest.raises(ValueError, match="too small"):
        mixer_of(ds_a, ds_b, weights={"a": 1000, "b": 1}).loader(4, epoch_size=10)
    with pytest.raises(ValueError, match="counts add up"):
        mixer_of(ds_a, ds_b, counts={"a": 8, "b": 8}).loader(4, epoch_size=64)


def test_epoch_size_defaults(ds_a, ds_b):
    assert mixer_of(ds_a, ds_b).loader(4).epoch_size == 128 + 96
    assert mixer_of(ds_a, ds_b, counts={"a": 40, "b": 24}).loader(4).epoch_size == 64
    streams = DatasetMixer({"s": Stream(32, 4), "t": Stream(32, 4)})
    with pytest.raises(ValueError, match="epoch_size is needed"):
        streams.loader(4)
    assert streams.loader(4, epoch_size=32).epoch_size == 32


def test_hydra_yaml_instantiation_and_cli_overrides(ds_a, ds_b):
    pytest.importorskip("omegaconf")
    hydra = pytest.importorskip("hydra")
    from hydra import compose, initialize
    from hydra.core.config_store import ConfigStore
    from hydra.core.global_hydra import GlobalHydra
    from hydra.errors import InstantiationException
    from hydra.utils import instantiate
    from omegaconf import OmegaConf

    support.register("imagenet", ds_a)
    support.register("laion", ds_b)
    yaml = """
    _target_: stable_datasets.DatasetMixer
    datasets:
      imagenet: {_target_: stable_datasets.tests.loading._mixer_support.dataset, key: imagenet}
      laion: {_target_: stable_datasets.tests.loading._mixer_support.dataset, key: laion}
    weights: {imagenet: 0.5, laion: 0.5}
    """
    cfg = OmegaConf.create(yaml)
    for convert in ("none", "all"):
        mixer = instantiate(cfg, _convert_=convert)
        assert isinstance(mixer, DatasetMixer) and mixer.probabilities == {"imagenet": 0.5, "laion": 0.5}
        loader = mixer.loader(4, epoch_size=32, transforms=view_tf(), loader_kwargs=LK)
        assert sum(1 for _ in loader) == 8

    GlobalHydra.instance().clear()
    ConfigStore.instance().store(name="mixer_yaml", node=OmegaConf.to_container(cfg))
    with initialize(version_base=None, config_path=None):
        # +weights.imagenet=0.7 style overrides, through Hydra's own override grammar
        tuned = instantiate(compose("mixer_yaml", overrides=["weights.imagenet=0.7", "weights.laion=0.3"]))
        assert tuned.probabilities == pytest.approx({"imagenet": 0.7, "laion": 0.3})
        bare = OmegaConf.to_container(cfg)
        bare.pop("weights")
        ConfigStore.instance().store(name="mixer_bare", node=bare)
        added = instantiate(compose("mixer_bare", overrides=["+weights.imagenet=0.9", "+weights.laion=0.1"]))
        assert added.probabilities == pytest.approx({"imagenet": 0.9, "laion": 0.1})
        counted = instantiate(
            compose("mixer_bare", overrides=["+counts.imagenet=48", "+counts.laion=16"]),
        )
        assert counted.counts == {"imagenet": 48, "laion": 16}
        with pytest.raises(InstantiationException, match="'nope' are not datasets|\\['nope'\\] are not datasets"):
            instantiate(compose("mixer_yaml", overrides=["+weights.nope=0.5"]))
        with pytest.raises(InstantiationException, match="positive and finite"):
            instantiate(compose("mixer_yaml", overrides=["weights.laion=-1"]))
        with pytest.raises(InstantiationException, match="must be a number"):
            instantiate(compose("mixer_yaml", overrides=["weights.laion=lots"]))
    GlobalHydra.instance().clear()
    assert hydra is not None


def test_top_level_lazy_export():
    import stable_datasets

    assert stable_datasets.DatasetMixer is DatasetMixer
    with pytest.raises(AttributeError):
        stable_datasets.NoSuchThing  # noqa: B018


# ---- apportionment ------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("total", [0, 1, 7, 64, 1001])
@pytest.mark.parametrize("shares", [[1, 1], [3, 1], [0.6, 0.4], [5, 3, 2], [1, 1, 1], [0.001, 1]])
def test_apportion_adds_up_and_stays_within_one(total, shares):
    out = _apportion(total, shares)
    assert out.sum() == total and (out >= 0).all()
    ideal = total * np.asarray(shares, float) / sum(shares)
    assert (np.abs(out - ideal) < 1 + 1e-9).all()


# ---- ratios over an epoch ------------------------------------------------------------------------------------------


def test_stratified_batches_hold_the_exact_mix(ds_a, ds_b):
    loader = make(mixer_of(ds_a, ds_b, weights={"a": 3, "b": 1}), bs=8, batching="stratified", epoch_size=128)
    batches = list(loader)
    assert len(batches) == 16
    for b in batches:
        assert Counter(source_of(b["id"].tolist())) == {"a": 6, "b": 2}
    assert loader.state_dict()["sources"]["a"]["consumed"] == 96 and loader.state_dict()["complete"]


def test_stratified_remainders_even_out_across_steps(ds_a, ds_b):
    loader = make(mixer_of(ds_a, ds_b, weights={"a": 0.6, "b": 0.4}), bs=8, batching="stratified", epoch_size=128)
    seen_a, rows = 0, 0
    for b in loader:
        seen_a += source_of(b["id"].tolist()).count("a")
        rows += 8
        assert abs(seen_a - 77 / 128 * rows) < 1.0
        assert 4 <= source_of(b["id"].tolist()).count("a") <= 5
    state = loader.state_dict()
    assert state["quotas"] == {"a": 77, "b": 51}
    assert {n: s["consumed"] for n, s in state["sources"].items()} == {"a": 77, "b": 51}


def test_counts_give_an_exact_epoch(ds_a, ds_b):
    loader = make(mixer_of(ds_a, ds_b, counts={"a": 96, "b": 32}), bs=8, batching="stratified")
    assert loader.epoch_size == 128 and len(loader) == 16
    got = Counter(source_of(ids(list(loader))))
    assert got == {"a": 96, "b": 32}


@pytest.mark.parametrize("seed", [0, 3])
def test_random_draws_follow_the_weights(ds_a, ds_b, seed):
    loader = make(
        mixer_of(ds_a, ds_b, weights={"a": 0.7, "b": 0.3}), bs=16, batching="random", epoch_size=3200, seed=seed
    )
    counts = []
    for _ in loader:
        counts.append(loader.last_counts.copy())
    counts = np.array(counts)
    assert counts.shape == (200, 2) and (counts.sum(1) == 16).all()
    assert abs(counts[:, 0].sum() / 3200 - 0.7) < 0.04
    assert counts[:, 0].min() < counts[:, 0].max()


def test_random_counts_are_seeded_by_seed_epoch_and_position(ds_a, ds_b):
    def plan(**kw):
        loader = make(mixer_of(ds_a, ds_b), bs=8, batching="random", epoch_size=160, **kw)
        out = []
        for _ in loader:
            out.append(loader.last_counts.tolist())
        return out

    assert plan(seed=1) == plan(seed=1) != plan(seed=2)
    loader = make(mixer_of(ds_a, ds_b), bs=8, batching="random", epoch_size=160, seed=1)
    first = [loader.last_counts.tolist() for _ in loader]
    loader.set_epoch(1)
    second = [loader.last_counts.tolist() for _ in loader]
    assert first != second


def test_per_source_batches_are_pure_and_weighted(ds_a, ds_b):
    loader = make(
        mixer_of(ds_a, ds_b, weights={"a": 3, "b": 1}),
        bs=8,
        batching="per_source",
        epoch_size=128,
        include_source=True,
    )
    tags = []
    for b in loader:
        names = set(source_of(b["id"].tolist()))
        assert names == {b["source"]} and len(b["id"]) == 8
        tags.append(b["source"])
    assert Counter(tags) == {"a": 12, "b": 4}
    runs = max(len(list(g)) for _, g in itertools.groupby(tags))
    assert runs <= 4
    assert loader.last_source == tags[-1]


def test_every_row_once_when_quotas_match_the_sources(ds_a, ds_b):
    for mode in ("stratified", "per_source"):
        loader = make(mixer_of(ds_a, ds_b, counts={"a": 128, "b": 96}), bs=8, batching=mode)
        got = ids(list(loader))
        assert sorted(got) == list(range(128)) + list(range(1000, 1096)), mode


def test_a_small_source_wraps_into_its_next_epoch(ds_a, tmp_path):
    tiny = support.lance_dataset(tmp_path, n=16, id0=2000, seed=5)
    m = DatasetMixer({"a": ds_a, "t": tiny})
    loader = make(m, bs=8, batching="stratified", epoch_size=64)
    got = ids(list(loader))
    from_tiny = [i for i in got if i >= 2000]
    assert len(from_tiny) == 32 and Counter(Counter(from_tiny).values()) == {2: 16}
    full = list(make(m, bs=8, batching="stratified", epoch_size=64))
    state_mid = None
    loader = make(m, bs=8, batching="stratified", epoch_size=64)
    head = take(loader, 5)
    state_mid = loader.state_dict()
    resumed = make(m, bs=8, batching="stratified", epoch_size=64)
    resumed.load_state_dict(state_mid)
    assert_same(head + list(resumed), full)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("world", [1, 3])
@pytest.mark.parametrize("k", [2, 7, 13])
def test_resume_is_exact_across_wraps_of_ragged_sources(odd, mode, world, k):
    def build(rank):
        return make(
            mixer_of(*odd, weights={"a": 3, "b": 2}), bs=5, batching=mode, epoch_size=300, rank=rank, world_size=world
        )

    for rank in range(world):
        want = list(build(rank))
        first = build(rank)
        head = take(first, k)
        second = build(rank)
        second.load_state_dict(json.loads(json.dumps(first.state_dict())))
        assert_same(head + list(second), want)
    state = build(0)
    list(state)
    consumed = {n: s["consumed"] for n, s in state.state_dict()["sources"].items()}
    assert sum(consumed.values()) == 300 // (5 * world) * 5 * world


def test_ranks_get_the_same_mix_and_disjoint_rows(ds_a, ds_b):
    for mode in MODES:
        loaders = [
            make(mixer_of(ds_a, ds_b), bs=4, batching=mode, epoch_size=128, rank=r, world_size=4, seed=2)
            for r in range(4)
        ]
        per_rank = [list(ld) for ld in loaders]
        assert len({len(p) for p in per_rank}) == 1 and len(per_rank[0]) == 8
        for step in range(8):
            rows = [b[step]["id"].tolist() for b in per_rank]
            assert len({tuple(Counter(source_of(r)).items()) for r in rows}) == 1
            flat = sum(rows, [])
            assert len(set(flat)) == len(flat)


def test_rank_and_world_size_default_to_torch_distributed(ds_a, ds_b, monkeypatch):
    import torch.distributed as dist

    state = {"rank": 1, "world": 2}
    monkeypatch.setattr(dist, "is_available", lambda: True)
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_rank", lambda *a, **k: state["rank"])
    monkeypatch.setattr(dist, "get_world_size", lambda *a, **k: state["world"])

    def ids(**kw):
        loader = make(mixer_of(ds_a, ds_b), bs=4, batching="stratified", epoch_size=64, seed=2, **kw)
        return loader, [i for b in loader for i in b["id"].tolist()]

    loader, mine = ids()
    assert (loader.rank, loader.world_size) == (1, 2) and len(loader) == 8
    state["rank"] = 0
    _, other = ids()
    assert len(mine) == len(other) == 32 and not set(mine) & set(other), "the ranks read disjoint rows"
    explicit, rows = ids(rank=0, world_size=1)
    assert (explicit.rank, explicit.world_size) == (0, 1) and len(rows) == 64, "explicit arguments win"
    assert (mixer_of(ds_a, ds_b).loader(4, transforms=view_tf(), loader_kwargs=LK).world_size) == 2


# ---- pipelines: shared, per-source, and the children run unmodified -------------------------------------------------------


def test_the_mixed_batch_is_the_children_batches_unmodified(ds_a, ds_b):
    seed = 5
    tf = view_tf()
    loader = make(mixer_of(ds_a, ds_b), bs=8, batching="stratified", epoch_size=64, seed=seed, transforms=tf)
    direct = {
        name: ds.loader(
            4, shuffle=True, seed=_child_seed(seed, name), rank=0, world_size=1, drop_last=True, transforms=tf, **LK
        )
        for name, ds in (("a", ds_a), ("b", ds_b))
    }
    want = [{k: torch.cat([x[k], y[k]]) for k in x} for x, y in zip(direct["a"], direct["b"])][:8]
    assert_same(list(loader), want)
    for name, child in zip(loader.names, loader.children):
        assert child.obj.view_fast is not None and child.obj.view_fast.name == direct[name].view_fast.name
        assert child.obj.compiled_pipeline is not None
    text = str(loader.explain())
    assert "FAST[img2d.dense_ssl" in text and text.count("PlanLoader(mode='storage'") == 2


@pytest.mark.parametrize("mode", ["stratified", "random"])
def test_children_keep_their_cuda_pipelines_and_the_mix_stays_on_the_device(ds_a, ds_b, fake_cuda, mode):  # noqa: F811
    seed = 5
    kw = {"warn_fusion_breaks": False, "pin_memory": False}
    loader = make(mixer_of(ds_a, ds_b), bs=8, batching=mode, epoch_size=32, seed=seed, device="cuda", loader_kwargs=kw)
    assert all(c.obj.cuda and c.obj.view_fast is not None for c in loader.children)
    text = str(loader.explain())
    assert "CUDA stage on a dedicated stream" in text and text.count("device='cuda'") >= 3
    got = list(loader)
    assert len(got) == 4 and all(b["image"].shape == (8, 3, 16, 16) for b in got)
    if mode == "stratified":
        direct = [
            ds.loader(
                4, shuffle=True, seed=_child_seed(seed, n), rank=0, world_size=1, drop_last=True,
                transforms=view_tf(), device="cuda", **kw,
            )
            for n, ds in (("a", ds_a), ("b", ds_b))
        ]  # fmt: skip
        want = [{k: torch.cat([x[k], y[k]]) for k in x} for x, y in zip(*direct)][:4]
        assert_same(got, want)


def test_per_source_transforms(ds_a, ds_b):
    import stable_datasets.transforms as T

    tfs = {"a": T.Compose(T.CenterCrop(16), T.Normalize()), "b": T.Compose(T.CenterCrop(8), T.Normalize())}
    loader = make(
        mixer_of(ds_a, ds_b), bs=8, batching="per_source", epoch_size=64, transforms=tfs, include_source=True
    )
    shapes = {b["source"]: tuple(b["image"].shape[1:]) for b in loader}
    assert shapes == {"a": (3, 16, 16), "b": (3, 8, 8)}
    with pytest.raises(ValueError, match="per_source"):
        list(make(mixer_of(ds_a, ds_b), bs=8, batching="stratified", epoch_size=64, transforms=tfs))
    only_a = {"a": T.Compose(T.CenterCrop(16), T.Normalize())}
    own = make(
        mixer_of(ds_a, ds_b), bs=8, batching="per_source", epoch_size=64, transforms=only_a, include_source=True
    )
    shapes = {b["source"]: tuple(b["image"].shape[1:]) for b in own}
    assert shapes["a"] == (3, 16, 16) and shapes["b"] == (3, 24, 24)


def test_per_source_loader_options(ds_a, ds_b):
    loader = make(
        mixer_of(ds_a, ds_b),
        bs=8,
        batching="per_source",
        epoch_size=64,
        source_kwargs={"a": {"shuffle": False}},
        include_source=True,
    )
    a_ids = ids([b for b in loader if b["source"] == "a"])
    assert a_ids == list(range(len(a_ids)))
    shuffled = make(mixer_of(ds_a, ds_b), bs=8, batching="per_source", epoch_size=64, include_source=True)
    b_ids = ids([b for b in shuffled if b["source"] == "b"])
    assert b_ids != sorted(b_ids)


def test_keys_include_source_and_key_mismatch(ds_a, ds_b):
    loader = make(
        mixer_of(ds_a, ds_b), bs=8, batching="stratified", epoch_size=32, keys=["image", "id"], include_source=True
    )
    batch = next(iter(loader))
    assert set(batch) == {"image", "id", "source"} and batch["source"].tolist() == [0] * 4 + [1] * 4
    assert source_of(batch["id"].tolist()) == ["a"] * 4 + ["b"] * 4
    with pytest.raises(KeyError, match="nope"):
        next(iter(make(mixer_of(ds_a, ds_b), bs=8, epoch_size=32, keys=["nope"])))
    mixed = DatasetMixer({"a": ds_a, "s": Stream(32, 4)})
    with pytest.raises(ValueError, match="different keys"):
        list(mixed.loader(8, epoch_size=32, batching="stratified", transforms=view_tf(), loader_kwargs=LK))


# ---- heterogeneous sources ----------------------------------------------------------------------------------------


def hetero(ds_a, jpegs, tmp_path, *, stateful=True, **kw):
    records, _ = jpegs
    source = support.cached_source(records, tmp_path / "cache")
    sources = {
        "lance": ds_a,
        "cached": support.jpeg_factory(records, source, 48),
        "stream": Stream(40, 4, id0=3000, stateful=stateful),
    }
    mixer = DatasetMixer(sources, weights={"lance": 2, "cached": 1, "stream": 1})
    kw.setdefault("epoch_size", 64)
    kw.setdefault("keys", ["image"])
    return mixer.loader(8, transforms=view_tf(), loader_kwargs=LK, include_source=True, **kw), source


@pytest.mark.parametrize("mode", MODES)
def test_local_lance_cached_store_and_stream_mix(ds_a, jpegs, tmp_path, mode):
    loader, source = hetero(ds_a, jpegs, tmp_path, batching=mode, seed=4)
    batches = list(loader)
    assert len(batches) == 8
    rows = Counter()
    for b in batches:
        assert b["image"].shape[1:] == (3, 16, 16) and b["image"].dtype == torch.float32
        if mode == "per_source":
            rows[b["source"]] += len(b["image"])
        else:
            rows.update(loader.names[i] for i in b["source"].tolist())
    assert sum(rows.values()) == 64 and set(rows) == {"lance", "cached", "stream"}
    if mode != "random":
        assert rows == {"lance": 32, "cached": 16, "stream": 16}
    assert isinstance(loader.children[1].obj.source, type(source)) and source.stats().misses > 0
    stream_ids = [int(v) for b in batches for v in b["image"][:, 0, 0, 0].tolist() if v >= 3000 and v < 3100]
    assert len(stream_ids) == len(set(stream_ids))


def test_a_stream_without_state_replays_to_resume(ds_a, jpegs, tmp_path):
    loader, _ = hetero(ds_a, jpegs, tmp_path, stateful=False, batching="stratified")
    full = list(loader)
    assert loader.explain().sources[2].state == "replay"
    first, _ = hetero(ds_a, jpegs, tmp_path, stateful=False, batching="stratified")
    head = take(first, 3)
    state = first.state_dict()
    assert state["sources"]["stream"]["state"] is None and state["sources"]["stream"]["skip"] > 0
    second, _ = hetero(ds_a, jpegs, tmp_path, stateful=False, batching="stratified")
    second.load_state_dict(state)
    assert_same(head + list(second), full)


# ---- resume: same layout, bit for bit ------------------------------------------------------------------------------


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("k", [1, 3, 6])
def test_resume_is_bit_exact(ds_a, jpegs, tmp_path, mode, k):
    full, _ = hetero(ds_a, jpegs, tmp_path, batching=mode, seed=9)
    want = list(full)
    first, _ = hetero(ds_a, jpegs, tmp_path, batching=mode, seed=9)
    head = take(first, k)
    state = pickle.loads(pickle.dumps(json.loads(json.dumps(first.state_dict()))))
    assert state["samples_consumed"] == 8 * k and not state["complete"]
    second, _ = hetero(ds_a, jpegs, tmp_path, batching=mode, seed=9)
    second.load_state_dict(state)
    assert len(second) == 8 - k
    assert_same(head + list(second), want)


@pytest.mark.parametrize("mode", MODES)
def test_lance_resume_changes_nothing_across_workers(ds_a, ds_b, mode):
    def build(**kw):
        return make(mixer_of(ds_a, ds_b), bs=8, batching=mode, epoch_size=96, seed=3, loader_kwargs={**LK, **kw})

    want = list(build())
    first = build()
    head = take(first, 5)
    second = build(workers=2)
    second.load_state_dict(first.state_dict())
    try:
        assert_same(head + list(second), want)
    finally:
        second.close()


def test_resume_then_the_next_epoch_follows(ds_a, ds_b):
    def build():
        return make(mixer_of(ds_a, ds_b), bs=8, batching="stratified", epoch_size=64, seed=1)

    ref = build()
    ref.set_epoch(1)
    epoch1 = list(ref)
    first = build()
    head = take(first, 3)
    second = build()
    second.load_state_dict(first.state_dict())
    rest = list(second)
    assert len(head) + len(rest) == 8 and second.state_dict()["complete"]
    assert_same(list(second), epoch1)
    assert second.epoch == 1


def test_set_epoch_keeps_a_loaded_state_and_other_epochs_start_over(ds_a, ds_b):
    build = lambda: make(mixer_of(ds_a, ds_b), bs=8, batching="stratified", epoch_size=64)  # noqa: E731
    first = build()
    take(first, 3)
    second = build()
    second.load_state_dict(first.state_dict())
    second.set_epoch(0)
    assert len(second) == 5
    second.set_epoch(2)
    assert len(second) == 8 and ids(list(second)) != ids(list(build()))


def test_replaying_an_iteration_starts_the_epoch_over(ds_a, ds_b):
    loader = make(mixer_of(ds_a, ds_b), bs=8, batching="random", epoch_size=64)
    assert_same(list(loader), list(loader))


def test_state_mismatches_are_refused(ds_a, ds_b, tmp_path):
    base = make(mixer_of(ds_a, ds_b), bs=8, batching="stratified", epoch_size=64, seed=1)
    take(base, 2)
    state = base.state_dict()

    def build(**kw):
        kw = {"bs": 8, "batching": "stratified", "epoch_size": 64, "seed": 1, **kw}
        return make(kw.pop("mixer", None) or mixer_of(ds_a, ds_b), **kw)

    with pytest.raises(ValueError, match="seed"):
        build(seed=2).load_state_dict(state)
    with pytest.raises(ValueError, match="batching"):
        build(batching="random").load_state_dict(state)
    with pytest.raises(ValueError, match="epoch_size"):
        build(epoch_size=96).load_state_dict(state)
    with pytest.raises(ValueError, match="quotas"):
        build(mixer=mixer_of(ds_a, ds_b, weights={"a": 3, "b": 1})).load_state_dict(state)
    other = DatasetMixer({"a": ds_a, "z": ds_b})
    with pytest.raises(ValueError, match="sources"):
        make(other, bs=8, batching="stratified", epoch_size=64, seed=1).load_state_dict(state)
    with pytest.raises(ValueError, match="version"):
        build().load_state_dict({**state, "version": 99})
    with pytest.raises(ValueError, match="missing"):
        build().load_state_dict({k: v for k, v in state.items() if k != "segment"})
    with pytest.raises(TypeError):
        build().load_state_dict([1])  # type: ignore[arg-type]


# ---- elastic resume across world sizes ------------------------------------------------------------------------------


def positions(state):
    """What every rank agrees on: rows consumed per source and where each child stands."""
    return {
        n: (s["consumed"], s["state"]["epoch"], s["state"]["samples_consumed"]) for n, s in state["sources"].items()
    }


def rank_loaders(ds_a, ds_b, mode, world, *, seed=7, epoch_size=96, bs=4):
    return [
        make(
            mixer_of(ds_a, ds_b, weights={"a": 2, "b": 1}),
            bs=bs,
            batching=mode,
            epoch_size=epoch_size,
            rank=r,
            world_size=world,
            seed=seed,
        )
        for r in range(world)
    ]


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("before, after, steps", [(2, 4, 6), (4, 2, 3), (1, 3, 4), (3, 1, 4), (2, 2, 5)])
def test_elastic_resume_consumes_each_row_exactly_once(ds_a, ds_b, mode, before, after, steps):
    first = rank_loaders(ds_a, ds_b, mode, before)
    seen = []
    for ld in first:
        seen += ids(take(ld, steps))
    states = [ld.state_dict() for ld in first]
    assert all(positions(s) == positions(states[0]) for s in states)
    state = states[0]
    assert state["samples_consumed"] == steps * 4 * before

    second = rank_loaders(ds_a, ds_b, mode, after)
    for ld in second:
        ld.load_state_dict(json.loads(json.dumps(state)))
        seen += ids(list(ld))
    end = second[0].state_dict()
    assert end["complete"] and all(positions(ld.state_dict()) == positions(end) for ld in second)

    consumed = {n: s["consumed"] for n, s in end["sources"].items()}
    assert sum(consumed.values()) == end["samples_consumed"] == len(seen)
    assert len(seen) == len(set(seen)), "a row was read twice"
    for name, n, id0 in (("a", 128, 0), ("b", 96, 1000)):
        got = sorted(i for i in seen if (i >= 1000) == (name == "b"))
        assert len(got) == consumed[name]
        want = sorted(int(i) + id0 for i in child_order(n, 7, name)[: consumed[name]])
        assert got == want, f"source {name}: not the first {consumed[name]} rows of its epoch order"
    rows_left_out = 96 - len(seen)
    assert 0 <= rows_left_out < 4 * after
    if mode == "stratified":
        assert abs(consumed["a"] - 2 * consumed["b"]) <= 2 * after


@pytest.mark.parametrize("mode", MODES)
def test_elastic_resume_reproduces_the_uninterrupted_run_of_the_new_layout_tail(ds_a, ds_b, mode):
    first = rank_loaders(ds_a, ds_b, mode, 2)[0]
    take(first, 4)
    state = first.state_dict()
    resumed = rank_loaders(ds_a, ds_b, mode, 4)
    for ld in resumed:
        ld.load_state_dict(state)
    again = rank_loaders(ds_a, ds_b, mode, 4)
    for ld in again:
        ld.load_state_dict(state)
    for a, b in zip(resumed, again):
        assert_same(list(a), list(b))


def test_resume_twice_across_layout_changes(ds_a, ds_b):
    seen = []
    state = None
    for world, steps in ((2, 2), (4, 1), (1, 3)):
        loaders = rank_loaders(ds_a, ds_b, "stratified", world, epoch_size=96)
        for ld in loaders:
            if state is not None:
                ld.load_state_dict(state)
            seen += ids(take(ld, steps))
        state = loaders[0].state_dict()
    assert len(seen) == len(set(seen)) == 4 * (2 * 2 + 4 * 1 + 1 * 3) == 44
    assert state["samples_consumed"] == 44


# ---- explain --------------------------------------------------------------------------------------------------------


def test_explain_names_every_source(ds_a, ds_b):
    loader = make(mixer_of(ds_a, ds_b, weights={"a": 3, "b": 1}), bs=8, batching="stratified", epoch_size=128)
    report = loader.explain()
    text = str(report)
    assert "batching='stratified'" in text and "128 rows = 16 step(s)" in text
    assert "75.0%" in text and "25.0%" in text and "rows/epoch" in text
    assert "source 'a'" in text and "source 'b'" in text and "analyze (" not in text
    assert [s.name for s in report.sources] == ["a", "b"] and report.sources[0].quota == 96
    assert report.preview[0] == (6, 2)
    list(loader)
    after = str(loader.explain())
    assert "drawn so far (16 step(s)" in after and "a 96 (75.0%)" in after and "waited" in after


def test_explain_analyze_reports_every_source(ds_a, jpegs, tmp_path):
    loader, source = hetero(ds_a, jpegs, tmp_path, batching="random")
    next(iter(loader))
    text = str(loader.explain(analyze=True, batches=2))
    for name in ("lance", "cached", "stream"):
        assert f"source '{name}'" in text
    assert text.count("analyze (2 batch(es)") == 2
    assert "timings (ms)" in text and "bytes_read=" in text
    assert "cache (" in text, "the cached source's analyze lines are in the mixer report"
    assert "Stream(n=40, batch=4)" in text
    report = loader.explain(analyze=True)
    assert report.sources[0].report.analyze is not None and report.sources[2].report is None


def test_close_and_context_manager(ds_a, ds_b):
    with make(mixer_of(ds_a, ds_b), bs=8, epoch_size=64, loader_kwargs={**LK, "workers": 2}) as loader:
        assert len(take(loader, 2)) == 2
    assert all(c.it is None for c in loader.children)
    assert isinstance(loader, MixedLoader)
