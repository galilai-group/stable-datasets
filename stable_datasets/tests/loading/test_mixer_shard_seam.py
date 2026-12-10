"""``DatasetMixer`` over real ``stream_shards`` streams (``.tar`` and Parquet) next to a Lance dataset and a cached
packed-JPEG ``PlanLoader``. Every source keeps its own label range, so a batch says where each row came from."""

# ruff: noqa: E402  (the imports follow the importorskip checks)

from __future__ import annotations

import pickle
from collections import Counter

import numpy as np
import pytest


pytest.importorskip("numba")
pytest.importorskip("pyarrow")
pytest.importorskip("lance")
torch = pytest.importorskip("torch")

from stable_datasets import DatasetMixer, stream_shards
from stable_datasets.core.schema import Features, Image, Value
from stable_datasets.loading.mixing import MixedLoader
from stable_datasets.tests import _shards as shards
from stable_datasets.tests.loading import _mixer_support as support
from stable_datasets.tests.loading._mixer_support import assert_same, take, view_tf
from stable_datasets.tests.loading.test_cuda_stages import _jpeg_planner
from stable_datasets.tests.loading.test_plan_loader_unified import _make_lance_dataset


MODES = ["random", "stratified", "per_source"]
LK = {"warn_fusion_breaks": False}
TAR0, PQ0, LANCE0 = 1000, 2000, 3000
TAR_N, PQ_N, LANCE_N, JPEG_N = 36, 36, 48, 48
SIZES = {"tar": (TAR0, TAR_N), "parquet": (PQ0, PQ_N), "lance": (LANCE0, LANCE_N)}


def _source_of(label: int) -> str:
    for name, (lo, n) in SIZES.items():
        if lo <= label < lo + n:
            return name
    raise AssertionError(f"label {label} belongs to no source")


@pytest.fixture(scope="module")
def tar_dir(tmp_path_factory):
    root = tmp_path_factory.mktemp("seam_tar")
    for s in range(4):
        ids = range(TAR0 + s * 9, TAR0 + (s + 1) * 9)
        (root / f"train-{s:03d}.tar").write_bytes(shards.tar_bytes(ids))
    return root


@pytest.fixture(scope="module")
def parquet_dir(tmp_path_factory):
    root = tmp_path_factory.mktemp("seam_parquet")
    for s in range(3):
        ids = range(PQ0 + s * 12, PQ0 + (s + 1) * 12)
        (root / f"train-{s:03d}.parquet").write_bytes(shards.parquet_bytes(ids, row_group_size=4))
    return root


@pytest.fixture(scope="module")
def lance_ds(tmp_path_factory):
    rng = np.random.default_rng(5)
    features = Features({"image": Image(encode_format="PNG"), "label": Value("int64")})
    rows = [
        {"image": rng.integers(0, 256, (support.SIZE, support.SIZE, 3), dtype=np.uint8), "label": LANCE0 + i}
        for i in range(LANCE_N)
    ]
    return _make_lance_dataset(tmp_path_factory.mktemp("seam_lance"), features, rows)


@pytest.fixture(scope="module")
def jpegs(tmp_path_factory):
    return _jpeg_planner(tmp_path_factory.mktemp("seam_jpegs"), n=JPEG_N, size=32)


def tar_stream(tar_dir, batch=6, **kw):
    kw.setdefault("transforms", view_tf())
    kw.setdefault("warn_fusion_breaks", False)
    return stream_shards(str(tar_dir / "*.tar"), batch, fields={"image": "png", "label": "cls"}, **kw)


def parquet_stream(parquet_dir, batch=6, **kw):
    kw.setdefault("transforms", view_tf())
    kw.setdefault("warn_fusion_breaks", False)
    return stream_shards(str(parquet_dir / "*.parquet"), batch, columns=["image", "label"], **kw)


def mixed(tar_dir, parquet_dir, lance_ds, *, weights=None, bs=6, **kw):
    """tar and Parquet streams (prebuilt, used as given) next to the Lance dataset (a loader built by the mixer)."""
    mixer = DatasetMixer(
        {"tar": tar_stream(tar_dir), "parquet": parquet_stream(parquet_dir), "lance": lance_ds},
        weights=weights or {"tar": 1, "parquet": 1, "lance": 2},
    )
    kw.setdefault("transforms", {"lance": view_tf()})
    kw.setdefault("loader_kwargs", LK)
    kw.setdefault("keys", ("image", "label"))
    return mixer.loader(bs, **kw)


def labels(batches) -> list[int]:
    return torch.cat([b["label"] for b in batches]).tolist()


@pytest.mark.parametrize("batching", MODES)
def test_batching_modes_mix_tar_parquet_and_lance_rows(tar_dir, parquet_dir, lance_ds, batching):
    loader = mixed(tar_dir, parquet_dir, lance_ds, batching=batching, epoch_size=96, include_source=True)
    assert isinstance(loader, MixedLoader) and loader.names == ("tar", "parquet", "lance")
    batches = list(loader)
    assert sum(len(b["label"]) for b in batches) == 96
    per_source = Counter(_source_of(i) for i in labels(batches))
    assert set(per_source) == {"tar", "parquet", "lance"}, "rows of every source reach the mixed batches"
    if batching != "random":
        assert dict(per_source) == {"tar": 24, "parquet": 24, "lance": 48}, "each source supplies exactly its quota"
    for b in batches:
        assert b["image"].shape == (len(b["label"]), 3, support.OUT, support.OUT) and b["image"].dtype == torch.float32
        row_sources = [_source_of(i) for i in b["label"].tolist()]
        if batching == "per_source":
            assert len(set(row_sources)) == 1 and b["source"] == row_sources[0], "a batch is whole from one source"
        else:
            assert [loader.names[int(i)] for i in b["source"]] == row_sources
    if batching == "stratified":
        ideal = {"tar": 1.5, "parquet": 1.5, "lance": 3.0}
        for b in batches:
            mix = Counter(_source_of(i) for i in b["label"].tolist())
            assert all(abs(mix[n] - ideal[n]) < 1 for n in ideal), f"every stratified batch holds the mix: {mix}"


def test_every_row_of_every_source_is_read_exactly_once_per_epoch(tar_dir, parquet_dir, lance_ds):
    counts = {"tar": TAR_N, "parquet": PQ_N, "lance": LANCE_N}
    mixer = DatasetMixer(
        {"tar": tar_stream(tar_dir), "parquet": parquet_stream(parquet_dir), "lance": lance_ds}, counts=counts
    )
    for batching in ("stratified", "per_source"):  # random draws a source's rows per step: its quota is an average
        loader = mixer.loader(
            6, batching=batching, loader_kwargs=LK, keys=("image", "label"), transforms={"lance": view_tf()}
        )  # fmt: skip
        seen = labels(list(loader))
        for name, (lo, n) in SIZES.items():
            assert sorted(i for i in seen if _source_of(i) == name) == list(range(lo, lo + n)), f"{batching}: {name}"


def test_streams_built_by_a_factory_follow_the_mixers_seed_epoch_and_rank(tar_dir, lance_ds):
    def tar_factory(batch_size, *, rank, world_size, seed, shuffle, drop_last, device, transforms=None, **_):
        return tar_stream(
            tar_dir, batch_size, shuffle="windowed" if shuffle else False, seed=seed, rank=rank, world_size=world_size,
            drop_last=drop_last, device=device, transforms=transforms or view_tf(),
        )  # fmt: skip

    def make(world_size=1, rank=0):
        mixer = DatasetMixer({"tar": tar_factory, "lance": lance_ds}, weights={"tar": 1, "lance": 1})
        return mixer.loader(
            8, epoch_size=64, batching="random", seed=3, rank=rank, world_size=world_size, loader_kwargs=LK,
            keys=("image", "label"), transforms={"lance": view_tf(), "tar": view_tf()},
        )  # fmt: skip

    a, b = labels(list(make())), labels(list(make()))
    assert a == b and len(a) == 64, "the same seed gives the same epoch"
    assert {_source_of(i) for i in a} == {"tar", "lance"}
    loader = make()
    loader.set_epoch(1)
    assert labels(list(loader)) != a, "another epoch is another mix"
    r0, r1 = labels(list(make(2, 0))), labels(list(make(2, 1)))
    assert len(r0) == len(r1) == 32 and not (set(r0) & set(r1)), "ranks read disjoint rows"


def test_a_cached_loader_mixes_with_real_streams_and_explain_analyzes_every_source(
    tar_dir, parquet_dir, lance_ds, jpegs, tmp_path
):
    records, _ = jpegs
    cache = support.cached_source(records, tmp_path / "cache")
    mixer = DatasetMixer(
        {
            "tar": tar_stream(tar_dir),
            "parquet": parquet_stream(parquet_dir),
            "jpegs": support.jpeg_factory(records, cache, JPEG_N),
        },
        weights={"tar": 1, "parquet": 1, "jpegs": 2},
    )
    loader = mixer.loader(
        6, epoch_size=96, batching="random", seed=1, loader_kwargs=LK, keys=("image",),
        transforms={"jpegs": view_tf()},
    )  # fmt: skip
    assert len(list(loader)) == 16 and cache.stats().misses > 0
    text = str(loader.explain(analyze=True, batches=1))
    assert "cache (" in text and "source 'jpegs'" in text

    loader = mixed(tar_dir, parquet_dir, lance_ds, batching="random", epoch_size=96)
    assert "analyze (" not in str(loader.explain())
    next(iter(loader))
    report = loader.explain(analyze=True, batches=2)
    tar, parquet, lance = (s.report for s in report.sources)
    assert tar.mode == "shard-stream" and "tar shards" in tar.backend
    assert parquet.mode == "shard-stream" and "parquet shards" in parquet.backend
    assert lance.mode != "shard-stream"
    assert tar.analyze.batches == parquet.analyze.batches == 2
    assert report.sources[0].state == "own state_dict" and report.sources[2].state == "PlanLoader positions"


@pytest.mark.parametrize("batching", ["random", "per_source"])
def test_resume_is_exact_across_streams_and_a_lance_loader(tar_dir, parquet_dir, lance_ds, batching):
    kw = {"batching": batching, "epoch_size": 96, "seed": 4}
    want = list(mixed(tar_dir, parquet_dir, lance_ds, **kw))

    first = mixed(tar_dir, parquet_dir, lance_ds, **kw)
    head = take(first, 5)
    state = first.state_dict()
    assert set(state["sources"]) == {"tar", "parquet", "lance"} and state["samples_consumed"] == 30
    assert all(entry["state"] is not None for entry in state["sources"].values())

    resumed = mixed(tar_dir, parquet_dir, lance_ds, **kw)
    resumed.load_state_dict(pickle.loads(pickle.dumps(state)))
    assert_same(head + list(resumed), want)


def test_analyzing_the_streams_mid_epoch_does_not_move_the_epoch(tar_dir, parquet_dir, lance_ds):
    kw = {"batching": "stratified", "epoch_size": 96, "seed": 9}
    want = list(mixed(tar_dir, parquet_dir, lance_ds, **kw))
    loader = mixed(tar_dir, parquet_dir, lance_ds, **kw)
    it = iter(loader)
    head = [next(it) for _ in range(3)]
    loader.explain(analyze=True, batches=2)
    assert_same(head + list(it), want)


def test_resume_into_the_next_epoch_after_a_full_pass(tar_dir, parquet_dir, lance_ds):
    kw = {"batching": "stratified", "epoch_size": 96, "seed": 6}
    loader = mixed(tar_dir, parquet_dir, lance_ds, **kw)
    first_epoch = list(loader)
    loader.set_epoch(1)
    want = list(loader)
    assert labels(want) != labels(first_epoch)

    other = mixed(tar_dir, parquet_dir, lance_ds, **kw)
    other.set_epoch(1)
    head = take(other, 4)
    resumed = mixed(tar_dir, parquet_dir, lance_ds, **kw)
    resumed.load_state_dict(other.state_dict())
    assert_same(head + list(resumed), want)


@pytest.mark.parametrize("batching, explicit_epoch", [("random", True), ("per_source", False)])
def test_resume_after_a_stream_wrapped_does_not_replay_a_stale_position_next_epoch(
    tar_dir, parquet_dir, batching, explicit_epoch
):
    """A tar stream whose quota exceeds its 36 rows wraps inside the epoch; a state saved after the wrap and loaded
    into a fresh loader must not leak the loaded mid-epoch position into the epoch after it."""

    def make():
        mixer = DatasetMixer(
            {"tar": tar_stream(tar_dir), "parquet": parquet_stream(parquet_dir)}, weights={"tar": 3, "parquet": 1}
        )
        return mixer.loader(
            6, batching=batching, epoch_size=96, seed=4, loader_kwargs=LK, keys=("image", "label")
        )  # fmt: skip

    ref = make()
    want0 = list(ref)
    ref.set_epoch(1)
    want1 = list(ref)
    assert len(want0) == 16

    first = make()
    head = take(first, 14)
    resumed = make()
    resumed.load_state_dict(first.state_dict())
    assert_same(head + list(resumed), want0)
    if explicit_epoch:
        resumed.set_epoch(1)
    assert_same(list(resumed), want1)  # without set_epoch, a loaded state advances to the next epoch by itself
