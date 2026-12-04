"""``auto_tune`` + ``CachedSource`` seam: what ``auto_tune`` recommends is what a ``CachedSource`` read through an ``EpochSampler`` needs.

The tuner's minimum cache is sized without reading a byte; here it sizes a real ``CachedSource`` over a real restart-JPEG
pack, and a windowed epoch order then runs two epochs over it: the second must read nothing from upstream and evict
nothing. ``stable_datasets.auto_tune`` is the same function as ``stable_datasets.loading.tuning.auto_tune``."""

# ruff: noqa: E402  (the imports follow the importorskip checks)

from __future__ import annotations

import numpy as np
import pytest


pytest.importorskip("numba")
torch = pytest.importorskip("torch")

import stable_datasets
import stable_datasets.transforms as T
from stable_datasets.codecs import RestartJpeg
from stable_datasets.loading import EpochSampler, PlanLoader, Planner
from stable_datasets.loading.locality import layout_from_records, resolve_shuffle
from stable_datasets.loading.tuning import SizeModel, auto_tune
from stable_datasets.storage.sources import CachedSource, LocalSource
from stable_datasets.tests.loading.test_cuda_stages import _jpeg_planner


N = 48
SIZE = 32
BLOCK = 4096
BATCH = 4


def _pipeline():
    return T.Compose(T.CenterCrop(SIZE), T.Normalize())  # the whole 32x32 image: every byte of a record is read


@pytest.fixture(scope="module")
def pack(tmp_path_factory):
    records, local = _jpeg_planner(tmp_path_factory.mktemp("tuned_cached_jpegs"), n=N, size=SIZE)
    return records, local


def _sizes(records) -> SizeModel:
    """A size model measured on the pack: bytes per pixel of its restart JPEGs."""
    stored = sum(len(np.fromfile(f, np.uint8)) for f in records.files)
    return SizeModel(jpeg_bpp=stored / (N * SIZE * SIZE))


def _loader(records, source, *, shuffle):
    sampler = EpochSampler(
        N,
        shuffle=shuffle,
        seed=21,
        shards=layout_from_records(records, np.arange(N), 4 * BLOCK) if shuffle == "windowed" else None,
    )
    planner = Planner(RestartJpeg(), records, _pipeline(), sampler=sampler)
    return PlanLoader(planner, source, BATCH, seed=21, warn_fusion_breaks=False)


def test_auto_tune_is_a_lazy_top_level_export():
    assert "auto_tune" in stable_datasets.__all__
    assert stable_datasets.auto_tune is auto_tune
    with pytest.raises(AttributeError):
        stable_datasets.not_an_export  # noqa: B018


def test_the_tuned_minimum_cache_holds_the_pack_so_the_second_epoch_never_leaves_the_node(pack, tmp_path):
    records, local = pack
    report = stable_datasets.auto_tune(
        _pipeline(), storage="s3", shapes=(SIZE, SIZE), num_samples=N, batch_size=BATCH, sizes=_sizes(records)
    )
    assert report.profile.name == "s3"
    stored = sum(len(np.fromfile(f, np.uint8)) for f in records.files)
    assert stored <= report.min_cache_bytes <= 2 * stored, "the minimum cache covers the pack, without wild slack"

    limit = int(-(-report.min_cache_bytes // BLOCK) * BLOCK)  # the recommendation, rounded up to whole blocks
    source = CachedSource(LocalSource(records.files), str(tmp_path / "cache"), cache_limit=limit, block_size=BLOCK)
    want = list(_loader(records, local, shuffle="windowed"))
    loader = _loader(records, source, shuffle="windowed")
    first = list(loader)
    assert source.wait_prefetch(60)
    for a, b in zip(first, want):
        assert torch.equal(a["record"], b["record"]) and torch.equal(a["image"], b["image"])
    before = source.stats()
    assert before.misses > 0

    loader.set_epoch(1)
    second = list(loader)
    assert source.wait_prefetch(60)
    delta = source.stats() - before
    assert sorted(torch.cat([b["record"] for b in second]).tolist()) == list(range(N))
    assert delta.misses == 0 and delta.upstream_bytes == 0 and delta.hit_ratio == 1.0
    assert delta.evictions == 0, "the tuned minimum cache is enough to keep every block"


def test_shuffle_auto_follows_the_tuned_cache_size(pack, tmp_path):
    records, local = pack
    stored = sum(len(np.fromfile(f, np.uint8)) for f in records.files)
    report = auto_tune(
        _pipeline(), storage="s3", shapes=(SIZE, SIZE), num_samples=N, batch_size=BATCH, sizes=_sizes(records)
    )
    fits = int(-(-report.min_cache_bytes // BLOCK) * BLOCK)

    def cached(limit, name):
        return CachedSource(LocalSource(records.files), str(tmp_path / name), cache_limit=limit, block_size=BLOCK)

    roomy, tight = cached(fits, "roomy"), cached(int(stored // 2 // BLOCK * BLOCK), "tight")
    assert resolve_shuffle("auto", source=roomy, dataset_bytes=stored) == "uniform"
    assert resolve_shuffle("auto", source=tight, dataset_bytes=stored) == "windowed"

    for source in (roomy, tight):
        order = resolve_shuffle("auto", source=source, dataset_bytes=stored)
        got = list(_loader(records, source, shuffle=order))
        want = list(_loader(records, local, shuffle=order))
        assert len(got) == len(want) == N // BATCH
        for a, b in zip(got, want):
            assert torch.equal(a["record"], b["record"]) and torch.equal(a["image"], b["image"])
