"""The cost-model simulator and ``auto_tune``: the report, the ranking against real measured stores, and the cache keys
of tuned variants."""

# ruff: noqa: E402  (the imports follow the importorskip checks)

from __future__ import annotations

import itertools

import numpy as np
import pytest


pytest.importorskip("numba")
pytest.importorskip("torch")

import stable_datasets.transforms as T
from stable_datasets.core.cache import cache_fingerprint
from stable_datasets.core.schema import DatasetInfo, DatasetSource, Features, Image, Value, Version, Volume
from stable_datasets.core.splits import Split, SplitGenerator
from stable_datasets.core.utils import BaseDatasetBuilder
from stable_datasets.loading.tuning import (
    PROFILES,
    SizeModel,
    StorageProfile,
    TuningReport,
    auto_tune,
    candidates,
    derive,
    layout_key,
    score_planner,
)
from stable_datasets.storage import ResizedImageStorage, TileStorage, VideoStorage, VolumeStorage
from stable_datasets.tests.loading.tuning import _stores


LOCAL = StorageProfile("local", bandwidth=3e9, latency=5e-6)
CROP = T.Compose(T.RandomCrop((40, 40, 40)))


# -- the report -------------------------------------------------------------------------------------------------------


def test_report_structure_and_text():
    report = auto_tune(
        T.Compose(T.RandomCrop((128, 128, 128)), T.Normalize(mean=0.0, std=1.0)),
        storage="s3",
        shapes=(256, 256, 256),
        num_samples=1000,
        batch_size=4,
    )
    assert isinstance(report, TuningReport)
    assert report.profile is PROFILES["s3"] and report.workload.modality == "volume"
    assert report.derived.storage == VolumeStorage(chunk=128)
    secs = [s.seconds_per_batch for s in report.scores]
    assert secs == sorted(secs) and report.fastest is report.scores[0]
    assert report.derived_score.storage == report.derived.storage
    assert report.best in report.scores and report.storage == report.best.storage
    assert report.cache_key == layout_key(report.storage)
    best = report.best
    assert best.network_bytes_per_epoch > 0 and best.network_bytes_per_epoch == pytest.approx(
        best.bytes_per_batch * report.workload.epoch_of(best.storage) / report.workload.batch_size
    )
    assert 0 < best.ttfb_s and best.ttfb_s >= 2 * report.profile.latency
    assert 0 < report.min_cache_bytes <= best.stored_bytes
    assert best.seconds_per_batch == pytest.approx(best.io_s + best.latency_s + best.decode_s)
    text = str(report)
    for part in (
        "time to first batch",
        "network bytes / epoch",
        "minimum cache",
        "candidates",
        "VolumeStorage(chunk=128)",
    ):
        assert part in text


def test_only_network_storage_counts_network_bytes():
    pipe = T.Compose(T.RandomCrop((64, 64, 64)))
    kw = {"shapes": (192, 192, 192), "num_samples": 100, "batch_size": 4}
    local = auto_tune(pipe, "nvme", **kw)
    nfs = auto_tune(pipe, "nfs", **kw)
    s3 = auto_tune(pipe, "s3", **kw)
    assert local.network_bytes_per_epoch == 0
    assert nfs.network_bytes_per_epoch > 0 and s3.network_bytes_per_epoch > 0


def test_a_slower_store_costs_more_for_the_same_layout():
    pipe = T.Compose(T.RandomCrop((64, 64, 64)))
    kw = {"shapes": (192, 192, 192), "num_samples": 100, "batch_size": 4}

    def at(storage):
        r = auto_tune(pipe, storage, **kw)
        return next(s for s in r.scores if s.storage == VolumeStorage(chunk=32))

    assert at("nvme").seconds_per_batch < at("nfs").seconds_per_batch < at("s3").seconds_per_batch
    assert at("nvme").ttfb_s < at("nfs").ttfb_s < at("s3").ttfb_s


def test_min_cache_is_the_reachable_footprint_scaled_to_the_dataset():
    pipe = T.Compose(T.RandomCrop((32, 32, 32)))
    small = auto_tune(pipe, "nvme", shapes=(192, 192, 192), num_samples=64, batch_size=4)
    big = auto_tune(pipe, "nvme", shapes=(192, 192, 192), num_samples=640, batch_size=4)
    assert big.min_cache_bytes == pytest.approx(10 * small.min_cache_bytes, rel=0.2)
    assert big.best.stored_bytes == pytest.approx(10 * small.best.stored_bytes, rel=0.01)


def test_distant_storage_pays_back_larger_chunks():
    """Latency is what makes small chunks costly: the layout chosen for S3 is never a smaller chunk than for NVMe (on
    S3 the 1 MiB coalescing gap merges neighbouring chunks, so the candidates are within a few percent of each other
    and the derived, larger, chunk stays)."""
    pipe = T.Compose(T.RandomCrop((64, 64, 64)))
    kw = {"shapes": (192, 192, 192), "num_samples": 200, "batch_size": 8}
    nvme = auto_tune(pipe, "nvme", **kw).storage.chunk
    s3 = auto_tune(pipe, "s3", **kw).storage.chunk
    assert s3 >= nvme


def test_auto_tune_covers_every_modality():
    cases = {
        "image": auto_tune(T.Compose(T.RandomResizedCrop(64)), "nvme", shapes=(375, 500), num_samples=500),
        "tiles": auto_tune(T.Compose(T.RandomCrop(224)), "nfs", shapes=(20000, 20000), mpp=0.5, num_samples=20),
        "video": auto_tune(
            T.Compose(T.Resize(112)), "s3", shapes=(240, 256, 342), frames=16, stride=4, num_samples=100
        ),
        "volume": auto_tune(T.Compose(T.RandomCrop((64, 64, 64))), "nvme", shapes=(128, 128, 128), num_samples=50),
    }
    kinds = {"image": ResizedImageStorage, "tiles": TileStorage, "video": VideoStorage, "volume": VolumeStorage}
    for modality, report in cases.items():
        assert report.workload.modality == modality and isinstance(report.storage, kinds[modality])
        assert len(report.scores) >= 3 and all(s.seconds_per_batch > 0 for s in report.scores)
        assert report.best.reads_per_batch > 0 and report.min_cache_bytes > 0
        assert modality in str(report)
    assert cases["tiles"].storage.levels == (1,)
    assert (
        cases["video"].storage.keyint
        == derive(T.Compose(T.Resize(112)), "s3", shapes=(240, 342), frames=16, stride=4).storage.keyint
    )


def test_the_simulator_keeps_the_derived_layout_unless_another_is_clearly_faster():
    report = auto_tune(
        T.Compose(T.RandomCrop((40, 40, 40))), LOCAL, shapes=_stores.VOLUME_SHAPE, num_samples=24, batch_size=8
    )
    gain = report.derived_score.seconds_per_batch / report.fastest.seconds_per_batch - 1
    assert (report.best is report.fastest) == (gain > report.switch)
    assert candidates(report.derived.storage, report.derived.facts.edge)[0] is not None


def test_a_measured_size_model_rescales_the_bytes():
    pipe = T.Compose(T.RandomCrop((40, 40, 40)))
    kw = {"shapes": _stores.VOLUME_SHAPE, "num_samples": 24, "batch_size": 8}
    a = auto_tune(pipe, LOCAL, sizes=SizeModel(itemsize=2, volume_ratio=0.25), **kw)
    b = auto_tune(pipe, LOCAL, sizes=SizeModel(itemsize=2, volume_ratio=0.75), **kw)
    assert b.best.stored_bytes == pytest.approx(3 * a.best.stored_bytes, rel=0.05)


# -- the ranking against real stores ----------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def volume_stores(tmp_path_factory):
    root = tmp_path_factory.mktemp("volumes")
    data = _stores.volumes()
    out = {}
    for chunk in (16, 32, 64, 128):
        ds, size = _stores.volume_store(root, data, chunk)
        loader, run = _stores.measure(ds, CROP, batch_size=8)
        out[chunk] = (size, loader, run)
    return out


def concordant(predicted: dict, measured: dict, margin: float) -> tuple[int, int]:
    """``(agreeing, compared)`` over the pairs whose predicted times differ by more than ``margin``."""
    agree = total = 0
    for a, b in itertools.combinations(predicted, 2):
        lo, hi = sorted((a, b), key=predicted.get)
        if predicted[hi] > margin * predicted[lo]:
            total += 1
            agree += measured[lo] < measured[hi]
    return agree, total


def test_planner_scores_match_the_measured_plans_of_real_volume_stores(volume_stores):
    for chunk, (_, loader, run) in volume_stores.items():
        nbytes, reads, work, _ = score_planner(loader.planner, LOCAL, batch_size=8, batches=3)
        assert nbytes == pytest.approx(run.bytes_read / run.batches, rel=0.3), chunk
        assert reads == pytest.approx(run.read_calls / run.batches, rel=0.3), chunk


def test_simulator_ranks_volume_chunks_like_the_measured_loader(volume_stores):
    raw = len(_stores.volumes()) * np.prod(_stores.VOLUME_SHAPE) * 2
    ratio = volume_stores[32][0] / raw
    report = auto_tune(
        CROP,
        LOCAL,
        shapes=_stores.VOLUME_SHAPE,
        num_samples=24,
        batch_size=8,
        sizes=SizeModel(itemsize=2, volume_ratio=ratio),
    )
    predicted = {s.storage.chunk: s.seconds_per_batch for s in report.scores if s.storage.chunk in volume_stores}
    measured = {c: volume_stores[c][2].total_ms for c in predicted}
    assert set(predicted) == set(volume_stores)
    agree, total = concordant(predicted, measured, margin=1.3)
    assert total >= 3 and agree == total, (predicted, measured)
    best = min(predicted, key=predicted.get)
    assert measured[best] <= 1.3 * min(measured.values()), (predicted, measured)
    synthetic = {s.storage.chunk: s.bytes_per_batch for s in report.scores if s.storage.chunk in volume_stores}
    for chunk, nbytes in synthetic.items():
        assert nbytes == pytest.approx(volume_stores[chunk][2].bytes_read / volume_stores[chunk][2].batches, rel=0.4)


def test_simulator_ranks_image_sizes_like_the_measured_loader(tmp_path):
    pipe = T.Compose(T.RandomResizedCrop(64, scale=(0.3, 1.0)), T.Flip())
    report = auto_tune(pipe, LOCAL, shapes=_stores.IMAGE_SHAPE, num_samples=48, batch_size=16)
    sides = sorted({s.storage.max_side for s in report.scores})
    assert len(sides) >= 3
    data = _stores.images()
    predicted = {s.storage.max_side: s.seconds_per_batch for s in report.scores}
    measured = {}
    for side in sides:
        _, run = _stores.measure(_stores.image_store(tmp_path, data, side), pipe, batch_size=16)
        measured[side] = run.total_ms
    agree, total = concordant(predicted, measured, margin=1.2)
    assert total >= 2 and agree == total, (predicted, measured)
    assert min(predicted, key=predicted.get) == sides[0] and min(measured, key=measured.get) == sides[0]


# -- cache keys -------------------------------------------------------------------------------------------------------

CALLS = {"volumes": 0, "images": 0}


class TunedVolumes(BaseDatasetBuilder):
    VERSION = Version("1.0.0")
    SOURCE = DatasetSource(homepage="https://example.com/v", assets={}, license="CC0", citation="synthetic")

    def _info(self):
        return DatasetInfo(features=Features({"image": Volume("float32"), "id": Value("int64")}))

    def _candidate_splits(self):
        return [Split.TRAIN]

    def _split_generators(self):
        return [SplitGenerator(name=Split.TRAIN, gen_kwargs={})]

    def _iter_examples(self):
        CALLS["volumes"] += 1
        rng = np.random.default_rng(0)
        for i in range(4):
            yield i, {"image": rng.normal(size=(40, 48, 48)).astype(np.float32), "id": i}


class TunedImages(BaseDatasetBuilder):
    VERSION = Version("1.0.0")
    SOURCE = DatasetSource(homepage="https://example.com/i", assets={}, license="CC0", citation="synthetic")

    def _info(self):
        return DatasetInfo(features=Features({"image": Image(), "id": Value("int64")}))

    def _candidate_splits(self):
        return [Split.TRAIN]

    def _split_generators(self):
        return [SplitGenerator(name=Split.TRAIN, gen_kwargs={})]

    def _iter_examples(self):
        CALLS["images"] += 1
        for i, png in enumerate(_stores.images(4)):
            yield i, {"image": png, "id": i}


VARIANTS = [
    (T.Compose(T.RandomCrop((32, 32, 32))), "nvme"),
    (T.Compose(T.RandomCrop((64, 64, 64))), "nvme"),
    (T.Compose(T.RandomCrop((128, 128, 128))), "nvme"),
    (T.Compose(T.RandomCrop((128, 128, 128))), "s3"),
]


def test_tuned_variants_have_distinct_fingerprints():
    features = Features({"image": Volume("float32"), "id": Value("int64")})
    storages = [derive(p, s, shapes=(256, 256, 256)).storage for p, s in VARIANTS]
    assert len({s.chunk for s in storages}) == len(storages)
    names = {
        cache_fingerprint("TunedVolumes", "1.0.0", "default", "train", features=s.apply(features)) for s in storages
    }
    assert len(names) == len(storages)
    again = [derive(p, s, shapes=(256, 256, 256)).storage for p, s in VARIANTS]
    assert again == storages and [layout_key(s) for s in again] == [layout_key(s) for s in storages]


def test_tuned_volume_variants_coexist_in_one_cache_directory(tmp_path):
    CALLS["volumes"] = 0
    cache = tmp_path / "cache"
    dirs = {}
    for pipe, where in VARIANTS:
        storage = derive(pipe, where, shapes=(256, 256, 256)).storage
        ds = TunedVolumes(
            split="train", storage=storage, processed_cache_dir=str(cache), download_dir=str(tmp_path / "dl")
        )
        assert ds.storage == storage and len(ds) == 4
        dirs[storage.chunk] = ds._cache_dir
    assert CALLS["volumes"] == len(VARIANTS)
    assert len(set(dirs.values())) == len(dirs) == len(VARIANTS)
    assert len([p for p in cache.iterdir() if p.is_dir()]) == len(VARIANTS)

    for chunk, path in dirs.items():
        ds = TunedVolumes(
            split="train",
            storage=VolumeStorage(chunk=chunk),
            processed_cache_dir=str(cache),
            download_dir=str(tmp_path / "dl"),
        )
        assert ds._cache_dir == path and ds[0]["image"].shape == (40, 48, 48)
    assert CALLS["volumes"] == len(VARIANTS)
    batch = next(iter(ds.loader(2, transforms=T.Compose(T.RandomCrop((32, 32, 32))), seed=0)))
    assert tuple(batch["image"].shape) == (2, 1, 32, 32, 32)


def test_tuned_image_variants_coexist_in_one_cache_directory(tmp_path):
    CALLS["images"] = 0
    cache = tmp_path / "cache"
    kw = {"processed_cache_dir": str(cache), "download_dir": str(tmp_path / "dl")}
    tuned = [
        auto_tune(T.Compose(T.RandomResizedCrop(side)), "nvme", shapes=(384, 512), num_samples=4).storage
        for side in (64, 112)
    ]
    assert tuned[0].max_side != tuned[1].max_side
    dirs = [TunedImages(split="train", storage=s, **kw)._cache_dir for s in tuned]
    assert dirs[0] != dirs[1] and all(d is not None for d in dirs)
    assert all(".m-" in str(d) for d in dirs)
    assert CALLS["images"] == 2
    again = [TunedImages(split="train", storage=s, **kw)._cache_dir for s in tuned]
    assert again == dirs and CALLS["images"] == 2
    assert [TunedImages(split="train", storage=s, **kw)[0]["image"].size for s in tuned][0] != (512, 384)
