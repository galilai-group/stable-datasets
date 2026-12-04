"""``PlanLoader`` over an ``ObjectSource``: the batches are bit-identical to the ones ``LocalSource`` gives (including
selective MCU decode of restart-coded JPEGs), the next batches' reads are prefetched from the same seeds, and
``explain(analyze=True)`` reports what the network was asked for."""

# ruff: noqa: E402  (the imports follow the importorskip checks)

from __future__ import annotations

import time

import pytest


pytest.importorskip("numba")
torch = pytest.importorskip("torch")
obstore = pytest.importorskip("obstore")
from obstore.store import LocalStore, MemoryStore

import stable_datasets.transforms as T
from stable_datasets.codecs import RestartJpeg
from stable_datasets.loading import EpochSampler, PlanLoader, Planner
from stable_datasets.storage.sources import LocalSource, ObjectSource
from stable_datasets.tests.kernels.test_fast_equivalence import build_heterogeneous_jpeg_store


CHAINS = {
    "random_crop": lambda: T.Compose(T.RandomCrop(16), T.Normalize()),
    "rrc_flip": lambda: T.Compose(T.RandomResizedCrop(24, scale=(0.2, 0.6)), T.Flip(p=0.5), T.Normalize()),
    "center_crop": lambda: T.Compose(T.CenterCrop(32), T.Normalize()),
}


@pytest.fixture(scope="module")
def jpegs(tmp_path_factory):
    records, local = build_heterogeneous_jpeg_store(tmp_path_factory.mktemp("remote_jpegs"))
    return records, local, records.files[0]


@pytest.fixture(params=["memory", "local"])
def remote(request, jpegs, tmp_path):
    """An ObjectSource factory over the store's one pack, served from a MemoryStore or a LocalStore."""
    records, _, path = jpegs
    with open(path, "rb") as f:
        data = f.read()
    if request.param == "local":
        (tmp_path / "pack.bin").write_bytes(data)
        store = LocalStore(str(tmp_path))
    else:
        store = MemoryStore()
        obstore.put(store, "pack.bin", data)
    return lambda **kw: ObjectSource(["pack.bin"], store, **kw)


def loader(records, source, chain, *, batch_size=4, batches=6, seed=3, **kw):
    planner = Planner(RestartJpeg(), records, CHAINS[chain](), gap=0)
    return PlanLoader(planner, source, batch_size, seed=seed, batches=batches, warn_fusion_breaks=False, **kw)


def assert_same(a, b):
    assert len(a) == len(b) > 0
    for x, y in zip(a, b):
        assert x.keys() == y.keys()
        for k in x:
            if isinstance(x[k], torch.Tensor):
                assert torch.equal(x[k], y[k]), k
            else:
                assert x[k] == y[k], k


@pytest.mark.parametrize("chain", CHAINS)
@pytest.mark.parametrize("reference", [False, True])
def test_batches_are_bitwise_identical_to_localsource(jpegs, remote, chain, reference):
    records, local, _ = jpegs
    want = list(loader(records, local, chain, reference=reference))
    got = list(loader(records, remote(coalesce_gap=64, max_merged_size=4096), chain, reference=reference))
    assert_same(got, want)


def test_a_wide_coalesce_gap_changes_requests_not_pixels(jpegs, remote):
    records, local, _ = jpegs
    want = list(loader(records, local, "random_crop", batches=4))
    for gap in (0, 1, 500, 1 << 20):
        assert_same(list(loader(records, remote(coalesce_gap=gap), "random_crop", batches=4)), want)


def test_epoch_sampler_batches_match_localsource(jpegs, remote):
    records, local, _ = jpegs
    sampler = EpochSampler(len(records), shuffle=True, seed=9)

    def run(source):
        planner = Planner(RestartJpeg(), records, CHAINS["rrc_flip"](), sampler=sampler)
        return list(PlanLoader(planner, source, 2, seed=9, warn_fusion_breaks=False))

    assert_same(run(remote()), run(local))


def test_workers_with_spawned_processes_read_the_same_batches(jpegs, tmp_path):
    records, local, path = jpegs
    with open(path, "rb") as f:
        (tmp_path / "pack.bin").write_bytes(f.read())
    source = ObjectSource(["pack.bin"], LocalStore(str(tmp_path)), prefetch_batches=2)
    want = list(loader(records, local, "random_crop", batches=8))
    got = list(loader(records, source, "random_crop", batches=8, workers=2))
    assert_same(got, want)


# ---- partial reads, wasted bytes, explain ---------------------------------------------------------------------


def test_a_crop_fetches_only_its_mcu_units(jpegs, remote):
    records, _, _ = jpegs
    source = remote(coalesce_gap=0)
    report = loader(records, source, "random_crop", batch_size=6).explain(analyze=True, batches=2)
    a = report.analyze
    assert a.remote is not None
    assert a.remote.fetched_bytes == a.remote.useful_bytes == a.bytes_read  # gap 0: not one byte nobody asked for
    assert a.remote.wasted_ratio == 0 and a.remote.requests == a.read_calls > 0
    assert a.remote.fetched_bytes < 0.5 * a.full_record_bytes, "a 16x16 crop must not read whole images"
    assert a.remote.requests_per_sec > 0


def test_explain_analyze_reports_the_remote_metrics(jpegs, remote):
    records, _, _ = jpegs
    source = remote(coalesce_gap=1 << 20)
    lo = loader(records, source, "random_crop", batch_size=6)
    static = str(lo.explain())
    assert "source: ObjectSource(1 object(s)" in static and "remote (" not in static
    report = lo.explain(analyze=True, batches=2)
    text = str(report)
    assert "remote (2 batch(es)): requests=" in text and "wasted=" in text and "useful=" in text
    a = report.analyze
    assert a.remote.requests <= a.read_calls and a.remote.useful_bytes == a.bytes_read
    assert a.remote.fetched_bytes >= a.remote.useful_bytes
    assert a.remote.wasted_ratio == pytest.approx(1 - a.remote.useful_bytes / a.remote.fetched_bytes)
    assert report.source == source.describe()
    again = lo.explain(analyze=True, batches=1).analyze.remote
    assert again.requests > 0 and again.requests < a.remote.requests * 2, "each analyze reports its own batches"


def test_explain_of_a_local_source_has_no_remote_section(jpegs):
    records, local, _ = jpegs
    report = loader(records, local, "random_crop", batch_size=6).explain(analyze=True)
    assert report.analyze.remote is None and report.source is None
    assert "remote (" not in str(report) and "source:" not in str(report)


# ---- seeded prefetch --------------------------------------------------------------------------------------------


def test_the_next_batches_are_prefetched_from_the_same_seeds(jpegs, remote):
    records, local, _ = jpegs
    source = remote(coalesce_gap=0, prefetch_batches=2)
    got = list(loader(records, source, "rrc_flip", batches=8))
    assert_same(got, list(loader(records, local, "rrc_flip", batches=8)))
    s = source.stats()
    assert s.prefetch_requests > 0 and s.prefetch_hits >= s.prefetch_requests
    assert source.prefetch_pending() == 0, "every prefetched request was the one a batch then read"
    assert s.wasted_ratio == 0, "prefetching read no byte twice and none that no batch used"
    assert s.requests == s.prefetch_requests, "every read was prefetched, the first batch's included"


def test_prefetch_depth_zero_reads_directly(jpegs, remote):
    records, local, _ = jpegs
    source = remote(prefetch_batches=0)
    assert_same(
        list(loader(records, source, "rrc_flip", batches=4)), list(loader(records, local, "rrc_flip", batches=4))
    )
    assert source.stats().prefetch_requests == 0


def test_prefetch_hides_network_latency_behind_the_consumer(monkeypatch, jpegs, remote):
    records, local, _ = jpegs
    list(loader(records, local, "random_crop", batches=2))  # compile the decoders outside the timing
    real = obstore.get_range_async

    async def slow(store, key, **kw):
        import asyncio

        await asyncio.sleep(0.05)
        return await real(store, key, **kw)

    monkeypatch.setattr(obstore, "get_range_async", slow)

    def waited(depth):
        source = remote(coalesce_gap=0, prefetch_batches=depth, max_concurrency=64)
        it = iter(loader(records, source, "random_crop", batches=7))
        spent = 0.0
        for _ in range(7):
            t0 = time.perf_counter()
            next(it)
            spent += time.perf_counter() - t0
            time.sleep(0.15)  # the training step
        return spent

    direct, ahead = waited(0), waited(3)
    assert direct > 7 * 0.05 * 0.9
    assert ahead < 0.6 * direct, (direct, ahead)


def test_prefetch_does_not_outlive_an_epoch(jpegs, remote):
    records, _, _ = jpegs
    source = remote(coalesce_gap=0, prefetch_batches=3)
    lo = loader(records, source, "random_crop", batches=5)
    list(lo)
    assert source.prefetch_pending() == 0
    list(lo)  # a second pass starts clean: leftovers of the first are cancelled, not mistaken for reads
    assert source.prefetch_pending() == 0


# ---- Storage wiring: a pack staged on a store ---------------------------------------------------------------------


def test_a_staged_pack_is_read_back_with_the_same_pixels(tmp_path, monkeypatch):
    from stable_datasets.storage import ResizedImageStorage
    from stable_datasets.storage.packed import pack_loader, stage_pack
    from stable_datasets.tests.storage.test_resized_storage import build

    monkeypatch.setenv("SDS_INDEX_DIR", str(tmp_path / "indexes"))
    ds = build(tmp_path / "local", ResizedImageStorage(max_side=32), size=(48, 36), n=12)
    bucket = tmp_path / "bucket"
    bucket.mkdir()
    store = LocalStore(str(bucket))
    staged = stage_pack(ds, "image", "packs/train", store=store)
    assert "_index/meta.json" in staged.files and any(n.startswith("_pack.image.") for n in staged.files)
    tf = T.Compose(T.RandomResizedCrop(16, scale=(0.3, 0.9)), T.Flip(p=0.5), T.Normalize())
    local = list(ds.loader(4, transforms=tf, shuffle=True, seed=5))
    remote = pack_loader(
        ds, "image", 4, transforms=tf, shuffle=True, seed=5, remote="packs/train", store=store,
        source_options={"coalesce_gap": 4096},
    )  # fmt: skip
    assert isinstance(remote.source, ObjectSource) and remote.source.files[0].startswith("packs/train/_pack.image.")
    assert_same(list(remote), local)
    assert remote.source.stats().requests > 0
    assert isinstance(ds.loader(4, transforms=tf).source, LocalSource), "local datasets still read through LocalSource"
