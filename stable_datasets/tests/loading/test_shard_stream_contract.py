"""What every ``stream_shards`` format promises: epochs, drop_last, rank partitioning, resume, integrity checks, the shared
loader pipeline and the iterable-only boundary. Each test runs over WebDataset ``.tar`` and Parquet shards of 36 samples."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import pytest
import torch
from obstore.store import LocalStore

import stable_datasets.transforms as T
from stable_datasets import StableDataset, stream_shards, write_lance
from stable_datasets.loading import PlanLoader
from stable_datasets.storage.sources.shards import ShardIntegrityError, ShardSpec
from stable_datasets.tests._shards import labels, make_parquet_shards, make_tar_shards
from stable_datasets.tests.loading.test_cuda_stages import fake_cuda  # noqa: F401


TOTAL = 36


@dataclass
class ShardSet:
    path: str
    kwargs: dict

    def stream(self, batch=4, **kw):
        return stream_shards(self.path, batch, **{**self.kwargs, **kw})

    def files(self):
        return sorted(Path(self.path).iterdir())


@pytest.fixture(params=["tar", "parquet"])
def shards(request, tmp_path):
    if request.param == "tar":
        make_tar_shards(tmp_path / "s", 4, 9)
        return ShardSet(str(tmp_path / "s"), {"fields": {"image": "png", "label": "cls"}})
    make_parquet_shards(tmp_path / "s", 3, 12, row_group_size=5)
    return ShardSet(
        str(tmp_path / "s"), {"columns": ["image", "label"], "num_streams": 2, "window": 2, "cache_row_groups": 16}
    )


def _tf():
    return T.Compose(T.RandomResizedCrop(12, scale=(0.4, 1.0)), T.Flip(p=0.5), T.Normalize())


def _stop_after(stream, k):
    it = iter(stream)
    seen = [next(it) for _ in range(k)]
    state = stream.state_dict()
    it.close()
    return seen, state


def test_epochs_and_drop_last(shards):
    s = shards.stream(shuffle="windowed", seed=1)
    e0 = labels(s)
    s.set_epoch(1)
    e1 = labels(s)
    assert sorted(e0) == sorted(e1) == list(range(TOTAL))
    assert labels(shards.stream(shuffle="windowed", seed=1, epoch=1)) == e1

    finished = shards.stream(shuffle="windowed", seed=1)
    labels(finished)
    other = shards.stream(shuffle="windowed", seed=1)
    other.load_state_dict(finished.state_dict())
    assert labels(other) == e1 and other.epoch == 1

    assert labels(shards.stream(batch=5, drop_last=True)) == list(range(35))
    assert labels(shards.stream(batch=5)) == list(range(TOTAL))


def test_ranks_read_disjoint_shards_that_cover_the_dataset_and_resume(shards):
    for shuffle, world in ((False, 2), ("windowed", 3)):
        per_rank = [
            labels(shards.stream(batch=3, shuffle=shuffle, seed=9, rank=r, world_size=world)) for r in range(world)
        ]
        assert sorted(x for ranks in per_rank for x in ranks) == list(range(TOTAL))
        for a in range(world):
            for b in range(a + 1, world):
                assert not set(per_rank[a]) & set(per_rank[b])

    kw = {"batch": 3, "shuffle": "windowed", "seed": 4, "rank": 1, "world_size": 2}
    seen, state = _stop_after(shards.stream(**kw), 4)
    tail = shards.stream(**kw)
    tail.load_state_dict(state)
    assert labels(seen) + labels(tail) == labels(shards.stream(**kw))
    assert state["rank"] == 1 and state["world_size"] == 2


@pytest.mark.parametrize("shuffle, batch, stop", [(False, 5, 3), ("windowed", 4, 2), ("windowed", 7, 3)])
def test_mid_shard_resume_is_exact(shards, shuffle, batch, stop):
    kw = {"batch": batch, "shuffle": shuffle, "seed": 8}
    full = list(shards.stream(**kw))
    seen, state = _stop_after(shards.stream(**kw), stop)
    state = json.loads(json.dumps(state))
    assert state["samples_consumed"] == stop * batch
    tail = shards.stream(**kw)
    tail.load_state_dict(state)
    rest = list(tail)
    assert labels(seen) + labels(rest) == labels(full) and len(seen) + len(rest) == len(full)
    assert all(torch.equal(a["image"], b["image"]) for a, b in zip(seen + rest, full))


def test_load_state_dict_rejects_other_streams(shards):
    s = shards.stream(shuffle="windowed", seed=1)
    _, state = _stop_after(s, 1)
    with pytest.raises(ValueError, match="seed"):
        shards.stream(shuffle="windowed", seed=2).load_state_dict(state)
    with pytest.raises(ValueError, match="shuffle"):
        shards.stream(shuffle=False, seed=1).load_state_dict(state)
    with pytest.raises(ValueError, match="version"):
        shards.stream(shuffle="windowed", seed=1).load_state_dict({**state, "version": 99})
    with pytest.raises(TypeError):
        shards.stream().load_state_dict([1, 2])


def test_augmentation_is_batch_size_independent_deterministic_and_resumes(shards):
    kw = {"transforms": _tf(), "seed": 4, "shuffle": "windowed"}

    def by_label(batches):
        return {int(lab): img for b in batches for lab, img in zip(b["label"], b["image"])}

    def same(x, y):
        return x.keys() == y.keys() and all(torch.equal(x[k], y[k]) for k in x)

    a = by_label(shards.stream(batch=4, **kw))
    assert same(a, by_label(shards.stream(batch=7, **kw)))
    assert not same(a, by_label(shards.stream(batch=4, **{**kw, "seed": 5})))
    seen, state = _stop_after(shards.stream(batch=4, **kw), 4)
    tail = shards.stream(batch=4, **kw)
    tail.load_state_dict(state)
    assert same(by_label(seen + list(tail)), a)


def test_transforms_run_through_the_loader_pipeline_and_explain(shards):
    s = shards.stream(transforms=_tf(), seed=1)
    batches = list(s)
    assert batches[0]["image"].shape == (4, 3, 12, 12) and batches[0]["image"].dtype == torch.float32
    assert batches[0]["label"].dtype == torch.int64
    assert labels(batches) == list(range(TOTAL))
    text = repr(s.explain())
    assert "RandomResizedCrop" in text and "shard-stream" in text


def test_fake_cuda_path_matches_cpu_and_resumes(shards, fake_cuda):  # noqa: F811
    kw = {"batch": 4, "transforms": T.Compose(T.RandomResizedCrop(12), T.Flip(p=0.5), T.Normalize()), "seed": 3}
    cpu = list(shards.stream(device="cpu", **kw))
    s = shards.stream(device="cuda", **kw)
    assert s._cuda
    gpu = list(s)
    assert labels(gpu) == labels(cpu)
    assert all(g["image"].shape == c["image"].shape for g, c in zip(gpu, cpu))
    seen, state = _stop_after(shards.stream(device="cuda", **kw), 2)
    assert state["samples_consumed"] == 8
    tail = shards.stream(device="cuda", **kw)
    tail.load_state_dict(state)
    assert labels(seen) + labels(tail) == list(range(TOTAL))


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")
def test_real_cuda_batches(shards):
    batches = list(shards.stream(batch=4, device="cuda", transforms=_tf(), seed=0))
    assert batches[0]["image"].is_cuda and batches[0]["image"].shape == (4, 3, 12, 12)
    assert labels([{"label": b["label"].cpu()} for b in batches]) == list(range(TOTAL))


def test_matches_plan_loader_over_the_same_samples(shards, tmp_path):
    ds = write_lance(shards.stream(batch=6, transforms=T.Normalize()).take(TOTAL), tmp_path / "lance")
    got = list(shards.stream(batch=6, transforms=T.Normalize()))
    want = list(PlanLoader.from_dataset(ds, 6, transforms=T.Normalize(), workers=0))
    assert len(got) == len(want)
    for g, w in zip(got, want):
        assert torch.equal(g["label"], w["label"])
        assert torch.allclose(g["image"], w["image"])


def test_streams_are_iterable_only(shards):
    s = shards.stream()
    for name in ("materialize", "to_map_style", "__getitem__"):
        assert not hasattr(s, name), name
    with pytest.raises(TypeError):
        len(s)
    with pytest.raises(ValueError, match="windowed"):
        shards.stream(shuffle=True)
    with pytest.raises(ValueError, match="windowed"):
        shards.stream(shuffle="uniform")


def test_take_is_bounded_raw_and_round_trips_through_write_lance(shards, tmp_path):
    s = shards.stream(batch=4, shuffle="windowed", seed=2)
    taken = s.take(11)
    rows = list(taken)
    assert [r["label"] for r in rows] == labels(shards.stream(batch=1, shuffle="windowed", seed=2))[:11]
    assert set(taken.features) == {"image", "label"} and list(taken) == rows
    assert not hasattr(taken, "materialize") and not hasattr(taken, "to_map_style")
    assert len(labels(s)) == TOTAL, "take does not move the stream"
    assert len(list(s.take(0))) == 0 and len(list(s.take(10_000))) == TOTAL
    with pytest.raises(ValueError):
        s.take(-1)

    ds = write_lance(s.take(14), tmp_path / "piece")
    assert isinstance(ds, StableDataset) and len(ds) == 14
    assert [int(ds[i]["label"]) for i in range(14)] == [r["label"] for r in list(s.take(14))]
    assert ds[0]["image"].size == (16, 16)
    assert sum(len(b["label"]) for b in PlanLoader.from_dataset(ds, 5, workers=0)) == 14


def test_size_sha256_and_etag_are_verified(shards):
    files = shards.files()
    sha = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in files}

    def run(specs, **kw):
        return labels(stream_shards(specs, 4, **{**shards.kwargs, **kw}))

    good = [ShardSpec(str(p), size=p.stat().st_size, sha256=sha[p]) for p in files]
    assert run(good) == list(range(TOTAL))
    wrong_size = [ShardSpec(str(p), size=p.stat().st_size + 1) for p in files]
    with pytest.raises(ShardIntegrityError, match="size"):
        run(wrong_size)
    with pytest.raises(ShardIntegrityError):
        run([ShardSpec(str(p), sha256="0" * 64) for p in files])
    assert run(wrong_size, verify=False) == list(range(TOTAL))
    with pytest.raises(ShardIntegrityError):
        stream_shards(wrong_size, 4, verify=False, **shards.kwargs).verify()

    head = stream_shards([ShardSpec(str(p), sha256=sha[p]) for p in files], 4, **shards.kwargs)
    seen, state = _stop_after(head, 3)
    tail = stream_shards([ShardSpec(str(p), sha256=sha[p]) for p in files], 4, **shards.kwargs)
    tail.load_state_dict(state)
    assert labels(seen) + labels(tail) == list(range(TOTAL))

    store = LocalStore(prefix=shards.path)
    name = files[0].name
    etag = stream_shards([name], 4, store=store, **shards.kwargs).shards[0].etag()
    first = run([ShardSpec(name, etag=etag)], store=store)
    assert first == list(range(len(first))) and 0 < len(first) < TOTAL
    with pytest.raises(ShardIntegrityError, match="ETag"):
        run([ShardSpec(name, etag="stale")], store=store)
