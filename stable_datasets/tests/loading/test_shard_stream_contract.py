"""What every ``stream_shards`` format promises: epochs, drop_last, rank partitioning and resume, the shared loader
pipeline, and the iterable-only boundary. Each test runs over WebDataset ``.tar`` and Parquet shards of 36 samples."""

from __future__ import annotations

from dataclasses import dataclass

import pytest
import torch

import stable_datasets.transforms as T
from stable_datasets import stream_shards, write_lance
from stable_datasets.loading import PlanLoader
from stable_datasets.tests._shards import labels, make_parquet_shards, make_tar_shards


TOTAL = 36


@dataclass
class ShardSet:
    path: str
    kwargs: dict

    def stream(self, batch=4, **kw):
        return stream_shards(self.path, batch, **{**self.kwargs, **kw})


@pytest.fixture(params=["tar", "parquet"])
def shards(request, tmp_path):
    if request.param == "tar":
        make_tar_shards(tmp_path / "s", 4, 9)
        return ShardSet(str(tmp_path / "s"), {"fields": {"image": "png", "label": "cls"}})
    make_parquet_shards(tmp_path / "s", 3, 12, row_group_size=5)
    return ShardSet(str(tmp_path / "s"), {"columns": ["image", "label"]})


def _tf():
    return T.Compose(T.RandomResizedCrop(12, scale=(0.4, 1.0)), T.Flip(p=0.5), T.Normalize())


def test_set_epoch_matches_a_fresh_stream_of_that_epoch(shards):
    s = shards.stream(shuffle="windowed", seed=1)
    e0 = labels(s)
    s.set_epoch(1)
    e1 = labels(s)
    assert sorted(e0) == sorted(e1) == list(range(TOTAL))
    assert labels(shards.stream(shuffle="windowed", seed=1, epoch=1)) == e1


def test_drop_last(shards):
    assert labels(shards.stream(batch=5, drop_last=True)) == list(range(35))
    assert labels(shards.stream(batch=5)) == list(range(TOTAL))


@pytest.mark.parametrize("shuffle", [False, "windowed"])
@pytest.mark.parametrize("world", [2, 3])
def test_ranks_read_disjoint_shards_that_cover_the_dataset(shards, shuffle, world):
    per_rank = [
        labels(shards.stream(batch=3, shuffle=shuffle, seed=9, rank=r, world_size=world)) for r in range(world)
    ]
    assert sorted(x for ranks in per_rank for x in ranks) == list(range(TOTAL))
    for a in range(world):
        for b in range(a + 1, world):
            assert not set(per_rank[a]) & set(per_rank[b])
    assert labels(shards.stream(batch=3, shuffle=shuffle, seed=9, rank=1, world_size=world)) == per_rank[1]


def test_rank_state_resume(shards):
    kw = {"batch": 3, "shuffle": "windowed", "seed": 4, "rank": 1, "world_size": 2}
    full = labels(shards.stream(**kw))
    head = shards.stream(**kw)
    it = iter(head)
    seen = [next(it) for _ in range(4)]
    state = head.state_dict()
    it.close()
    tail = shards.stream(**kw)
    tail.load_state_dict(state)
    assert labels(seen) + labels(tail) == full
    assert state["rank"] == 1 and state["world_size"] == 2


def test_transforms_run_through_the_loader_pipeline_and_explain(shards):
    s = shards.stream(transforms=_tf(), seed=1)
    batches = list(s)
    assert batches[0]["image"].shape == (4, 3, 12, 12)
    assert batches[0]["image"].dtype == torch.float32
    assert labels(batches) == list(range(TOTAL))
    text = repr(s.explain())
    assert "RandomResizedCrop" in text and "shard-stream" in text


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
