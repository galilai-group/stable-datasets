"""One shared-memory handoff per staged batch.

PyTorch ships every tensor of a worker's batch through its own shared-memory file descriptor, fetched by a socket round
trip to the sending worker. A batch of a few dozen small tensors therefore stalled the main process for ~13 ms per
batch regardless of worker count; ``pack_staged`` moves them into one buffer.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest
import torch

import stable_datasets.transforms as T
from stable_datasets.loading import PlanLoader
from stable_datasets.loading._batches import PlanBatches, make_control, worker_init
from stable_datasets.loading.stages import (
    COALESCE_BYTES,
    PackedStaged,
    StagedBatch,
    map_tensors,
    pack_staged,
    unpack_staged,
)
from stable_datasets.tests.loading.test_cuda_stages import _jpeg_planner_with, fake_cuda  # noqa: F401


@dataclasses.dataclass
class _Groups:
    offs: list


def _staged(big_bytes=COALESCE_BYTES + 8):
    g = np.random.default_rng(0)
    return StagedBatch(
        "codec",
        index=3,
        plan="a plan",
        buf=torch.from_numpy(g.integers(0, 255, big_bytes, dtype=np.uint8)),
        piece_start=torch.zeros(0, dtype=torch.int64),
        canvas=_Groups([torch.arange(5, dtype=torch.int64) + i for i in range(9)]),
        views={"buf": torch.from_numpy(g.random(37).astype(np.float32)), "flag": torch.tensor([True, False, True])},
        extras={"note": "text", "n": 4, "x": torch.arange(6, dtype=torch.int32).view(2, 3).t()},
    )


def _tensors(obj):
    out = []
    map_tensors(obj, lambda t: out.append(t) or t)
    return out


def test_pack_moves_every_small_tensor_into_one_buffer_and_unpack_restores_them():
    staged = _staged()
    before = _tensors(staged)
    packed = pack_staged(staged)
    assert isinstance(packed, PackedStaged)
    shipped = _tensors(packed.staged) + [packed.buf]
    assert len(before) == 14
    big = [t for t in before if t.numel() * t.element_size() >= COALESCE_BYTES]
    assert len(shipped) == len(big) + 1 + 1  # the large tensor, the empty piece_start, one small-tensor buffer
    got = unpack_staged(packed)
    assert isinstance(got, StagedBatch) and got.kind == "codec" and got.index == 3 and got.plan == "a plan"
    assert got.extras["note"] == "text" and got.extras["n"] == 4
    for a, b in zip(_tensors(staged), _tensors(got)):
        assert a.dtype == b.dtype and a.shape == b.shape and torch.equal(a, b)
    small = [t for t in _tensors(got) if t.numel() * t.element_size() < COALESCE_BYTES and t.numel()]
    assert len({t.untyped_storage().data_ptr() for t in small}) == 1


def test_pack_leaves_a_batch_without_small_tensors_alone():
    staged = StagedBatch("ready", batch={"image": torch.zeros(COALESCE_BYTES, dtype=torch.uint8), "n": 1})
    assert pack_staged(staged) is staged
    assert unpack_staged(staged) is staged


def test_packed_views_are_aligned_for_every_dtype():
    got = unpack_staged(pack_staged(_staged()))
    for t in _tensors(got):
        if t.numel():
            assert t.data_ptr() % t.element_size() == 0


def test_pin_memory_pins_one_small_buffer_and_each_large_tensor(monkeypatch):
    pinned: list[int] = []
    monkeypatch.setattr(torch.Tensor, "is_pinned", lambda self: self.untyped_storage().data_ptr() in pinned)

    def _pin(self):
        out = self.clone()
        pinned.append(out.untyped_storage().data_ptr())
        return out

    monkeypatch.setattr(torch.Tensor, "pin_memory", _pin)
    packed = pack_staged(_staged())
    got = packed.pin_memory()
    assert isinstance(got, StagedBatch)
    assert (
        len([p for p in pinned if p]) == 2
    )  # the large tensor and the small-tensor buffer; the unpacked views are not pinned again
    for t in _tensors(got):
        if t.numel():
            assert t.untyped_storage().data_ptr() in pinned


def _spec(planner, source, loader, stage):
    return PlanBatches(
        planner, source, 4, 55, make_control(0, 0, 5, shared=False), loader.key, False, False, 0,
        "torch", None, stage, None, loader.fused_views,
    )  # fmt: skip


@pytest.mark.parametrize("workers", [0, 2])
def test_loader_batches_cross_the_process_boundary_as_one_small_buffer(tmp_path, fake_cuda, workers):  # noqa: F811
    tf = T.MultiView(
        {
            "g": T.Compose(T.RandomResizedCrop(32, scale=(0.4, 1.0)), T.Flip(p=0.5), T.Normalize()),
            "l": T.Compose(T.RandomResizedCrop(16, scale=(0.1, 0.4)), T.Normalize()),
        }
    )
    planner, source = _jpeg_planner_with(tmp_path, tf)
    loader = PlanLoader(planner, source, batch_size=4, seed=55, device="cuda", workers=0, pin_memory=False)
    assert loader.codec_stage == "bytes"
    local = list(_spec(planner, source, loader, "bytes"))
    assert all(isinstance(s, StagedBatch) for s in local)  # nothing is packed without a process boundary
    n_local = len(_tensors(local[0]))
    assert n_local >= 5

    received = list(
        torch.utils.data.DataLoader(
            _spec(planner, source, loader, "bytes"),
            batch_size=None,
            num_workers=workers,
            multiprocessing_context="spawn" if workers else None,
            worker_init_fn=worker_init if workers else None,
        )
    )
    assert len(received) == len(local)
    for r, want in zip(received, local):
        assert isinstance(r, PackedStaged) == bool(workers)
        shipped = _tensors(r.staged) + [r.buf] if workers else _tensors(r)
        assert len(shipped) <= 3 if workers else len(shipped) == n_local
        got = unpack_staged(r)
        for a, b in zip(_tensors(want), _tensors(got)):
            assert torch.equal(a, b)
        assert got.index == want.index
    loader.close()
