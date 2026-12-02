"""Slurm-style preemption and elastic restart, end to end.

A job trains, is killed mid-epoch (its iterators and loaders are simply dropped), and a *new* process-equivalent set of
loaders resumes from the checkpointed ``state_dict()``. The oracle is the uninterrupted run of the same loader with
``workers=0``: sampling and augmentation are stateless per sample, so the resumed run must reproduce the remaining
samples and their augmentation tensors bit for bit, with no sample dropped or repeated, whatever topology it restarts
with. Ranks are simulated by one loader per rank, advanced in lockstep like DDP.
"""

from __future__ import annotations

import json

import torch

import stable_datasets.transforms as T
from stable_datasets.tests.scenarios import _support as S


SEED = S.SEED


# -- (a) identical topology ---------------------------------------------------------------------------------------
def test_midepoch_preemption_restart_is_bit_exact_with_identical_topology(image_ds, make_loader):
    ws, bs, k = 2, 4, 3
    tf = lambda: S.dino_tf(24, 12)  # noqa: E731  (2 global + 6 local views per sample)
    want = S.oracle(make_loader, image_ds, world_size=ws, batch_size=bs, tf=tf)

    first = S.Job(make_loader, image_ds, world_size=ws, batch_size=bs, workers=1, tf=tf)
    before, states = first.run(steps=k)
    first.kill()
    for rank in range(ws):
        S.assert_batches_equal(before[rank], want[rank][:k], f"rank {rank} before the preemption")
        assert states[rank]["samples_consumed"] == k * bs * ws, "only yielded batches count, not prefetched ones"
    assert states[0]["samples_consumed"] == states[1]["samples_consumed"]

    resumed = S.Job(make_loader, image_ds, world_size=ws, batch_size=bs, workers=1, tf=tf, state=states[0])
    assert [len(loader) for loader in resumed.loaders] == [len(w) - k for w in want]
    after, final = resumed.run()
    for rank in range(ws):
        S.assert_batches_equal(after[rank], want[rank][k:], f"rank {rank} after the restart")
    S.assert_partition([S.flat(before), S.flat(after)], 50)
    S.assert_samples_equal(
        S.samples(S.flat(before) + S.flat(after)), S.samples(S.flat(want)), "vs the uninterrupted run"
    )
    assert all(s["samples_consumed"] == 50 for s in final), "the resumed epoch ran to its end"


# -- (b) elastic topology -------------------------------------------------------------------------------------------
def test_elastic_restarts_change_world_size_batch_size_and_workers(small_image_ds, make_loader):
    n = 192
    tf = lambda: S.aug_tf(8)  # noqa: E731
    want = S.samples(S.flat(S.oracle(make_loader, small_image_ds, world_size=1, batch_size=16, tf=tf)))
    assert len(want) == n

    # 2 ranks x batch 16, in-process workers: 2 steps = 64 samples
    job_a = S.Job(make_loader, small_image_ds, world_size=2, batch_size=16, workers=0, tf=tf)
    a, states = job_a.run(steps=2)
    job_a.kill()
    assert states[0]["samples_consumed"] == 64

    # 4 ranks x batch 16, rank 0 with 2 spawned workers: 1 step = 64 more samples
    job_b = S.Job(
        make_loader, small_image_ds, world_size=4, batch_size=16, workers=2, spawn_ranks=1, tf=tf, state=states[0]
    )
    assert [len(loader) for loader in job_b.loaders] == [2] * 4
    b, states = job_b.run(steps=1)
    job_b.kill()
    assert states[0]["samples_consumed"] == 128 and states[0]["world_size"] == 4

    # 1 rank x batch 64, 4 spawned workers: the last 64 samples
    job_c = S.Job(make_loader, small_image_ds, world_size=1, batch_size=64, workers=4, tf=tf, state=states[0])
    c, final = job_c.run()
    assert [len(x["id"]) for x in c[0]] == [64] and final[0]["samples_consumed"] == n

    S.assert_partition([S.flat(a), S.flat(b), S.flat(c)], n)
    got = S.samples(S.flat(a) + S.flat(b) + S.flat(c))
    S.assert_samples_equal(got, want, "every sample keeps its augmentation across 2 -> 4 -> 1 ranks")


# -- (c) crash rollback to a periodic checkpoint ------------------------------------------------------------------
def test_crash_rolls_back_to_an_earlier_periodic_checkpoint(image_ds, make_loader):
    bs, every, crash_at = 4, 2, 5
    tf = lambda: S.jepa_tf(32, 8, 0.25)  # noqa: E731  (PatchMask draws a different subset for every sample)
    (want,) = S.oracle(make_loader, image_ds, world_size=1, batch_size=bs, tf=tf)

    job = S.Job(make_loader, image_ds, world_size=1, batch_size=bs, workers=1, tf=tf)
    (loader,) = job.loaders
    checkpoints, seen = {}, []
    it = iter(loader)
    for step in range(1, crash_at + 1):
        seen.append(next(it))
        if step % every == 0:
            checkpoints[step] = json.dumps(loader.state_dict())  # a periodic checkpoint file
    S.assert_batches_equal(seen, want[:crash_at], "batches before the crash")
    job.kill()  # crash: the batch of step 5 was never checkpointed
    assert sorted(checkpoints) == [2, 4]

    # two restarts from different checkpoints, side by side (their spawned workers start together)
    last = S.Job(
        make_loader, image_ds, world_size=1, batch_size=bs, workers=1, tf=tf, state=json.loads(checkpoints[4])
    )
    older = S.Job(
        make_loader, image_ds, world_size=1, batch_size=bs, workers=1, tf=tf, state=json.loads(checkpoints[2])
    )
    ((after_last,), _), ((after_older,), _) = S.run_jobs([last, older])
    S.assert_batches_equal(after_last, want[4:], "rollback to the step-4 checkpoint")
    assert S.batches_equal(after_last[0], seen[4]), "the lost step replays the very same batch"
    S.assert_batches_equal(after_older, want[2:], "rollback to the step-2 checkpoint")
    S.assert_partition([seen[:2], after_older], 50)


# -- (d) Lightning / SPT resume order ------------------------------------------------------------------------------
class DataModule:
    """The slice of a Lightning ``LightningDataModule`` that checkpoints the loader."""

    def __init__(self, loader):
        self.loader = loader

    def state_dict(self):
        return {"train_loader": self.loader.state_dict()}

    def load_state_dict(self, state):
        self.loader.load_state_dict(state["train_loader"])


def _fit(datamodule, epochs, start_epoch):
    """The Trainer fit loop: ``set_epoch`` at the top of every epoch, then iterate."""
    out = {}
    for epoch in range(start_epoch, epochs):
        datamodule.loader.set_epoch(epoch)
        out[epoch] = S.drain(datamodule.loader)
    return out


def test_lightning_resume_order_load_state_dict_then_idempotent_set_epoch(image_ds, make_loader):
    bs = 8

    def new_loader(workers):
        return make_loader(image_ds, bs, transforms=S.aug_tf(16), shuffle=True, seed=SEED, workers=workers)

    oracle = new_loader(0)
    want = {}
    for epoch in range(3):
        oracle.set_epoch(epoch)
        want[epoch] = S.drain(oracle)

    # job 1: epoch 1, killed after 3 batches; the checkpoint hook runs inside the training step
    first = DataModule(new_loader(0))
    first.loader.set_epoch(1)
    it = iter(first.loader)
    pre = [next(it) for _ in range(3)]
    ckpt = json.loads(json.dumps(first.state_dict()))
    it.close()
    first.loader.close()
    S.assert_batches_equal(pre, want[1][:3], "epoch 1 before the preemption")
    assert ckpt["train_loader"]["epoch"] == 1 and ckpt["train_loader"]["samples_consumed"] == 3 * bs

    # job 2: restore first (Trainer), then the fit loop calls set_epoch(1) again; rollover to epoch 2 is automatic
    second = DataModule(new_loader(1))
    second.load_state_dict(ckpt)
    second.loader.set_epoch(1)
    second.loader.set_epoch(1)
    restored = second.state_dict()["train_loader"]
    assert restored == dict(ckpt["train_loader"], workers=1), "set_epoch(restored epoch) must not rewind the loader"
    assert len(second.loader) == len(want[1]) - 3
    S.assert_batches_equal(S.drain(second.loader), want[1][3:], "rest of epoch 1")
    assert second.state_dict()["train_loader"]["samples_consumed"] == 50
    S.assert_batches_equal(S.drain(second.loader), want[2], "epoch 2 starts on its own, from sample 0")
    assert second.state_dict()["train_loader"]["epoch"] == 2

    # job 3: the same checkpoint through a literal fit loop; set_epoch(2) starts epoch 2 from 0
    third = DataModule(new_loader(0))
    third.load_state_dict(ckpt)
    got = _fit(third, epochs=3, start_epoch=ckpt["train_loader"]["epoch"])
    assert sorted(got) == [1, 2]
    S.assert_batches_equal(got[1], want[1][3:], "fit loop: rest of epoch 1")
    S.assert_batches_equal(got[2], want[2], "fit loop: epoch 2")

    # a different epoch than the restored one starts from the beginning
    fourth = DataModule(new_loader(0))
    fourth.load_state_dict(ckpt)
    fourth.loader.set_epoch(2)
    assert fourth.state_dict()["train_loader"]["samples_consumed"] == 0
    S.assert_batches_equal(S.drain(fourth.loader), want[2], "set_epoch(other) rewinds to sample 0")

    # a checkpoint taken after an epoch finished resumes in the next one
    finished = dict(ckpt["train_loader"], samples_consumed=50)
    fifth = DataModule(new_loader(0))
    fifth.load_state_dict({"train_loader": finished})
    S.assert_batches_equal(S.drain(fifth.loader), want[2], "a finished epoch resumes in epoch + 1")


# -- (e) independent validation loader ----------------------------------------------------------------------------
def _val_tf():
    return T.Compose(T.CenterCrop(24), T.Normalize())


def test_validation_loader_restarts_independently_of_the_train_state(image_ds, make_loader):
    bs = 8

    def train_loader(state=None):
        loader = make_loader(image_ds, bs, transforms=S.aug_tf(16), shuffle=True, seed=SEED, workers=1)
        if state is not None:
            loader.load_state_dict(state)
        return loader

    def val_loader(workers):
        return make_loader(image_ds, 16, transforms=_val_tf(), shuffle=False, workers=workers)

    (want,) = S.oracle(make_loader, image_ds, world_size=1, batch_size=bs, tf=lambda: S.aug_tf(16))
    val_want = S.drain(val_loader(0))
    assert S.batch_ids(val_want) == list(range(50))

    train, val = train_loader(), val_loader(1)
    train_it, val_it = iter(train), iter(val)
    first_train, first_val = S.first_batches([train_it, val_it])  # both loaders' workers start together
    seen = [first_train, *(next(train_it) for _ in range(2))]
    state = train.state_dict()
    assert state["samples_consumed"] == 3 * bs

    S.assert_batches_equal([first_val, *val_it], val_want, "validation pass 1, train iterator suspended mid-epoch")
    assert train.state_dict() == state, "validating never touches the train state"
    assert val.state_dict()["samples_consumed"] == 50 and val.state_dict()["epoch"] == 0

    seen += [next(train_it) for _ in range(2)]  # the suspended train epoch carries on unharmed
    S.assert_batches_equal(seen, want[:5], "train batches around the validation pass")
    ckpt = S.json_roundtrip(train.state_dict())
    assert ckpt["samples_consumed"] == 5 * bs
    train_it.close()
    train.close()
    val.close()

    # preempted: restore the train loader from its state; the validation loader starts over (no state at all)
    resumed = train_loader(ckpt)
    fresh_val = val_loader(1)
    val_iter, train_iter = iter(fresh_val), iter(resumed)
    val_got, train_got = ([b] for b in S.first_batches([val_iter, train_iter]))
    val_got.extend(val_iter)
    train_got.extend(train_iter)
    S.assert_batches_equal(val_got, val_want, "restarted validation loader reproduces the pass")
    S.assert_batches_equal(train_got, want[5:], "train resumes where it stopped")
    S.assert_partition([seen[:5], train_got], 50)
    assert torch.equal(torch.cat([b["id"] for b in val_got]), torch.arange(50))
