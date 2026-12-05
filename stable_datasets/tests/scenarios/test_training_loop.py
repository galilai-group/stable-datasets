"""Training-loop scenarios: what a user sees over many epochs of ``ds.loader(...)`` with spawned workers.

Real Lance data on ``tmp_path``, real ``PlanLoader``, real transforms (DINO ``MultiView`` and JEPA ``PatchMask``), real
``num_workers > 0`` (``spawn``). The ``workers=0`` run of the same loader is the oracle: sampling and augmentation are
independent of ``num_workers``, so the worker run must equal it bit for bit.
"""

from __future__ import annotations

import pytest
import torch

from stable_datasets.tests.scenarios import _support as S


N = 50  # image_ds rows
BS = 8  # 6 full batches and a ragged batch of 2
SEED = 3


def _kw(**extra):
    return {"shuffle": True, "seed": SEED, **extra}


def _model():
    torch.manual_seed(0)
    return torch.nn.Sequential(
        torch.nn.Conv2d(3, 4, 3), torch.nn.AdaptiveAvgPool2d(1), torch.nn.Flatten(), torch.nn.Linear(4, 3)
    )


def _train_step(model, opt, batch):
    loss = torch.nn.functional.cross_entropy(model(batch["image"]), batch["label"])
    opt.zero_grad()
    loss.backward()
    opt.step()
    return loss.item()


# -- multi-epoch loop -----------------------------------------------------------------------------------------------
def test_multi_epoch_loop_covers_each_epoch_exactly_once_with_distinct_shuffles(image_ds, make_loader, capfd):
    loader = make_loader(image_ds, BS, transforms=S.aug_tf(16), workers=2, **_kw())
    oracle = make_loader(image_ds, BS, transforms=S.aug_tf(16), workers=0, **_kw())
    model = _model()
    opt = torch.optim.SGD(model.parameters(), lr=0.05)
    before = [p.detach().clone() for p in model.parameters()]

    epochs, orders = [], []
    for epoch in range(3):
        loader.set_epoch(epoch)
        assert len(loader) == 7
        batches = []
        for batch in loader:
            assert torch.isfinite(torch.tensor(_train_step(model, opt, batch)))
            batches.append(batch)
        assert [len(b["id"]) for b in batches] == [BS] * 6 + [2]
        assert sorted(S.batch_ids(batches)) == list(range(N)), "every sample exactly once per epoch"
        epochs.append(batches)
        orders.append(S.batch_ids(batches))

        oracle.set_epoch(epoch)
        S.assert_batches_equal(batches, list(oracle), f"epoch {epoch} vs workers=0")

    assert len({tuple(o) for o in orders}) == 3, "each epoch reshuffles"
    assert any(not torch.equal(a, b) for a, b in zip(model.parameters(), before)), "the model trained"

    loader.set_epoch(0)  # (seed, epoch) is a pure function: revisiting epoch 0 replays it bit for bit
    S.assert_batches_equal(list(loader), epochs[0], "epoch 0 replayed")

    # an evaluation-style loop that stops after a few batches, again and again, on the same persistent workers
    for attempt in range(6):
        for i, batch in enumerate(loader):
            assert S.batches_equal(batch, epochs[0][i]), f"attempt {attempt} batch {i}"
            if i == attempt % 3:
                break
        assert loader.state_dict()["samples_consumed"] == ((attempt % 3) + 1) * BS
    S.assert_batches_equal(S.drain(loader), epochs[0], "a full epoch after six early breaks")

    other_seed = make_loader(image_ds, BS, transforms=S.aug_tf(16), workers=0, shuffle=True, seed=SEED + 1)
    assert S.batch_ids(list(other_seed)) != orders[0], "the seed changes the shuffle"
    loader.close()
    S.assert_no_children()
    assert "terminate called" not in capfd.readouterr().err


def test_drop_last_drops_only_the_ragged_tail(image_ds, make_loader):
    loader = make_loader(image_ds, BS, transforms=S.aug_tf(16), workers=0, drop_last=True, **_kw())
    for epoch in range(2):
        loader.set_epoch(epoch)
        batches = list(loader)
        ids = S.batch_ids(batches)
        assert len(loader) == len(batches) == N // BS and all(len(b["id"]) == BS for b in batches)
        assert len(ids) == len(set(ids)) == (N // BS) * BS


def test_unshuffled_epochs_replay_in_dataset_order_with_fresh_augmentations(image_ds, make_loader):
    loader = make_loader(image_ds, BS, transforms=S.aug_tf(16), workers=0, shuffle=False, seed=SEED)
    first = S.drain(loader)
    loader.set_epoch(1)
    second = S.drain(loader)
    assert S.batch_ids(first) == S.batch_ids(second) == list(range(N))
    assert not S.batches_equal(first[0], second[0]), "the augmentation stream still moves with the epoch"


# -- DINO MultiView -------------------------------------------------------------------------------------------------
def test_dino_multiview_two_global_six_local_over_epochs(image_ds, make_loader):
    loader = make_loader(image_ds, BS, transforms=S.dino_tf(24, 12), workers=2, **_kw())
    oracle = make_loader(image_ds, BS, transforms=S.dino_tf(24, 12), workers=0, **_kw())
    reference = make_loader(image_ds, BS, transforms=S.dino_tf(24, 12), workers=0, reference=True, **_kw())

    per_epoch = []
    for epoch in range(2):
        loader.set_epoch(epoch)
        batches = S.drain(loader)
        assert sorted(S.batch_ids(batches)) == list(range(N))
        for b in batches:
            views = [v["image"] for v in b["views"]]
            n = len(b["id"])
            assert [tuple(v.shape) for v in views] == [(n, 3, 24, 24)] * 2 + [(n, 3, 12, 12)] * 6
            assert all(torch.isfinite(v).all() for v in views)
            assert not torch.equal(views[0], views[1]), "the two global views draw independent augmentations"
            assert not torch.equal(views[2], views[3]), "the local views draw independent augmentations"
        per_epoch.append(S.samples(batches))

        oracle.set_epoch(epoch)
        S.assert_batches_equal(batches, S.drain(oracle), f"DINO epoch {epoch} vs workers=0")
        reference.set_epoch(epoch)
        S.assert_batches_close(batches, S.drain(reference), atol=1e-4, what=f"DINO epoch {epoch} FAST vs reference")

    a, b = per_epoch
    assert a.keys() == b.keys() and all(
        not torch.equal(a[i][("views", 0, "image")], b[i][("views", 0, "image")]) for i in a
    ), "views are fresh every epoch"


# -- JEPA PatchMask -------------------------------------------------------------------------------------------------
def _check_patch_group(group, n, n_patches=16, kept=4, patch_dim=8 * 8 * 3):
    tokens, keep = group["image"], group["keep_idx"]
    assert tuple(tokens.shape) == (n, kept, patch_dim) and tuple(keep.shape) == (n, kept)
    assert keep.min() >= 0 and keep.max() < n_patches
    assert all(len(set(row)) == kept for row in keep.tolist()), "a patch is kept at most once per sample"
    assert torch.isfinite(tokens).all()


def test_jepa_patchmask_keeps_a_distinct_random_subset_per_sample_and_epoch(image_ds, make_loader):
    loader = make_loader(image_ds, BS, transforms=S.jepa_tf(32, 8, 0.25), workers=0, **_kw())
    oracle = make_loader(image_ds, BS, transforms=S.jepa_tf(32, 8, 0.25), workers=0, **_kw())
    reference = make_loader(image_ds, BS, transforms=S.jepa_tf(32, 8, 0.25), workers=0, reference=True, **_kw())

    masks = []
    for epoch in range(2):
        loader.set_epoch(epoch)
        batches = S.drain(loader)
        assert sorted(S.batch_ids(batches)) == list(range(N))
        for b in batches:
            _check_patch_group(b, len(b["id"]))
        keep = torch.cat([b["keep_idx"] for b in batches])
        assert len({tuple(r) for r in keep.tolist()}) > N // 2, "masks differ between samples"
        masks.append(keep)

        oracle.set_epoch(epoch)
        S.assert_batches_equal(batches, S.drain(oracle), f"PatchMask epoch {epoch} is deterministic")
        reference.set_epoch(epoch)
        ref = S.drain(reference)
        assert torch.equal(torch.cat([b["keep_idx"] for b in ref]), keep), "reference keeps the same patches"
        S.assert_batches_close(batches, ref, atol=1e-4, what=f"PatchMask epoch {epoch} FAST vs reference")
    assert not torch.equal(masks[0], masks[1]), "masks are redrawn every epoch"


def test_ijepa_context_target_multiview_with_patchmask(image_ds, make_loader):
    loader = make_loader(image_ds, BS, transforms=S.ijepa_tf(32, 8), workers=0, **_kw())
    other_batch_size = make_loader(image_ds, 5, transforms=S.ijepa_tf(32, 8), workers=0, **_kw())
    reference = make_loader(image_ds, BS, transforms=S.ijepa_tf(32, 8), workers=0, reference=True, **_kw())
    batches = S.drain(loader)
    assert sorted(S.batch_ids(batches)) == list(range(N))
    for b in batches:
        n = len(b["id"])
        _check_patch_group(b["context"], n)
        assert tuple(b["target"]["image"].shape) == (n, 3, 32, 32)
    S.assert_samples_equal(S.samples(batches), S.samples(S.drain(other_batch_size)), "I-JEPA at batch size 5")
    S.assert_batches_close(batches, S.drain(reference), atol=1e-4, what="I-JEPA FAST vs reference")


# -- partial epochs -------------------------------------------------------------------------------------------------
def test_batches_n_yields_a_partial_epoch_and_chains_through_state(image_ds, make_loader):
    full = S.drain(make_loader(image_ds, BS, transforms=S.aug_tf(16), workers=0, **_kw()))
    loader = make_loader(image_ds, BS, transforms=S.aug_tf(16), workers=2, batches=3, **_kw())
    assert len(loader) == 3

    head = S.drain(loader)
    assert len(head) == 3
    S.assert_batches_equal(head, full[:3], "first 3 batches of the epoch")
    state = S.json_roundtrip(loader.state_dict())
    assert state["epoch"] == 0 and state["samples_consumed"] == 3 * BS

    S.assert_batches_equal(S.drain(loader), full[:3], "a partial epoch replays the same window")
    loader.set_epoch(1)
    assert S.batch_ids(S.drain(loader)) != S.batch_ids(head), "the next epoch has its own order"

    nxt = make_loader(image_ds, BS, transforms=S.aug_tf(16), workers=0, batches=3, **_kw())
    nxt.load_state_dict(state)
    tail = S.drain(nxt)
    S.assert_batches_equal(tail, full[3:6], "the next partial window continues the epoch")
    assert nxt.state_dict()["samples_consumed"] == 6 * BS

    oversized = make_loader(image_ds, BS, transforms=S.aug_tf(16), workers=0, batches=1000, **_kw())
    assert len(oversized) == 7, "batches is capped at the epoch"
    assert sorted(S.batch_ids(S.drain(oversized))) == list(range(N))


# -- early break and teardown --------------------------------------------------------------------------------------
def test_early_break_then_close_never_leaks_workers_across_loaders(image_ds, make_loader, capfd):
    for tf, key in ((S.ijepa_tf(32, 8), "context"), (S.dino_tf(24, 12), "views")):
        loader = make_loader(image_ds, BS, transforms=tf, workers=2, **_kw())
        for i, batch in enumerate(loader):
            assert key in batch
            if i == 1:
                break
        loader.close()
        S.assert_no_children()
    err = capfd.readouterr().err
    assert "terminate called" not in err and "Traceback" not in err


# -- reference vs FAST -----------------------------------------------------------------------------------------------
@pytest.mark.parametrize("optimize", ["exact", "approx", "off"])
def test_optimize_modes_agree_on_png_datasets_and_reference_is_the_off_path(image_ds, make_loader, optimize):
    tf = S.aug_tf(16)
    ref = S.drain(make_loader(image_ds, BS, transforms=tf, workers=0, reference=True, **_kw()))
    got_loader = make_loader(image_ds, BS, transforms=tf, workers=0, optimize=optimize, **_kw())
    assert got_loader.reference is (optimize == "off")
    S.assert_batches_close(S.drain(got_loader), ref, atol=1e-4, what=f"optimize={optimize} vs reference")
