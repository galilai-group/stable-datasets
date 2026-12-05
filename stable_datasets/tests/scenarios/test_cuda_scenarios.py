"""CUDA scenarios: multi-epoch loops, early-break teardown, preemption resume, ``MultiView`` and ``PatchMask``.

Skipped on hosts without a CUDA GPU; ``pytest -m gpu`` runs them where there is one. The CPU loader (``workers=0``)
is the oracle: its sampling and augmentation draws are the CUDA loader's (they are made per sample on the CPU), so the
ids and masks must match exactly and the GPU-fused views to within the fused kernels' rounding.
"""

from __future__ import annotations

import pytest
import torch

from stable_datasets.tests.scenarios import _support as S


pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU"),
]

BS = 8
SEED = 3
ATOL = 0.05  # normalized units: the fused CUDA views agree with the CPU reference to about one uint8 level


def _kw(**extra):
    return {"shuffle": True, "seed": SEED, **extra}


def _on_gpu(batch) -> bool:
    return all(t.is_cuda for _, t in S.leaves(batch) if isinstance(t, torch.Tensor))


def _model():
    torch.manual_seed(0)
    net = torch.nn.Sequential(
        torch.nn.Conv2d(3, 4, 3), torch.nn.AdaptiveAvgPool2d(1), torch.nn.Flatten(), torch.nn.Linear(4, 3)
    )
    return net.cuda()


def _step(model, opt, batch):
    loss = torch.nn.functional.cross_entropy(model(batch["image"]), batch["label"])
    opt.zero_grad()
    loss.backward()
    opt.step()
    return loss.item()


def _compare_epoch(got, want, what):
    assert S.batch_ids(got) == S.batch_ids(want), f"{what}: ids"
    S.assert_samples_close(S.samples(got), S.samples(want), atol=ATOL, what=what)


# -- multi-epoch training --------------------------------------------------------------------------------------------
def test_cuda_multi_epoch_training_loop_matches_the_cpu_oracle(image_ds, make_loader):
    loader = make_loader(image_ds, BS, transforms=S.aug_tf(16), device="cuda", workers=2, **_kw())
    oracle = make_loader(image_ds, BS, transforms=S.aug_tf(16), workers=0, **_kw())
    model = _model()
    opt = torch.optim.SGD(model.parameters(), lr=0.05)
    reserved = []
    for epoch in range(4):
        loader.set_epoch(epoch)
        oracle.set_epoch(epoch)
        got = []
        for batch in loader:
            assert _on_gpu(batch)
            assert torch.isfinite(torch.tensor(_step(model, opt, batch)))
            got.append(S.to_cpu(batch))
        assert sorted(S.batch_ids(got)) == list(range(50)), "every sample exactly once per epoch"
        _compare_epoch(got, S.drain(oracle), f"epoch {epoch}")
        torch.cuda.synchronize()
        reserved.append(torch.cuda.memory_reserved())
    assert reserved[-1] <= reserved[1] * 1.05 + (1 << 20), f"reserved CUDA memory grows with epochs: {reserved}"


# -- early break --------------------------------------------------------------------------------------------------------
def test_cuda_early_break_teardown_is_repeatable_and_leaves_no_workers(image_ds, make_loader, capfd):
    for _ in range(3):
        loader = make_loader(image_ds, BS, transforms=S.aug_tf(16), device="cuda", workers=2, **_kw())
        for i, batch in enumerate(loader):
            assert _on_gpu(batch)
            if i == 1:
                break
        loader.close()
        S.assert_no_children()

    loader = make_loader(image_ds, BS, transforms=S.aug_tf(16), device="cuda", workers=2, **_kw())
    for attempt in range(4):
        for i, _ in enumerate(loader):
            if i == attempt % 3:
                break
    assert sorted(S.batch_ids([S.to_cpu(b) for b in loader])) == list(range(50)), "healthy after repeated breaks"
    loader.close()
    S.assert_no_children()
    assert "terminate called" not in capfd.readouterr().err


# -- preemption resume ---------------------------------------------------------------------------------------------------
def test_cuda_preemption_resume_across_a_batch_size_and_worker_change(image_ds, make_loader):
    tf = S.aug_tf
    want = S.drain(make_loader(image_ds, BS, transforms=tf(16), workers=0, **_kw()))
    first = make_loader(image_ds, BS, transforms=tf(16), device="cuda", workers=2, **_kw())
    it = iter(first)
    before = [S.to_cpu(next(it)) for _ in range(3)]
    state = S.json_roundtrip(first.state_dict())
    it.close()
    first.close()
    assert state["samples_consumed"] == 3 * BS, "prefetched CUDA batches are not counted"
    _compare_epoch(before, want[:3], "before the preemption")

    same = make_loader(image_ds, BS, transforms=tf(16), device="cuda", workers=1, **_kw())
    same.load_state_dict(state)
    rest = [S.to_cpu(b) for b in same]
    _compare_epoch(rest, want[3:], "resumed with identical batch size")

    other = make_loader(image_ds, 5, transforms=tf(16), device="cuda", workers=0, **_kw())
    other.load_state_dict(state)
    rest = [S.to_cpu(b) for b in other]
    assert sorted(S.batch_ids(before) + S.batch_ids(rest)) == list(range(50)), "no drop, no duplicate"
    S.assert_samples_close(
        S.samples(rest), S.samples(want), atol=ATOL, what="resumed with batch size 5 and in-process workers"
    )
    again = [S.to_cpu(b) for b in other]
    assert sorted(S.batch_ids(again)) == list(range(50)), "after the resumed epoch the loader rolls on to epoch 1"
    assert S.batch_ids(again) != S.batch_ids(want), "epoch 1 has its own order"


# -- MultiView and PatchMask ---------------------------------------------------------------------------------------------
def test_cuda_dino_multiview_two_global_six_local(image_ds, make_loader):
    loader = make_loader(image_ds, BS, transforms=S.dino_tf(24, 12), device="cuda", workers=2, **_kw())
    got = []
    for batch in loader:
        assert _on_gpu(batch)
        n = len(batch["id"])
        shapes = [tuple(v["image"].shape) for v in batch["views"]]
        assert shapes == [(n, 3, 24, 24)] * 2 + [(n, 3, 12, 12)] * 6
        got.append(S.to_cpu(batch))
    assert sorted(S.batch_ids(got)) == list(range(50))
    want = S.drain(make_loader(image_ds, BS, transforms=S.dino_tf(24, 12), workers=0, **_kw()))
    _compare_epoch(got, want, "DINO views")


def test_cuda_jepa_patchmask_keeps_the_same_patches_as_the_cpu_loader(image_ds, make_loader):
    loader = make_loader(image_ds, BS, transforms=S.ijepa_tf(32, 8), device="cuda", workers=2, **_kw())
    got = []
    for batch in loader:
        assert _on_gpu(batch)
        ctx = batch["context"]
        assert ctx["keep_idx"].shape[1] == 4 and ctx["image"].shape[1:] == (4, 8 * 8 * 3)
        got.append(S.to_cpu(batch))
    want = S.drain(make_loader(image_ds, BS, transforms=S.ijepa_tf(32, 8), workers=0, **_kw()))
    assert torch.equal(
        torch.cat([b["context"]["keep_idx"] for b in got]), torch.cat([b["context"]["keep_idx"] for b in want])
    )
    _compare_epoch(got, want, "I-JEPA context and target")
