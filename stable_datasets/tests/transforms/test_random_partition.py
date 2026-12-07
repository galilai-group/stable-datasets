"""``RandomChoice`` / ``RandomApply`` run each branch only on the rows that chose it and scatter the results back."""

from __future__ import annotations

import numpy as np
import pytest
import torch

import stable_datasets.transforms as T
from stable_datasets.transforms.node import shapes_from_batch


class Mark(T.Op):
    """Writes ``value + noise[i]`` into the image and records how many rows each batched call saw."""

    default_source = "image"
    modalities = ("image",)
    is_recognized = True

    def __init__(self, value: float, log: list[int]):
        self.value, self.log = value, log
        self.source = self.target = None
        self._validate_keys()

    def draw(self, rng, shapes):
        return {"noise": rng.random(len(shapes))}

    def apply(self, x, params, i, origin=None, *, key=None, interpolation=None):
        return torch.zeros_like(x, dtype=torch.float32) + self.value + float(params["noise"][i])

    def apply_batch_tensor(self, xs, params, origins=None, *, key=None, interpolation=None):
        self.log.append(len(xs))
        noise = torch.as_tensor(params["noise"], dtype=torch.float32).view(-1, 1, 1, 1)
        return torch.zeros_like(xs, dtype=torch.float32) + self.value + noise

    def signature(self):
        return ("Mark", self.value)


def _batch(n=12, size=6):
    return {"image": torch.randint(0, 256, (n, 3, size, size), dtype=torch.uint8), "label": torch.arange(n)}


def _reference(tf, batch, seed):
    """Per-sample ``apply`` over parameters drawn exactly as ``apply_batch`` draws them."""
    params = tf.draw(np.random.default_rng(seed), shapes_from_batch(tf, batch))
    rows = [tf.apply({k: v[i] for k, v in batch.items()}, params, i) for i in range(len(batch["label"]))]
    return params, rows


def _assert_rows_equal(out, rows):
    for i, row in enumerate(rows):
        assert torch.equal(out["image"][i], row["image"]), f"row {i}"
        assert out["label"][i] == row["label"]


@pytest.mark.parametrize("seed", range(4))
def test_each_branch_sees_only_its_rows_and_results_equal_the_per_sample_reference(seed):
    log: list[list[int]] = [[], [], []]
    tf = T.Compose(T.RandomChoice([Mark(10, log[0]), Mark(20, log[1]), Mark(30, log[2])], p=[0.2, 0.5, 0.3]))
    batch = _batch()
    out = tf.apply_batch(batch, rng=np.random.default_rng(seed))
    params, rows = _reference(tf, batch, seed)
    counts = np.bincount(params[0]["choice"], minlength=3)
    assert [sum(entries) for entries in log] == counts.tolist()
    assert all(len(entries) <= 1 for entries in log), "one batched call per branch"
    _assert_rows_equal(out, rows)


def test_a_branch_nobody_chose_never_runs():
    log: list[list[int]] = [[], [], []]
    tf = T.Compose(T.RandomChoice([Mark(10, log[0]), Mark(20, log[1]), Mark(30, log[2])], p=[1.0, 0.0, 0.0]))
    out = tf.apply_batch(_batch(), rng=np.random.default_rng(0))
    assert log == [[12], [], []] and out["image"].shape == (12, 3, 6, 6)


def test_a_batch_of_one_and_the_label_riding_along():
    tf = T.Compose(T.RandomChoice([T.Flip(p=1.0), T.Flip(p=0.0)]))
    batch = _batch(n=1)
    out = tf.apply_batch(batch, rng=np.random.default_rng(0))
    assert out["image"].shape == batch["image"].shape and torch.equal(out["label"], batch["label"])


def test_random_apply_runs_its_op_only_on_the_rows_that_apply():
    log: list[int] = []
    tf = T.Compose(T.RandomApply(Mark(10, log), p=0.4))
    batch = _batch(n=40)
    out = tf.apply_batch(batch, rng=np.random.default_rng(3))
    params, rows = _reference(tf, batch, 3)
    applied = params[0]["apply"]
    assert 0 < applied.sum() < 40 and log == [int(applied.sum())]
    _assert_rows_equal(out, rows)
    skipped = ~applied
    assert torch.equal(out["image"][torch.as_tensor(skipped)], batch["image"][torch.as_tensor(skipped)])


def test_branches_with_different_output_shapes_come_back_as_exact_rows():
    tf = T.Compose(T.RandomChoice([T.Resize((8, 8)), T.Resize((6, 10))]))
    batch = _batch()
    out = tf.apply_batch(batch, rng=np.random.default_rng(1))
    params, rows = _reference(tf, batch, 1)
    assert isinstance(out["image"], list)
    assert [tuple(t.shape) for t in out["image"]] == [tuple(r["image"].shape) for r in rows]
    assert {tuple(t.shape[-2:]) for t in out["image"]} == {(8, 8), (6, 10)}
    for got, want in zip(out["image"], rows):
        assert torch.equal(got, want["image"])


def test_branches_with_different_dtypes_promote_instead_of_truncating():
    tf = T.Compose(T.RandomChoice([T.Flip(p=1.0), T.ToImage()]))
    batch = _batch()
    out = tf.apply_batch(batch, rng=np.random.default_rng(2))
    params, rows = _reference(tf, batch, 2)
    assert out["image"].dtype == torch.float32
    for i, row in enumerate(rows):
        want = row["image"].to(torch.float32)
        assert torch.equal(out["image"][i], want)


def test_the_compiled_pipeline_partitions_the_same_way():
    log: list[list[int]] = [[], []]
    tf = T.Compose(T.RandomChoice([Mark(10, log[0]), Mark(20, log[1])]), T.Normalize(mean=0.0, std=2.0))
    compiled = tf.compile()
    batch = _batch(n=16)
    out = compiled.apply_batch({k: v.clone() for k, v in batch.items()}, rng=np.random.default_rng(5))
    assert sum(sum(entries) for entries in log) == 16 and max(len(entries) for entries in log) == 1
    ref = tf.apply_batch({k: v.clone() for k, v in batch.items()}, rng=np.random.default_rng(5))
    assert torch.equal(out["image"], ref["image"])


def test_the_compiled_random_apply_partitions_and_matches_the_reference():
    log: list[int] = []
    tf = T.Compose(T.RandomApply(Mark(10, log), p=0.5), T.Flip(p=0.5))
    compiled = tf.compile()
    batch = _batch(n=24)
    out = compiled.apply_batch({k: v.clone() for k, v in batch.items()}, rng=np.random.default_rng(9))
    ref = tf.apply_batch({k: v.clone() for k, v in batch.items()}, rng=np.random.default_rng(9))
    assert len(log) == 2 and 0 < log[0] < 24 and log[0] == log[1]
    assert torch.equal(out["image"], ref["image"])


def test_nested_choices_and_multiview_branches_slice_their_parameters_too():
    inner = T.RandomChoice([T.Flip(p=1.0), T.Resize((6, 6)), T.Grayscale(p=1.0)])
    tf = T.Compose(T.RandomChoice([inner, T.RandomApply(T.Flip(p=1.0), p=0.5)], p=[0.7, 0.3]))
    batch = _batch(n=30)
    out = tf.apply_batch(batch, rng=np.random.default_rng(4))
    _, rows = _reference(tf, batch, 4)
    for i, row in enumerate(rows):
        assert torch.equal(out["image"][i].to(torch.float32), row["image"].to(torch.float32)), f"row {i}"


def test_a_choice_inside_a_multiview_stays_per_sample_deterministic():
    tf = T.Compose(T.MultiView([T.RandomChoice([T.Flip(p=1.0), T.Flip(p=0.0)]), T.Flip(p=0.5)]))
    batch = _batch(n=10)
    first = tf.apply_batch(batch, rng=np.random.default_rng(6))
    again = tf.apply_batch(batch, rng=np.random.default_rng(6))
    for a, b in zip(first["views"], again["views"]):
        assert torch.equal(a["image"], b["image"])
