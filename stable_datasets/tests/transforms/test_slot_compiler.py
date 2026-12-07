"""Tests for the plan-time slot compiler: zero dict lookups in the compiled hot loop and
exact parity with uncompiled dict execution across flat, dotted, paired, and MultiView pipelines.
"""

from collections.abc import Mapping

import numpy as np
import pytest


torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")

import stable_datasets.transforms as T  # noqa: E402


class CountingMapping(Mapping):
    """Mapping proxy that counts every ``__getitem__`` lookup to prove zero dict lookups in the hot loop."""

    def __init__(self, data: dict):
        self._data = data
        self.getitem_count = 0

    def __getitem__(self, key):
        self.getitem_count += 1
        return self._data[key]

    def __iter__(self):
        return iter(self._data)

    def __len__(self):
        return len(self._data)


def _sample(seed=0, h=96, w=128):
    g = torch.Generator().manual_seed(seed)
    return {
        "image": torch.randint(0, 256, (3, h, w), generator=g, dtype=torch.uint8),
        "mask": torch.randint(0, 5, (h, w), generator=g, dtype=torch.int64),
        "label": 2,
    }


def _assert_equal_tree(a, b, atol=1e-5):
    if isinstance(a, dict):
        assert set(a.keys()) == set(b.keys())
        for k in a:
            _assert_equal_tree(a[k], b[k], atol=atol)
    elif isinstance(a, list):
        assert len(a) == len(b)
        for x, y in zip(a, b):
            _assert_equal_tree(x, y, atol=atol)
    elif isinstance(a, torch.Tensor):
        assert a.shape == b.shape and a.dtype == b.dtype
        if a.is_floating_point():
            assert torch.allclose(a, b, rtol=0, atol=atol)
        else:
            assert torch.equal(a, b)
    elif isinstance(a, np.ndarray):
        assert np.array_equal(a, b)
    else:
        assert a == b


def test_compiled_hot_loop_does_zero_dict_lookups():
    interp_proxy = CountingMapping({"image": "bilinear", "mask": "nearest"})
    tf = T.Compose(
        T.RandomResizedCrop(48, scale=(0.3, 1.0), source=["image", "mask"], interpolation=interp_proxy),
        T.Flip(p=0.5, source=["image", "mask"]),
        T.ColorJitter(0.4, 0.4, 0.2, 0.1, p=0.8, source="image"),
        T.Grayscale(p=0.2, source="image"),
        T.Normalize(source="image"),
    )
    compiled = tf.compile(input_keys=["image", "mask", "label"])
    interp_lookups_after_compile = interp_proxy.getitem_count

    # Prepare 8 samples and ingest them once at the boundary.
    batch_size = 8
    raw_samples = [_sample(seed=i) for i in range(batch_size)]
    wrapped = [CountingMapping(s) for s in raw_samples]
    batch_slots = [compiled.ingest(s) for s in wrapped]
    # Ingress reads each required input key exactly once per sample.
    for s in wrapped:
        assert s.getitem_count == 3  # image, mask, label

    shapes = {"image": np.tile([[96, 128]], (batch_size, 1)), "mask": np.tile([[96, 128]], (batch_size, 1))}
    params = compiled.draw(np.random.default_rng(77), shapes)

    # Hot loop: operates purely on flat integer-indexed lists. Zero dict lookups on samples or interpolation.
    out_batch_slots = [compiled.run_slots(batch_slots[i], params, i) for i in range(batch_size)]
    for s in wrapped:
        assert s.getitem_count == 3  # zero additional sample lookups during hot loop
    assert interp_proxy.getitem_count == interp_lookups_after_compile  # zero interpolation dict lookups

    # Materialize outputs and verify exact match with uncompiled dict execution.
    for i in range(batch_size):
        got = compiled.materialize(out_batch_slots[i])
        want = tf.apply(raw_samples[i], params, i)
        _assert_equal_tree(got, want, atol=1e-6)


def test_slot_compiler_handles_multiview_sparse_patches_and_dotted_paths():
    # Named MultiView with PatchMask (LeVJEPA style) + passthrough label.
    levjepa = T.MultiView(
        {
            "global": T.Compose(
                T.RandomResizedCrop(64, scale=(0.4, 1.0), source="video"),
                T.Flip(p=0.5, source="video"),
                T.ColorJitter(0.4, 0.4, 0.2, 0.1, p=0.8, source="video"),
                T.Normalize(source="video"),
                T.PatchMask(patch_size=16, keep_ratio=0.25, source="video", target="patches", mask_target="patch_idx"),
            ),
            "local": T.Compose(
                T.RandomResizedCrop(32, scale=(0.1, 0.4), source="video"),
                T.Flip(p=0.5, source="video"),
                T.Normalize(source="video"),
            ),
        },
        record_params=True,
    )
    compiled = levjepa.compile(input_keys=["video", "label"])
    g = torch.Generator().manual_seed(4)
    sample = {"video": torch.randint(0, 256, (3, 96, 128), generator=g, dtype=torch.uint8), "label": 9}

    shapes = {"video": np.array([[96, 128]])}
    params = levjepa.draw(np.random.default_rng(21), shapes)
    got = compiled.execute_sample(sample, params, 0)
    want = levjepa.apply(sample, params, 0)
    _assert_equal_tree(got, want, atol=1e-6)
    assert got["global"]["patches"].shape == (4, 3 * 16 * 16)
    assert got["global"]["patch_idx"].shape == (4,)
    assert got["local"]["video"].shape == (3, 32, 32)
    assert got["global"]["label"] == 9 and got["local"]["label"] == 9
    assert "label" not in got and "_params" in got

    # List MultiView followed by a dotted-path op in Compose ("views.0.image").
    v0 = T.Compose(T.RandomResizedCrop(32, scale=(0.3, 1.0)), T.Flip(p=0.5))
    v1 = T.Compose(T.RandomResizedCrop(32, scale=(0.3, 1.0)), T.Flip(p=0.5))
    pipe = T.Compose(T.MultiView([v0, v1]), T.Normalize(source="views.0.image"))
    c_pipe = pipe.compile(input_keys=["image", "mask", "label"])

    s2 = _sample(seed=8)
    p2 = pipe.draw(np.random.default_rng(33), {"image": np.array([[96, 128]])})
    got2 = c_pipe.execute_sample(s2, p2, 0)
    want2 = pipe.apply(s2, p2, 0)
    _assert_equal_tree(got2, want2, atol=1e-6)
    assert isinstance(got2["views"], list) and len(got2["views"]) == 2


def test_slot_compiler_with_random_apply_random_choice_and_origin():
    tf = T.Compose(
        T.Flip(p=1.0),
        T.RandomChoice([T.RandomResizedCrop(32, scale=(0.2, 0.5)), T.RandomCrop((32, 32))]),
        T.RandomApply(T.Solarize(0.5, p=1.0), p=0.5),
        T.Normalize(),
    )
    compiled = tf.compile(input_keys=["image"])
    samples = [_sample(seed=i) for i in range(6)]
    shapes = np.tile([[96, 128]], (6, 1))
    params = tf.draw(np.random.default_rng(55), shapes)

    # Full-input batch execution matches uncompiled.
    got_batch = compiled.execute_batch([{"image": s["image"]} for s in samples], params)
    want_batch = tf.apply_batch([{"image": s["image"]} for s in samples], params)
    _assert_equal_tree(got_batch, want_batch, atol=1e-6)

    # Partial-region execution with origin through compiled Flip -> RandomChoice([RRC, RandomCrop]).
    boxes = tf.region(params)
    for i, s in enumerate(samples):
        y0, x0, y1, x1 = boxes[i]
        part_sample = {"image": s["image"][:, y0:y1, x0:x1]}
        got_part = compiled.execute_sample(part_sample, params, i, origin=boxes[i, :2])
        want_full = tf.apply({"image": s["image"]}, params, i)
        _assert_equal_tree(got_part, want_full, atol=5e-4)
