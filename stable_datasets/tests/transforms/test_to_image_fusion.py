"""A ``ToImage`` right after the crop keeps the fused view kernels (dense and sparse patches) instead of trailing."""

from __future__ import annotations

import numpy as np
import torch

import stable_datasets.transforms as T
from stable_datasets.tests.loading.test_cuda_stages import _image_ds, cuda_runtime, fake_cuda  # noqa: F401


def _load(ds, tf, **kw):
    return list(ds.loader(4, transforms=tf, shuffle=True, seed=7, warn_fusion_breaks=False, **kw))


def _close(a, b, *, atol, frac=0.0):
    a, b = np.asarray(a, dtype=np.float32), np.asarray(b, dtype=np.float32)
    assert a.shape == b.shape and (np.abs(a - b) > atol).mean() <= frac


def test_to_image_after_the_crop_stays_fused(tmp_path):
    tf = T.Compose(T.RandomResizedCrop(24), T.ToImage(), T.Normalize())
    text = str(tf.explain())
    assert "view=view_frames" in text and "trailing" not in text
    ds = _image_ds(tmp_path, n=12)
    fast, ref = _load(ds, tf, workers=0), _load(ds, tf, reference=True)
    for a, b in zip(fast, ref):
        _close(a["image"], b["image"], atol=2e-4)


def test_to_image_after_the_crop_stays_fused_for_sparse_patches(tmp_path):
    tf = T.Compose(
        T.RandomResizedCrop(24), T.ToImage(), T.Normalize(), T.PatchMask(8, keep_ratio=0.5, mask_target="keep_idx")
    )
    assert "view=view_patches" in str(tf.explain())
    ds = _image_ds(tmp_path, n=12)
    fast, ref = _load(ds, tf, workers=0), _load(ds, tf, reference=True)
    assert len(fast) == len(ref) == 3
    for a, b in zip(fast, ref):
        assert torch.equal(a["keep_idx"], b["keep_idx"])
        _close(a["image"], b["image"], atol=2e-4)


def test_to_image_after_the_crop_matches_the_reference_on_cuda(tmp_path, cuda_runtime):  # noqa: F811
    tf = T.Compose(T.RandomResizedCrop(24), T.ToImage(), T.Normalize())
    ds = _image_ds(tmp_path, n=12)
    staged, ref = _load(ds, tf, device="cuda", workers=0, pin_memory=False), _load(ds, tf, reference=True)
    assert len(staged) == len(ref) == 3
    for a, b in zip(staged, ref):
        _close(a["image"].cpu(), b["image"], atol=2e-4, frac=0.0 if cuda_runtime == "fake" else 0.001)


def test_to_image_after_the_crop_matches_the_reference_for_sparse_patches_on_cuda(tmp_path, cuda_runtime):  # noqa: F811
    tf = T.Compose(
        T.RandomResizedCrop(24), T.ToImage(), T.Normalize(), T.PatchMask(8, keep_ratio=0.5, mask_target="keep_idx")
    )
    ds = _image_ds(tmp_path, n=12)
    staged, ref = _load(ds, tf, device="cuda", workers=0, pin_memory=False), _load(ds, tf, reference=True)
    assert len(staged) == len(ref) == 3
    for a, b in zip(staged, ref):
        assert torch.equal(a["keep_idx"].cpu(), b["keep_idx"])
        _close(a["image"].cpu(), b["image"], atol=2e-4, frac=0.0 if cuda_runtime == "fake" else 0.001)


def test_to_image_with_flip_and_color_jitter_still_plans_one_fused_view():
    tf = T.Compose(
        T.RandomResizedCrop(24), T.ToImage(), T.Flip(), T.ToImage(), T.ColorJitter(0.2, 0.2, 0.2), T.Normalize()
    )
    assert "trailing" not in str(tf.explain())


def test_an_op_after_to_image_still_trails_the_fused_view():
    tf = T.Compose(T.RandomResizedCrop(24), T.ToImage(), T.RandomRotation(10), T.Normalize())
    assert "view=view_frames + trailing" in str(tf.explain())
