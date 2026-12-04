"""transforms.kernels.views.cpu_roi (numba roi_align on uint8 channels-last frames) against torchvision.ops.roi_align on the float
canvas, for whole frames and sub-regions, adaptive and fixed sampling ratios."""

import numpy as np
import pytest


# ruff: noqa: E402  (the imports follow the importorskip checks)

torch = pytest.importorskip("torch")
roi_align = pytest.importorskip("torchvision.ops").roi_align
pytest.importorskip("numba")

from stable_datasets.transforms.kernels.views import cpu_roi


@pytest.mark.parametrize("sr", [2, 1, 0])
def test_matches_torchvision_roi_align(sr):
    rng = np.random.default_rng(sr)
    n, H, W = 8, 64, 90
    src = rng.integers(0, 256, (n, H, W, 3), dtype=np.uint8)
    geo = np.array([[0, 0, H, W]] * n, np.int64)
    geo[3], geo[5] = [5, 7, 40, 60], [0, 0, 33, 41]  # valid sub-regions of a padded canvas
    boxes = np.zeros((n, 4), np.float32)
    for f, (_, _, h, w) in enumerate(geo):
        bh, bw = rng.uniform(5, h), rng.uniform(5, w)
        by, bx = rng.uniform(0, h - bh), rng.uniform(0, w - bw)
        boxes[f] = [by, bx, by + bh, bx + bw]
    boxes[6] = [0, 0, H, W]
    got = cpu_roi.roi_align_u8(src, geo, boxes, np.full(n, sr), (24, 32))
    for f, (y0, x0, h, w) in enumerate(geo):
        frame = torch.from_numpy(src[f, y0 : y0 + h, x0 : x0 + w]).permute(2, 0, 1).float().div(255)[None]
        rois = torch.tensor([[0, boxes[f, 1], boxes[f, 0], boxes[f, 3], boxes[f, 2]]])
        want = roi_align(frame, rois, (24, 32), 1.0, sr, aligned=True)[0].numpy()
        np.testing.assert_allclose(got[f], want, atol=1e-5)


def test_dense_view_stage_uses_it_without_changing_the_batch(monkeypatch):
    """The CPU dense view of a uint8 canvas gives torchvision's result whichever kernel runs it."""
    from stable_datasets.transforms.kernels.views import runners

    rng = np.random.default_rng(0)
    src = torch.from_numpy(rng.integers(0, 256, (3, 4, 40, 56, 3), dtype=np.uint8))
    info = {
        "B": 3, "out_h": 16, "out_w": 16, "sr": np.full(3, 2), "flip": np.array([True, False, True]),
        "boxes": np.array([[2, 3, 30, 40], [0, 0, 40, 56], [10, 12, 25, 30]], np.float32),
        "jitter": None, "hue": None, "has_contrast": False, "solarize": None, "sol_thresh": None,
        "apply_norm": False, "mean": None, "std": None, "contrast_pivot": "image", "trailing_ops": [],
        "trailing_params": [],
    }  # fmt: skip
    zeros = np.zeros(3, np.int64)
    args = (src, zeros, zeros, np.full(3, 40), np.full(3, 56), 4, True, True, info)
    fast = runners._run_dense_cpu_or_torch(*args)
    monkeypatch.setattr(cpu_roi, "available", lambda: False)
    slow = runners._run_dense_cpu_or_torch(*args)
    np.testing.assert_allclose(fast.numpy(), slow.numpy(), atol=1e-5)
