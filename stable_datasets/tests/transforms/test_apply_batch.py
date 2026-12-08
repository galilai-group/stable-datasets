"""Tests for tensor-in pipeline.apply_batch(batch_dict) on CPU and GPU (zero disk decode)."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from stable_datasets.transforms import (
    CenterCrop,
    ColorJitter,
    Compose,
    Flip,
    GaussianBlur,
    Grayscale,
    MultiView,
    Normalize,
    Op,
    PatchMask,
    PercentileScaler,
    RandomApply,
    RandomChoice,
    RandomResizedCrop,
    Resize,
    Solarize,
    ZScoreScaler,
    compile_pipeline,
)


def _reference_per_sample(pipeline, batch, params):
    raw = pipeline.transform if hasattr(pipeline, "transform") else pipeline
    b = len(next(iter(batch.values())))
    outs = []
    for i in range(b):
        sample_i = {k: v[i] for k, v in batch.items()}
        if hasattr(raw, "apply_sample"):
            outs.append(raw.apply_sample(sample_i, params, i))
        else:
            outs.append(raw.apply(sample_i, params, i))
    return outs


def _assert_matches_per_sample(batched_out, ref_items, *, atol=1e-5):
    for k, v in batched_out.items():
        if k == "_params":
            assert v == [it[k] for it in ref_items]
        elif isinstance(v, dict):
            _assert_matches_per_sample(v, [it[k] for it in ref_items], atol=atol)
        elif isinstance(v, list) and v and isinstance(v[0], dict):
            for j, sub in enumerate(v):
                _assert_matches_per_sample(sub, [it[k][j] for it in ref_items], atol=atol)
        elif isinstance(v, torch.Tensor):
            ref = torch.stack([it[k] for it in ref_items], dim=0)
            assert v.dtype == ref.dtype
            assert v.device == ref.device
            if v.is_floating_point():
                assert torch.allclose(v, ref, atol=atol), f"mismatch on {k}: max diff={(v - ref).abs().max()}"
            else:
                assert torch.equal(v, ref), f"exact mismatch on {k}"


def test_compiled_pipeline_apply_batch_vision_ops_parity_and_passthrough():
    torch.manual_seed(0)
    batch = {
        "image": torch.randint(0, 256, (8, 3, 64, 64), dtype=torch.uint8),
        "mask": torch.randint(0, 4, (8, 64, 64), dtype=torch.int64),
        "reward": torch.randn(8),
        "done": torch.tensor([False, True, False, False, True, False, False, True]),
    }
    tf = Compose(
        RandomResizedCrop(
            32,
            scale=(0.3, 1.0),
            source=["image", "mask"],
            interpolation={"image": "bilinear", "mask": "nearest"},
        ),
        Flip(p=0.5, source=["image", "mask"]),
        ColorJitter(0.3, 0.3, 0.2, hue=0.1, p=0.8, gray_p=0.2, source="image"),
        Grayscale(p=0.3, source="image"),
        Solarize(threshold=0.5, p=0.4, source="image"),
        GaussianBlur(kernel_size=5, sigma=(0.3, 1.2), p=0.6, source="image"),
        Normalize(source="image"),
    )
    compiled = tf.compile()

    rng1 = np.random.default_rng(42)
    params = compiled.draw(rng1, {"image": np.full((8, 2), 64, np.int64), "mask": np.full((8, 2), 64, np.int64)})
    out_compiled = compiled.apply_batch(batch, params)
    out_compose = tf.apply_batch(batch, params)
    ref_items = _reference_per_sample(compiled, batch, params)

    # Passthrough keys preserved untouched!
    assert torch.equal(out_compiled["reward"], batch["reward"])
    assert torch.equal(out_compiled["done"], batch["done"])
    assert out_compiled["mask"].dtype == torch.int64
    _assert_matches_per_sample(out_compiled, ref_items, atol=1e-5)
    _assert_matches_per_sample(out_compose, ref_items, atol=1e-5)


def test_uint8_random_resized_crop_on_cpu_resamples_in_one_pass_and_matches_the_float_path(monkeypatch):
    pytest.importorskip("numba")
    from stable_datasets.transforms.kernels.views import cpu

    calls = []
    dense_views = cpu.dense_views
    monkeypatch.setattr(cpu, "dense_views", lambda *a, **k: calls.append(1) or dense_views(*a, **k))
    x = torch.randint(0, 256, (6, 3, 96, 80), dtype=torch.uint8, generator=torch.Generator().manual_seed(0))
    for size, scale in [(32, (0.3, 1.0)), (160, (0.5, 1.0))]:  # shrinks the crops, then enlarges them
        op = RandomResizedCrop(size, scale=scale)
        params = {**op.draw(np.random.default_rng(3), np.tile([96, 80], (6, 1))), "_in": np.tile([96, 80], (6, 1))}
        got = op.apply_batch_tensor(x, params)
        want = op.apply_batch_tensor(x.float() / 255.0, params)
        assert got.dtype == torch.float32 and tuple(got.shape) == (6, 3, size, size)
        torch.testing.assert_close(got, want, atol=1e-4, rtol=0)
    assert len(calls) == 2


def test_apply_batch_patch_mask_and_multiview_and_combinators():
    torch.manual_seed(2)
    batch = {"image": torch.rand(6, 3, 64, 64), "label": torch.arange(6)}

    # PatchMask with extra mask_target
    pm_tf = Compose(Resize(32), PatchMask(patch_size=8, keep_ratio=0.25, mask_target="kept_idx")).compile()
    pm_params = pm_tf.draw(np.random.default_rng(7), {"image": np.full((6, 2), 64, np.int64)})
    pm_out = pm_tf.apply_batch(batch, pm_params)
    assert pm_out["image"].shape == (6, 4, 3 * 8 * 8)
    assert pm_out["kept_idx"].shape == (6, 4)
    _assert_matches_per_sample(pm_out, _reference_per_sample(pm_tf, batch, pm_params), atol=1e-5)

    # MultiView (named and list)
    mv_named = MultiView(
        {
            "g": Compose(RandomResizedCrop(32), Normalize()),
            "l": Compose(RandomResizedCrop(16), Flip(), Normalize()),
        }
    ).compile()
    mv_params = mv_named.draw(np.random.default_rng(8), {"image": np.full((6, 2), 64, np.int64)})
    mv_out = mv_named.apply_batch(batch, mv_params)
    assert mv_out["g"]["image"].shape == (6, 3, 32, 32)
    assert mv_out["l"]["image"].shape == (6, 3, 16, 16)
    assert set(mv_out) == {"g", "l"}
    assert torch.equal(mv_out["g"]["label"], batch["label"]) and torch.equal(mv_out["l"]["label"], batch["label"])
    _assert_matches_per_sample(mv_out, _reference_per_sample(mv_named, batch, mv_params), atol=1e-5)

    # RandomApply & RandomChoice
    rc_tf = Compose(
        RandomApply(Solarize(threshold=0.5, p=1.0), p=0.5),
        RandomChoice([Flip(p=1.0), Grayscale(p=1.0)], p=[0.5, 0.5]),
        CenterCrop(32),
    ).compile()
    rc_params = rc_tf.draw(np.random.default_rng(9), {"image": np.full((6, 2), 64, np.int64)})
    rc_out = rc_tf.apply_batch(batch, rc_params)
    _assert_matches_per_sample(rc_out, _reference_per_sample(rc_tf, batch, rc_params), atol=1e-5)


class _Double(Op):
    def __init__(self, *, source="image"):
        self.source, self.target = source, None
        self._validate_keys()

    def apply(self, x, params, i, origin=None, *, key=None, interpolation=None):
        return x * 2.0


def test_apply_batch_fitted_scalers_custom_op_and_standalone_op():
    data = np.random.default_rng(3).standard_normal((32, 4)).astype(np.float32)
    zs = ZScoreScaler(source="obs").fit(data)
    ps = PercentileScaler(5.0, 95.0, source="act").fit(data)

    batch = {"obs": torch.from_numpy(data[:6]), "act": torch.from_numpy(data[6:12]), "reward": torch.ones(6)}
    pipe = compile_pipeline(Compose(zs, ps, _Double(source="obs")), warn_fusion_breaks=False)
    out = pipe.apply_batch(batch)
    assert torch.allclose(out["obs"], zs(batch["obs"]) * 2.0, atol=1e-6)
    assert torch.allclose(out["act"], ps(batch["act"]), atol=1e-6)
    assert torch.equal(out["reward"], batch["reward"])

    # Standalone Op.apply_batch directly
    op = Resize(16)
    img_batch = {"image": torch.rand(4, 3, 32, 32)}
    res = op.apply_batch(img_batch)
    assert res["image"].shape == (4, 3, 16, 16)


@pytest.mark.gpu
def test_apply_batch_preserves_cuda_device_zero_disk_decode():
    if not torch.cuda.is_available():
        pytest.skip("CUDA device required")
    device = torch.device("cuda")
    batch = {
        "image": torch.randint(0, 256, (8, 3, 64, 64), dtype=torch.uint8, device=device),
        "mask": torch.randint(0, 4, (8, 64, 64), dtype=torch.int64, device=device),
        "reward": torch.randn(8, device=device),
    }
    pipe = Compose(
        RandomResizedCrop(
            32,
            source=["image", "mask"],
            interpolation={"image": "bilinear", "mask": "nearest"},
        ),
        Flip(p=0.5, source=["image", "mask"]),
        ColorJitter(0.2, 0.2, 0.2, p=0.8, source="image"),
        Normalize(source="image"),
    ).compile()
    out = pipe.apply_batch(batch, rng=np.random.default_rng(0))
    assert out["image"].device.type == "cuda"
    assert out["mask"].device.type == "cuda"
    assert out["reward"].device.type == "cuda"
    assert out["image"].shape == (8, 3, 32, 32)
    assert out["mask"].shape == (8, 32, 32)
