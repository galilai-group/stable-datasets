"""Tests for dict-in/dict-out transforms, shared keys with per-field interpolation, single-sample
vs batched reference parity (atol=1e-5), record_params, FittedOp, and zero legacy shims.
"""

import numpy as np
import pytest


torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")

import stable_datasets.transforms as T  # noqa: E402


def _make_sample(seed=0, h=96, w=128):
    g = torch.Generator().manual_seed(seed)
    return {
        "image": torch.randint(0, 256, (3, h, w), generator=g, dtype=torch.uint8),
        "mask": torch.randint(0, 7, (h, w), generator=g, dtype=torch.int64),
        "depth": torch.rand((1, h, w), generator=g, dtype=torch.float32),
        "label": 4,
    }


def test_no_legacy_stable_pretraining_shims():
    forbidden = [
        "PILGaussianBlur",
        "ControlledTransform",
        "RoundRobinMultiViewTransform",
        "RepeatedRandomSampler",
        "ToImage",
        "RGB",
    ]
    for name in forbidden:
        assert not hasattr(T, name), f"Legacy shim {name} must not exist in stable_datasets.transforms"


def test_dict_in_dict_out_flat_and_dotted_paths_do_not_mutate_input():
    sample = _make_sample()
    orig_img = sample["image"].clone()

    tf = T.Compose(
        T.RandomResizedCrop(48, scale=(0.3, 1.0), source="image", target="crop"),
        T.Flip(p=1.0, source="crop"),
        T.Normalize(source="crop"),
    )
    out = tf(sample, rng=np.random.default_rng(0))
    assert isinstance(out, dict)
    assert torch.equal(sample["image"], orig_img)
    assert "crop" not in sample
    assert out["crop"].shape == (3, 48, 48)
    assert out["label"] == 4

    # Dotted paths over nested dict AND list-indexed views.
    nested = {
        "views": [{"image": sample["image"].clone()}, {"image": sample["image"].clone()}],
        "meta": {"img": sample["image"].clone()},
    }
    tf_dot = T.Compose(
        T.RandomCrop((32, 32), source="views.0.image", target="views.0.image"),
        T.Flip(p=1.0, source="meta.img", target="meta.flipped"),
    )
    out_dot = tf_dot(nested, rng=np.random.default_rng(1))
    assert out_dot["views"][0]["image"].shape == (3, 32, 32)
    assert out_dot["views"][1]["image"].shape == (3, 96, 128)
    assert nested["views"][0]["image"].shape == (3, 96, 128)  # caller untouched
    assert torch.equal(out_dot["meta"]["flipped"], sample["image"].flip(-1))
    assert "flipped" not in nested["meta"]


def test_paired_image_mask_depth_shared_keys_and_per_field_interpolation():
    sample = _make_sample(seed=3, h=100, w=120)
    # Use distinct integer class IDs {0, 10, 20, 30, 40, 50, 60} so any bilinear blending is immediately obvious.
    mask_ids = sample["mask"] * 10
    sample["mask"] = mask_ids

    tf = T.Compose(
        T.RandomResizedCrop(
            64,
            scale=(0.3, 0.9),
            source=["image", "mask", "depth"],
            interpolation={"image": "bilinear", "mask": "nearest", "depth": "bilinear"},
        ),
        T.Flip(p=1.0, source=["image", "mask", "depth"]),
        T.ColorJitter(0.4, 0.4, 0.2, 0.1, p=0.8, source="image"),
        T.Normalize(source="image"),
    )
    out = tf(sample, rng=np.random.default_rng(10))
    assert out["image"].shape == (3, 64, 64) and out["image"].dtype == torch.float32
    assert out["mask"].shape == (64, 64) and out["mask"].dtype == torch.int64
    assert out["depth"].shape == (1, 64, 64) and out["depth"].dtype == torch.float32
    # Nearest interpolation must preserve exact discrete class IDs (multiples of 10 only).
    assert set(out["mask"].unique().tolist()).issubset({0, 10, 20, 30, 40, 50, 60})

    # Also verify Resize with sequence-form interpolation preserves mask dtype and values.
    rs = T.Resize((40, 50), source=["image", "mask"], interpolation=["bilinear", "nearest"])
    out_rs = rs(sample, rng=np.random.default_rng(0))
    assert out_rs["image"].shape == (3, 40, 50) and out_rs["image"].dtype == torch.float32
    assert out_rs["mask"].shape == (40, 50) and out_rs["mask"].dtype == torch.int64
    assert set(out_rs["mask"].unique().tolist()).issubset({0, 10, 20, 30, 40, 50, 60})

    # Regions propagated for image and mask match identically.
    params = tf.draw(np.random.default_rng(10), {"image": [[100, 120]], "mask": [[100, 120]], "depth": [[100, 120]]})
    r_img = tf.regions(params, source="image")
    r_msk = tf.regions(params, source="mask")
    assert np.array_equal(r_img.boxes, r_msk.boxes)


def test_3d_volume_shared_crop_and_scalar_normalize():
    g = torch.Generator().manual_seed(2)
    vol = torch.randint(-500, 1000, (1, 48, 56, 40), generator=g, dtype=torch.int16)
    mask = torch.randint(0, 3, (48, 56, 40), generator=g, dtype=torch.int64)
    tf_3d = T.Compose(
        T.RandomCrop((32, 32, 32), source=["image", "mask"]),
        T.Normalize(-100, 240, source="image"),
    )
    out = tf_3d({"image": vol, "mask": mask}, rng=np.random.default_rng(4))
    assert out["image"].shape == (1, 32, 32, 32) and out["image"].dtype == torch.float32
    assert out["mask"].shape == (32, 32, 32) and out["mask"].dtype == torch.int64

    params = tf_3d.draw(np.random.default_rng(4), {"image": [[48, 56, 40]], "mask": [[48, 56, 40]]})
    sz, sy, sx = params[0]["start"][0]
    want_vol = (vol[:, sz : sz + 32, sy : sy + 32, sx : sx + 32].float() - (-100.0)) / 240.0
    want_mask = mask[sz : sz + 32, sy : sy + 32, sx : sx + 32]
    assert torch.allclose(out["image"], want_vol, atol=1e-6)
    assert torch.equal(out["mask"], want_mask)


def _assert_nested_allclose(a, b, atol=1e-5):
    if isinstance(a, dict):
        assert set(a.keys()) == set(b.keys())
        for k in a:
            if k == "_params":
                continue
            _assert_nested_allclose(a[k], b[k], atol=atol)
    elif isinstance(a, list):
        assert len(a) == len(b)
        for x, y in zip(a, b):
            _assert_nested_allclose(x, y, atol=atol)
    elif isinstance(a, torch.Tensor):
        assert a.shape == b.shape and a.dtype == b.dtype
        if a.is_floating_point():
            assert torch.allclose(a, b, rtol=0, atol=atol), f"max diff={(a - b).abs().max()}"
        else:
            assert torch.equal(a, b)
    elif isinstance(a, np.ndarray):
        assert np.allclose(a, b, rtol=0, atol=atol)
    else:
        assert a == b


def _pipelines_for_parity():
    view = T.Compose(
        T.RandomResizedCrop(64, scale=(0.2, 1.0)),
        T.Flip(p=0.5),
        T.ColorJitter(0.4, 0.4, 0.2, 0.1, p=0.8),
        T.Grayscale(p=0.5),
        T.Solarize(threshold=0.5, p=0.5),
        T.GaussianBlur(5, sigma=(0.1, 2.0), p=0.5),
        T.Normalize(),
    )
    paired = T.Compose(
        T.RandomResizedCrop(
            48, scale=(0.3, 1.0), source=["image", "mask"], interpolation={"image": "bilinear", "mask": "nearest"}
        ),
        T.Flip(p=0.5, source=["image", "mask"]),
        T.Normalize(source="image"),
    )
    mv_list = T.MultiView([view, T.Compose(T.RandomResizedCrop(32, scale=(0.1, 0.4)), T.Flip(), T.Normalize())])
    mv_named = T.MultiView(
        {
            "global": T.Compose(
                T.RandomResizedCrop(64, scale=(0.4, 1.0)),
                T.Flip(p=0.5),
                T.Normalize(),
                T.PatchMask(patch_size=16, keep_ratio=0.5, target="patches", mask_target="patch_idx"),
            ),
            "local": T.Compose(T.RandomResizedCrop(32, scale=(0.1, 0.4)), T.Flip(), T.Normalize()),
        }
    )
    rand_comb = T.Compose(
        T.RandomChoice([T.RandomResizedCrop(48, scale=(0.4, 0.9)), T.CenterCrop(48)]),
        T.RandomApply(T.Compose(T.Flip(p=1.0), T.Solarize(0.5, p=1.0)), p=0.6),
        T.Normalize(),
    )
    return [
        ("ssl_compose", view),
        ("paired_image_mask", paired),
        ("multiview_list", mv_list),
        ("multiview_named_sparse", mv_named),
        ("random_choice_apply", rand_comb),
    ]


@pytest.mark.parametrize("name,tf", _pipelines_for_parity(), ids=lambda x: x if isinstance(x, str) else "")
def test_single_sample_call_matches_batched_reference_atol_1e5(name, tf):
    sample = _make_sample(seed=7, h=96, w=128)
    single = tf(sample, rng=np.random.default_rng(1234))

    # Batched reference on N=1 with identical RNG seed.
    shapes = {"image": np.array([[96, 128]]), "mask": np.array([[96, 128]])}
    params = tf.draw(np.random.default_rng(1234), shapes)
    batched = tf.apply_batch([sample], params)

    # Extract index 0 from batched output and verify exact match within atol=1e-5.
    def _unbatch0(obj):
        if isinstance(obj, dict):
            return {k: _unbatch0(v) for k, v in obj.items()}
        if isinstance(obj, list):
            if obj and isinstance(obj[0], (dict, list)):
                return [_unbatch0(v) for v in obj]
            return obj[0]
        if isinstance(obj, torch.Tensor):
            return obj[0]
        return obj

    _assert_nested_allclose(single, _unbatch0(batched), atol=1e-5)


def test_record_params_writes_clean_params_metadata():
    sample = _make_sample(seed=1)
    tf = T.Compose(
        T.RandomResizedCrop(48, scale=(0.3, 1.0)),
        T.Flip(p=0.5),
        T.ColorJitter(0.4, 0.4, 0.2, 0.1, p=1.0),
        T.Normalize(),
        record_params=True,
    )
    out = tf(sample, rng=np.random.default_rng(5))
    assert "_params" not in sample
    assert "_params" in out
    rec = out["_params"]
    assert isinstance(rec, list) and len(rec) == 4
    assert [r["op"] for r in rec] == ["RandomResizedCrop", "Flip", "ColorJitter", "Normalize"]
    assert rec[0]["box"].shape == (4,)
    assert isinstance(rec[1]["flip"], bool)
    assert rec[2]["jitter"].shape == (4,) and "hue" in rec[2]

    # MultiView record_params.
    mv = T.MultiView({"a": T.Compose(T.Flip(p=1.0)), "b": T.Compose(T.CenterCrop(32))}, record_params=True)
    mv_out = mv(sample, rng=np.random.default_rng(2))
    assert "_params" in mv_out and set(mv_out["_params"].keys()) == {"a", "b"}
    assert mv_out["_params"]["a"][0]["flip"] is True
    assert mv_out["_params"]["b"][0]["start"].tolist() == [32, 48]


def test_color_jitter_hue_matches_torchvision():
    from torchvision.transforms.functional import adjust_hue

    g = torch.Generator().manual_seed(9)
    rgb = torch.rand((3, 32, 32), generator=g, dtype=torch.float32)
    op = T.ColorJitter(brightness=0.0, contrast=0.0, saturation=0.0, hue=0.25, p=1.0)
    for hf in (-0.2, 0.0, 0.15, 0.4):
        params = {"jitter": np.array([[1.0, 1.0, 1.0, 0.0]]), "hue": np.array([hf])}
        got = op.apply(rgb, params, 0)
        want = adjust_hue(rgb, hf)
        assert torch.allclose(got, want, atol=1e-4), f"hue={hf}, max diff={(got - want).abs().max()}"


def test_fitted_op_scalers_invertible_and_world_model_composition():
    rng = np.random.default_rng(0)
    ds = [{"action": rng.normal(loc=[2.0, -5.0, 0.5], scale=[0.5, 3.0, 1.2]).astype(np.float32)} for _ in range(128)]

    z = T.ZScoreScaler(source="action")
    with pytest.raises(RuntimeError, match="fitted"):
        z(ds[0])

    z.fit(ds, column="action")
    assert z.is_fitted
    x_t = torch.tensor([1.5, -2.0, 2.3], dtype=torch.float32)
    y_t = z(x_t)
    assert torch.allclose(z.inverse(y_t), x_t, atol=1e-5)

    # Dict round-trip + state_dict persistence.
    sample_dict = {"action": x_t}
    scaled_dict = z(sample_dict)
    inv_dict = z.inverse(scaled_dict)
    assert torch.allclose(inv_dict["action"], x_t, atol=1e-5)

    z2 = T.ZScoreScaler(source="action").load_state_dict(z.state_dict())
    assert torch.allclose(z2(x_t), y_t, atol=1e-6)

    # PercentileScaler round-trip on numpy & torch.
    p = T.PercentileScaler(low=5.0, high=95.0, source="action").fit(ds, column="action")
    x_np = np.array([1.5, -2.0, 2.3], dtype=np.float32)
    assert np.allclose(p.inverse(p(x_np)), x_np, atol=1e-5)
    assert torch.allclose(p.inverse(p(x_t)), x_t, atol=1e-5)

    # World model episode composition (master plan example #5).
    g = torch.Generator().manual_seed(1)
    ep = {
        "pixels": torch.randint(0, 256, (3, 64, 64), generator=g, dtype=torch.uint8),
        "goal_pixels": torch.randint(0, 256, (3, 64, 64), generator=g, dtype=torch.uint8),
        "action": x_t,
    }
    wm_tf = T.Compose(
        T.Resize(32, source=["pixels", "goal_pixels"]),
        T.Normalize(source=["pixels", "goal_pixels"]),
        z,
    )
    out = wm_tf(ep, rng=np.random.default_rng(0))
    assert out["pixels"].shape == (3, 32, 32)
    assert out["goal_pixels"].shape == (3, 32, 32)
    assert torch.allclose(z.inverse(out["action"]), x_t, atol=1e-5)
