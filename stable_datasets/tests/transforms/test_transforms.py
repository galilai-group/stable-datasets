import numpy as np
import pytest


torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")

from stable_datasets.transforms import (  # noqa: E402
    ColorJitter,
    Compose,
    Flip,
    GaussianBlur,
    Grayscale,
    Normalize,
    RandomCrop,
    RandomResizedCrop,
    Resize,
)


def images(n=6, seed=0, shapes=((120, 160), (97, 211), (64, 64), (300, 90), (224, 224), (31, 47))):
    g = torch.Generator().manual_seed(seed)
    return [torch.randint(0, 256, (3, h, w), generator=g, dtype=torch.uint8) for h, w in shapes[:n]]


def shapes_of(xs):
    return np.array([x.shape[-2:] for x in xs])


def same(a, b, chain):
    """Equal, to float rounding where roi_align resamples (its sample positions come from region coordinates)."""
    if any(isinstance(op, RandomResizedCrop) for op in chain.ops):
        return torch.allclose(a, b, rtol=0, atol=5e-4)  # measured: under 3e-5 before Normalize
    return torch.equal(a, b)


def crop_region(x, box):
    nd = len(box) // 2
    return x[(..., *[slice(int(a), int(b)) for a, b in zip(box[:nd], box[nd:])])]


CHAINS = [
    Compose(RandomResizedCrop(96, scale=(0.08, 1.0))),
    Compose(RandomResizedCrop(64, scale=(0.02, 0.3)), Flip(), ColorJitter(p=1.0, gray_p=0.5), Normalize()),
    Compose(Normalize(mean=(0.1, 0.2, 0.3), std=(0.5, 0.6, 0.7)), RandomResizedCrop(48, scale=(0.5, 1.0))),
    Compose(RandomCrop((40, 50)), Flip(p=1.0)),
    Compose(RandomCrop(70)),
]


@pytest.mark.parametrize("chain", CHAINS, ids=lambda c: "-".join(op[0] for op in c.signature()))
def test_the_region_alone_gives_the_same_output(chain):
    xs = images()
    if isinstance(chain.ops[0], Normalize):
        xs = [x.float() / 255 for x in xs]
    params = chain.draw(np.random.default_rng(3), shapes_of(xs))
    boxes = chain.region(params)
    assert (boxes[:, :2] >= 0).all() and (boxes[:, 2:] <= shapes_of(xs)).all()
    for i, x in enumerate(xs):
        full = chain.apply(x, params, i)
        part = chain.apply(crop_region(x, boxes[i]), params, i, origin=boxes[i, :2])
        assert full.shape == part.shape
        assert same(full, part, chain), i


def test_region_is_small_for_small_crops():
    xs = images()
    chain = Compose(RandomResizedCrop(32, scale=(0.01, 0.02)))
    boxes = chain.region(chain.draw(np.random.default_rng(0), shapes_of(xs)))
    area = np.prod(boxes[:, 2:] - boxes[:, :2], 1)
    assert (area < 0.2 * np.prod(shapes_of(xs), 1)).all()


def test_random_resized_crop_boxes():
    shapes = np.tile([[480, 640]], (2000, 1))
    op = RandomResizedCrop(224, scale=(0.2, 0.6), ratio=(0.5, 2.0))
    b = op.draw(np.random.default_rng(1), shapes)["box"]
    h, w = b[:, 2] - b[:, 0], b[:, 3] - b[:, 1]
    assert (b[:, :2] >= 0).all() and (b[:, 2] <= 480 + 1e-9).all() and (b[:, 3] <= 640 + 1e-9).all()
    frac = h * w / (480 * 640)
    assert frac.min() >= 0.2 - 1e-9 and frac.max() <= 0.6 + 1e-9
    assert (w / h).min() >= 0.5 - 1e-9 and (w / h).max() <= 2.0 + 1e-9


def test_random_resized_crop_matches_roi_align_on_the_whole_frame():
    from torchvision.ops import roi_align

    x = images(1)[0]
    op = RandomResizedCrop(56, scale=(0.3, 1.0))
    chain = Compose(op)
    params = chain.draw(np.random.default_rng(0), shapes_of([x]))
    y0, x0, y1, x1 = params[0]["box"][0]
    want = roi_align(x[None].float() / 255, torch.tensor([[0, x0, y0, x1, y1]], dtype=torch.float32), 56, 1.0,
                     op.sampling_ratio(x.shape[-2:]), aligned=True)[0]  # fmt: skip
    assert torch.equal(chain.apply(x, params, 0), want)


def test_clips_share_parameters_across_frames():
    g = torch.Generator().manual_seed(0)
    clip = torch.randint(0, 256, (4, 3, 90, 120), generator=g, dtype=torch.uint8)
    chain = Compose(RandomResizedCrop(32), Flip(p=1.0), ColorJitter(p=1.0, gray_p=0.0))
    params = chain.draw(np.random.default_rng(0), [[90, 120]])
    out = chain.apply(clip, params, 0)
    assert out.shape == (4, 3, 32, 32)
    one = Compose(*chain.ops).apply(clip[2], params, 0)
    assert torch.allclose(out[2], one)


def test_random_crop_nd_and_padding():
    vol = torch.arange(2 * 10 * 12 * 14).reshape(2, 10, 12, 14)
    chain = Compose(RandomCrop((4, 5, 6)))
    params = chain.draw(np.random.default_rng(0), [[10, 12, 14]])
    out = chain.apply(vol, params, 0)
    s = params[0]["start"][0]
    assert torch.equal(out, vol[:, s[0] : s[0] + 4, s[1] : s[1] + 5, s[2] : s[2] + 6])
    small = Compose(RandomCrop((8, 8)))
    p = small.draw(np.random.default_rng(0), [[5, 20]])
    out = small.apply(torch.ones(1, 5, 20), p, 0)
    assert out.shape == (1, 8, 8) and out[:, 5:].sum() == 0 and out[:, :5].min() == 1
    assert small.out_shape(p).tolist() == [[8, 8]]


def test_jitter_and_gray():
    x = images(1)[0].float() / 255
    off = Compose(ColorJitter(p=0.0, gray_p=0.0))
    assert torch.equal(off.apply(x, off.draw(np.random.default_rng(0), [[120, 160]]), 0), x)
    gray = Compose(ColorJitter(p=0.0, gray_p=1.0))
    y = gray.apply(x, gray.draw(np.random.default_rng(0), [[120, 160]]), 0)
    assert torch.equal(y[0], y[1]) and torch.equal(y[1], y[2])


def test_contrast_uses_luma_mean():
    """Contrast adjustment must pivot on the grayscale luma mean, not the unweighted RGB channel average."""
    from torchvision.transforms.functional import adjust_contrast

    # Pure green image: unweighted RGB mean = 1/3 ≈ 0.3333, Rec.601 luma mean = 0.587.
    green = torch.zeros((3, 8, 8), dtype=torch.float32)
    green[1] = 1.0
    op = ColorJitter(brightness=0.0, contrast=0.5, saturation=0.0, p=1.0, gray_p=0.0)
    params = {"jitter": np.array([[1.0, 0.0, 1.0, 0.0]], dtype=np.float64)}
    out = op.apply(green, params, 0)
    # With contrast factor = 0, every pixel collapses to the pivot mean mu.
    assert torch.allclose(out, torch.full_like(green, 0.587), atol=1e-6)
    assert not torch.allclose(out, torch.full_like(green, 1.0 / 3.0), atol=1e-2)

    # Matches torchvision.transforms.functional.adjust_contrast on an arbitrary RGB image.
    rgb = images(1, seed=42)[0].float() / 255.0
    for factor in (0.0, 0.5, 1.4):
        p = {"jitter": np.array([[1.0, factor, 1.0, 0.0]], dtype=np.float64)}
        got = op.apply(rgb, p, 0)
        want = adjust_contrast(rgb, factor)
        assert torch.allclose(got, want, atol=1e-3), f"factor={factor}, max diff={(got - want).abs().max()}"

    # Grayscale 1-channel input still works cleanly.
    gray1 = torch.linspace(0.0, 1.0, 16, dtype=torch.float32).reshape(1, 4, 4)
    got1 = op.apply(gray1, {"jitter": np.array([[1.0, 0.0, 1.0, 0.0]], dtype=np.float64)}, 0)
    assert torch.allclose(got1, torch.full_like(gray1, 0.5), atol=1e-6)


def test_whole_input_chains():
    xs = images(2)
    # Resize reads the whole input, so it cannot start from a non-zero partial region.
    whole = Compose(Resize((20, 30)), RandomCrop((10, 10)))
    params = whole.draw(np.random.default_rng(0), shapes_of(xs))
    assert (whole.region(params)[:, 2:] == shapes_of(xs)).all()
    with pytest.raises(ValueError, match="whole input"):
        whole.apply(xs[0][:, 1:], params, 0, origin=(1, 0))
    resized = Compose(Resize((20, 30)), Normalize())
    p = resized.draw(np.random.default_rng(0), shapes_of(xs))
    assert resized.apply(xs[1], p, 1).shape == (3, 20, 30)

    # Flip -> RandomResizedCrop now commutes via backward Regions propagation and reads only the flipped crop.
    commuted = Compose(Flip(p=1.0), RandomResizedCrop(32, scale=(0.05, 0.2)))
    cp = commuted.draw(np.random.default_rng(0), shapes_of(xs))
    boxes = commuted.region(cp)
    assert (np.prod(boxes[:, 2:] - boxes[:, :2], 1) < np.prod(shapes_of(xs), 1)).all()
    for i, x in enumerate(xs):
        full = commuted.apply(x, cp, i)
        part = commuted.apply(crop_region(x, boxes[i]), cp, i, origin=boxes[i, :2])
        assert same(full, part, commuted), i


def test_draws_are_reproducible_and_signatures_name_settings():
    chain = CHAINS[1]
    a = chain.draw(np.random.default_rng(7), [[100, 100]] * 3)
    b = chain.draw(np.random.default_rng(7), [[100, 100]] * 3)
    for pa, pb in zip(a, b):
        for k in pa:
            assert np.array_equal(pa[k], pb[k])
    assert chain.signature() == CHAINS[1].signature()
    assert Compose(RandomResizedCrop(96)).signature() != Compose(RandomResizedCrop(64)).signature()


@pytest.mark.gpu
def test_the_fused_view_kernel_takes_the_same_parameters():
    """transforms.kernels.views fuses RandomResizedCrop, Flip, ColorJitter and Normalize: same parameters, same output."""
    if not torch.cuda.is_available():
        pytest.skip("needs a GPU")
    pytest.importorskip("triton")
    import math

    from stable_datasets.transforms.kernels.views import Views, view_frames

    B, T, H, W = 3, 4, 128, 160
    g = torch.Generator(device="cuda").manual_seed(0)
    clip = torch.randint(0, 256, (B, T, H, W, 3), device="cuda", generator=g, dtype=torch.uint8)
    rrc = RandomResizedCrop(64, scale=(0.3, 1.0))
    chain = Compose(rrc, Flip(), ColorJitter(p=1.0, gray_p=0.3), Normalize())
    params = chain.draw(np.random.default_rng(0), [[H, W]] * B)
    box = torch.tensor(params[0]["box"][:, [1, 0, 3, 2]], dtype=torch.float32, device="cuda").contiguous()
    max_side = math.sqrt(rrc.scale[1] * H * W * rrc.ratio[1])
    views = Views(box, torch.tensor(params[1]["flip"], device="cuda"),
                  torch.tensor(params[2]["jitter"], dtype=torch.float32, device="cuda").contiguous(), rrc.size,
                  rrc.sampling_ratio((H, W)), B, min(max_side, max(H, W)))  # fmt: skip
    fused = view_frames(clip, views)
    ref = torch.stack([chain.apply(clip[b].permute(0, 3, 1, 2), params, b) for b in range(B)])
    assert (fused - ref).abs().max() < 2e-4


def test_the_view_kernels_reject_non_contiguous_parameters():
    """The kernels index box / flip / jitter by row * width: a column-indexed (strided) box would silently read the
    wrong rows for B > 1, so Views must hand them over contiguous."""
    pytest.importorskip("triton")
    from stable_datasets.transforms.kernels.views import Views, view_frames

    clip = torch.zeros(2, 1, 32, 32, 3, dtype=torch.uint8)
    boxes = np.array([[0, 0, 32, 32], [0, 0, 32, 32]], dtype=np.float32)[:, [1, 0, 3, 2]]
    strided = torch.tensor(boxes, dtype=torch.float32).t().contiguous().t()
    assert not strided.is_contiguous()
    flip = torch.zeros(2, dtype=torch.bool)
    with pytest.raises(ValueError, match="Views.box"):
        view_frames(clip, Views(strided, flip, None, 16, 1, 2, 32.0))


def test_primitive_ops_default_to_neutral_probabilities():
    assert Flip().p == 0.5
    assert ColorJitter().p == 1.0 and ColorJitter().gray_p == 0.0
    assert Grayscale().p == 1.0 and GaussianBlur(7).p == 1.0


import stable_datasets.transforms as T  # noqa: E402


class TestContrastPivotValidation:
    """``ColorJitter(contrast_pivot="view")`` in front of a tubelet ``PatchMask`` fails when the pipeline is built."""

    MSG = "not supported in front of a tubelet PatchMask"

    def test_compose_rejects_it_at_construction(self):
        with pytest.raises(ValueError, match=self.MSG):
            T.Compose(
                T.RandomResizedCrop(16),
                T.ColorJitter(0.4, 0.4, 0.2, contrast_pivot="view"),
                T.Normalize(),
                T.PatchMask(8, keep_ratio=0.5, tubelet_size=2),
            )

    def test_every_multiview_branch_is_checked_when_it_is_built(self):
        def bad():
            return T.Compose(
                T.ColorJitter(contrast_pivot="view", source="video"), T.PatchMask(8, tubelet_size=2, source="video")
            )

        with pytest.raises(ValueError, match=self.MSG):
            T.MultiView({"ok": T.Compose(T.Normalize()), "bad": bad()})

    def test_a_loader_rejects_it_before_any_worker_starts(self, tmp_path):
        from stable_datasets.tests.loading.test_cuda_stages import _image_ds

        with pytest.raises(ValueError, match=self.MSG):
            _image_ds(tmp_path, n=4).loader(
                2,
                transforms=T.Compose(
                    T.ColorJitter(contrast_pivot="view"), T.PatchMask(8, keep_ratio=0.5, tubelet_size=2)
                ),
                workers=2,
            )

    @pytest.mark.parametrize(
        "ops",
        [
            lambda: (T.ColorJitter(0.4, 0.4, 0.2, contrast_pivot="view"), T.PatchMask(8, keep_ratio=0.5)),
            lambda: (T.ColorJitter(0.4, 0.4, 0.2, contrast_pivot="image"), T.PatchMask(8, tubelet_size=2)),
            lambda: (T.ColorJitter(0.4, 0.0, 0.2, contrast_pivot="view"), T.PatchMask(8, tubelet_size=2)),
            lambda: (T.ColorJitter(contrast_pivot="view", source="a"), T.PatchMask(8, tubelet_size=2, source="b")),
            lambda: (T.PatchMask(8, tubelet_size=2), T.ColorJitter(contrast_pivot="view")),
        ],
        ids=["sparse-2d", "exact-pivot", "no-contrast", "other-stream", "jitter-after-mask"],
    )
    def test_supported_combinations_still_build(self, ops):
        T.Compose(*ops())
