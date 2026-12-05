"""Parametrized view-stage (``"view"``) fused fast-path equivalence tests, view-level contrast-pivot tests,
separable ``GaussianBlur`` + ``torch.compile`` trailing fallback tests, ``explain(analyze=True)``
decode-stage + view-stage reporting tests, and ``@pytest.mark.gpu`` Triton equivalence & DINOv2/SimCLR benchmark tests.
"""

from __future__ import annotations

import time

import numpy as np
import pytest
import torch

from stable_datasets.codecs import RestartJpeg
from stable_datasets.loading import EpochSampler, PlanLoader, Planner
from stable_datasets.tests.kernels.test_fast_equivalence import build_heterogeneous_jpeg_store
from stable_datasets.transforms import (
    ColorJitter,
    CompileFallbackWarning,
    Compose,
    Flip,
    GaussianBlur,
    Grayscale,
    MultiView,
    Normalize,
    PatchMask,
    RandomResizedCrop,
    Solarize,
    compile_pipeline,
)
from stable_datasets.transforms.kernels import (
    TrailingCompiled,
    compile_trailing_op,
    execute_view_fast_dict,
    list_fast,
    run_trailing_ops,
    select_view_fast,
)


@pytest.fixture(scope="module")
def jpeg_store(tmp_path_factory):
    return build_heterogeneous_jpeg_store(tmp_path_factory.mktemp("site2_jpeg"), include_gray=False)


def _assert_nested_close(a, b, *, atol: float = 5e-4, exact_int: bool = True):
    if isinstance(a, dict):
        assert isinstance(b, dict) and set(a.keys()) == set(b.keys())
        for k in a:
            _assert_nested_close(a[k], b[k], atol=atol, exact_int=exact_int)
    elif isinstance(a, list):
        assert isinstance(b, list) and len(a) == len(b)
        for x, y in zip(a, b):
            _assert_nested_close(x, y, atol=atol, exact_int=exact_int)
    elif isinstance(a, torch.Tensor):
        a_cpu, b_cpu = a.detach().cpu(), b.detach().cpu()
        assert a_cpu.shape == b_cpu.shape, f"shape mismatch: {a_cpu.shape} vs {b_cpu.shape}"
        assert a_cpu.dtype == b_cpu.dtype, f"dtype mismatch: {a_cpu.dtype} vs {b_cpu.dtype}"
        if not a_cpu.is_floating_point() and exact_int:
            assert torch.equal(a_cpu, b_cpu)
        else:
            diff = (a_cpu.float() - b_cpu.float()).abs().max().item()
            assert diff <= atol, f"max abs diff {diff:.6g} > {atol:.6g}"
    else:
        assert a == b


def _make_img_batch(b: int = 4, h: int = 96, w: int = 112, seed: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, 256, (b, 3, h, w), generator=g, dtype=torch.uint8)


def _make_video_batch(
    b: int = 2, t: int = 4, h: int = 80, w: int = 96, seed: int = 1, ch_last: bool = False
) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    shape = (b, t, h, w, 3) if ch_last else (b, t, 3, h, w)
    return torch.randint(0, 256, shape, generator=g, dtype=torch.uint8)


# ---------------------------------------------------------------------------------------------------------------
# 1. Parametrized CPU equivalence over ALL registered view-stage FAST entries vs reference=True
# ---------------------------------------------------------------------------------------------------------------
SITE2_CASES = [
    (
        "img2d.dense_ssl",
        "img2d",
        ("img2d.dense_ssl",),
        Compose(
            Flip(p=0.5),
            RandomResizedCrop(48, scale=(0.3, 0.9)),
            Flip(p=0.5),
            ColorJitter(0.4, 0.4, 0.2, 0.1, p=0.9),
            Grayscale(p=0.3),
            Solarize(0.5, p=0.4),
            GaussianBlur(23, sigma=(0.1, 2.0), p=0.6),
            Normalize(),
        ),
    ),
    (
        "img2d.sparse_patches.image",
        "img2d",
        ("img2d.sparse_patches", "image"),
        Compose(
            RandomResizedCrop(64, scale=(0.4, 0.9)),
            Flip(p=0.5),
            ColorJitter(0.4, 0.4, 0.2, 0.05, p=1.0, contrast_pivot="image"),
            Solarize(0.6, p=0.3),
            Normalize(),
            PatchMask(patch_size=16, keep_ratio=0.35, target="patches", mask_target="patch_idx"),
        ),
    ),
    (
        "img2d.sparse_patches.view_c2",
        "img2d",
        ("img2d.sparse_patches", "view"),
        Compose(
            RandomResizedCrop(64, scale=(0.4, 0.9)),
            Flip(p=0.5),
            ColorJitter(0.4, 0.4, 0.2, 0.05, p=1.0, contrast_pivot="view"),
            Grayscale(p=0.3),
            Normalize(),
            PatchMask(patch_size=16, keep_ratio=0.35, target="patches", mask_target="patch_idx"),
        ),
    ),
    (
        "img2d.paired_spatial",
        "img2d",
        ("img2d.paired_spatial",),
        Compose(
            Flip(p=0.5, source=["image", "mask"]),
            RandomResizedCrop(48, scale=(0.3, 0.9), source=["image", "mask"], interpolation={"mask": "nearest"}),
            Flip(p=0.5, source=["image", "mask"]),
            ColorJitter(0.4, 0.4, 0.2, 0.1, p=0.8, source="image"),
            Normalize(source="image"),
        ),
    ),
    (
        "video.dense_clips",
        "video",
        ("video.dense_clips",),
        Compose(
            RandomResizedCrop(48, scale=(0.3, 0.9), source="video"),
            Flip(p=0.5, source="video"),
            ColorJitter(0.4, 0.4, 0.2, 0.05, p=0.9, source="video"),
            Grayscale(p=0.3, source="video"),
            Normalize(source="video"),
        ),
    ),
    (
        "video.sparse_patches.image",
        "video",
        ("video.sparse_patches", "image"),
        Compose(
            RandomResizedCrop(64, scale=(0.4, 0.9), source="video"),
            Flip(p=0.5, source="video"),
            ColorJitter(0.4, 0.4, 0.2, 0.0, p=1.0, contrast_pivot="image", source="video"),
            Normalize(source="video"),
            PatchMask(patch_size=16, keep_ratio=0.35, source="video", target="patches", mask_target="patch_idx"),
        ),
    ),
    (
        "video.sparse_patches.view_c2",
        "video",
        ("video.sparse_patches", "view"),
        Compose(
            RandomResizedCrop(64, scale=(0.4, 0.9), source="video"),
            Flip(p=0.5, source="video"),
            ColorJitter(0.4, 0.4, 0.2, 0.0, p=1.0, contrast_pivot="view", source="video"),
            Normalize(source="video"),
            PatchMask(patch_size=16, keep_ratio=0.35, source="video", target="patches", mask_target="patch_idx"),
        ),
    ),
]


VOL3D_KEY = ("vol3d", ("vol3d.chunk_crop_norm",))
VOL3D_SPARSE_KEY = ("vol3d", ("vol3d.sparse_patches",))


def test_site2_test_matrix_covers_every_registered_cpu_view_entry():
    from stable_datasets.tests.kernels._modal_cases import MODAL_CASES

    registered_keys = {(e.codec, e.signature) for e in list_fast(stage="view", device="cpu")}
    tested_keys = {(codec, sig) for _, codec, sig, _ in SITE2_CASES} | {(c[1], c[2]) for c in MODAL_CASES}
    tested_keys.add(VOL3D_KEY)  # test_vol3d_cpu_fast_equivalence_vs_reference
    tested_keys.add(VOL3D_SPARSE_KEY)  # test_vol3d_sparse_patches_cpu_fast_equivalence_vs_reference
    assert registered_keys.issubset(tested_keys), f"untested view stage entries: {registered_keys - tested_keys}"


def test_vol3d_cpu_fast_equivalence_vs_reference():
    """``vol3d.chunk_crop_norm`` on whole volumes (no codec regions) equals the reference chain."""
    from stable_datasets.transforms import RandomCrop

    tf = Compose(
        Flip(p=0.5, axis=-1, source="volume"),
        RandomCrop((8, 12, 16), source="volume"),
        Flip(p=0.5, axis=-3, source="volume"),
        Normalize(mean=(0.1, -0.2), std=(1.5, 0.7), channel_axis=-4, source="volume"),
    )
    top_sel, _, view_plan = select_view_fast(tf, device="cpu", modality="vol3d", reference=False)
    assert top_sel is not None and top_sel.matched and (top_sel.codec, top_sel.signature) == VOL3D_KEY
    assert view_plan is not None and view_plan.matched_all

    g = torch.Generator().manual_seed(0)
    batch = {"volume": torch.randn(3, 2, 20, 24, 28, generator=g), "label": torch.tensor([0, 1, 2])}
    compiled = compile_pipeline(tf, input_keys=list(batch), warn_fusion_breaks=False)
    params = compiled.draw(np.random.default_rng(4), {"volume": np.tile([20, 24, 28], (3, 1))})
    ref = compiled.apply_batch(batch, params, reference=True)
    out = compiled.apply_batch(batch, params)
    torch.testing.assert_close(out["volume"], ref["volume"], atol=1e-5, rtol=0)
    assert torch.equal(out["label"], batch["label"])


def test_vol3d_sparse_patches_cpu_fast_equivalence_vs_reference():
    """``vol3d.sparse_patches`` on whole volumes (no codec regions) equals the reference chain."""
    from stable_datasets.transforms import PatchMask3D, RandomCrop

    tf = Compose(
        Flip(p=0.5, axis=-1, source="volume"),
        RandomCrop((8, 12, 16), source="volume"),
        Flip(p=0.5, axis=-3, source="volume"),
        Normalize(mean=(0.1, -0.2), std=(1.5, 0.7), channel_axis=-4, source="volume"),
        PatchMask3D((4, 4, 8), keep_ratio=0.5, source="volume", target="tokens", mask_target="keep"),
    )
    top_sel, _, view_plan = select_view_fast(tf, device="cpu", modality="vol3d", reference=False)
    assert top_sel is not None and top_sel.matched and (top_sel.codec, top_sel.signature) == VOL3D_SPARSE_KEY
    assert view_plan is not None and view_plan.matched_all

    g = torch.Generator().manual_seed(0)
    batch = {"volume": torch.randn(3, 2, 20, 24, 28, generator=g), "label": torch.tensor([0, 1, 2])}
    compiled = compile_pipeline(tf, input_keys=list(batch), warn_fusion_breaks=False)
    params = compiled.draw(np.random.default_rng(4), {"volume": np.tile([20, 24, 28], (3, 1))})
    ref = compiled.apply_batch(batch, params, reference=True)
    out = compiled.apply_batch(batch, params)
    assert tuple(out["tokens"].shape) == (3, 6, 2 * 4 * 4 * 8)
    torch.testing.assert_close(out["tokens"], ref["tokens"], atol=1e-5, rtol=0)
    assert torch.equal(out["keep"], ref["keep"]) and torch.equal(out["label"], batch["label"])


@pytest.mark.parametrize("name,modality,expected_sig,tf", SITE2_CASES, ids=[c[0] for c in SITE2_CASES])
def test_site2_cpu_fast_equivalence_vs_reference(name, modality, expected_sig, tf):
    """Every registered view-stage CPU FAST entry matches reference=True on identical drawn params."""
    top_sel, _, view_plan = select_view_fast(tf, device="cpu", modality=modality, reference=False)
    assert top_sel is not None and top_sel.matched
    assert top_sel.codec == modality
    assert top_sel.signature == expected_sig
    assert view_plan is not None and view_plan.matched_all

    if modality == "img2d" and expected_sig == ("img2d.paired_spatial",):
        img = _make_img_batch(4, 96, 112, seed=11)
        g = torch.Generator().manual_seed(12)
        mask = torch.randint(0, 21, (4, 96, 112), generator=g, dtype=torch.int64)
        batch = {"image": img, "mask": mask, "label": torch.tensor([0, 1, 2, 3])}
        shapes = {"image": np.tile([96, 112], (4, 1)), "mask": np.tile([96, 112], (4, 1))}
    elif modality == "img2d":
        img = _make_img_batch(4, 96, 112, seed=13)
        batch = {"image": img, "label": torch.tensor([1, 0, 1, 0])}
        shapes = {"image": np.tile([96, 112], (4, 1))}
    else:
        vid = _make_video_batch(2, 4, 80, 96, seed=15, ch_last=False)
        batch = {"video": vid, "label": torch.tensor([0, 1])}
        shapes = {"video": np.tile([80, 96], (2, 1))}

    compiled = compile_pipeline(tf, input_keys=list(batch.keys()), warn_fusion_breaks=False)
    params = compiled.draw(np.random.default_rng(42), shapes)

    fast_out = compiled.apply_batch(batch, params, reference=False)
    ref_out = compiled.apply_batch(batch, params, reference=True)
    # When PatchMask renames source -> target ("patches"), sparse view-stage intentionally skips materializing
    # the intermediate dense source tensor; verify all final target outputs + passthrough keys match exactly.
    bp = view_plan.branches[0]
    assert bp is not None
    compare_keys = set(bp.targets) | set(bp.extra_targets) | (set(batch.keys()) - set(tf.sources))
    for k in compare_keys:
        _assert_nested_close(fast_out[k], ref_out[k], atol=5e-4, exact_int=True)

    # Also verify direct execute_view_fast_dict matches reference=True
    direct_out = execute_view_fast_dict(batch, view_plan, params, device="cpu", reference=False)
    assert direct_out is not None
    for k in compare_keys:
        _assert_nested_close(direct_out[k], ref_out[k], atol=5e-4, exact_int=True)


def test_site2_paired_spatial_preserves_integer_and_bool_mask_dtypes():
    img = _make_img_batch(3, 64, 80, seed=21)
    tf = Compose(
        Flip(p=0.5, source=["image", "mask"]),
        RandomResizedCrop(32, scale=(0.4, 0.9), source=["image", "mask"], interpolation={"mask": "nearest"}),
        ColorJitter(0.3, 0.3, 0.2, 0.0, p=1.0, source="image"),
        Normalize(source="image"),
    )
    compiled = compile_pipeline(tf, input_keys=["image", "mask"])
    shapes = {"image": np.tile([64, 80], (3, 1)), "mask": np.tile([64, 80], (3, 1))}

    for dtype in (torch.int64, torch.int32, torch.uint8, torch.bool):
        g = torch.Generator().manual_seed(99)
        if dtype == torch.bool:
            mask = torch.randint(0, 2, (3, 64, 80), generator=g, dtype=torch.uint8).bool()
        else:
            mask = torch.randint(0, 19, (3, 64, 80), generator=g, dtype=dtype)
        batch = {"image": img, "mask": mask}
        params = compiled.draw(np.random.default_rng(7), shapes)
        fast_out = compiled.apply_batch(batch, params, reference=False)
        ref_out = compiled.apply_batch(batch, params, reference=True)
        assert fast_out["mask"].dtype == dtype
        assert torch.equal(fast_out["mask"], ref_out["mask"])
        assert torch.allclose(fast_out["image"], ref_out["image"], rtol=0, atol=5e-4)


def _video_launch_meta(*, contrast=0.4, pivot="image", sparse=False, canvas=(96, 112), ly0=None, lx0=None, vh=None):
    """The host ``meta`` of a video launch over a ``(2, 4, *canvas, 3)`` uint8 canvas, with geometry overrides."""
    from stable_datasets.transforms.kernels.views.launch import launch_meta
    from stable_datasets.transforms.kernels.views.runners import _unpack_source_for_canvas, extract_branch_arrays

    ops = [
        RandomResizedCrop(64, scale=(0.4, 0.9), source="video"),
        Flip(p=0.5, source="video"),
        ColorJitter(0.4, contrast, 0.2, 0.0, p=1.0, contrast_pivot=pivot, source="video"),
        Normalize(source="video"),
    ]
    if sparse:
        ops.append(
            PatchMask(patch_size=16, keep_ratio=0.35, source="video", target="patches", mask_target="patch_idx")
        )
    tf = Compose(*ops)
    _, _, view_plan = select_view_fast(tf, device="cpu", modality="video", reference=False)
    plan = view_plan.branches[0]
    src = torch.zeros((2, 4, *canvas, 3), dtype=torch.uint8)
    params = tf.draw(np.random.default_rng(0), {"video": np.tile(canvas, (2, 1))})
    t, ly, lx, h, w, frames, _, origins, ch_last = _unpack_source_for_canvas(src)
    info = extract_branch_arrays(plan, params, origins)
    meta = launch_meta(
        info, h if vh is None else np.asarray(vh), w, ly if ly0 is None else np.asarray(ly0),
        lx if lx0 is None else np.asarray(lx0),
    )  # fmt: skip
    return meta, t, frames, ch_last


@pytest.mark.parametrize(
    ("kwargs", "sparse", "expected"),
    [
        ({}, False, True),
        ({"contrast": 0.0}, False, True),
        ({"pivot": "view"}, False, False),
        ({"contrast": 0.0, "pivot": "view"}, False, True),
        ({"pivot": "view"}, True, True),
        ({"pivot": "image"}, True, False),
        ({"ly0": [3, 0]}, False, False),
        ({"lx0": [0, 5]}, True, False),
        ({"vh": [96, 80]}, False, False),
        ({"vh": [80, 80]}, False, False),
        ({"canvas": (64, 64)}, False, True),
    ],
    ids=[
        "dense",
        "dense-no-contrast",
        "dense-view-pivot",
        "dense-view-pivot-no-contrast",
        "sparse-view-pivot",
        "sparse-frame-pivot",
        "mcu-offset-ly0",
        "mcu-offset-lx0",
        "ragged-valid-height",
        "uniform-but-short-valid-height",
        "small-canvas",
    ],
)
def test_tensor_core_video_dispatch_needs_uniform_geometry_and_the_kernels_pivot(kwargs, sparse, expected):
    """The CPU-checkable half of the Triton dispatch: the tensor-core kernels ignore ``ly0/lx0/vh/vw`` and pivot dense
    contrast per frame, so any canvas or jitter they cannot honour goes to the generic kernel."""
    from stable_datasets.transforms.kernels.views.runners import use_tensor_core_video

    meta, canvas, frames, ch_last = _video_launch_meta(sparse=sparse, **kwargs)
    assert use_tensor_core_video(meta, canvas, frames, ch_last, sparse) is expected


@pytest.mark.parametrize("norm", [Normalize(mean=(0.5,), std=(0.25,)), Normalize()], ids=["len1", "default3"])
@pytest.mark.parametrize("patches", [False, True], ids=["dense", "sparse"])
def test_site2_normalize_on_one_channel_images_matches_reference_width(norm, patches):
    """A length-1 ``Normalize`` is a scalar on any channel count (1 channel stays 1); a length-3 one broadcasts a
    1-channel image to its own 3 channels. The fused path must give the reference's shape and values."""
    ops = [RandomResizedCrop(32, scale=(0.4, 0.9)), Flip(p=0.5), norm]
    if patches:
        ops.append(PatchMask(patch_size=16, keep_ratio=0.5, target="patches", mask_target="patch_idx"))
    tf = Compose(*ops)
    top_sel, _, view_plan = select_view_fast(tf, device="cpu", modality="img2d", reference=False)
    assert top_sel is not None and top_sel.matched and view_plan is not None and view_plan.matched_all
    g = torch.Generator().manual_seed(3)
    batch = {"image": torch.randint(0, 256, (3, 1, 40, 40), generator=g, dtype=torch.uint8)}
    compiled = compile_pipeline(tf, input_keys=["image"], warn_fusion_breaks=False)
    params = compiled.draw(np.random.default_rng(8), {"image": np.tile([40, 40], (3, 1))})
    key = "patches" if patches else "image"
    ref = compiled.apply_batch(batch, params, reference=True)[key]
    fast = compiled.apply_batch(batch, params)[key]
    direct = execute_view_fast_dict(batch, view_plan, params, device="cpu")
    assert direct is not None
    width = len(norm.mean) if len(norm.mean) > 1 else 1
    if patches:
        assert ref.shape[-1] == width * 16 * 16  # flattened (B, S, C * ph * pw) tokens
    else:
        assert ref.shape[1] == width
    for got in (fast, direct[key]):
        assert got.shape == ref.shape
        torch.testing.assert_close(got, ref, atol=5e-4, rtol=0)


def test_site2_video_channels_last_matches_channels_first():
    vid_ncthw = _make_video_batch(2, 4, 64, 80, seed=31, ch_last=False)
    vid_nthwc = vid_ncthw.permute(0, 1, 3, 4, 2).contiguous()
    tf = Compose(
        RandomResizedCrop(48, scale=(0.4, 0.9), source="video"),
        Flip(p=0.5, source="video"),
        ColorJitter(0.4, 0.4, 0.2, 0.0, p=1.0, contrast_pivot="view", source="video"),
        Normalize(source="video"),
        PatchMask(patch_size=16, keep_ratio=0.5, source="video"),
    )
    _, _, plan = select_view_fast(tf, device="cpu", modality="video", reference=False)
    assert plan is not None
    shapes = {"video": np.tile([64, 80], (2, 1))}
    params = tf.draw(np.random.default_rng(5), shapes)

    out_cf = execute_view_fast_dict({"video": vid_ncthw}, plan, params, device="cpu")
    out_cl = execute_view_fast_dict({"video": vid_nthwc}, plan, params, device="cpu")
    assert out_cf is not None and out_cl is not None
    assert torch.allclose(out_cf["video"], out_cl["video"], rtol=0, atol=1e-5)


# ---------------------------------------------------------------------------------------------------------------
# 2. contrast_pivot="view" vs exact "image" semantics
# ---------------------------------------------------------------------------------------------------------------
def test_color_jitter_contrast_pivot_view_vs_image():
    with pytest.raises(ValueError, match="contrast_pivot"):
        ColorJitter(contrast_pivot="invalid")  # type: ignore[arg-type]

    # High spatial contrast image: bright left half, dark right half so kept-patch mean != full-frame mean
    img = torch.zeros((2, 3, 64, 64), dtype=torch.uint8)
    img[:, :, :, :32] = 240
    img[:, :, :, 32:] = 15

    rrc = RandomResizedCrop(64, scale=(1.0, 1.0), ratio=(1.0, 1.0))
    pm = PatchMask(patch_size=16, keep_ratio=0.25)

    tf_img = Compose(rrc, ColorJitter(0.0, 0.8, 0.0, 0.0, p=1.0, contrast_pivot="image"), pm)
    tf_view = Compose(rrc, ColorJitter(0.0, 0.8, 0.0, 0.0, p=1.0, contrast_pivot="view"), pm)

    shapes = {"image": np.array([[64, 64], [64, 64]], dtype=np.int64)}
    params = tf_img.draw(np.random.default_rng(17), shapes)

    c_img = compile_pipeline(tf_img, input_keys=["image"])
    c_view = compile_pipeline(tf_view, input_keys=["image"])

    # Each mode's view-stage FAST matches its own reference=True
    out_img_fast = c_img.apply_batch({"image": img}, params, reference=False)
    out_img_ref = c_img.apply_batch({"image": img}, params, reference=True)
    assert torch.allclose(out_img_fast["image"], out_img_ref["image"], rtol=0, atol=1e-5)

    out_view_fast = c_view.apply_batch({"image": img}, params, reference=False)
    out_view_ref = c_view.apply_batch({"image": img}, params, reference=True)
    assert torch.allclose(out_view_fast["image"], out_view_ref["image"], rtol=0, atol=1e-5)

    # With keep_ratio=0.25 and strong spatial luminance gradient, view pivot differs from full-image pivot
    assert not torch.allclose(out_img_fast["image"], out_view_fast["image"], rtol=0, atol=1e-3)

    # With keep_ratio=1.0 (all patches kept), view pivot equals full-image pivot!
    tf_img_all = Compose(
        rrc, ColorJitter(0.0, 0.8, 0.0, 0.0, p=1.0, contrast_pivot="image"), PatchMask(16, keep_ratio=1.0)
    )
    tf_view_all = Compose(
        rrc, ColorJitter(0.0, 0.8, 0.0, 0.0, p=1.0, contrast_pivot="view"), PatchMask(16, keep_ratio=1.0)
    )
    params_all = tf_img_all.draw(np.random.default_rng(17), shapes)
    o1 = compile_pipeline(tf_img_all).apply_batch({"image": img}, params_all, reference=False)
    o2 = compile_pipeline(tf_view_all).apply_batch({"image": img}, params_all, reference=False)
    assert torch.allclose(o1["image"], o2["image"], rtol=0, atol=1e-5)


# ---------------------------------------------------------------------------------------------------------------
# 3. End-to-end DecodedCanvas (decode-stage) -> view-stage Fused View + PlanLoader.explain(analyze=True)
# ---------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize(
    "chain_name,chain,expected_view_sig",
    [
        (
            "dense_ssl_blur_solarize",
            Compose(
                Flip(p=0.5),
                RandomResizedCrop(48, scale=(0.25, 0.7)),
                ColorJitter(0.4, 0.4, 0.2, 0.1, p=0.9),
                Grayscale(p=0.3),
                Solarize(0.5, p=0.4),
                GaussianBlur(23, sigma=(0.1, 2.0), p=0.5),
                Normalize(),
            ),
            ("img2d.dense_ssl",),
        ),
        (
            "sparse_exact_pivot",
            Compose(
                RandomResizedCrop(64, scale=(0.35, 0.75)),
                Flip(p=0.5),
                ColorJitter(0.4, 0.4, 0.2, 0.0, p=1.0, contrast_pivot="image"),
                Normalize(),
                PatchMask(patch_size=16, keep_ratio=0.35),
            ),
            ("img2d.sparse_patches", "image"),
        ),
        (
            "sparse_contrast_pivot",
            Compose(
                RandomResizedCrop(64, scale=(0.35, 0.75)),
                Flip(p=0.5),
                ColorJitter(0.4, 0.4, 0.2, 0.0, p=1.0, contrast_pivot="view"),
                Normalize(),
                PatchMask(patch_size=16, keep_ratio=0.35),
            ),
            ("img2d.sparse_patches", "view"),
        ),
        (
            "dinov2_multiview",
            MultiView(
                {
                    "global_0": Compose(
                        RandomResizedCrop(48, scale=(0.4, 0.8)),
                        Flip(p=0.5),
                        ColorJitter(0.4, 0.4, 0.2, 0.1, p=0.8),
                        Grayscale(p=0.2),
                        GaussianBlur(23, p=0.5),
                        Normalize(),
                    ),
                    "global_1": Compose(
                        RandomResizedCrop(48, scale=(0.4, 0.8)),
                        Flip(p=0.5),
                        ColorJitter(0.4, 0.4, 0.2, 0.1, p=0.8),
                        Solarize(0.5, p=0.4),
                        Normalize(),
                    ),
                    "local_0": Compose(
                        RandomResizedCrop(32, scale=(0.15, 0.35)),
                        Flip(p=0.5),
                        ColorJitter(0.4, 0.4, 0.2, 0.1, p=0.8),
                        Normalize(),
                    ),
                }
            ),
            ("img2d.dense_ssl",),
        ),
        (
            "positional_multiview",
            MultiView(
                [
                    Compose(RandomResizedCrop(48, scale=(0.35, 0.75)), Flip(p=0.5), Normalize()),
                    Compose(RandomResizedCrop(32, scale=(0.15, 0.4)), Solarize(0.5, p=0.5), Normalize()),
                ]
            ),
            ("img2d.dense_ssl",),
        ),
    ],
)
def test_site1_canvas_to_site2_view_plan_loader_equivalence_and_explain(
    jpeg_store, chain_name, chain, expected_view_sig
):
    """End-to-end decode-stage DecodedCanvas -> view-stage FAST matches reference=True and reports both sites in explain()."""
    records, source = jpeg_store
    n = len(records)
    planner = Planner(RestartJpeg(dct_scale="1/1"), records, chain, sampler=EpochSampler(n, shuffle=False), gap=16)

    fast_loader = PlanLoader(planner, source, batch_size=n, seed=37, device="cpu", reference=False)
    ref_loader = PlanLoader(planner, source, batch_size=n, seed=37, device="cpu", reference=True)

    assert fast_loader.decode_fast is not None and fast_loader.decode_fast.matched
    assert fast_loader.view_fast is not None and fast_loader.view_fast.matched
    assert fast_loader.view_fast.signature == expected_view_sig

    assert ref_loader.decode_fast is not None and not ref_loader.decode_fast.matched
    assert ref_loader.view_fast is not None and not ref_loader.view_fast.matched
    assert ref_loader.view_fast.fallback_reason == "reference=True"

    fast_batch = next(iter(fast_loader))
    ref_batch = next(iter(ref_loader))
    _assert_nested_close(fast_batch, ref_batch, atol=5e-4, exact_int=True)

    # Verify explain(analyze=True) reports BOTH decode and view selections
    rep_fast = fast_loader.explain(analyze=True)
    assert rep_fast.decode_fast is not None and rep_fast.decode_fast.matched
    assert rep_fast.view_fast is not None and rep_fast.view_fast.matched
    assert rep_fast.analyze is not None
    assert rep_fast.analyze.fast_decode_name == rep_fast.decode_fast.name
    assert rep_fast.analyze.fast_view_name == rep_fast.view_fast.name
    text_fast = str(rep_fast)
    assert "decode stage: FAST[" in text_fast
    assert "view stage: FAST[" in text_fast

    rep_ref = ref_loader.explain(analyze=True)
    assert rep_ref.view_fast is not None and not rep_ref.view_fast.matched
    assert rep_ref.analyze is not None and rep_ref.analyze.fast_view_name is None
    assert "view stage: reference (fallback: reference=True" in str(rep_ref)


def test_explain_reports_site2_fallback_for_unmatched_custom_callable(jpeg_store):
    records, source = jpeg_store
    # A custom callable BEFORE RRC breaks view-stage fusion -> cleanly falls back to reference
    chain_break = Compose(lambda x: x * 0.5, RandomResizedCrop(48, scale=(0.3, 0.7)))
    planner = Planner(RestartJpeg(), records, chain_break, sampler=EpochSampler(len(records), shuffle=False))
    loader = PlanLoader(planner, source, batch_size=2, batches=1, seed=0)
    rep = loader.explain(analyze=True)
    assert rep.decode_fast is not None and rep.decode_fast.matched
    assert rep.view_fast is not None and not rep.view_fast.matched
    assert rep.view_fast.fallback_reason is not None
    assert "view stage: reference (fallback:" in str(rep)

    # A custom callable AFTER RRC stays fused in view-stage (executed via trailing op helper) and matches reference=True
    chain_trail = Compose(RandomResizedCrop(48, scale=(0.3, 0.7)), lambda x: x * 0.5)
    planner_t = Planner(RestartJpeg(), records, chain_trail, sampler=EpochSampler(len(records), shuffle=False))
    fast_t = PlanLoader(planner_t, source, batch_size=2, batches=1, seed=5, reference=False)
    ref_t = PlanLoader(planner_t, source, batch_size=2, batches=1, seed=5, reference=True)
    assert fast_t.view_fast is not None and fast_t.view_fast.matched
    _assert_nested_close(next(iter(fast_t)), next(iter(ref_t)), atol=5e-4)


# ---------------------------------------------------------------------------------------------------------------
# 4. Separable GaussianBlur(23) & torch.compile trailing fallback helper
# ---------------------------------------------------------------------------------------------------------------
def test_separable_gaussian_blur_23_and_trailing_compile_helper():
    x = torch.rand(4, 3, 48, 48, dtype=torch.float32)
    blur = GaussianBlur(kernel_size=23, sigma=(0.1, 2.0), p=0.5)
    params = blur.draw(np.random.default_rng(12), np.tile([48, 48], (4, 1)))
    # Ensure mixed active/inactive samples in batch
    params["sigma"][0] = 0.0
    params["sigma"][1] = 1.5
    params["sigma"][2] = 0.0
    params["sigma"][3] = 0.8

    batched = blur.apply_batch_tensor(x, params)
    per_sample = torch.stack([blur.apply(x[i], params, i) for i in range(4)], dim=0)
    assert torch.allclose(batched, per_sample, rtol=0, atol=1e-5)
    # Inactive samples are untouched
    assert torch.equal(batched[0], x[0])
    assert torch.equal(batched[2], x[2])

    # Trailing compile helper respects reference=True and produces identical output
    op_trailing = Compose(lambda t: t * 0.75 + 0.1).ops[0]
    p_trailing = op_trailing.draw(np.random.default_rng(0), np.tile([48, 48], (4, 1)))
    wrapped = compile_trailing_op(lambda t: t * 0.75 + 0.1, reference=True)
    assert isinstance(wrapped, TrailingCompiled)
    assert wrapped.is_compiled is False
    assert wrapped.fallback_reason == "reference=True"
    assert torch.allclose(wrapped(x), x * 0.75 + 0.1)

    y_ref = run_trailing_ops((blur, op_trailing), (params, p_trailing), x, reference=True)
    y_fast = run_trailing_ops((blur, op_trailing), (params, p_trailing), x, reference=False)
    assert torch.allclose(y_fast, y_ref, rtol=0, atol=1e-5)

    # Verify runtime eager fallback if compiled path raises
    wrapped_fb = compile_trailing_op(lambda t: t + 1.0, enabled=True, reference=False)
    if wrapped_fb.is_compiled:

        def _boom(_t):
            raise RuntimeError("synthetic dynamo failure")

        wrapped_fb._compiled = _boom
        with pytest.warns(CompileFallbackWarning, match="synthetic dynamo failure"):
            out_fb = wrapped_fb(x)
        assert not wrapped_fb.is_compiled
        assert "synthetic dynamo failure" in (wrapped_fb.fallback_reason or "")
        assert torch.allclose(out_fb, x + 1.0)


# ---------------------------------------------------------------------------------------------------------------
# 5. GPU Triton Equivalence & DINOv2/SimCLR Throughput Benchmark (@pytest.mark.gpu for Hydra qed)
# ---------------------------------------------------------------------------------------------------------------
@pytest.mark.gpu
@pytest.mark.parametrize("name,modality,expected_sig,tf", SITE2_CASES, ids=[c[0] for c in SITE2_CASES])
def test_site2_gpu_triton_equivalence_vs_reference(name, modality, expected_sig, tf):
    """Triton GPU view-stage kernels match CPU reference=True within <= 1 uint8 level (exact int for paired masks)."""
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    pytest.importorskip("triton")

    top_sel, _, view_plan = select_view_fast(tf, device="cuda", modality=modality, reference=False)
    assert top_sel is not None and top_sel.matched
    assert top_sel.signature == expected_sig
    assert view_plan is not None and view_plan.matched_all

    if modality == "img2d" and expected_sig == ("img2d.paired_spatial",):
        img = _make_img_batch(4, 96, 112, seed=11)
        g = torch.Generator().manual_seed(12)
        mask = torch.randint(0, 21, (4, 96, 112), generator=g, dtype=torch.int64)
        cpu_batch = {"image": img, "mask": mask}
        gpu_batch = {"image": img.cuda(), "mask": mask.cuda()}
        shapes = {"image": np.tile([96, 112], (4, 1)), "mask": np.tile([96, 112], (4, 1))}
    elif modality == "img2d":
        img = _make_img_batch(4, 96, 112, seed=13)
        cpu_batch = {"image": img}
        gpu_batch = {"image": img.cuda()}
        shapes = {"image": np.tile([96, 112], (4, 1))}
    else:
        vid = _make_video_batch(2, 4, 80, 96, seed=15, ch_last=False)
        cpu_batch = {"video": vid}
        gpu_batch = {"video": vid.cuda()}
        shapes = {"video": np.tile([80, 96], (2, 1))}

    compiled = compile_pipeline(tf, input_keys=list(cpu_batch.keys()), warn_fusion_breaks=False)
    params = compiled.draw(np.random.default_rng(42), shapes)

    gpu_out = compiled.apply_batch(gpu_batch, params, reference=False)
    ref_out = compiled.apply_batch(cpu_batch, params, reference=True)
    # 1 uint8 level = 1/255 ~= 0.00392; after ImageNet Normalize (/0.224) <= 0.02 (~1 uint8 level in pixel space)
    bp = view_plan.branches[0]
    assert bp is not None
    compare_keys = set(bp.targets) | set(bp.extra_targets) | (set(cpu_batch.keys()) - set(tf.sources))
    for k in compare_keys:
        _assert_nested_close(gpu_out[k], ref_out[k], atol=0.025, exact_int=True)


@pytest.mark.gpu
def test_site1_gpu_canvas_to_site2_gpu_triton_end_to_end(jpeg_store):
    """End-to-end GPU decode-stage DecodedCanvas -> GPU view-stage Triton kernel (dense + sparse view pivot + MultiView)."""
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    pytest.importorskip("triton")

    records, source = jpeg_store
    n = len(records)
    chains = [
        Compose(
            Flip(p=0.5),
            RandomResizedCrop(64, scale=(0.3, 0.8)),
            ColorJitter(0.4, 0.4, 0.2, 0.1, p=0.9),
            Grayscale(p=0.2),
            Solarize(0.5, p=0.3),
            Normalize(),
        ),
        Compose(
            RandomResizedCrop(64, scale=(0.35, 0.8)),
            Flip(p=0.5),
            ColorJitter(0.4, 0.4, 0.2, 0.0, p=1.0, contrast_pivot="view"),
            Normalize(),
            PatchMask(patch_size=16, keep_ratio=0.35),
        ),
    ]
    for chain in chains:
        planner = Planner(RestartJpeg(dct_scale="1/1"), records, chain, sampler=EpochSampler(n, shuffle=False), gap=16)
        gpu_loader = PlanLoader(planner, source, batch_size=n, seed=71, device="cuda", reference=False)
        ref_loader = PlanLoader(planner, source, batch_size=n, seed=71, device="cpu", reference=True)

        assert gpu_loader.decode_fast is not None and gpu_loader.decode_fast.matched
        assert gpu_loader.view_fast is not None and gpu_loader.view_fast.matched

        gpu_batch = next(iter(gpu_loader))
        ref_batch = next(iter(ref_loader))
        assert gpu_batch["image"].is_cuda
        _assert_nested_close(gpu_batch, ref_batch, atol=0.025, exact_int=True)


@pytest.mark.gpu
def test_gpu_dinov2_simclr_throughput_benchmark(tmp_path):
    """Hydra qed GPU throughput benchmark for DINOv2 (2x224 + 8x96) and SimCLR (2x224) decode-stage + view-stage."""
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    pytest.importorskip("triton")

    records, source = build_heterogeneous_jpeg_store(tmp_path, large=True)

    dinov2 = MultiView(
        {
            "global_0": Compose(
                RandomResizedCrop(224, scale=(0.32, 1.0)),
                Flip(p=0.5),
                ColorJitter(0.4, 0.4, 0.2, 0.1, p=0.8),
                Grayscale(p=0.2),
                GaussianBlur(23, p=1.0),
                Normalize(),
            ),
            "global_1": Compose(
                RandomResizedCrop(224, scale=(0.32, 1.0)),
                Flip(p=0.5),
                ColorJitter(0.4, 0.4, 0.2, 0.1, p=0.8),
                Grayscale(p=0.2),
                GaussianBlur(23, p=0.1),
                Solarize(0.5, p=0.2),
                Normalize(),
            ),
            **{
                f"local_{k}": Compose(
                    RandomResizedCrop(96, scale=(0.05, 0.32)),
                    Flip(p=0.5),
                    ColorJitter(0.4, 0.4, 0.2, 0.1, p=0.8),
                    Grayscale(p=0.2),
                    GaussianBlur(23, p=0.5),
                    Normalize(),
                )
                for k in range(8)
            },
        }
    )

    simclr = MultiView(
        [
            Compose(
                RandomResizedCrop(224, scale=(0.08, 1.0)),
                Flip(p=0.5),
                ColorJitter(0.8, 0.8, 0.8, 0.2, p=0.8),
                Grayscale(p=0.2),
                GaussianBlur(23, p=0.5),
                Normalize(),
            )
            for _ in range(2)
        ]
    )

    for label, pipeline in (("dinov2", dinov2), ("simclr", simclr)):
        planner = Planner(RestartJpeg(dct_scale="1/1"), records, pipeline, gap=16)
        loader = PlanLoader(planner, source, batch_size=32, batches=4, seed=0, device="cuda")
        # Warmup Triton JIT
        next(iter(loader))
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        rep = loader.explain(analyze=True, batches=3)
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        assert rep.decode_fast is not None and rep.decode_fast.matched
        assert rep.view_fast is not None and rep.view_fast.matched
        assert rep.analyze is not None and rep.analyze.samples == 96
        assert rep.analyze.samples_per_sec > 0.0 and dt > 0.0, f"{label} benchmark failed"
