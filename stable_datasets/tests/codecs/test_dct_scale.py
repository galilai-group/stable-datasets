"""Unit tests for per-codec reduced-size JPEG DCT decode (1/2, 1/4, 1/8, and 'auto' scale selection)."""

from __future__ import annotations

import numpy as np
import pytest

from stable_datasets.codecs import (
    RestartJpeg,
    choose_dct_scale,
    normalize_dct_scale,
    select_dct_scales,
)
from stable_datasets.core.schema import VideoDecodeConfig
from stable_datasets.transforms import (
    CenterCrop,
    Compose,
    Flip,
    MultiView,
    Normalize,
    RandomCrop,
    RandomResizedCrop,
    Resize,
)


def _psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    return 99.9 if mse == 0.0 else float(10.0 * np.log10((255.0**2) / mse))


def _box_downscale(img: np.ndarray, scale: int) -> np.ndarray:
    """Exact area/box average downscale reference for dimensions divisible by ``scale``."""
    h, w, c = img.shape
    return img.reshape(h // scale, scale, w // scale, scale, c).mean(axis=(1, 3))


def _natural_test_images(h: int = 192, w: int = 256, seed: int = 0) -> list[np.ndarray]:
    """Smooth gradients + soft structures + mild texture resembling natural photographs."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:h, :w].astype(np.float64)
    r = 128.0 + 70.0 * np.sin(2.0 * np.pi * xx / w) * np.cos(np.pi * yy / h)
    g = 120.0 + 60.0 * np.cos(2.0 * np.pi * yy / h) + 30.0 * (xx / w)
    b = 100.0 + 80.0 * np.sin(np.pi * (xx + yy) / (w + h))
    base = np.stack([r, g, b], axis=-1)
    # Add a soft Gaussian blob and gentle noise
    cy, cx = h * 0.4, w * 0.6
    blob = 65.0 * np.exp(-(((yy - cy) ** 2 + (xx - cx) ** 2) / (2.0 * 28.0**2)))
    base[..., 0] += blob
    base[..., 2] -= 0.5 * blob
    noisy = base + rng.normal(0.0, 4.0, base.shape)
    return [np.clip(np.round(noisy), 0, 255).astype(np.uint8)]


def test_normalize_dct_scale_valid_and_invalid():
    assert normalize_dct_scale(None) == "1/1"
    assert normalize_dct_scale(1) == "1/1"
    assert normalize_dct_scale("1/1") == "1/1"
    assert normalize_dct_scale(1.0) == "1/1"
    assert normalize_dct_scale(2) == "1/2"
    assert normalize_dct_scale("1/2") == "1/2"
    assert normalize_dct_scale(0.5) == "1/2"
    assert normalize_dct_scale(4) == "1/4"
    assert normalize_dct_scale("1/4") == "1/4"
    assert normalize_dct_scale(0.25) == "1/4"
    assert normalize_dct_scale(8) == "1/8"
    assert normalize_dct_scale("1/8") == "1/8"
    assert normalize_dct_scale(0.125) == "1/8"
    assert normalize_dct_scale("auto") == "auto"
    assert normalize_dct_scale(" AUTO ") == "auto"

    for bad in ("1/3", "1/16", 3, 16, 0.3, True, False, "approx"):
        with pytest.raises(ValueError):
            normalize_dct_scale(bad)

    assert repr(RestartJpeg()) == "RestartJpeg()"
    assert repr(RestartJpeg(dct_scale="1/4")) == "RestartJpeg(dct_scale='1/4')"
    assert RestartJpeg(dct_scale="1/2").dct_denom == 2
    assert RestartJpeg(dct_scale="auto").dct_denom is None

    # VideoDecodeConfig also validates and normalizes dct_scale cleanly.
    cfg = VideoDecodeConfig(num_frames=8, dct_scale=4)
    assert cfg.dct_scale == "1/4"
    cfg_auto = VideoDecodeConfig(num_frames=8, dct_scale="auto")
    assert cfg_auto.dct_scale == "auto"


def test_choose_dct_scale_never_undersamples():
    # Exact boundary checks
    assert choose_dct_scale((224, 224), 224) == "1/1"
    assert choose_dct_scale((447, 447), 224) == "1/1"
    assert choose_dct_scale((448, 448), 224) == "1/2"
    assert choose_dct_scale((895, 895), 224) == "1/2"
    assert choose_dct_scale((896, 896), 224) == "1/4"
    assert choose_dct_scale((1791, 1791), 224) == "1/4"
    assert choose_dct_scale((1792, 1792), 224) == "1/8"

    # Non-square source limited by the tighter axis (never undersamples short axis)
    assert choose_dct_scale((2048, 300), 224) == "1/1"
    assert choose_dct_scale((2048, 500), 224) == "1/2"
    assert choose_dct_scale((1000, 2000), (200, 100)) == "1/4"


def test_select_dct_scales_for_transform_chains():
    rng = np.random.default_rng(0)
    shapes = np.array([[256, 256], [512, 512], [1024, 1024], [2048, 2048]], dtype=np.int64)

    # Pure Resize(224) selects exact largest safe denominator per sample
    tf_resize = Compose(Flip(p=0.5), Resize(224), Normalize())
    p_resize = tf_resize.draw(rng, shapes)
    assert select_dct_scales(tf_resize, p_resize, shapes).tolist() == [1, 2, 4, 8]

    # Non-resizing ops (RandomCrop / CenterCrop / Flip / None) always stay at 1/1
    for tf_keep in (None, Compose(Flip()), Compose(RandomCrop(64)), Compose(CenterCrop(64))):
        p = [] if tf_keep is None else tf_keep.draw(rng, shapes)
        assert select_dct_scales(tf_keep, p, shapes).tolist() == [1, 1, 1, 1]

    # RandomResizedCrop chooses per-sample scale from actual drawn crop size (never undersampling)
    tf_rrc = Compose(Flip(p=1.0), RandomResizedCrop(64, scale=(0.25, 0.9), ratio=(0.9, 1.1)), Normalize())
    p_rrc = tf_rrc.draw(rng, shapes)
    denoms = select_dct_scales(tf_rrc, p_rrc, shapes)
    boxes = p_rrc[1]["box"]
    for i in range(len(shapes)):
        crop_h = float(boxes[i, 2] - boxes[i, 0])
        crop_w = float(boxes[i, 3] - boxes[i, 1])
        d = int(denoms[i])
        assert crop_h / d >= 64.0 and crop_w / d >= 64.0
        if d < 8:
            assert min(crop_h / (2 * d), crop_w / (2 * d)) < 64.0

    # MultiView takes minimum ratio across ALL views so no branch undersamples
    mv = MultiView(
        {
            "global": Compose(Resize(256), Normalize()),
            "local": Compose(Resize(64), Normalize()),
        }
    )
    p_mv = mv.draw(rng, shapes)
    # Constrained by global Resize(256): [256->1, 512->2, 1024->4, 2048->8]
    assert select_dct_scales(mv, p_mv, shapes).tolist() == [1, 2, 4, 8]


@pytest.mark.parametrize(
    "case,save",
    [
        ("4:2:0 q90", {"quality": 90, "subsampling": 2}),
        ("4:2:2 q90", {"quality": 90, "subsampling": 1}),
        ("4:4:4 q90", {"quality": 90, "subsampling": 0}),
        ("4:2:0 q90 opt", {"quality": 90, "subsampling": 2, "optimize": True}),
        ("gray q90", {"quality": 90, "gray": True}),
    ],
)
@pytest.mark.parametrize("scale_str,denom", [("1/2", 2), ("1/4", 4), ("1/8", 8)])
def test_cpu_reduced_dct_shapes_and_accuracy(case, save, scale_str, denom):
    pytest.importorskip("numba")
    pytest.importorskip("PIL")
    from stable_datasets.tests.codecs.test_gpu_jpeg import restart_coded

    save = dict(save)
    gray = save.pop("gray", False)
    imgs = _natural_test_images(h=192, w=256, seed=42)
    (j, seg), *_ = restart_coded(imgs, gray=gray, **save)

    full = RestartJpeg(dct_scale="1/1").decode_region(j, seg, (0, 0, 192, 256))
    got = RestartJpeg(dct_scale=scale_str).decode_region(j, seg, (0, 0, 192, 256))
    assert got.shape == (192 // denom, 256 // denom, 1 if gray else 3)
    assert got.dtype == np.uint8

    # Compare against exact box-average downscale of full-resolution 1/1 decode
    ref_down = _box_downscale(full, denom)
    psnr_box = _psnr(got, ref_down)
    max_abs = float(np.abs(got.astype(np.float64) - ref_down).max())
    assert psnr_box >= 38.0, f"{case} {scale_str}: PSNR vs box_ref={psnr_box:.2f} dB"
    assert max_abs <= 12.0, f"{case} {scale_str}: max_abs vs box_ref={max_abs:.2f}"

    # Verify RestartJpeg.decode(j) matches decode_region on the full frame
    got_whole = RestartJpeg(dct_scale=scale_str).decode(j)
    assert np.array_equal(got_whole, got)

    # Also compare against libjpeg-turbo's own scaled decode when simplejpeg is available
    simplejpeg = pytest.importorskip("simplejpeg")
    libj = simplejpeg.decode_jpeg(
        j.tobytes(),
        colorspace="GRAY" if gray else "RGB",
        min_height=192 // denom,
        min_width=256 // denom,
        min_factor=denom,
        fastdct=False,
        fastupsample=True,
    ).reshape(got.shape)
    psnr_libj = _psnr(got, libj)
    assert psnr_libj >= 40.0, f"{case} {scale_str}: PSNR vs libjpeg-turbo={psnr_libj:.2f} dB"


@pytest.mark.parametrize("scale_str,denom", [("1/1", 1), ("1/2", 2), ("1/4", 4), ("1/8", 8)])
def test_reduced_dct_odd_dimensions_and_partial_boxes(scale_str, denom):
    pytest.importorskip("numba")
    pytest.importorskip("PIL")
    from stable_datasets.tests.codecs.test_gpu_jpeg import frames, restart_coded

    h, w = 133, 197  # non-multiple of 8 and 16
    (j, seg), *_ = restart_coded(frames(1, h=h, w=w, seed=7), quality=90, subsampling=2)
    full_s = RestartJpeg(dct_scale=scale_str).decode_region(j, seg, (0, 0, h, w))
    assert full_s.shape == (-(-h // denom), -(-w // denom), 3)

    # Partial region box matches exact slice of full scaled decode
    box = (16, 32, 112, 160)
    part_s = RestartJpeg(dct_scale=scale_str).decode_region(j, seg, box)
    y0_s, x0_s = box[0] // denom, box[1] // denom
    y1_s, x1_s = -(-box[2] // denom), -(-box[3] // denom)
    assert part_s.shape == (y1_s - y0_s, x1_s - x0_s, 3)
    assert np.array_equal(part_s, full_s[y0_s:y1_s, x0_s:x1_s])


@pytest.mark.gpu
@pytest.mark.parametrize(
    "case,save",
    [
        ("4:2:0 q90", {"quality": 90, "subsampling": 2}),
        ("4:2:2 q90", {"quality": 90, "subsampling": 1}),
        ("4:4:4 q90", {"quality": 90, "subsampling": 0}),
        ("4:2:0 q90 opt", {"quality": 90, "subsampling": 2, "optimize": True}),
        ("gray q90", {"quality": 90, "gray": True}),
    ],
)
@pytest.mark.parametrize("scale", [1, 2, 4, 8])
def test_gpu_triton_reduced_dct_matches_cpu_bitwise(case, save, scale):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    pytest.importorskip("triton")
    pytest.importorskip("numba")
    from stable_datasets.codecs.gpu_jpeg import (
        decode_mcus_np,
        decode_rgb_scaled,
        header,
        mcu_offsets,
        pixels_scaled_np,
    )
    from stable_datasets.tests.codecs.test_gpu_jpeg import frames, restart_coded

    save = dict(save)
    gray = save.pop("gray", False)
    for j, seg in restart_coded(frames(2, h=136, w=200, seed=3), gray=gray, **save):
        hdr = header(j.tobytes())
        off = mcu_offsets(j, seg, hdr["sos_end"])
        data_gpu = torch.from_numpy(np.concatenate([j, np.zeros(16, np.uint8)])).cuda()
        got = decode_rgb_scaled(data_gpu, torch.from_numpy(off).cuda(), hdr, scale=scale).cpu().numpy()
        want = pixels_scaled_np(decode_mcus_np(j, off, hdr), hdr, scale=scale)
        assert np.array_equal(got, want), (case, scale)
