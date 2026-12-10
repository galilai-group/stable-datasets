"""``Resize(int)`` sets the shorter edge and keeps the aspect ratio; ``Resize((h, w))`` is exact."""

from __future__ import annotations

import numpy as np
import pytest
import torch

import stable_datasets.transforms as T


SHAPES = [(480, 640), (640, 480), (300, 300), (100, 333), (333, 100), (257, 1023)]


def _image(h, w, dtype=torch.float32):
    x = torch.rand(3, h, w)
    return x if dtype == torch.float32 else (x * 255).to(dtype)


def _shorter_edge(size, h, w):
    """torchvision's rule: the shorter edge becomes ``size``, the longer is ``int(size * long / short)``."""
    return (size, int(size * w / h)) if h <= w else (int(size * h / w), size)


@pytest.mark.parametrize("mode", ["bilinear", "nearest", "bicubic"])
@pytest.mark.parametrize(("h", "w"), SHAPES)
def test_an_int_size_sets_the_shorter_edge(h, w, mode):
    op = T.Resize(64, interpolation=mode)
    out = T.Compose(op)({"image": _image(h, w)})["image"]
    assert tuple(out.shape[-2:]) == _shorter_edge(64, h, w)


def test_a_tuple_size_is_exact_and_a_one_element_tuple_is_an_int():
    assert tuple(T.Resize((40, 90))({"image": _image(480, 640)})["image"].shape) == (3, 40, 90)
    assert T.Resize((64,)) == T.Resize(64)
    assert tuple(T.Resize([64])({"image": _image(100, 300)})["image"].shape[-2:]) == (64, 192)


@pytest.mark.parametrize("size", [0, -4, (0, 4), (4, -1), (1, 2, 3)])
def test_a_bad_size_is_an_error(size):
    with pytest.raises(ValueError, match="Resize size"):
        T.Resize(size)


def test_out_shape_matches_what_apply_produces_per_sample():
    op = T.Resize(48)
    shapes = np.array(SHAPES)
    planned = op.out_shape({}, shapes)
    for (h, w), want in zip(SHAPES, planned):
        assert tuple(op.apply(_image(h, w), {}, 0).shape[-2:]) == tuple(want)


def test_a_batch_of_one_shape_is_resized_at_once_and_matches_per_sample():
    xs = torch.rand(4, 3, 120, 200)
    op = T.Resize(32)
    out = T.Compose(op).apply_batch({"image": xs}, rng=np.random.default_rng(0))["image"]
    assert tuple(out.shape) == (4, 3, 32, 53)
    for i in range(4):
        torch.testing.assert_close(out[i], op.apply(xs[i], {}, i))


def test_a_batch_of_mixed_aspect_ratios_returns_a_list_of_exact_outputs():
    items = [_image(h, w) for h, w in SHAPES]
    out = T.Compose(T.Resize(32)).apply_batch({"image": items}, rng=np.random.default_rng(0))["image"]
    assert isinstance(out, list)
    assert [tuple(t.shape[-2:]) for t in out] == [_shorter_edge(32, h, w) for h, w in SHAPES]


def test_a_video_clip_keeps_its_frames_and_resizes_each_to_the_shorter_edge():
    clip = torch.rand(5, 3, 90, 160)
    out = T.Compose(T.Resize(45, source="video"))({"video": clip})["video"]
    assert tuple(out.shape) == (5, 3, 45, 80)


def test_an_image_and_its_mask_resize_to_the_same_shape():
    tf = T.Compose(T.Resize(32, source=["image", "mask"], interpolation={"image": "bilinear", "mask": "nearest"}))
    sample = {"image": _image(100, 300), "mask": torch.randint(0, 3, (1, 100, 300), dtype=torch.uint8)}
    out = tf(sample)
    assert out["image"].shape[-2:] == out["mask"].shape[-2:] == (32, 96)
    assert out["mask"].dtype == torch.uint8


def test_the_signature_tells_a_shorter_edge_from_a_square():
    assert T.Resize(32).signature() != T.Resize((32, 32)).signature()


# -- torchvision -----------------------------------------------------------------------------------------------------


@pytest.fixture(params=["v1", "v2"])
def tv(request):
    pytest.importorskip("torchvision")
    if request.param == "v1":
        import torchvision.transforms as tvt
    else:
        import torchvision.transforms.v2 as tvt
    return tvt


@pytest.mark.parametrize("size", [64, [64]])
@pytest.mark.parametrize(("h", "w"), SHAPES)
def test_torchvision_resize_with_one_size_lowers_and_matches(tv, size, h, w):
    ext = tv.Resize(size)
    (op,) = T.Compose(ext).ops
    assert isinstance(op, T.Resize) and op.size == 64
    x = _image(h, w)
    got = T.Compose(ext)({"image": x})["image"]
    want = ext(x)
    assert got.shape == want.shape
    torch.testing.assert_close(got, want, rtol=0, atol=1e-5)


# -- the fused paired spatial path -------------------------------------------------------------------------------------


def test_compiled_and_reference_pipelines_agree_on_a_shorter_edge_resize():
    tf = T.Compose(T.Resize(24), T.Normalize())
    xs = torch.randint(0, 256, (3, 3, 60, 90), dtype=torch.uint8)
    ref = tf.apply_batch({"image": xs}, rng=np.random.default_rng(0))["image"]
    one = torch.stack([tf({"image": xs[i]})["image"] for i in range(3)])
    assert tuple(ref.shape) == (3, 3, 24, 36)
    torch.testing.assert_close(ref, one, rtol=0, atol=1e-5)


def test_the_dct_downscale_follows_the_shorter_edge():
    from stable_datasets.codecs.jpeg import select_dct_scales

    scales = select_dct_scales(T.Compose(T.Resize(100)), [{}], np.array([[800, 1600], [200, 4000], [450, 450]]))
    assert scales.tolist() == [8, 2, 4]
