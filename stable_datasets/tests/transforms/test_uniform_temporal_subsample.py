"""``UniformTemporalSubsample``: index math, edge cases, single/batched/ragged/JAX parity, the planner's view-stage
matching, ``explain()``, and the lowering of external ``UniformTemporalSubsample`` callables.

The decode pushdown into ``VideoStorage`` is covered in ``tests/video/test_video_temporal_subsample.py``.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest
import torch

import stable_datasets.transforms as T
from stable_datasets.transforms import UniformTemporalSubsample, uniform_temporal_indices
from stable_datasets.transforms.kernels.views import match_view_plan
from stable_datasets.transforms.ops.temporal import pushdown_site


def _clip(t: int, *, base: int = 0) -> torch.Tensor:
    """A ``(t, 3, 4, 5)`` clip whose frame ``k`` is filled with ``base + k``."""
    return (torch.arange(t, dtype=torch.float32) + base).view(t, 1, 1, 1).expand(t, 3, 4, 5).contiguous()


def _frames(x: torch.Tensor) -> list[int]:
    return [int(v) for v in x[:, 0, 0, 0]]


@pytest.mark.parametrize("length", range(1, 40))
@pytest.mark.parametrize("num_frames", [1, 2, 3, 4, 7, 8, 16, 33, 48])
def test_indices_equal_torch_linspace_long(length, num_frames):
    want = torch.linspace(0, length - 1, num_frames).long().numpy()
    got = uniform_temporal_indices(num_frames, length)
    np.testing.assert_array_equal(got, want)
    assert got.dtype == np.int64
    assert got.min() >= 0 and got.max() <= length - 1
    assert (np.diff(got) >= 0).all()
    if num_frames <= length:
        assert (np.diff(got) > 0).all()


def test_indices_without_torch_match_torch(monkeypatch):
    import builtins

    from stable_datasets.transforms.ops import temporal

    real_import = builtins.__import__

    def no_torch(name, *args, **kwargs):
        if name == "torch" or name.startswith("torch."):
            raise ImportError("no torch")
        return real_import(name, *args, **kwargs)

    temporal._indices.cache_clear()
    monkeypatch.setattr(builtins, "__import__", no_torch)
    try:
        got = {(n, t): temporal._indices(n, t).copy() for n in (1, 2, 5, 8, 16, 33) for t in range(1, 70)}
    finally:
        monkeypatch.undo()
        temporal._indices.cache_clear()
    for (n, t), idx in got.items():
        np.testing.assert_array_equal(idx, torch.linspace(0, t - 1, n).long().numpy())


def test_indices_return_fresh_arrays():
    a = uniform_temporal_indices(4, 16)
    a[:] = 0
    assert uniform_temporal_indices(4, 16).tolist() == [0, 5, 10, 15]


def test_edge_cases_one_frame_equal_length_and_upsampling():
    clip = _clip(10)
    assert _frames(UniformTemporalSubsample(1)(clip)) == [0]
    assert _frames(UniformTemporalSubsample(10)(clip)) == list(range(10))
    assert _frames(UniformTemporalSubsample(4)(clip)) == [0, 3, 6, 9]
    assert _frames(UniformTemporalSubsample(1)(_clip(1))) == [0]
    up = UniformTemporalSubsample(7)(_clip(3))
    assert _frames(up) == torch.linspace(0, 2, 7).long().tolist() == [0, 0, 0, 1, 1, 1, 2]


def test_invalid_arguments_raise_value_error():
    for bad in (0, -1, -8, True, 2.5, "4", None):
        with pytest.raises(ValueError):
            UniformTemporalSubsample(bad)
    with pytest.raises(ValueError):
        UniformTemporalSubsample(4, temporal_dim=1.5)
    with pytest.raises(ValueError):
        UniformTemporalSubsample(4)(torch.zeros(0, 3, 4, 4))
    with pytest.raises(ValueError):
        uniform_temporal_indices(4, 0)
    with pytest.raises(ValueError):
        UniformTemporalSubsample(4).apply_batch_tensor(torch.zeros(2, 0, 3, 4, 4), {})
    with pytest.raises(ValueError):
        UniformTemporalSubsample(4, temporal_dim=5)(torch.zeros(6, 3, 4, 4))


def test_other_frame_axes_and_negative_dims():
    x = torch.arange(2 * 6 * 5, dtype=torch.float32).view(2, 6, 5)
    got = UniformTemporalSubsample(3, temporal_dim=1)(x)
    torch.testing.assert_close(got, x[:, [0, 2, 5]])
    got = UniformTemporalSubsample(3, temporal_dim=-2)(x)
    torch.testing.assert_close(got, x[:, [0, 2, 5]])
    batch = torch.stack([x, x + 100])
    got = UniformTemporalSubsample(3, temporal_dim=1)._subsample(batch, batched=True)
    torch.testing.assert_close(got, batch[:, :, [0, 2, 5]])
    assert UniformTemporalSubsample(3, temporal_dim=-4).is_frame_axis
    assert not UniformTemporalSubsample(3, temporal_dim=1).is_frame_axis


def test_signature_and_defaults():
    op = UniformTemporalSubsample(8)
    assert op.default_source == "video" and op.modalities == ("video",) and op.pointwise
    assert op.sources == ("video",) and op.targets == ("video",)
    assert UniformTemporalSubsample(8, source="clip").sources == ("clip",)
    assert UniformTemporalSubsample(8, source="clip", target="small").targets == ("small",)
    assert op.signature() == ("UniformTemporalSubsample", 8, 0)
    assert op.signature() != UniformTemporalSubsample(4).signature()
    assert op.signature() != UniformTemporalSubsample(8, temporal_dim=1).signature()


def test_numpy_and_list_samples():
    clip = _clip(9).numpy()
    out = UniformTemporalSubsample(3)(clip)
    assert isinstance(out, np.ndarray) and out[:, 0, 0, 0].tolist() == [0, 4, 8]
    frames = [clip[k] for k in range(9)]
    out = UniformTemporalSubsample(3)(frames)
    assert isinstance(out, list) and [f[0, 0, 0] for f in out] == [0, 4, 8]


def test_single_sample_equals_batched_rows():
    op = UniformTemporalSubsample(5)
    batch = torch.stack([_clip(17, base=100 * b) for b in range(3)])
    got = op.apply_batch_tensor(batch, {})
    assert got.shape == (3, 5, 3, 4, 5)
    for b in range(3):
        torch.testing.assert_close(got[b], op(batch[b]))
    torch.testing.assert_close(got, batch[:, torch.linspace(0, 16, 5).long()])
    pipe = T.Compose(op)
    torch.testing.assert_close(pipe.apply_batch({"video": batch})["video"], got)


def test_ragged_clips_each_use_their_own_length():
    op = UniformTemporalSubsample(4)
    clips = [_clip(10), _clip(13, base=50), _clip(4, base=90)]
    got = op.apply_batch_tensor(clips, {})
    assert got.shape == (3, 4, 3, 4, 5)
    for i, c in enumerate(clips):
        torch.testing.assert_close(got[i], op(c))
    assert _frames(got[1]) == [50 + k for k in torch.linspace(0, 12, 4).long().tolist()]
    mixed = [_clip(10), torch.zeros(6, 3, 8, 8)]
    out = op.apply_batch_tensor(mixed, {})
    assert isinstance(out, list) and [o.shape[0] for o in out] == [4, 4]


def test_batched_apply_through_a_compiled_pipeline_and_a_dict_key():
    batch = torch.stack([_clip(12, base=7 * b) for b in range(2)])
    pipe = T.compile_pipeline(T.Compose(UniformTemporalSubsample(3, source="clip")))
    out = pipe.apply_batch({"clip": batch, "label": torch.tensor([0, 1])})
    torch.testing.assert_close(out["clip"], batch[:, [0, 5, 11]])
    torch.testing.assert_close(out["label"], torch.tensor([0, 1]))
    renamed_pipe = T.Compose(UniformTemporalSubsample(3, source="clip", target="small"), warn_fusion_breaks=False)
    renamed = renamed_pipe.apply_batch({"clip": batch})
    torch.testing.assert_close(renamed["small"], batch[:, [0, 5, 11]])
    torch.testing.assert_close(renamed["clip"], batch)


def test_identity_when_length_equals_num_frames_keeps_the_object():
    clip = _clip(6)
    assert UniformTemporalSubsample(6)(clip) is clip


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_cuda_batch_equals_cpu_batch():
    op = UniformTemporalSubsample(5)
    batch = torch.stack([_clip(17, base=3 * b) for b in range(3)])
    got = op.apply_batch_tensor(batch.cuda(), {})
    assert got.is_cuda
    torch.testing.assert_close(got.cpu(), op.apply_batch_tensor(batch, {}))
    ragged = op.apply_batch_tensor([_clip(9).cuda(), _clip(20).cuda()], {})
    assert ragged.is_cuda and ragged.shape[1] == 5


def test_jax_arrays_match_torch():
    jnp = pytest.importorskip("jax.numpy")
    op = UniformTemporalSubsample(4)
    batch = torch.stack([_clip(11, base=5 * b) for b in range(2)])
    want = op.apply_batch_tensor(batch, {}).numpy()
    got = op.apply_batch_tensor(jnp.asarray(batch.numpy()), {})
    assert type(got).__module__.startswith(("jax", "jaxlib"))
    np.testing.assert_array_equal(np.asarray(got), want)
    one = op(jnp.asarray(batch[0].numpy()))
    np.testing.assert_array_equal(np.asarray(one), want[0])
    ragged = op.apply_batch_tensor([jnp.asarray(_clip(9).numpy()), jnp.asarray(_clip(21).numpy())], {})
    assert ragged.shape == (2, 4, 3, 4, 5)
    pipe = T.Compose(op).apply_batch({"video": jnp.asarray(batch.numpy())})["video"]
    np.testing.assert_array_equal(np.asarray(pipe), want)


# ---------------------------------------------------------------------------------------------------------------
# Where the op may be pushed into decode
# ---------------------------------------------------------------------------------------------------------------
def _site(*ops):
    return pushdown_site(ops)


def test_pushdown_site_accepts_per_frame_ops_before_it():
    uts = UniformTemporalSubsample(4)
    assert _site(uts) == (0, None)
    assert _site(T.RandomResizedCrop(16), T.Flip(), uts, T.Normalize()) == (2, None)
    assert _site(T.Resize((8, 8)), T.ColorJitter(0.4, 0.4, 0.4, 0.1), T.Grayscale(), uts)[0] == 3
    assert _site(T.RandomApply(T.Flip(), p=0.5), uts)[0] == 1
    assert _site(T.Compose(T.CenterCrop(8), T.Flip()), uts)[0] == 1
    assert _site(T.ColorJitter(0.4, 0.4, 0.4, 0.1, contrast_pivot="image"), uts)[0] == 1
    assert _site(T.PatchMask(patch_size=4, num_keep=2), T.Flip()) == (None, None)


@pytest.mark.parametrize(
    "ops, why",
    [
        ((UniformTemporalSubsample(4), UniformTemporalSubsample(2)), "several"),
        ((UniformTemporalSubsample(4, temporal_dim=1),), "temporal_dim"),
        ((UniformTemporalSubsample(4, source="a", target="b"),), "one key"),
        ((T.ColorJitter(0.4, 0.4, 0.4, 0.1, contrast_pivot="view"), UniformTemporalSubsample(4)), "ColorJitter"),
        ((T.PatchMask(patch_size=4, num_keep=2), UniformTemporalSubsample(4)), "PatchMask"),
        ((lambda x: x, UniformTemporalSubsample(4)), "before UniformTemporalSubsample"),
    ],
)
def test_pushdown_site_declines_with_a_reason(ops, why):
    site, reason = pushdown_site(ops)
    assert site is None and why in reason


# ---------------------------------------------------------------------------------------------------------------
# View-stage matching: the op leads, the spatial ops still fuse
# ---------------------------------------------------------------------------------------------------------------
def test_leading_op_keeps_the_dense_clip_view_fused():
    pipe = T.Compose(
        UniformTemporalSubsample(4, source="video"),
        T.RandomResizedCrop((16, 16), source="video"),
        T.Flip(source="video"),
        T.ColorJitter(0.4, 0.4, 0.4, 0.1, source="video"),
        T.Normalize(source="video"),
    )
    plan = match_view_plan(pipe, modality="video")
    (bp,) = plan.branches
    assert bp is not None and bp.signature == ("video.dense_clips",) and bp.temporal_idx == 0
    assert bp.rrc_idx == 1 and bp.post_flip_indices == (2,) and bp.cj_idx == 3 and bp.norm_idx == 4
    assert bp.sources == ("video",) and bp.targets == ("video",)


def test_leading_op_keeps_tubelet_patch_mask_fused():
    pipe = T.Compose(
        UniformTemporalSubsample(4, source="video"),
        T.RandomResizedCrop((32, 32), source="video"),
        T.PatchMask(patch_size=16, tubelet_size=2, num_keep=2, source="video"),
    )
    (bp,) = match_view_plan(pipe, modality="video").branches
    assert bp is not None and bp.signature[0] == "video.sparse_patches" and bp.temporal_idx == 0
    assert bp.patch_mask_idx == 2


def test_trailing_op_runs_after_the_fused_view_stage():
    pipe = T.Compose(
        T.RandomResizedCrop((16, 16), source="video"),
        T.Flip(source="video"),
        UniformTemporalSubsample(4, source="video"),
    )
    (bp,) = match_view_plan(pipe, modality="video").branches
    assert bp is not None and bp.temporal_idx is None and bp.trailing_indices == (2,)


def test_a_leading_op_on_another_frame_axis_does_not_fuse():
    pipe = T.Compose(
        UniformTemporalSubsample(4, temporal_dim=1, source="video"), T.RandomResizedCrop((16, 16), source="video")
    )
    (bp,) = match_view_plan(pipe, modality="video").branches
    assert bp is None


def test_a_disconnected_stream_after_the_op_does_not_fuse():
    pipe = T.Compose(UniformTemporalSubsample(4, source="video"), T.RandomResizedCrop((16, 16), source="other"))
    (bp,) = match_view_plan(pipe, modality="video").branches
    assert bp is None


def test_view_runner_subsamples_a_batch_it_was_not_decoded_for():
    from stable_datasets.transforms.kernels.views.runners import subsample_frames

    pipe = T.Compose(
        UniformTemporalSubsample(4, source="video"),
        T.RandomResizedCrop((16, 16), source="video"),
    )
    (bp,) = match_view_plan(pipe, modality="video").branches
    batch = torch.stack([_clip(16), _clip(16, base=50)])
    got = subsample_frames(batch, bp)
    torch.testing.assert_close(got, batch[:, [0, 5, 10, 15]])
    again = subsample_frames(got, bp)
    assert again is got
    with pytest.raises(ValueError):
        subsample_frames(batch[0], bp)
    no_op = match_view_plan(T.Compose(T.RandomResizedCrop((16, 16), source="video")), modality="video").branches[0]
    assert subsample_frames(batch, no_op) is batch


def _compiled_clips(*ops, t=12):
    from stable_datasets.tests.kernels.test_site2_views import _make_video_batch

    batch = {"video": _make_video_batch(2, t, 80, 96, seed=3), "label": torch.tensor([0, 1])}
    compiled = T.compile_pipeline(T.Compose(*ops), input_keys=list(batch), warn_fusion_breaks=False)
    params = compiled.draw(np.random.default_rng(5), {"video": np.tile([80, 96], (2, 1))})
    return compiled, batch, params


def _video_ops(*tail):
    return (
        UniformTemporalSubsample(4, source="video"),
        T.RandomResizedCrop((16, 16), source="video"),
        T.Flip(source="video"),
        *tail,
    )


@pytest.mark.parametrize("layout", ["NCHW", "NHWC"])
def test_compiled_clip_pipeline_subsamples_before_the_fused_views(layout):
    ops = _video_ops(T.ColorJitter(0.4, 0.4, 0.4, 0.1, source="video"), T.Normalize(source="video"))
    compiled, batch, params = _compiled_clips(*ops)
    ref = compiled.apply_batch(batch, params, reference=True)["video"]
    fast = compiled.apply_batch(batch, params, layout=layout)["video"]
    want = ref if layout == "NCHW" else ref.movedim(-3, -1)
    assert ref.shape == (2, 4, 3, 16, 16) and fast.shape == want.shape
    assert torch.allclose(fast.float(), want.float(), atol=1e-3)
    sel = T.kernels.views.select_view_fast(T.Compose(*ops), device="cpu", modality="video")[2]
    assert sel.branches[0].signature == ("video.dense_clips",) and sel.branches[0].temporal_idx == 0


def test_compiled_clip_pipeline_with_tubelets_subsamples_first():
    ops = (
        UniformTemporalSubsample(8, source="video"),
        T.RandomResizedCrop((32, 32), source="video"),
        T.PatchMask(patch_size=16, tubelet_size=2, num_keep=2, source="video"),
    )
    compiled, batch, params = _compiled_clips(*ops, t=16)
    ref = compiled.apply_batch(batch, params, reference=True)["video"]
    fast = compiled.apply_batch(batch, params)["video"]
    assert ref.shape == fast.shape and torch.allclose(fast.float(), ref.float(), atol=1e-3)


def test_compiled_clip_pipeline_on_jax_matches_the_torch_reference():
    jax = pytest.importorskip("jax")
    ops = _video_ops(T.Normalize(source="video"))
    compiled, batch, params = _compiled_clips(*ops)
    ref = compiled.apply_batch(batch, params, reference=True)["video"]
    for reference in (False, True):
        out = compiled.apply_batch(batch, params, backend="jax", layout="NCHW", reference=reference)["video"]
        assert isinstance(out, jax.Array)
        np.testing.assert_allclose(np.asarray(out), ref.numpy(), atol=2e-3)


def test_decoded_canvas_is_subsampled_by_the_view_runner():
    from stable_datasets.codecs.gpu_jpeg import DecodedCanvas
    from stable_datasets.transforms.kernels.views.runners import subsample_frames

    pipe = T.Compose(_video_ops())
    (bp,) = match_view_plan(pipe, modality="video").branches
    pixels = torch.randint(0, 255, (2, 12, 8, 8, 3), dtype=torch.uint8).numpy()
    canvas = DecodedCanvas(
        canvas=pixels,
        origins=np.zeros((2, 2), np.int64),
        boxes=np.tile([0, 0, 8, 8], (2, 1)).astype(np.int64),
        channels=np.full(2, 3, np.int64),
        dct_scales=np.ones(2, np.int32),
        full_shapes=np.tile([8, 8], (2, 1)).astype(np.int64),
    )
    got = subsample_frames(canvas, bp)
    assert isinstance(got, DecodedCanvas) and got.canvas.shape == (2, 4, 8, 8, 3)
    np.testing.assert_array_equal(got.canvas, pixels[:, [0, 3, 7, 11]])
    assert got.boxes is canvas.boxes and subsample_frames(got, bp).canvas is got.canvas


# ---------------------------------------------------------------------------------------------------------------
# explain()
# ---------------------------------------------------------------------------------------------------------------
def test_explain_reports_the_pushdown_without_a_fusion_break():
    pipe = T.Compose(
        UniformTemporalSubsample(8),
        T.RandomResizedCrop((16, 16)),
        T.Flip(),
        T.ColorJitter(0.4, 0.4, 0.4, 0.1),
        T.Normalize(),
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error", T.FusionBreakWarning)
        report = pipe.explain()
    (br,) = report.branches
    assert report.temporal_pushdown and br.temporal_pushdown
    assert report.partial_decode and not report.has_fusion_breaks
    assert "pushed into video decode" in br.temporal_decode and "num_frames=8" in br.temporal_decode
    assert "temporal_pushdown" in br.decode_site and br.decode_site.startswith("partial_crop")
    assert br.view_site == "view_frames" and br.fast_view_signature == ("video.dense_clips",)
    assert br.ops[0].role == "temporal_subsample"
    text = str(report)
    assert "temporal: UniformTemporalSubsample(num_frames=8) @ 0 pushed into video decode" in text


def test_explain_of_the_op_alone_is_a_partial_frame_decode():
    report = T.Compose(UniformTemporalSubsample(4)).explain()
    assert report.partial_decode and report.temporal_pushdown and not report.has_fusion_breaks
    assert report.branches[0].decode_site == "temporal_pushdown (UniformTemporalSubsample)"
    assert T.Compose(T.RandomResizedCrop(16)).explain().temporal_pushdown is False


def test_explain_with_tubelet_patch_mask_stays_sparse_and_fused():
    pipe = T.Compose(
        UniformTemporalSubsample(4),
        T.RandomResizedCrop((32, 32)),
        T.PatchMask(patch_size=16, tubelet_size=2, num_keep=2),
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error", T.FusionBreakWarning)
        report = pipe.explain()
    br = report.branches[0]
    assert report.temporal_pushdown and not report.has_fusion_breaks
    assert br.view_site.startswith("view_tubelets")


def test_explain_warns_when_the_op_cannot_be_pushed_down():
    pipe = T.Compose(T.PatchMask(patch_size=4, num_keep=2), UniformTemporalSubsample(4))
    with pytest.warns(T.FusionBreakWarning, match="UniformTemporalSubsample is not pushed into video decode"):
        report = pipe.explain()
    assert report.has_fusion_breaks and not report.temporal_pushdown
    assert "runs after a full decode" in report.branches[0].temporal_decode
    quiet = T.Compose(T.PatchMask(patch_size=4, num_keep=2), UniformTemporalSubsample(4), warn_fusion_breaks=False)
    with warnings.catch_warnings():
        warnings.simplefilter("error", T.FusionBreakWarning)
        report = quiet.explain()
    assert report.branches[0].fusion_breaks[0].silenced
    bad_dim = T.Compose(UniformTemporalSubsample(4, temporal_dim=1), warn_fusion_breaks=False).explain()
    assert not bad_dim.temporal_pushdown and "temporal_dim=1" in bad_dim.branches[0].temporal_decode


# ---------------------------------------------------------------------------------------------------------------
# Lowering of external UniformTemporalSubsample callables
# ---------------------------------------------------------------------------------------------------------------
def _external(module: str, **attrs):
    cls = type("UniformTemporalSubsample", (), {"__call__": lambda self, x: x})
    cls.__module__ = module
    obj = cls()
    obj.__dict__.update(attrs)
    return obj


def _lowered(fn):
    (op,) = T.Compose(fn).ops
    return op


@pytest.mark.parametrize(
    "module",
    [
        "pytorchvideo.transforms.transforms",
        "pytorchvideo.transforms",
        "torchvision.transforms.v2._temporal",
        "stable_pretraining.data.transforms",
        "some_lab.video_aug",
    ],
)
def test_external_uniform_temporal_subsample_lowers_to_the_native_op(module):
    op = _lowered(_external(module, _num_samples=8, _temporal_dim=-3))
    assert isinstance(op, UniformTemporalSubsample)
    assert op.num_frames == 8 and op.temporal_dim == 0 and op.translated_from.endswith("UniformTemporalSubsample")


@pytest.mark.parametrize(
    "attrs, num_frames",
    [
        ({"num_samples": 6}, 6),
        ({"num_samples": 6, "temporal_dim": -3}, 6),
        ({"num_frames": 5}, 5),
        ({"num_frames": 5, "temporal_dim": 0}, 5),
        ({"_num_samples": 3, "temporal_dim": 1}, 3),
        ({"num_samples": 7, "temporal_dim": -4}, 7),
    ],
)
def test_external_attribute_spellings(attrs, num_frames):
    op = _lowered(_external("pytorchvideo.transforms", **attrs))
    assert op.num_frames == num_frames and op.temporal_dim == 0


def test_external_source_and_target_are_kept():
    op = _lowered(_external("pytorchvideo.transforms", num_samples=4, source="clip", target="small"))
    assert op.sources == ("clip",) and op.targets == ("small",)


def test_external_lowered_op_is_fused_pushed_down_and_equal_to_the_original_selection():
    ext = _external("pytorchvideo.transforms", num_samples=4)
    pipe = T.Compose(ext, T.RandomResizedCrop((16, 16)), T.Flip())
    with warnings.catch_warnings():
        warnings.simplefilter("error", T.FusionBreakWarning)
        report = pipe.explain()
    assert report.temporal_pushdown and not report.has_fusion_breaks and report.partial_decode
    assert "translated to native fused op" in str(report)
    assert pushdown_site(pipe.ops) == (0, None)
    clip = _clip(13)
    np.testing.assert_array_equal(_frames(_lowered(ext)(clip)), _frames(clip[torch.linspace(0, 12, 4).long()]))


@pytest.mark.parametrize(
    "attrs, why",
    [
        ({"num_samples": 4, "temporal_dim": 2}, "temporal_dim"),
        ({"num_samples": 4, "temporal_dim": -1}, "temporal_dim"),
        ({"num_samples": 0}, "positive"),
        ({"temporal_dim": -3}, "sample count"),
        ({"num_samples": "4"}, "sample count"),
    ],
)
def test_external_declines_what_it_cannot_reproduce(attrs, why):
    from stable_datasets.transforms.ops import _UnmarkedCallable
    from stable_datasets.transforms.translate import translate_callable

    fn = _external("pytorchvideo.transforms", **attrs)
    res = translate_callable(fn)
    assert res.matched and res.node is None and why in res.reason
    (op,) = T.Compose(fn).ops
    assert isinstance(op, _UnmarkedCallable)
    with pytest.warns(T.FusionBreakWarning):
        T.Compose(fn).explain()


def test_unrelated_classes_are_not_lowered():
    fn = type("Subsample", (), {"__call__": lambda self, x: x, "num_samples": 4})()
    assert T.translate.translate_callable(fn).matched is False


def test_a_subclass_of_an_external_class_lowers_too():
    base = type("UniformTemporalSubsample", (), {"__call__": lambda self, x: x})
    base.__module__ = "pytorchvideo.transforms"
    sub = type("MySubsample", (base,), {})()
    sub._num_samples, sub._temporal_dim = 4, -3
    assert isinstance(_lowered(sub), UniformTemporalSubsample)
