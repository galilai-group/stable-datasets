"""``UniformTemporalSubsample`` pushed into ``VideoStorage`` decode: only the ``num_frames`` frames of each clip window
are read and turned into pixels (H.264 GOP ranges and restart-JPEG frames/MCUs, CPU and CUDA halves), the spatial ops
after it still fuse, and the batches equal decode-everything-then-subsample.

pytest stable_datasets/tests/video/test_video_temporal_subsample.py      (needs ffmpeg, torchcodec, lance and PyAV)
"""

import shutil
import subprocess
import warnings

import numpy as np
import pytest
import torch

from stable_datasets.codecs import JpegFrames
from stable_datasets.codecs import video_decode as vd
from stable_datasets.codecs.video_decode import fast_decode_h264_cpu, fast_decode_jpeg_frames_cpu, prepare_h264_batch
from stable_datasets.core.schema import DatasetInfo, DatasetSource, Features, Value, Version, Video, VideoStorage
from stable_datasets.core.splits import SplitGenerator
from stable_datasets.core.utils import BaseDatasetBuilder
from stable_datasets.loading import fetch
from stable_datasets.transforms import (
    ColorJitter,
    Compose,
    Flip,
    FusionBreakWarning,
    Normalize,
    PatchMask,
    RandomResizedCrop,
    UniformTemporalSubsample,
)
from stable_datasets.transforms.kernels.views import match_view_plan


pytest.importorskip("torchcodec")
pytest.importorskip("lance")
pytest.importorskip("av")
pytestmark = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")

VIDEOS = []


class TemporalVideos(BaseDatasetBuilder):
    VERSION = Version("0.1.0")
    SOURCE = DatasetSource(homepage="https://example.com", assets={}, citation="synthetic test videos")

    def _info(self):
        return DatasetInfo(features=Features({"video": Video(), "label": Value("int64")}))

    def _split_generators(self):
        return [SplitGenerator(name="train", gen_kwargs={})]

    def _iter_examples(self):
        for i, p in enumerate(VIDEOS):
            yield str(i), {"video": str(p), "label": 10 + i}


@pytest.fixture(scope="module")
def sources(tmp_path_factory):
    d = tmp_path_factory.mktemp("uts_src")
    for i, (size, secs) in enumerate([("320x240", 3), ("240x320", 4)]):
        p = d / f"v{i}.mp4"
        subprocess.run(
            ["ffmpeg", "-loglevel", "error", "-y", "-f", "lavfi", "-i", f"testsrc2=size={size}:rate=30", "-t",
             str(secs), "-pix_fmt", "yuv420p", str(p)],
            check=True,
        )  # fmt: skip
        VIDEOS.append(p)
    return VIDEOS


@pytest.fixture(scope="module", params=["h264", "jpeg"])
def ds(request, sources, tmp_path_factory):
    storage = VideoStorage(codec=request.param, fps=7.5, short_edge=96, keyint=4)
    return TemporalVideos(split="train", processed_cache_dir=tmp_path_factory.mktemp("uts_proc"), storage=storage)


ROWS = np.array([0, 1])


def _crop():
    return RandomResizedCrop((32, 32), scale=(0.4, 1.0))


def _chain(*ops):
    return Compose(*ops)


def _plan(loader, rows=ROWS, seed=2, **kwargs):
    planner = loader.planner
    plan = planner.plan(np.random.default_rng(seed), len(rows), np.asarray(rows), **kwargs)
    buf, start = fetch(plan, loader.source)
    return planner, plan, buf, start


def _positions(num_frames, frames):
    return torch.linspace(0, frames - 1, num_frames).long().numpy()


def _fast_decode(ds, planner, plan, buf, start):
    fn = fast_decode_h264_cpu if planner.codec.name == "h264" else fast_decode_jpeg_frames_cpu
    return fn(plan, planner, buf, start)


@pytest.mark.parametrize(
    ("frames", "stride", "num_frames"), [(16, 1, 4), (8, 2, 4), (16, 1, 1), (12, 1, 12), (10, 2, 5)]
)
def test_the_plan_names_only_the_selected_frames_of_each_window(ds, frames, stride, num_frames):
    kw = {"frames": frames, "stride": stride, "seed": 1}
    pushed = ds.loader(2, transforms=_chain(UniformTemporalSubsample(num_frames), _crop()), **kw)
    dense = ds.loader(2, transforms=_chain(_crop()), **kw)
    _, p, *_ = _plan(pushed)
    _, d, *_ = _plan(dense)
    assert p.clip.shape == (2, num_frames) and d.clip.shape == (2, frames)
    np.testing.assert_array_equal(p.clip, d.clip[:, _positions(num_frames, frames)])
    assert (np.diff(p.clip, axis=1) > 0).all() or num_frames == 1
    if num_frames < frames:
        assert len(p.units.ids) < len(d.units.ids) and p.size.sum() < d.size.sum()


def test_a_clip_shorter_than_num_frames_decodes_its_whole_window(ds):
    pushed = ds.loader(2, frames=6, transforms=_chain(UniformTemporalSubsample(10), _crop()), seed=1)
    dense = ds.loader(2, frames=6, transforms=_chain(_crop()), seed=1)
    _, p, *_ = _plan(pushed)
    _, d, *_ = _plan(dense)
    assert p.clip.shape == d.clip.shape == (2, 6)
    np.testing.assert_array_equal(p.units.ids, d.units.ids)


def test_jpeg_units_cover_exactly_the_selected_frames(sources, tmp_path_factory):
    store = VideoStorage(codec="jpeg", fps=7.5, short_edge=96)
    ds = TemporalVideos(split="train", processed_cache_dir=tmp_path_factory.mktemp("uts_jpeg"), storage=store)
    loader = ds.loader(2, frames=16, transforms=_chain(UniformTemporalSubsample(4), _crop()), seed=1)
    planner, plan, *_ = _plan(loader)
    per = JpegFrames.blocks({k: planner.records.meta[k][int(plan.record[0])] for k in ("h", "w", "mcu_h", "mcu_w")})
    for i in range(2):
        mine = plan.units.ids[plan.units.offsets[i] : plan.units.offsets[i + 1]]
        np.testing.assert_array_equal(np.unique(mine // per), plan.clip[i])


def test_h264_units_are_the_gops_of_the_selected_frames(sources, tmp_path_factory):
    store = VideoStorage(fps=7.5, short_edge=96, keyint=4)
    ds = TemporalVideos(split="train", processed_cache_dir=tmp_path_factory.mktemp("uts_mp4"), storage=store)
    loader = ds.loader(2, frames=16, transforms=_chain(UniformTemporalSubsample(4), _crop()), seed=1)
    planner, plan, *_ = _plan(loader)
    keyint = int(planner.records.meta["keyint"][0])
    for i in range(2):
        ids = plan.units.of(i)
        assert np.isin(plan.clip[i], ids).all()
        wanted = {int(g * keyint + k) for f in plan.clip[i] for g in [f // keyint] for k in range(f % keyint + 1)}
        assert set(ids.tolist()) == wanted  # the keyframe to each selected frame, nothing between them
        assert len(ids) < 16


def test_only_num_frames_frames_become_pixels(ds, monkeypatch):
    num_frames, frames = 4, 16
    converted = []
    images = []
    real_yuv = vd.yuv420_to_rgb_into
    monkeypatch.setattr(vd, "yuv420_to_rgb_into", lambda *a, **k: (converted.append(1), real_yuv(*a, **k))[1])
    from stable_datasets.codecs import gpu_jpeg

    real_np = gpu_jpeg.decode_canvas_np
    monkeypatch.setattr(
        gpu_jpeg, "decode_canvas_np", lambda ep, *a, **k: (images.append(len(ep)), real_np(ep, *a, **k))[1]
    )

    for ops, want in [((UniformTemporalSubsample(num_frames), _crop()), num_frames), ((_crop(),), frames)]:
        converted.clear()
        images.clear()
        loader = ds.loader(2, frames=frames, transforms=_chain(*ops), seed=1)
        planner, plan, buf, start = _plan(loader)
        canvas = _fast_decode(ds, planner, plan, buf, start)
        assert canvas.canvas.shape[:2] == (2, want)
        assert (sum(converted) if planner.codec.name == "h264" else sum(images)) == 2 * want


def test_h264_cuda_half_is_built_for_the_selected_frames_only(sources, tmp_path_factory):
    store = VideoStorage(fps=7.5, short_edge=96, keyint=4)
    ds = TemporalVideos(split="train", processed_cache_dir=tmp_path_factory.mktemp("uts_mp4_cuda"), storage=store)
    pushed = ds.loader(2, frames=16, transforms=_chain(UniformTemporalSubsample(4), _crop()), seed=1)
    dense = ds.loader(2, frames=16, transforms=_chain(_crop()), seed=1)
    pp, p, pbuf, pstart = _plan(pushed)
    dp, d, dbuf, dstart = _plan(dense)
    pre, ref = prepare_h264_batch(p, pp, pbuf, pstart), prepare_h264_batch(d, dp, dbuf, dstart)
    assert len(pre.table) < len(ref.table)
    at = 0
    for i in range(2):
        ids = p.units.of(i)
        assert (pre.rows[i] == at + np.searchsorted(ids, p.clip[i])).all() and len(pre.rows[i]) == 4
        at += len(ids)


def test_jpeg_cuda_half_is_built_for_the_selected_frames_only(sources, tmp_path_factory):
    store = VideoStorage(codec="jpeg", fps=7.5, short_edge=96)
    ds = TemporalVideos(split="train", processed_cache_dir=tmp_path_factory.mktemp("uts_jpeg_cuda"), storage=store)
    loader = ds.loader(2, frames=16, transforms=_chain(UniformTemporalSubsample(4), _crop()), seed=1)
    planner, plan, buf, start = _plan(loader)
    frame_plan, _, _ = vd._frame_plan(plan, planner, start)
    assert len(frame_plan) == 2 * 4
    assert (np.diff(frame_plan.units.offsets) > 0).all()


# ---------------------------------------------------------------------------------------------------------------
# Same pixels as decoding every frame and subsampling afterwards
# ---------------------------------------------------------------------------------------------------------------
PIPELINES = {
    "crop_flip_jitter_norm": lambda: (
        _crop(), Flip(), ColorJitter(0.4, 0.4, 0.4, 0.1), Normalize((0.5,) * 3, (0.25,) * 3),
    ),
    "crop": lambda: (_crop(),),
    "flip_crop": lambda: (Flip(), _crop()),
    "view_contrast_before": lambda: (_crop(), ColorJitter(0.4, 0.4, 0.4, 0.1, contrast_pivot="image"), Normalize()),
}  # fmt: skip


@pytest.mark.parametrize("name", list(PIPELINES))
@pytest.mark.parametrize(("frames", "stride", "num_frames"), [(16, 1, 4), (8, 2, 4), (16, 1, 16), (6, 1, 10)])
def test_pushed_down_batches_equal_decode_all_then_subsample(ds, name, frames, stride, num_frames):
    ops = PIPELINES[name]()
    kw = {"frames": frames, "stride": stride, "seed": 7}
    fast = next(iter(ds.loader(2, transforms=_chain(UniformTemporalSubsample(num_frames), *ops), **kw)))["video"]
    ref = next(iter(ds.loader(2, transforms=_chain(UniformTemporalSubsample(num_frames), *ops), reference=True, **kw)))
    dense = next(iter(ds.loader(2, transforms=_chain(*PIPELINES[name]()), **kw)))["video"]
    idx = torch.linspace(0, frames - 1, num_frames).long()
    assert fast.shape == ref["video"].shape == (2, num_frames, 3, 32, 32)
    assert torch.allclose(fast, ref["video"], atol=1e-3)
    assert torch.allclose(fast, dense[:, idx], atol=1e-3)


def test_subsampling_after_the_spatial_ops_pushes_down_too(ds):
    ops = (_crop(), Flip(), UniformTemporalSubsample(4), Normalize())
    loader = ds.loader(2, frames=16, transforms=_chain(*ops), seed=3)
    _, plan, *_ = _plan(loader)
    assert plan.clip.shape == (2, 4)
    fast = next(iter(loader))["video"]
    ref = next(iter(ds.loader(2, frames=16, transforms=_chain(*ops), seed=3, reference=True)))["video"]
    assert fast.shape == (2, 4, 3, 32, 32) and torch.allclose(fast, ref, atol=1e-3)


def test_an_op_that_reads_across_frames_keeps_the_subsample_after_decode(ds):
    ops = (_crop(), ColorJitter(0.4, 0.4, 0.4, 0.1, contrast_pivot="view"), UniformTemporalSubsample(4))
    with pytest.warns(FusionBreakWarning, match="not pushed into video decode"):
        loader = ds.loader(2, frames=16, transforms=_chain(*ops), seed=3)
        fast = next(iter(loader))["video"]
    _, plan, *_ = _plan(loader)
    assert plan.clip.shape == (2, 16)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FusionBreakWarning)
        ref = next(iter(ds.loader(2, frames=16, transforms=_chain(*ops), seed=3, reference=True)))["video"]
    assert fast.shape == (2, 4, 3, 32, 32) and torch.allclose(fast, ref, atol=1e-3)
    assert loader.explain().transform_report.has_fusion_breaks


def test_full_decode_planning_leaves_the_subsample_to_the_op(ds):
    loader = ds.loader(2, frames=16, transforms=_chain(UniformTemporalSubsample(4), _crop()), seed=1)
    _, plan, *_ = _plan(loader, full_decode=True)
    assert plan.clip.shape == (2, 16)


# ---------------------------------------------------------------------------------------------------------------
# Downstream ops still fuse
# ---------------------------------------------------------------------------------------------------------------
def test_the_view_stage_stays_fused_and_explain_reports_the_pushdown(ds):
    ops = (
        UniformTemporalSubsample(8), _crop(), Flip(), ColorJitter(0.4, 0.4, 0.4, 0.1), Normalize(),
    )  # fmt: skip
    loader = ds.loader(2, frames=16, transforms=_chain(*ops), seed=1)
    (bp,) = match_view_plan(loader.planner.chain, modality="video").branches
    assert bp is not None and bp.signature == ("video.dense_clips",) and bp.temporal_idx == 0
    assert bp.trailing_indices == ()
    with warnings.catch_warnings():
        warnings.simplefilter("error", FusionBreakWarning)
        report = loader.explain(emit_warnings=True)
    tf = report.transform_report
    assert tf.temporal_pushdown and tf.partial_decode and not tf.has_fusion_breaks
    assert "temporal_pushdown" in tf.branches[0].decode_site and tf.branches[0].view_site == "view_frames"
    assert "view stage FAST[video.dense_clips" in str(report) and "temporal: UniformTemporalSubsample" in str(report)


@pytest.mark.parametrize("tubelet", [2, 4])
def test_tubelet_patch_mask_sees_the_subsampled_clip(ds, tubelet):
    def chain():
        return _chain(UniformTemporalSubsample(8), _crop(), PatchMask(patch_size=16, tubelet_size=tubelet, num_keep=3))

    fast = ds.loader(2, frames=16, transforms=chain(), seed=4)
    planner, plan, *_ = _plan(fast)
    assert plan.clip.shape == (2, 8)
    (bp,) = match_view_plan(planner.chain, modality="video").branches
    assert bp is not None and bp.signature[0] == "video.sparse_patches" and bp.temporal_idx == 0
    a = next(iter(fast))["video"]
    b = next(iter(ds.loader(2, frames=16, transforms=chain(), seed=4, reference=True)))["video"]
    assert a.shape == b.shape == (2, 3, 3 * tubelet * 16 * 16)
    assert np.abs(a.numpy() - b.numpy()).max() < 1e-3
    dense = ds.loader(2, frames=16, transforms=_chain(UniformTemporalSubsample(8), _crop()), seed=4)
    _, d, *_ = _plan(dense)
    assert len(plan.units.ids) <= len(d.units.ids)
    assert plan.regions.num_boxes == 2 * 3 * tubelet


def test_external_pytorchvideo_style_subsample_is_lowered_pushed_down_and_fused(ds):
    external = type("UniformTemporalSubsample", (), {"__call__": lambda self, x: x})
    external.__module__ = "pytorchvideo.transforms"
    fake = external()
    fake._num_samples, fake._temporal_dim = 4, -3
    loader = ds.loader(2, frames=16, transforms=_chain(fake, _crop(), Flip()), seed=1)
    _, plan, *_ = _plan(loader)
    assert plan.clip.shape == (2, 4)
    with warnings.catch_warnings():
        warnings.simplefilter("error", FusionBreakWarning)
        report = loader.explain(emit_warnings=True)
    assert report.transform_report.temporal_pushdown
    native = ds.loader(2, frames=16, transforms=_chain(UniformTemporalSubsample(4), _crop(), Flip()), seed=1)
    a, b = next(iter(loader))["video"], next(iter(native))["video"]
    assert torch.equal(a, b)


def test_a_bare_op_as_the_whole_pipeline(ds):
    loader = ds.loader(2, frames=16, transforms=UniformTemporalSubsample(4), seed=1)
    _, plan, *_ = _plan(loader)
    assert plan.clip.shape == (2, 4)
    out = next(iter(loader))["video"]
    dense = next(iter(ds.loader(2, frames=16, seed=1)))["video"]
    assert len(out) == 2 and all(o.shape[0] == 4 for o in out) and all(d.shape[0] == 16 for d in dense)
    idx = torch.linspace(0, 15, 4).long()
    assert all(torch.equal(o, d[idx]) for o, d in zip(out, dense))


def test_resume_and_epochs_draw_the_same_frames(ds):
    def loader():
        return ds.loader(1, frames=16, transforms=_chain(UniformTemporalSubsample(4), _crop()), seed=3)

    first, second = list(loader()), list(loader())
    for a, b in zip(first, second):
        assert torch.equal(a["video"], b["video"])


def _cuda_with_triton():
    try:
        import triton  # noqa: F401
    except ImportError:
        return False
    return torch.cuda.is_available()


@pytest.mark.gpu
@pytest.mark.skipif(not _cuda_with_triton(), reason="needs a GPU and triton")
def test_cuda_batches_equal_the_cpu_batches(ds):
    ops = (UniformTemporalSubsample(4), _crop(), Flip(), Normalize((0.5,) * 3, (0.25,) * 3))
    kw = {"frames": 16, "seed": 5}
    cpu = next(iter(ds.loader(2, transforms=_chain(*ops), **kw)))["video"]
    cuda = next(iter(ds.loader(2, transforms=_chain(*ops), device="cuda", **kw)))["video"]
    assert cuda.is_cuda and cuda.shape == cpu.shape
    assert torch.allclose(cuda.cpu(), cpu, atol=0.05)
