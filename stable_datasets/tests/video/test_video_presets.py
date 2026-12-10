"""VideoStorage presets ("fast", "compact") and the load-time decoder dispatch of PlanLoader.

A "fast" store (Baseline H.264 with a slice index) decodes on the GPU with ``gpu_h264`` (Triton); a "compact" one (High
profile, B-frames, no slice index) with ``NvdecPool``; with no NVDEC, both on CPU workers with PyAV after one
``PerformanceWarning``. Everything runs on the CPU here: the CUDA paths use ``fake_cuda`` and a fake NVDEC backend.

pytest stable_datasets/tests/video/test_video_presets.py      (needs ffmpeg, ffprobe, torchcodec, lance and PyAV)
"""

# ruff: noqa: E402  (the imports follow the importorskip checks)

import dataclasses
import logging
import shutil
import subprocess
import threading
import warnings
from pathlib import Path

import numpy as np
import pytest
import torch


pytest.importorskip("torchcodec")
pytest.importorskip("lance")
pytest.importorskip("av")
pytestmark = pytest.mark.skipif(
    shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None, reason="needs ffmpeg and ffprobe"
)

import lance

from stable_datasets import VideoPrep
from stable_datasets.codecs import Mp4Clips, nvdec
from stable_datasets.codecs.video import decode_mp4_planes
from stable_datasets.codecs.video_decode import fast_decode_mp4_cpu
from stable_datasets.core.fallbacks import PerformanceWarning, active_fallbacks
from stable_datasets.core.schema import DatasetInfo, DatasetSource, Features, Value, Version, Video, VideoStorage
from stable_datasets.core.splits import SplitGenerator
from stable_datasets.core.utils import BaseDatasetBuilder
from stable_datasets.loading import ClipWindows, fetch
from stable_datasets.loading.plan import decode_plan_canvas
from stable_datasets.storage._mp4_store import Mp4Store, store_info
from stable_datasets.storage._video_build import build_store
from stable_datasets.storage.video import H264_PRESETS, resolve_h264
from stable_datasets.tests.loading.test_cuda_stages import fake_cuda  # noqa: F401  (a pytest fixture)
from stable_datasets.tests.video._nvdec_fake import FakeBackend
from stable_datasets.transforms import Compose, Resize
from stable_datasets.transforms.kernels import registry


VIDEOS = []


class PresetVideos(BaseDatasetBuilder):
    VERSION = Version("0.1.0")
    SOURCE = DatasetSource(homepage="https://example.com", assets={}, citation="synthetic test videos")

    def _info(self):
        return DatasetInfo(features=Features({"video": Video(), "label": Value("int64")}))

    def _split_generators(self):
        return [SplitGenerator(name="train", gen_kwargs={})]

    def _iter_examples(self):
        for i, p in enumerate(VIDEOS):
            yield str(i), {"video": str(p), "label": 10 + i}


@pytest.fixture(scope="module", autouse=True)
def sources(tmp_path_factory):
    d = tmp_path_factory.mktemp("src")
    VIDEOS.clear()
    for i, (size, secs) in enumerate([("320x240", 6), ("240x320", 8)]):  # 45 and 60 frames at 7.5 fps
        p = d / f"v{i}.mp4"
        subprocess.run(
            ["ffmpeg", "-loglevel", "error", "-y", "-f", "lavfi", "-i", f"testsrc2=size={size}:rate=30", "-t",
             str(secs), "-pix_fmt", "yuv420p", str(p)],
            check=True,
        )  # fmt: skip
        VIDEOS.append(p)


def _build(tmp_path_factory, name, **options):
    storage = VideoStorage(fps=7.5, short_edge=96, **options)
    return PresetVideos(split="train", processed_cache_dir=tmp_path_factory.mktemp(name), storage=storage)


@pytest.fixture(scope="module")
def fast(tmp_path_factory):
    return _build(tmp_path_factory, "fast")


@pytest.fixture(scope="module")
def compact(tmp_path_factory):
    return _build(tmp_path_factory, "compact", preset="compact")


@pytest.fixture(scope="module")
def jpeg(tmp_path_factory):
    return _build(tmp_path_factory, "jpeg", codec="jpeg")


@pytest.fixture(scope="module")
def legacy(tmp_path_factory):
    return _build(tmp_path_factory, "legacy", keyint=4, crf=18)  # the sizes before the presets


def _store_bytes(ds):
    """What a store's videos (and slice index) occupy on disk."""
    return sum(f.stat().st_size for f in (Path(ds._backend.store_path) / "data").rglob("*") if f.is_file())


def _video_bytes(ds, v=0):
    return bytes(Mp4Store(ds._backend.store_path).source(v).numpy())


def _probe(data, entries):
    r = subprocess.run(
        ["ffprobe", "-loglevel", "error", "-select_streams", "v", "-show_entries", entries, "-of", "csv=p=0", "-"],
        input=data, capture_output=True, check=True,
    )  # fmt: skip
    return [line.split(",")[:2] for line in r.stdout.decode().splitlines()]


def _nals_per_frame(data):
    from stable_datasets.codecs import h264

    _, _, nal_len, samples = h264.mp4_samples(data)
    return {sum(1 for n in h264.sample_nals(data, o, s, nal_len) if n[0] & 31 in (1, 5)) for o, s in samples}


# ---- presets and overrides -------------------------------------------------------------------------------------------


def test_presets_resolve_to_their_defaults():
    fast, compact = VideoStorage(), VideoStorage(preset="compact")
    assert (fast.preset, fast.profile, fast.keyint, fast.crf) == ("fast", "baseline", 16, 23)
    assert (compact.preset, compact.profile, compact.keyint, compact.crf) == ("compact", "high", 32, 23)
    assert fast.slice_index and not compact.slice_index
    assert fast.fps is None and compact.fps is None  # no frame is dropped unless asked: fps=7.5 is explicit
    assert fast.format == compact.format == "mp4"
    assert VideoStorage(fps=7.5, short_edge=256).fps == 7.5
    assert set(H264_PRESETS) == {"fast", "compact"}


def test_explicit_options_override_the_preset():
    s = VideoStorage(preset="compact", keyint=16, crf=20)
    assert (s.profile, s.keyint, s.crf) == ("high", 16, 20)
    s = VideoStorage(preset="fast", profile="high")
    assert (s.profile, s.keyint, s.crf) == ("high", 16, 23) and not s.slice_index
    s = VideoStorage(preset="compact", profile="baseline", keyint=8)
    assert (s.profile, s.keyint, s.slice_index) == ("baseline", 8, True)
    assert VideoStorage(keyint=4, crf=18) == VideoStorage(preset="fast", keyint=4, crf=18)
    assert resolve_h264("compact", keyint=8) == {"preset": "compact", "profile": "high", "keyint": 8, "crf": 23}


def test_replace_keeps_resolved_values_and_the_compact_alias_names_the_preset():
    s = VideoStorage(preset="compact")
    assert dataclasses.replace(s, preset="fast").profile == "high"  # switch presets by building a new storage
    assert VideoStorage(preset="fast").profile == "baseline"
    assert VideoStorage.aliases["compact"] == {"codec": "h264", "preset": "compact"}
    from stable_datasets.storage.base import Storage

    assert Storage.coerce("compact") == VideoStorage(preset="compact") and Storage.coerce("mp4") == VideoStorage()


@pytest.mark.parametrize(
    "options, match",
    [
        ({"preset": "tiny"}, "preset"),
        ({"profile": "main"}, "profile"),
        ({"keyint": 0}, "keyint"),
        ({"crf": 60}, "crf"),
        ({"fps": 0}, "fps"),
        ({"fps": -7.5}, "fps"),
    ],
)
def test_bad_options_fail_at_construction(options, match):
    with pytest.raises(ValueError, match=match):
        VideoStorage(**options)


def test_spec_prep_and_settings_carry_the_preset():
    s = VideoStorage(preset="compact", fps=7.5, short_edge=96)
    spec = s.spec(Features({"video": Video(), "label": Value("int64")}))["video"]
    assert (spec["preset"], spec["profile"], spec["keyint"], spec["crf"]) == ("compact", "high", 32, 23)
    prep = VideoPrep(**spec)
    assert prep.storage() == s and (prep.profile, prep.keyint) == ("high", 32)
    default = VideoPrep()
    assert (default.preset, default.profile, default.keyint, default.crf) == ("fast", "baseline", 16, 23)
    assert VideoPrep.build(preset="compact", keyint=8).keyint == 8


# ---- the stores a preset builds --------------------------------------------------------------------------------------


def test_fast_store_is_baseline_with_a_slice_index_and_keyframes_every_16(fast):
    path = fast._backend.store_path
    info = store_info(path)
    assert (info["preset"], info["profile"], info["keyint"], info["crf"], info["slice_index"]) == (
        "fast", "baseline", 16, 23, True
    )  # fmt: skip
    assert "slices" in lance.dataset(path).schema.names and Mp4Store(path).sloc is not None
    data = _video_bytes(fast)
    ((profile, b_frames),) = _probe(data, "stream=profile,has_b_frames")
    assert profile in ("Baseline", "Constrained Baseline") and b_frames == "0"
    frames = _probe(data, "frame=key_frame,pict_type")
    assert [i for i, (key, _) in enumerate(frames) if key == "1"] == list(range(0, len(frames), 16))
    assert {t for _, t in frames} == {"I", "P"}
    assert len(_nals_per_frame(data)) == 1 and _nals_per_frame(data) != {1}  # one slice per macroblock row


def test_compact_store_is_high_profile_with_b_frames_one_slice_and_no_slice_index(compact):
    path = compact._backend.store_path
    info = store_info(path)
    assert (info["preset"], info["profile"], info["keyint"], info["crf"], info["slice_index"], info["b_frames"]) == (
        "compact", "high", 32, 23, False, True
    )  # fmt: skip
    assert "slices" not in lance.dataset(path).schema.names and Mp4Store(path).sloc is None
    data = _video_bytes(compact)
    ((profile, _),) = _probe(data, "stream=profile,has_b_frames")
    assert profile == "High"
    frames = _probe(data, "frame=key_frame,pict_type")
    assert "B" in {t for _, t in frames}
    assert [i for i, (key, _) in enumerate(frames) if key == "1"] == list(range(0, len(frames), 32))
    assert _nals_per_frame(data) == {1}  # one slice per frame: no per-row slice records to skip or index


def test_compact_is_smaller_than_fast_which_is_smaller_than_the_old_defaults(fast, compact, legacy):
    sizes = {name: _store_bytes(ds) for name, ds in (("fast", fast), ("compact", compact), ("legacy", legacy))}
    assert sizes["compact"] < 0.9 * sizes["fast"] < sizes["fast"] < sizes["legacy"] / 1.5, sizes


def test_overrides_reach_the_store(tmp_path_factory):
    ds = _build(tmp_path_factory, "override", preset="compact", keyint=16, crf=28)
    info = store_info(ds._backend.store_path)
    assert (info["profile"], info["keyint"], info["crf"], info["slice_index"]) == ("high", 16, 28, False)
    frames = _probe(_video_bytes(ds), "frame=key_frame,pict_type")
    assert [i for i, (key, _) in enumerate(frames) if key == "1"] == list(range(0, len(frames), 16))
    mixed = _build(tmp_path_factory, "mixed", preset="fast", profile="high")  # a preset's profile can be overridden
    assert store_info(mixed._backend.store_path)["slice_index"] is False


def test_a_store_from_before_the_presets_is_refused_with_the_fix():
    import json

    from stable_datasets.storage._mp4_store import VIDEO_FORMAT, VIDEO_KEY, video_format

    class Schema:
        def __init__(self, fmt):
            self.metadata = {VIDEO_KEY: json.dumps({"format": fmt, "keyint": 4}).encode()}

    with pytest.raises(ValueError, match="rebuild the store"):
        video_format(Schema(VIDEO_FORMAT - 1))
    with pytest.raises(ValueError, match="newer"):
        video_format(Schema(VIDEO_FORMAT + 1))
    assert video_format(Schema(VIDEO_FORMAT))["keyint"] == 4


def test_build_store_takes_the_preset(tmp_path):
    stats = build_store(
        VIDEOS, str(tmp_path / "s.lance"), short_edge=96, fps=7.5, format="mp4", preset="compact", cpu=2
    )
    assert stats["videos"] == 2 and not stats["failed"]
    assert store_info(str(tmp_path / "s.lance"))["profile"] == "high"


# ---- reading them through the planner --------------------------------------------------------------------------------


def _plan(loader, rows):
    planner = loader.planner
    plan = planner.plan(np.random.default_rng(0), len(rows), np.asarray(rows))
    buf, start = fetch(plan, loader.source)
    return planner, plan, buf, start


def test_loader_picks_the_codec_from_what_the_store_records(fast, compact):
    a, b = fast.loader(2, frames=8), compact.loader(2, frames=8)
    assert a.planner.codec.name == "h264" and b.planner.codec.name == "mp4-clips"
    assert a.planner.records.static["video"]["preset"] == "fast"
    assert b.planner.records.static["video"] == store_info(compact._backend.store_path)
    assert (b.planner.records.meta["keyint"] == 32).all() and sorted(b.planner.records.meta["T"].tolist()) == [45, 60]
    assert (b.planner.records.ragged_off == np.arange(3)).all()  # one unit per video: the whole MP4


def test_mp4_clips_codec_reads_a_whole_video_per_clip(compact):
    loader = compact.loader(4, frames=8)
    rec = loader.planner.records
    meta = dict(rec.meta)
    box = np.array([[3, 0, 0, 11, 8, 8], [0, 0, 0, 0, 8, 8]])  # the second spans no frame
    units = Mp4Clips.cover(meta, np.array([0, 1]), box)
    assert units.offsets.tolist() == [0, 1, 1] and units.ids.tolist() == [0]
    from stable_datasets.transforms import Regions

    multi = Regions(np.array([[2, 0, 0, 3, 8, 8], [40, 0, 0, 41, 8, 8], [0, 0, 0, 0, 1, 1]]), np.array([0, 2, 3]))
    assert Mp4Clips.cover(meta, np.array([0, 1]), multi).offsets.tolist() == [0, 1, 1]
    start, size = Mp4Clips.unit_ranges(
        meta, rec.ragged, rec.ragged_off, np.array([1, 0]), Mp4Clips.cover(meta, np.array([1, 0]), box[[0, 0]])
    )
    assert start.tolist() == [0, 0] and size.tolist() == [rec.ragged[1], rec.ragged[0]]
    assert Mp4Clips.header_size(meta, np.array([0, 1])).tolist() == [0, 0]
    planner, plan, buf, starts = _plan(loader, [0, 1, 0, 1])
    assert (plan.size[4:] == rec.ragged[plan.record]).all()  # each clip reads exactly its video's bytes


def test_pyav_clips_match_the_whole_video_even_off_the_keyframes(compact):
    data = _video_bytes(compact)
    keyint, total = 32, int(Mp4Store(compact._backend.store_path).n[0])
    whole = decode_mp4_planes(data, range(total), keyint)
    assert sorted(whole) == list(range(total))
    for frames in ([0], [5, 6, 7], [31, 32, 33], [37, 38, 39, 44], [44], [2, 40]):
        got = decode_mp4_planes(data, frames, keyint)
        assert sorted(got) == sorted(frames)
        for f in frames:  # B-frames reorder the samples: each decoded frame lands on its display index
            for g, w in zip(got[f], whole[f]):
                np.testing.assert_array_equal(g, w)
    assert len({whole[f][0].tobytes() for f in range(total)}) > total // 2  # the frames differ (testsrc2 moves)


def test_compact_reference_and_fast_cpu_decode_agree_and_match_torchcodec(compact):
    loader = compact.loader(4, frames=8, stride=2)
    planner, plan, buf, start = _plan(loader, [0, 1, 0, 1])
    ref = decode_plan_canvas(plan, planner, buf, start)[1]
    canvas = fast_decode_mp4_cpu(plan, planner, buf, start)
    store = Mp4Store(compact._backend.store_path)
    for i in range(4):
        got = canvas.canvas[i][:, : canvas.boxes[i, 2], : canvas.boxes[i, 3]]
        np.testing.assert_array_equal(got, ref[i].permute(0, 2, 3, 1).numpy())
        v, first = int(plan.record[i]), int(plan.clip[i][0])
        want = store.decode(v, first, int(plan.clip[i][-1]) - first + 1)[::2]
        assert got.shape == want.shape and np.abs(got.astype(int) - want.astype(int)).mean() < 8


@pytest.mark.parametrize("preset", ["fast", "compact"])
def test_cpu_loader_decodes_both_presets_and_explains_them(preset, fast, compact):
    ds = {"fast": fast, "compact": compact}[preset]
    loader = ds.loader(2, frames=8, transforms=Compose(Resize((16, 16))), batches=1)
    batch = next(iter(loader))
    assert batch["video"].shape == (2, 8, 3, 16, 16)
    text = str(loader.explain())
    info = store_info(ds._backend.store_path)
    assert f"video store: preset='{preset}', profile={info['profile']}" in text and f"keyint={info['keyint']}" in text
    assert "video decoder: cpu_pyav" in text and "fallback" not in text.split("video decoder")[1].splitlines()[0]
    assert ("slice index" if preset == "fast" else "no slice index") in text


# ---- load-time dispatch on CUDA --------------------------------------------------------------------------------------


@pytest.fixture
def fake_nvdec(monkeypatch):
    backend = FakeBackend()
    monkeypatch.setattr(nvdec, "BACKEND", backend)
    nvdec.close_pools()
    yield backend
    nvdec.close_pools()


def _cuda_loader(ds, **kw):
    kw = {"frames": 8, "transforms": Compose(Resize((16, 16))), "device": "cuda", "workers": 0, **kw}
    return ds.loader(2, **kw)


def test_fast_store_on_cuda_keeps_the_triton_decoder(fast, fake_cuda):  # noqa: F811
    loader = _cuda_loader(fast)
    assert loader.codec_stage == "bytes" and loader.decode_fast.name == "video.h264_gpu_triton"
    text = str(loader.explain())
    assert (
        "video decoder: gpu_h264" in text
        and "preset='fast'" in text
        and "fallback" not in text.split("video decoder")[1].splitlines()[0]
    )


def test_compact_store_on_cuda_dispatches_to_the_nvdec_pool_and_close_shuts_it_down(compact, fake_cuda, fake_nvdec):  # noqa: F811
    loader = _cuda_loader(compact)
    assert loader.codec_stage == "bytes" and loader.decode_fast.name == "video.mp4_nvdec_pool"
    text = str(loader.explain())
    assert "video decoder: nvdec_pool (up to 16 threads" in text and "preset='compact'" in text
    assert "video decoder fallback" not in text
    batch = next(iter(loader))
    ref = next(
        iter(compact.loader(2, frames=8, transforms=Compose(Resize((16, 16))), reference=True, seed=loader.seed))
    )
    assert batch["video"].shape == ref["video"].shape == (2, 8, 3, 16, 16)
    assert (batch["video"].float() - ref["video"].float()).abs().mean() < 8  # other colour conversion
    assert len(nvdec.active_pools()) == 1 and any(t.name.startswith("nvdec") for t in threading.enumerate())
    assert len({t for t, _ in fake_nvdec.opened}) >= 1 and len(fake_nvdec.streams) == len(set(fake_nvdec.initialized))
    loader.close()
    assert nvdec.active_pools() == [] and not any(t.name.startswith("nvdec") for t in threading.enumerate())
    loader.close()  # idempotent
    again = _cuda_loader(compact)
    next(iter(again))  # a pool restarts on the next decode
    assert len(nvdec.active_pools()) == 1
    again.close()
    assert nvdec.active_pools() == []


def test_compact_store_without_nvdec_decodes_on_cpu_workers_after_one_warning(compact, fake_cuda, monkeypatch):  # noqa: F811
    key = ("decode", "mp4-clips", ("clips",), "cuda")
    entry = registry.FAST[key]
    monkeypatch.setitem(
        registry.FAST,
        key,
        dataclasses.replace(
            entry,
            available=lambda: False,
            unavailable=lambda: (
                "torchcodec is a CPU build, which cannot use NVDEC",
                "install the CUDA build of torchcodec",
            ),
        ),
    )
    with pytest.warns(PerformanceWarning, match=r"video\.mp4_nvdec_pool") as rec:
        loader = _cuda_loader(compact, workers=0)
    assert len([w for w in rec if issubclass(w.category, PerformanceWarning)]) == 1
    assert "install the CUDA build of torchcodec" in str(rec[0].message)
    assert loader.codec_stage != "bytes" and loader.decode_fast.name == "video.mp4_cpu_av"
    text = str(loader.explain())
    assert "video decoder: cpu_pyav" in text
    assert (
        "video decoder fallback:" in text
        and "CPU build" in text
        and "fix: install the CUDA build of torchcodec" in text
    )
    assert "fast:video.mp4_nvdec_pool" in active_fallbacks()
    with warnings.catch_warnings():
        warnings.simplefilter("error", PerformanceWarning)
        _cuda_loader(compact, workers=0)  # one warning per process, not per loader
    batch = next(iter(loader))
    assert batch["video"].shape == (2, 8, 3, 16, 16)
    assert not nvdec.active_pools()


@pytest.mark.skipif(torch.cuda.is_available(), reason="needs a host without CUDA")
def test_compact_store_on_a_host_without_cuda_explains_the_cpu_fallback(compact):
    with pytest.warns(PerformanceWarning, match=r"video\.mp4_nvdec_pool.*no CUDA device") as rec:
        loader = compact.loader(2, frames=8, device="cuda")
    assert len(rec) == 1
    text = str(loader.explain())
    assert "video decoder: cpu_pyav" in text and "video decoder fallback:" in text and "fix: run on a GPU node" in text


def test_an_nvdec_failure_at_decode_time_falls_back_to_the_cpu_once(compact, fake_cuda, monkeypatch):  # noqa: F811
    def broken(_):
        raise RuntimeError("NVDEC: unsupported stream")

    monkeypatch.setattr(nvdec, "BACKEND", FakeBackend(fail=broken))
    nvdec.close_pools()
    kw = {"frames": 8, "transforms": Compose(Resize((16, 16))), "seed": 4}
    with pytest.warns(PerformanceWarning, match="NVDEC could not decode this batch") as rec:
        batch = next(iter(_cuda_loader(compact, **kw)))
    assert len([w for w in rec if issubclass(w.category, PerformanceWarning)]) == 1
    cpu = next(iter(compact.loader(2, frames=8, transforms=Compose(Resize((16, 16))), seed=4)))
    assert torch.equal(batch["video"], cpu["video"])
    nvdec.close_pools()


# ---- keyframe-aligned clip starts ------------------------------------------------------------------------------------


def test_keyframe_alignment_is_discoverable_and_hinted(fast, compact):
    plain = compact.loader(2, frames=8)
    assert "video hint: clips start on any frame" in str(plain.explain()) and "align='keyframe'" in str(
        plain.explain()
    )
    for ds, keyint in ((compact, 32), (fast, 16)):
        loader = ds.loader(4, windows=ClipWindows(frames=8, align="keyframe"))
        assert loader.planner.windows.align == keyint
        assert "video hint" not in str(loader.explain())
        plan = loader.planner.plan(np.random.default_rng(1), 64)
        assert (plan.clip[:, 0] % keyint == 0).all() and len(set(plan.clip[:, 0].tolist())) > 1
    tiny = fast.loader(2, frames=8, windows=ClipWindows(frames=8, align=4))
    assert "video hint" in str(tiny.explain())  # a multiple of 4 is not a keyframe grid of 16
    assert ClipWindows(frames=8, align="keyframe").resolve(1).align is None


# ---- the resolved configuration is logged once -----------------------------------------------------------------------


@pytest.fixture
def caplog(caplog):
    """``caplog`` that also sees loguru's INFO records (the library logs through loguru)."""
    from loguru import logger

    sink = logger.add(lambda m: logging.getLogger("stable_datasets").info(m.record["message"]), level="INFO")
    caplog.set_level(logging.INFO, logger="stable_datasets")
    yield caplog
    logger.remove(sink)


def _lines(caplog, prefix):
    return [r.getMessage() for r in caplog.records if r.getMessage().startswith(prefix)]


def test_resolved_config_lines_of_each_preset_and_override():
    assert VideoStorage("compact", fps=7.5, short_edge=384).describe() == (
        "preset=compact codec=h264 profile=high keyint=32 crf=23 b_frames=3 slices=1/frame slice_index=False "
        "fps=7.5 short_edge=384 canvas=auto overrides={}"
    )
    assert VideoStorage(fps=7.5, short_edge=96).describe() == (
        "preset=fast codec=h264 profile=baseline keyint=16 crf=23 b_frames=0 slices=1/mb-row slice_index=True "
        "fps=7.5 short_edge=96 canvas=auto overrides={}"
    )
    assert VideoStorage("compact", keyint=16, crf=20).resolved()["overrides"] == {"keyint": 16, "crf": 20}
    assert VideoStorage("compact", keyint=32).resolved()["overrides"] == {}  # equal to the preset's: not an override
    assert VideoStorage("compact", profile="baseline").resolved()["overrides"] == {"profile": "baseline"}


def test_compact_build_logs_the_resolved_config_once(tmp_path_factory, caplog):
    ds = _build(tmp_path_factory, "log_default", preset="compact")
    assert ds._backend.store_path
    assert _lines(caplog, "VideoStorage resolved:") == [
        "VideoStorage resolved: preset=compact codec=h264 profile=high keyint=32 crf=23 b_frames=3 slices=1/frame "
        "slice_index=False fps=7.5 short_edge=96 canvas=auto overrides={}"
    ]


def test_compact_build_logs_the_overrides(tmp_path_factory, caplog):
    ds = _build(tmp_path_factory, "log_override", preset="compact", keyint=16, crf=28)
    assert ds._backend.store_path
    assert _lines(caplog, "VideoStorage resolved:") == [
        "VideoStorage resolved: preset=compact codec=h264 profile=high keyint=16 crf=28 b_frames=3 slices=1/frame "
        "slice_index=False fps=7.5 short_edge=96 canvas=auto overrides={'keyint': 16, 'crf': 28}"
    ]
    assert len(_lines(caplog, "VideoStorage resolved:")) == 1  # the build, not each sample or batch


def test_loading_a_built_store_does_not_log_the_config_again_and_the_loader_logs_its_decoder_once(compact, caplog):
    loader = compact.loader(2, frames=8, transforms=Compose(Resize((16, 16))))
    for _ in loader:
        pass
    for _ in loader:
        pass
    assert _lines(caplog, "VideoStorage resolved:") == []
    assert _lines(caplog, "video loader:") == [
        "video loader: decoder=cpu_pyav device=cpu codec=mp4-clips preset=compact profile=high keyint=32"
    ]


def test_loader_logs_the_nvdec_decoder_on_cuda(compact, fake_cuda, fake_nvdec, caplog):  # noqa: F811
    loader = _cuda_loader(compact)
    assert _lines(caplog, "video loader:") == [
        "video loader: decoder=nvdec_pool device=cuda codec=mp4-clips preset=compact profile=high keyint=32"
    ]
    assert loader.video_decoder() == "nvdec_pool"
    loader.close()


def test_loader_logs_the_triton_decoder_for_a_fast_store(fast, fake_cuda, caplog):  # noqa: F811
    loader = _cuda_loader(fast)
    assert _lines(caplog, "video loader:") == [
        "video loader: decoder=gpu_h264 device=cuda codec=h264 preset=fast profile=baseline keyint=16"
    ]
    assert loader.video_decoder() == "gpu_h264"


# ---- the JPEG frame store next to the MP4 presets --------------------------------------------------------------------


def test_a_jpeg_blob_store_loads_in_place_beside_both_presets(jpeg, fast, compact, caplog):
    """A JPEG store keeps its frames as Lance blobs (no ``_clips.jpeg.bin`` copy) and none of the preset machinery
    (resolved-config line, decoder dispatch, ``video store:`` of an MP4) applies to it."""
    store = Path(jpeg._backend.store_path)
    loader = jpeg.loader(2, frames=8, transforms=Compose(Resize((16, 16))), batches=1)
    batch = next(iter(loader))
    assert (store / "_clips.jpeg.npz").exists() and (store / "_clips.jpeg.frames.npy").exists()
    assert not list(store.parent.rglob("_clips.jpeg.bin")) and not list(store.rglob("_pack.*"))
    assert "video" not in loader.planner.records.static
    assert _lines(caplog, "VideoStorage resolved:") == [] and _lines(caplog, "video loader:") == []
    text = str(loader.explain())
    assert "video store: restart-coded JPEG frames" in text and "preset=" not in text

    for other in (fast, compact):
        ref = next(iter(other.loader(2, frames=8, transforms=Compose(Resize((16, 16))), batches=1)))
        assert batch["video"].shape == ref["video"].shape == (2, 8, 3, 16, 16)
        assert sorted(batch["label"].tolist()) == sorted(ref["label"].tolist())


def test_keyframe_alignment_is_a_no_op_on_a_jpeg_store(jpeg):
    loader = jpeg.loader(4, windows=ClipWindows(frames=8, align="keyframe"))
    assert loader.planner.windows.align is None and "video hint" not in str(loader.explain())
