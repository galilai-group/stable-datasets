"""Dual CPU + GPU decoding (``cpu_decode_offload=``): CPU workers decode some batches while the CUDA stream decodes the rest.

``fake_cuda`` (see ``test_cuda_stages``) runs the CUDA entries on CPU tensors, so the routing, staging, resume and
reporting are checked on any machine; H.264 has no CPU simulation of its Triton decoder, so those tests swap in the CPU
decoder behind the CUDA entry (counting its calls). The tests at the bottom need a real GPU.
"""

from __future__ import annotations

import dataclasses
import shutil
import time

import numpy as np
import pytest
import torch

import stable_datasets.transforms as T
from stable_datasets.loading import EpochSampler, PlanLoader, Uniform
from stable_datasets.loading import _batches as batches_mod
from stable_datasets.loading._batches import PlanBatches, make_control, note_consumed, queued_batches, write_control
from stable_datasets.loading.decode_split import DecodeCounts, DecodeSplit, check_cpu_decode_offload
from stable_datasets.loading.scaling import estimate_shm
from stable_datasets.loading.stages import check_worker_stage_cpu, unpack_staged
from stable_datasets.tests.loading.test_cuda_stages import (  # noqa: F401
    _invert,
    _jpeg_planner_with,
    _stop,
    _wait_no_children,
    fake_cuda,
    needs_cuda,
)
from stable_datasets.transforms.kernels import registry


use_fake_cuda = pytest.mark.usefixtures("fake_cuda")

N_IMAGES = 40
BATCH = 4
BATCHES = N_IMAGES // BATCH


def _tf():
    return T.Compose(T.RandomResizedCrop(32, scale=(0.25, 0.75)), T.Flip(p=0.5), T.Normalize())


def _jpeg(tmp_path, tf=None):
    return _jpeg_planner_with(tmp_path, tf or _tf(), n=N_IMAGES)


def _loader(planner, source, **kw):
    kw = {"batch_size": BATCH, "seed": 55, "device": "cuda", "pin_memory": False, **kw}
    return PlanLoader(planner, source, **kw)


def _same(got, ref, atol=1e-5, *, numbered=True):
    assert len(got) == len(ref) > 1
    for a, b in zip(got, ref):
        assert torch.equal(a["sample_idx"], b["sample_idx"]) and (not numbered or a["batch"] == b["batch"])
        assert a["image"].shape == b["image"].shape
        assert torch.allclose(a["image"].float(), b["image"].float(), atol=atol)


def _routes(loader, epoch=0, cursor_batches=0):
    """Which batches (``"cpu"`` / ``"gpu"``) the loader's fixed split routes to the CPU workers, by step."""
    split = loader.decode_split
    return ["cpu" if split.fixed(b, epoch, 0) else "gpu" for b in range(cursor_batches, BATCHES)]


def _staged(loader, n):
    dl = loader._build_data_loader()
    write_control(loader._ctrl, 0, 0, n)
    staged = [unpack_staged(s) for s in dl]
    _stop(dl)
    return staged


# -- the split itself ------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("value", [True, False, "gpu", "AUTO", -0.1, 1.5, None, [0.5]])
def test_cpu_decode_offload_rejects_anything_but_a_share_or_auto(value):
    with pytest.raises(ValueError, match="cpu_decode_offload must be a share in"):
        check_cpu_decode_offload(value)


@pytest.mark.parametrize("value, want", [(0, 0.0), (1, 1.0), (0.25, 0.25), (np.float32(0.5), 0.5), ("auto", "auto")])
def test_cpu_decode_offload_accepts_shares_and_auto(value, want):
    assert check_cpu_decode_offload(value) == want


@pytest.mark.parametrize("share", [0.1, 0.25, 0.5, 2 / 3, 0.9])
def test_fixed_share_spreads_evenly_and_ignores_workers_and_resume_point(share):
    split = DecodeSplit(share, batch_size=4, seed=7)
    for epoch in (0, 1, 5):
        pattern = [split.fixed(b, epoch, 0) for b in range(60)]
        for start in range(0, 40):  # every window of 20 batches holds share * 20, rounded
            assert abs(sum(pattern[start : start + 20]) - 20 * share) <= 1
        # a resumed window (cursor in samples) sees the same step, so the same route
        assert [split.fixed(b, epoch, 4 * 13) for b in range(10)] == pattern[13:23]
    assert [split.fixed(b, 0, 0) for b in range(60)] != [split.fixed(b, 1, 0) for b in range(60)]


def test_fixed_share_steps_are_the_same_on_every_rank():
    two = DecodeSplit(0.5, batch_size=4, world_size=2, seed=3)
    assert two.step(5, 0) == 5 and two.step(0, 4 * 2 * 7) == 7  # cursor counts every rank's samples
    assert [two.fixed(b, 0, 0) for b in range(3, 8)] == [two.fixed(b, 0, 4 * 2 * 3) for b in range(5)]
    assert not DecodeSplit(0.0, 4).fixed(3, 0, 0) and DecodeSplit(1.0, 4).fixed(3, 0, 0)


def test_adaptive_split_decodes_on_the_cpu_only_once_enough_batches_wait():
    split = DecodeSplit(None, 4, headroom=3)
    assert split.adaptive
    assert [split.cpu(0, epoch=0, cursor=0, queued=q) for q in range(6)] == [False, False, False, True, True, True]
    assert DecodeSplit.auto_headroom(workers=2, prefetch=2) == 3
    assert DecodeSplit.auto_headroom(workers=1, prefetch=1) == 2
    assert "not reproducible" in split.describe() and "cpu_decode_offload=0.25" in DecodeSplit(0.25, 4).describe()


def test_control_counts_what_the_consumer_has_not_taken_yet():
    ctrl = make_control(0, 0, None, shared=False, workers=2)
    assert queued_batches(ctrl) == 0
    for worker in (0, 1, 1):
        batches_mod.note_produced(ctrl, worker)
    assert queued_batches(ctrl) == 3
    note_consumed(ctrl)
    assert queued_batches(ctrl) == 2
    write_control(ctrl, 1, 0, 8)
    assert queued_batches(ctrl) == 0 and ctrl[:3].tolist() == [1, 0, 8]


def test_decode_counts_report_both_shares():
    counts = DecodeCounts(cpu=1, gpu=3)
    assert counts.total == 4 and counts.cpu_share == 0.25 and counts.gpu_share == 0.75
    assert "cpu 1 batch(es) (25.0%)" in str(counts) and DecodeCounts().cpu_share == 0.0


# -- JPEG store ------------------------------------------------------------------------------------------------------


@use_fake_cuda
@pytest.mark.parametrize("workers", [0, 2])
def test_a_fixed_share_routes_those_batches_to_the_cpu_and_matches_pure_gpu_decode(tmp_path, workers):
    planner, source = _jpeg(tmp_path)
    ref = list(_loader(planner, source, workers=0))
    loader = _loader(planner, source, workers=workers, cpu_decode_offload=0.5)
    assert loader.codec_stage == "bytes" and loader.decode_split.share == 0.5
    got = list(loader)
    loader.close()
    _same(got, ref)
    want = _routes(loader)
    assert loader.decode_stats() == DecodeCounts(cpu=want.count("cpu"), gpu=want.count("gpu"))
    assert want.count("cpu") == BATCHES // 2 and want.count("gpu") == BATCHES // 2


@use_fake_cuda
@pytest.mark.parametrize("workers", [0, 2])
def test_workers_hand_over_compressed_bytes_or_decoded_canvases_per_the_split(tmp_path, workers):
    planner, source = _jpeg(tmp_path)
    loader = _loader(planner, source, workers=workers, cpu_decode_offload=0.4)
    staged = _staged(loader, BATCHES)
    loader.close()
    kinds = ["hybrid" if r == "cpu" else "codec" for r in _routes(loader)]
    assert [s.kind for s in staged] == kinds and {"hybrid", "codec"} == set(kinds)
    for s in staged:
        check_worker_stage_cpu(s, stage="test")  # workers never hold a CUDA tensor
        if s.kind == "hybrid":
            assert s.src["canvas"].dtype == torch.uint8 and not s.src["canvas"].is_cuda
        else:
            assert s.buf.dtype == torch.uint8 and not s.buf.is_cuda


@use_fake_cuda
@pytest.mark.parametrize("workers", [0, 2])
def test_cpu_decode_offload_one_decodes_every_batch_in_the_workers(tmp_path, workers):
    planner, source = _jpeg(tmp_path)
    ref = list(_loader(planner, source, workers=0))
    loader = _loader(planner, source, workers=workers, cpu_decode_offload=1.0)
    assert loader.codec_stage == "hybrid" and loader.exec_device == "cpu"
    got = list(loader)
    loader.close()
    _same(got, ref)
    assert loader.decode_stats() == DecodeCounts(cpu=BATCHES, gpu=0)


@use_fake_cuda
def test_the_default_is_pure_gpu_decode_and_reports_no_split(tmp_path):
    planner, source = _jpeg(tmp_path)
    loader = _loader(planner, source, workers=0)
    assert loader.decode_split is None and loader.cpu_decode_offload == 0.0 and loader._worker_stage() == "bytes"
    list(loader)
    assert loader.decode_stats() == DecodeCounts(cpu=0, gpu=BATCHES)
    assert "decode split" not in str(loader.explain())


@use_fake_cuda
@pytest.mark.parametrize("workers_a, workers_b", [(2, 0), (0, 2), (2, 3)])
def test_resume_is_exact_across_worker_counts_with_a_fixed_share(tmp_path, workers_a, workers_b):
    planner, source = _jpeg(tmp_path)
    full = _loader(planner, source, workers=0, cpu_decode_offload=0.5)
    ref = list(full)
    first = _loader(planner, source, workers=workers_a, cpu_decode_offload=0.5)
    it = iter(first)
    head = [next(it) for _ in range(3)]
    state = first.state_dict()
    first.close()
    assert state["samples_consumed"] == 3 * BATCH

    resumed = _loader(planner, source, workers=workers_b, cpu_decode_offload=0.5)
    resumed.load_state_dict(state)
    tail = list(resumed)
    resumed.close()
    _same(head + tail, ref, numbered=False)  # a resumed run counts its batches from the resume point
    want = _routes(resumed, cursor_batches=3)  # the resumed run keeps each remaining batch on its original device
    assert resumed.decode_stats() == DecodeCounts(cpu=want.count("cpu"), gpu=want.count("gpu"))


@use_fake_cuda
def test_epochs_split_differently_but_deterministically_and_persistent_workers_keep_up(tmp_path):
    planner, source = _jpeg(tmp_path)
    loader = _loader(planner, source, workers=2, cpu_decode_offload=0.5, persistent_workers=True)
    other = _loader(planner, source, workers=0, cpu_decode_offload=0.5)
    try:
        for epoch in (0, 1, 0):
            loader.set_epoch(epoch)
            other.set_epoch(epoch)
            _same(list(loader), list(other))
        assert loader.decode_stats() == other.decode_stats() and loader.decode_stats().total == 3 * BATCHES
    finally:
        loader.close()
    assert _wait_no_children() == []


@use_fake_cuda
def test_a_cpu_only_op_in_the_chain_means_the_workers_already_decode_everything(tmp_path):
    tf = T.Compose(_invert, T.RandomResizedCrop(32, scale=(0.25, 0.75)), T.Flip(p=0.5), T.Normalize())
    planner, source = _jpeg(tmp_path, tf)
    with pytest.raises(ValueError, match="already decode every batch"):
        _loader(planner, source, workers=2, cpu_decode_offload=0.5, warn_fusion_breaks=False)
    loader = _loader(planner, source, workers=2, cpu_decode_offload=1.0, warn_fusion_breaks=False)
    assert loader.codec_stage == "hybrid" and loader.decode_split.share == 1.0
    loader.close()


@use_fake_cuda
def test_cpu_decode_offload_validation_names_what_to_change(tmp_path):
    planner, source = _jpeg(tmp_path)
    with pytest.raises(ValueError, match="device='cuda'"):
        PlanLoader(planner, source, batch_size=BATCH, cpu_decode_offload=0.5)
    with pytest.raises(ValueError, match="needs workers > 0"):
        _loader(planner, source, workers=0, cpu_decode_offload="auto")
    with pytest.raises(ValueError, match="optimize='off'"):
        _loader(planner, source, workers=2, cpu_decode_offload=0.5, reference=True)
    with pytest.raises(ValueError, match="cpu_decode_offload must be a share"):
        _loader(planner, source, workers=2, cpu_decode_offload=2.0)
    with pytest.raises(ValueError, match="row-storage|codec store"):
        from stable_datasets.tests.loading.test_cuda_stages import _image_ds

        _image_ds(tmp_path / "rows").loader(4, device="cuda", cpu_decode_offload=0.5)


# -- adaptive ("auto") -----------------------------------------------------------------------------------------------


def _dual(planner, source, split, ctrl, hybrid):
    return PlanBatches(
        planner, source, BATCH, 55, ctrl, "image", False, False, 0, "torch", None, "dual", hybrid, True, split
    )


@use_fake_cuda
@pytest.mark.parametrize("queued, kind", [(0, "codec"), (2, "codec"), (3, "hybrid"), (50, "hybrid")])
def test_an_adaptive_worker_decodes_on_the_cpu_only_when_batches_wait_for_the_consumer(
    tmp_path, monkeypatch, queued, kind
):
    planner, source = _jpeg(tmp_path)
    loader = _loader(planner, source, workers=2, cpu_decode_offload="auto")
    split = loader.decode_split
    assert split.adaptive and split.headroom == 3
    monkeypatch.setattr(batches_mod, "queued_batches", lambda ctrl: queued)
    ctrl = make_control(0, 0, 4, shared=False, workers=2)
    staged = [unpack_staged(s) for s in _dual(planner, source, split, ctrl, loader._split_hybrid)]
    assert [s.kind for s in staged] == [kind] * 4
    assert int(ctrl[batches_mod._PRODUCED :].sum()) == 4  # each finished batch is counted for the pace


@use_fake_cuda
def test_adaptive_decoding_follows_the_pace_of_the_consumer(tmp_path, monkeypatch):
    planner, source = _jpeg(tmp_path)
    loader = _loader(planner, source, workers=2, cpu_decode_offload="auto")
    split = loader.decode_split
    pace = iter([0, 0, 5, 5, 1, 4])
    monkeypatch.setattr(batches_mod, "queued_batches", lambda ctrl: next(pace))
    ctrl = make_control(0, 0, 6, shared=False, workers=2)
    kinds = [unpack_staged(s).kind for s in _dual(planner, source, split, ctrl, loader._split_hybrid)]
    assert kinds == ["codec", "codec", "hybrid", "hybrid", "codec", "hybrid"]


def _auto_run(planner, source, pause):
    loader = _loader(planner, source, workers=2, cpu_decode_offload="auto")
    try:
        for _ in loader:
            time.sleep(pause)
    finally:
        loader.close()
    return loader.decode_stats()


@use_fake_cuda
def test_auto_gives_cpu_workers_most_batches_when_the_consumer_is_slow(tmp_path):
    planner, source = _jpeg_planner_with(tmp_path, _tf(), n=96)
    slow = _auto_run(planner, source, 0.08)
    assert slow.total == 24 and slow.cpu >= 12


@use_fake_cuda
def test_auto_batches_are_the_same_samples_with_the_same_pixels(tmp_path):
    planner, source = _jpeg(tmp_path)
    ref = list(_loader(planner, source, workers=0))
    loader = _loader(planner, source, workers=2, cpu_decode_offload="auto")
    got = list(loader)
    loader.close()
    _same(got, ref)
    assert loader.decode_stats().total == BATCHES


# -- explain, analyze and /dev/shm -----------------------------------------------------------------------------------


@use_fake_cuda
def test_explain_shows_the_split_both_decoders_and_what_was_decoded_where(tmp_path):
    planner, source = _jpeg(tmp_path)
    loader = _loader(planner, source, workers=2, cpu_decode_offload=0.5)
    report = loader.explain()
    text = str(report)
    assert report.decode_split.startswith("cpu_decode_offload=0.5") and "deterministic" in report.decode_split
    assert report.cpu_decode_fast.name == "jpeg_restart.cpu_canvas" and report.gpu_decode_fast.name.startswith(
        "jpeg_restart.gpu"
    )
    assert "decode split: cpu_decode_offload=0.5" in text
    assert "cpu workers: FAST[jpeg_restart.cpu_canvas]" in text and "via libjpeg-turbo" in text
    assert "cuda stream: FAST[jpeg_restart.gpu" in text and "gpu_jpeg" in text
    assert any(
        "cpu-routed batches: decode stage FAST[jpeg_restart.cpu_canvas] (cpu)" in s for s in report.worker_stages
    )
    assert any(s.startswith("cuda-routed batches: decode stage FAST[jpeg_restart.gpu") for s in report.main_stages)
    assert "decoded so far" not in text
    list(loader)
    loader.close()
    assert "decoded so far: cpu 5 batch(es) (50.0%), gpu 5 batch(es) (50.0%)" in str(loader.explain())

    auto = str(_loader(planner, source, workers=2, cpu_decode_offload="auto").explain())
    assert "decode split: cpu_decode_offload='auto' (adaptive, not reproducible" in auto


@use_fake_cuda
def test_analyze_counts_the_batches_each_device_decoded(tmp_path):
    planner, source = _jpeg(tmp_path)
    loader = _loader(planner, source, workers=0, cpu_decode_offload=0.5)
    stats = loader.explain(analyze=True, batches=BATCHES).analyze
    loader.close()
    want = _routes(loader)
    assert (stats.cpu_batches, stats.gpu_batches) == (want.count("cpu"), want.count("gpu"))
    assert stats.samples == N_IMAGES and stats.decode_ms > 0


@use_fake_cuda
def test_shm_estimate_budgets_compressed_and_decoded_batches(tmp_path):
    planner, source = _jpeg(tmp_path)
    gpu = _loader(planner, source, workers=2).shm_estimate()
    cpu = _loader(planner, source, workers=2, cpu_decode_offload=1.0).shm_estimate()
    half = _loader(planner, source, workers=2, cpu_decode_offload=0.5).shm_estimate()
    auto = _loader(planner, source, workers=2, cpu_decode_offload="auto").shm_estimate()
    assert gpu.cpu_batch_bytes is None and gpu.batch_bytes < cpu.batch_bytes
    assert half.batch_bytes == gpu.batch_bytes and half.cpu_batch_bytes == cpu.batch_bytes
    assert half.cpu_share == 0.5 and auto.cpu_share == 1.0
    assert gpu.peak_bytes < half.peak_bytes < auto.peak_bytes == cpu.peak_bytes
    assert "CPU-decoded" in str(half) and "50% budgeted decoded" in str(half)


def test_estimate_shm_mixes_batch_sizes_by_the_decoded_share():
    plain = estimate_shm(4, 2, 100, ranks=2)
    assert plain.peak_bytes == 2 * 4 * 2 * 100 and plain.mean_batch_bytes == 100
    mixed = estimate_shm(4, 2, 100, ranks=2, cpu_batch_bytes=1000, cpu_share=0.25)
    assert mixed.batches_in_flight == 16 and mixed.cpu_batches_in_flight == 4
    assert mixed.peak_bytes == 12 * 100 + 4 * 1000 and mixed.mean_batch_bytes == 5200 / 16
    assert estimate_shm(4, 2, 100, ranks=2, cpu_batch_bytes=1000, cpu_share=1.0).peak_bytes == 16 * 1000
    assert estimate_shm(4, 2, 100, ranks=2, cpu_batch_bytes=1000, cpu_share=0.0).peak_bytes == 16 * 100
    tight = dataclasses.replace(mixed, free_bytes=5000)
    assert tight.tight and "workers * prefetch is at most" in tight.advice()


# -- H.264 and JPEG video stores -------------------------------------------------------------------------------------

pytest.importorskip("torchcodec")
pytest.importorskip("lance")
pytest.importorskip("av")

from stable_datasets.tests.video.test_video_clips import jpeg, mp4, sources  # noqa: E402, F401


needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")
FRAMES = {"frames": 4, "stride": 2}


@pytest.fixture
def video_cuda_decoder_is_cpu(monkeypatch, fake_cuda):  # noqa: F811
    """No Triton off a GPU: the CUDA video decode entries (H.264 and JPEG frames) run the CPU decoder and count their
    calls (in this process)."""
    calls = []
    registry.ensure_builtin_fast_paths()
    for key, entry in list(registry.FAST.items()):
        stage, codec, _, device = key
        if stage != "decode" or codec not in ("h264", "video-jpeg") or device != "cuda":
            continue
        cpu = registry.FAST[(stage, codec, key[2], "cpu")].fn

        def fn(plan, planner, buf, piece_start, *, device="cuda", prepared=None, _cpu=cpu):
            calls.append(len(plan))
            return _cpu(plan, planner, buf, piece_start)

        monkeypatch.setitem(registry.FAST, key, dataclasses.replace(entry, fn=fn, prepare=None, available=None))
    return calls


def _video_tf():
    return T.Compose(T.RandomResizedCrop((24, 24), scale=(0.3, 1.0)), T.Flip(p=0.5), T.Normalize())


def _video_loader(ds, batch_size=2, **kw):
    """Eight batches of random clips of the two test videos (``Uniform`` draws them deterministically from the seed)."""
    kw = {"transforms": _video_tf(), "sampler": Uniform(), "batches": 8, "seed": 5, "device": "cuda", **FRAMES, **kw}
    kw.setdefault("pin_memory", False)
    return ds.loader(batch_size, **kw)


def _video_same(got, ref, atol):
    assert len(got) == len(ref) >= 1
    for a, b in zip(got, ref):
        assert a["video"].shape == b["video"].shape
        assert (a["video"].float() - b["video"].float()).abs().max() <= atol


@needs_ffmpeg
@pytest.mark.parametrize("workers", [0, 2])
def test_h264_store_splits_decoding_between_pyav_workers_and_the_gpu_decoder(mp4, video_cuda_decoder_is_cpu, workers):  # noqa: F811
    ref = list(_video_loader(mp4, workers=0))
    n = len(ref)
    assert n == 8
    video_cuda_decoder_is_cpu.clear()
    loader = _video_loader(mp4, workers=workers, cpu_decode_offload=0.5)
    assert loader.codec_stage == "bytes" and loader._split_hybrid is not None
    got = list(loader)
    loader.close()
    _video_same(got, ref, atol=1e-4)
    want = [loader.decode_split.fixed(b, 0, 0) for b in range(n)]
    assert loader.decode_stats() == DecodeCounts(cpu=sum(want), gpu=n - sum(want))
    assert 0 < sum(want) < n
    assert len(video_cuda_decoder_is_cpu) == n - sum(want)  # the GPU decoder saw only its own batches


@needs_ffmpeg
def test_h264_workers_ship_bytes_or_decoded_clips_and_report_both_backends(mp4, video_cuda_decoder_is_cpu):  # noqa: F811
    loader = _video_loader(mp4, workers=2, cpu_decode_offload=0.5)
    staged = _staged(loader, 8)
    loader.close()
    assert {s.kind for s in staged} == {"hybrid", "codec"}
    for s in staged:
        check_worker_stage_cpu(s, stage="test")
    text = str(loader.explain())
    assert "decode split: cpu_decode_offload=0.5" in text
    assert "FAST[video.h264_cpu_av]" in text and "via PyAV" in text
    assert "FAST[video.h264_gpu_triton]" in text and "gpu_h264" in text


@needs_ffmpeg
def test_h264_resume_is_exact_across_worker_counts_with_a_fixed_share(mp4, video_cuda_decoder_is_cpu):  # noqa: F811
    def loader(**kw):  # an epoch of 2 one-clip batches: one decodes on the CPU, the other on the GPU decoder
        return _video_loader(
            mp4, 1, sampler=EpochSampler(shuffle=True, seed=1), batches=None, cpu_decode_offload=0.5, **kw
        )

    ref = list(loader(workers=0))
    assert len(ref) == 2
    first = loader(workers=2)
    it = iter(first)
    head = next(it)
    state = first.state_dict()
    first.close()
    resumed = loader(workers=0)
    resumed.load_state_dict(state)
    tail = list(resumed)
    resumed.close()
    _video_same([head, *tail], ref, atol=0)
    # the clip of step 1 decodes where it always did, whichever worker count resumed
    assert resumed.decode_stats().cpu == int(resumed.decode_split.fixed(1, 0, 0))


@needs_ffmpeg
def test_h264_cpu_decode_one_matches_the_gpu_decoder_within_a_level(mp4, video_cuda_decoder_is_cpu):  # noqa: F811
    ref = list(_video_loader(mp4, workers=0))
    loader = _video_loader(mp4, workers=2, cpu_decode_offload=1.0)
    assert loader.codec_stage == "hybrid" and loader._hybrid.modality == "video"
    got = list(loader)
    loader.close()
    _video_same(got, ref, atol=1e-4)
    assert loader.decode_stats() == DecodeCounts(cpu=len(ref), gpu=0)


@needs_ffmpeg
@pytest.mark.parametrize("workers", [0, 2])
def test_jpeg_video_store_splits_decoding_and_matches_pure_gpu_decode(jpeg, video_cuda_decoder_is_cpu, workers):  # noqa: F811
    ref = list(_video_loader(jpeg, workers=0))
    loader = _video_loader(jpeg, workers=workers, cpu_decode_offload=0.5)
    got = list(loader)
    loader.close()
    _video_same(got, ref, atol=1e-4)
    stats = loader.decode_stats()
    assert stats.cpu >= 1 and stats.gpu >= 1 and stats.total == len(ref)
    assert "video.jpeg_cpu_canvas" in str(loader.explain())


@needs_ffmpeg
def test_auto_decodes_clips_of_either_codec_to_the_same_values(mp4, video_cuda_decoder_is_cpu):  # noqa: F811
    ref = list(_video_loader(mp4, workers=0))
    loader = _video_loader(mp4, workers=2, cpu_decode_offload="auto")
    got = list(loader)
    loader.close()
    _video_same(got, ref, atol=1e-4)
    assert loader.decode_stats().total == len(ref)


# -- real GPU --------------------------------------------------------------------------------------------------------


@needs_cuda
@pytest.mark.gpu
@pytest.mark.parametrize("cpu_decode_offload", [0.5, "auto"])
def test_a_real_gpu_decodes_the_gpu_share_next_to_cpu_workers(tmp_path, cpu_decode_offload):
    planner, source = _jpeg(tmp_path)
    ref = [{k: v.cpu() if hasattr(v, "cpu") else v for k, v in b.items()} for b in _loader(planner, source, workers=0)]
    loader = _loader(planner, source, workers=2, cpu_decode_offload=cpu_decode_offload)
    got = [{k: v.cpu() if hasattr(v, "cpu") else v for k, v in b.items()} for b in loader]
    loader.close()
    _same(got, ref, atol=1e-4)
    assert loader.decode_stats().total == BATCHES
