"""NvdecPool without a GPU: a fake backend decodes on the CPU while the pool's own behaviour is asserted (a thread per
clip in flight, capped at 16, one CUDA stream per thread, the crop / orientation written into the canvas, errors only
after every clip is done, threads joined on close), and the NVDEC availability checks.

pytest stable_datasets/tests/video/test_nvdec_pool.py      (needs ffmpeg and torchcodec)
"""

import shutil
import threading
import time

import numpy as np
import pytest
import torch

from stable_datasets.codecs import nvdec
from stable_datasets.codecs.nvdec import MAX_THREADS, NvdecJob, NvdecPool
from stable_datasets.tests.video._nvdec_fake import FakeBackend


pytest.importorskip("torchcodec")
pytestmark = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")

H, W, T = 48, 64, 20


@pytest.fixture(scope="module")
def mp4():
    from stable_datasets.storage._mp4_store import encode

    yy, xx = np.mgrid[:H, :W]
    frames = np.stack(
        [
            np.stack(
                [128 + 90 * np.sin((xx + 3 * t) / 9 + yy / 13), 128 + 80 * np.cos(yy / 7 + t / 3), xx * 2 % 256], -1
            )
            for t in range(T)
        ]
    ).astype(np.uint8)
    return np.frombuffer(encode([frames], H, W, 7.5, keyint=8, profile="high"), np.uint8).copy()


def _frames(mp4, indices):
    from torchcodec.decoders import VideoDecoder

    return VideoDecoder(torch.from_numpy(mp4.copy()), seek_mode="approximate").get_frames_at(indices).data


def _job(mp4, frames, *, valid=(H, W), turned=False, box=(0, 0, H, W)):
    y0, x0, y1, x1 = box
    out = torch.zeros((len(frames), y1 - y0, x1 - x0, 3), dtype=torch.uint8)
    return NvdecJob(mp4, np.asarray(frames, np.int64), out, valid, turned, box)


def test_thread_count_is_capped_at_sixteen():
    assert MAX_THREADS == 16
    assert NvdecPool(threads=64).threads == 16
    assert NvdecPool(threads=4).threads == 4
    assert NvdecPool(threads=0).threads == 1
    assert NvdecPool().threads == MAX_THREADS


def test_clips_decode_concurrently_each_thread_on_its_own_stream(mp4):
    backend = FakeBackend(barrier=threading.Barrier(6))  # every clip must be inside open() at once
    pool = NvdecPool("cuda", backend=backend)
    jobs = [_job(mp4, [2 * k, 2 * k + 1, 2 * k + 2]) for k in range(6)]
    try:
        pool.decode(jobs)
        threads = {t for t, _ in backend.opened}
        assert len(threads) == 6 and len(backend.initialized) == 6
        assert len({id(s) for s in backend.streams.values()}) == 6  # a CUDA stream per thread
        assert all(
            stream is backend.streams[t] for t, stream in backend.opened
        )  # each clip ran on its thread's stream
        assert all(s.waited_on == [backend.main] and s.synchronized == 1 for s in backend.streams.values())
        for k, job in enumerate(jobs):
            want = _frames(mp4, [2 * k, 2 * k + 1, 2 * k + 2]).permute(0, 2, 3, 1)
            assert torch.equal(job.out, want)
    finally:
        pool.close()


def test_a_busy_pool_never_runs_more_threads_than_its_cap(mp4):
    active, peak, lock = 0, 0, threading.Lock()

    def slow(_):
        nonlocal active, peak
        with lock:
            active += 1
            peak = max(peak, active)
        time.sleep(0.03)
        with lock:
            active -= 1

    pool = NvdecPool("cuda", threads=3, backend=FakeBackend(fail=slow))
    jobs = [_job(mp4, [0]) for _ in range(9)]
    try:
        pool.decode(jobs)
    finally:
        pool.close()
    assert peak == 3 and all(job.out.any() for job in jobs)


@pytest.mark.parametrize(
    "valid, turned, box",
    [((H, W), False, (0, 0, H, W)), ((40, 56), False, (3, 5, 30, 50)), ((40, 56), True, (4, 2, 50, 31))],
)
def test_frames_are_cropped_turned_and_written_into_the_canvas(mp4, valid, turned, box):
    pool = NvdecPool("cuda", backend=FakeBackend())
    job = _job(mp4, [1, 5, 5, 12], valid=valid, turned=turned, box=box)
    try:
        pool.decode([job])
    finally:
        pool.close()
    x = _frames(mp4, [1, 5, 5, 12])[:, :, : valid[0], : valid[1]]
    if turned:
        x = x.transpose(2, 3)
    y0, x0, y1, x1 = box
    assert torch.equal(job.out, x[:, :, y0:y1, x0:x1].permute(0, 2, 3, 1))


def test_the_first_error_is_raised_after_every_clip_finished(mp4):
    marked = np.concatenate([mp4, np.zeros(1, np.uint8)])  # the one clip whose decoder fails

    def fail_the_marked_one(data):
        if len(data) == len(marked):
            raise RuntimeError("NVDEC: unsupported stream")
        time.sleep(0.2)  # the healthy clips are slower than the failing one

    pool = NvdecPool("cuda", backend=FakeBackend(fail=fail_the_marked_one))
    ok = [_job(mp4, [0, 1]) for _ in range(3)]
    try:
        with pytest.raises(RuntimeError, match="unsupported stream"):
            pool.decode([ok[0], _job(marked, [0]), ok[1], ok[2]])
        assert all(job.out.any() for job in ok)  # written before decode() returned
    finally:
        pool.close()


def test_close_joins_the_threads_and_the_pool_cannot_decode_again(mp4):
    pool = NvdecPool("cuda", backend=FakeBackend())
    pool.decode([_job(mp4, [0, 1]) for _ in range(4)])
    assert pool.alive_threads >= 1 and any(t.name.startswith("nvdec") for t in threading.enumerate())
    pool.close()
    assert pool.closed and pool.alive_threads == 0
    assert not any(t.name.startswith("nvdec") for t in threading.enumerate())
    with pytest.raises(RuntimeError, match="closed"):
        pool.decode([_job(mp4, [0])])
    pool.close()  # idempotent


def test_empty_batch_starts_no_threads():
    pool = NvdecPool("cuda", backend=FakeBackend())
    pool.decode([])
    assert pool.alive_threads == 0
    pool.close()


def test_pools_are_shared_per_device_and_close_pools_shuts_them_down(monkeypatch, mp4):
    monkeypatch.setattr(nvdec, "BACKEND", FakeBackend())
    nvdec.close_pools()
    a, b, other = nvdec.get_pool("cuda"), nvdec.get_pool("cuda"), nvdec.get_pool("cuda:1")
    assert a is b and a is not other and len(nvdec.active_pools()) == 2
    a.decode([_job(mp4, [0])])
    nvdec.close_pools()
    assert a.closed and other.closed and nvdec.active_pools() == []
    assert not any(t.name.startswith("nvdec") for t in threading.enumerate())
    assert nvdec.get_pool("cuda") is not a  # a later decode makes a fresh pool
    nvdec.close_pools()


def test_unavailability_reasons(monkeypatch):
    torchcodec = pytest.importorskip("torchcodec")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert not nvdec.nvdec_available()
    assert nvdec.nvdec_unavailable() is None  # no CUDA device: the registry's own reason
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torchcodec, "__version__", "1.0.0+cpu")
    assert not nvdec.nvdec_available()
    missing, fix = nvdec.nvdec_unavailable()
    assert "CPU build" in missing and "CUDA build of torchcodec" in fix
    monkeypatch.setattr(torchcodec, "__version__", "1.0.0+cu128")
    assert nvdec.nvdec_available() and nvdec.nvdec_unavailable() is None
