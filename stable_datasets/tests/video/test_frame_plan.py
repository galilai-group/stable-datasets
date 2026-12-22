"""``video_decode._frame_plan`` (a clip batch of JpegFrames units as the (clip, frame) image batch the canvas decoders
take) against the direct reference ``(clip[sample] == frame_of[:, None]).argmax(1)``, and the deferred H.264 error
flag a loader checks when it ends. Neither needs a GPU, ffmpeg or torchcodec."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from stable_datasets.codecs import gpu_h264, h264
from stable_datasets.codecs.base import Units
from stable_datasets.codecs.video_decode import _frame_plan, finish_deferred_h264


def _batch(clips, reads):
    """A clip batch whose frames are one MCU each (a unit id is its frame index): sample i reads ``reads[i]``."""
    clips = np.asarray(clips, np.int64)
    n, frames = clips.shape
    meta = {k: np.full(n, 8, np.int64) for k in ("h", "w", "mcu_h", "mcu_w")}
    units = Units.from_lists([np.sort(r) for r in reads])
    plan = SimpleNamespace(
        clip=clips,
        record=np.arange(n),
        units=units,
        spatial_boxes=np.zeros((n, 4), np.int64),
        size=np.ones(n + len(units.ids), np.int64),
    )
    return plan, SimpleNamespace(records=SimpleNamespace(meta=meta)), np.arange(n + len(units.ids), dtype=np.int64)


def _check(clips, reads):
    plan, planner, start = _batch(clips, reads)
    ep, _, _ = _frame_plan(plan, planner, start)
    n, frames = plan.clip.shape
    sample = plan.units.sample()
    frame_of = plan.units.ids
    want = (plan.clip[sample] == frame_of[:, None]).argmax(1)
    np.testing.assert_array_equal(ep.piece_sample[n * frames :], sample * frames + want)
    np.testing.assert_array_equal(np.diff(ep.units.offsets), np.bincount(sample * frames + want, minlength=n * frames))


def test_a_skipped_frame_far_past_the_read_ones_does_not_shift_the_next_clip():
    _check([[11, 12, 13, 14], [0, 1, 2, 3]], [[12], [0, 1]])


def test_dense_batches_still_resolve_every_slot():
    _check([[0, 1, 2, 3], [4, 5, 6, 7]], [[0, 1, 2, 3], [4, 5, 6, 7]])


@pytest.mark.parametrize("seed", range(5))
def test_sparse_tubelet_reads_resolve_the_slot_of_the_reference(seed):
    rng = np.random.default_rng(seed)
    n, frames = int(rng.integers(1, 7)), int(rng.integers(1, 9))
    clips = np.sort(rng.integers(0, 400, (n, frames)), axis=1) + np.arange(frames)  # strictly increasing frame ids
    reads = [rng.choice(clips[i], int(rng.integers(1, frames + 1)), replace=False) for i in range(n)]
    _check(clips, reads)


class _Event:
    def __init__(self):
        self.synchronized = 0

    def synchronize(self):
        self.synchronized += 1


@pytest.fixture
def pending(monkeypatch):
    table = {}
    monkeypatch.setattr(gpu_h264, "_PENDING", table)
    return table


def test_the_last_batchs_deferred_h264_error_is_raised_when_the_loader_ends(pending):
    event = _Event()
    pending[torch.device("cuda:0")] = (1, event)
    with pytest.raises(h264.UnsupportedStream, match="previous batch"):
        finish_deferred_h264("cuda:0")
    assert event.synchronized == 1
    assert not pending
    finish_deferred_h264("cuda:0")  # consumed: nothing left to raise


def test_a_clean_last_batch_and_other_devices_are_left_alone(pending):
    event = _Event()
    pending[torch.device("cuda:0")] = (0, event)
    finish_deferred_h264("cuda:1")
    assert len(pending) == 1
    finish_deferred_h264("cuda:0")
    assert not pending


def test_jpeg_clip_batch_geometry_defaults_and_clip_geometry():
    from stable_datasets.codecs.video_decode import JpegClipBatch, _jpeg_clip_geometry

    minimal = JpegClipBatch(frames=None)
    assert minimal.scales is None and minimal.origins is None
    plan = SimpleNamespace(
        clip=np.arange(6).reshape(2, 3),
        record=np.array([0, 1], np.int64),
        spatial_boxes=np.array([[10, 20, 64, 64], [16, 0, 48, 80]], np.int64),
    )
    planner = SimpleNamespace(
        records=SimpleNamespace(
            meta={
                "h": np.array([64, 48], np.int64),
                "w": np.array([64, 80], np.int64),
                "mcu_h": np.array([8, 16], np.int64),
                "mcu_w": np.array([8, 16], np.int64),
            }
        )
    )
    origins, boxes, channels, scales, full_shapes = _jpeg_clip_geometry(plan, planner)
    np.testing.assert_array_equal(origins, [[8, 16], [16, 0]])
    np.testing.assert_array_equal(boxes, plan.spatial_boxes)
    np.testing.assert_array_equal(channels, [3, 3])
    np.testing.assert_array_equal(scales, [1, 1])
    np.testing.assert_array_equal(full_shapes, [[64, 64], [48, 80]])
