import numpy as np
import pytest

from stable_datasets.loading import ClassBalanced, ClipWindows, SamplingIndex, Uniform, Weighted


def test_weighted_follows_weights_and_uniform_is_seeded():
    index = SamplingIndex(np.arange(4), weight=np.array([0.0, 1.0, 3.0, 0.0]))
    rows = Weighted().draw(np.random.default_rng(0), index, 40_000)
    counts = np.bincount(rows, minlength=4) / len(rows)
    assert counts[0] == 0 and counts[3] == 0 and abs(counts[2] - 0.75) < 0.01
    whole = SamplingIndex.whole(10)
    a = Uniform().draw(np.random.default_rng(5), whole, 50)
    assert np.array_equal(a, Uniform().draw(np.random.default_rng(5), whole, 50)) and a.max() < 10


def test_class_balanced_draws_each_label_equally():
    label = np.array([0] * 90 + [1] * 9 + [2])
    rows = ClassBalanced().draw(np.random.default_rng(0), SamplingIndex(np.arange(100), label=label), 30_000)
    freq = np.bincount(label[rows]) / len(rows)
    assert np.allclose(freq, 1 / 3, atol=0.015)


def test_clip_windows_strided_every_start():
    index = ClipWindows(frames=4, stride=2, mode="strided", hop=1).index([10, 3, 7])  # a window spans 7 frames
    assert np.bincount(index.record, minlength=3).tolist() == [4, 0, 1]
    assert index.box.tolist() == [[0, 7], [1, 8], [2, 9], [3, 10], [0, 7]]


def test_clip_windows_modes():
    lengths = [20, 5, 9]
    strided = ClipWindows(frames=4, mode="strided").index(lengths)  # back to back: 5 windows, 1, 2
    assert strided.record.tolist() == [0] * 5 + [1] + [2] * 2
    assert strided.box[:, 0].tolist() == [0, 4, 8, 12, 16, 0, 0, 4]
    uniform = ClipWindows(frames=4, stride=2, mode="uniform", clips=3).index(lengths)  # span 7: video 1 is too short
    assert uniform.record.tolist() == [0] * 3 + [2] * 3 and uniform.box[:, 0].tolist() == [0, 6, 13, 0, 1, 2]
    centre = ClipWindows(frames=4, mode="uniform").index([10])
    assert centre.box.tolist() == [[3, 7]]
    rand = ClipWindows(frames=4, stride=2).index(lengths)
    assert rand.box is None and rand.record.tolist() == [0, 2]


def test_clip_windows_start_is_seeded_and_fits():
    w = ClipWindows(frames=4, stride=2)
    lo, hi = np.zeros(200, np.int64), np.full(200, 10, np.int64)
    start = w.start(np.random.default_rng(1), lo, hi)
    assert np.array_equal(start, w.start(np.random.default_rng(1), lo, hi))
    assert start.min() == 0 and start.max() == 3 and w.frame_ids(start[:2]).shape == (2, 4)
    assert w.start(np.random.default_rng(1), np.array([5]), np.array([12])).tolist() == [5]  # exactly one window


def test_aligned_clip_windows_start_on_the_grid():
    w = ClipWindows(frames=4, stride=2, align=8)  # a window spans 7 frames
    lo, hi = np.zeros(300, np.int64), np.full(300, 30, np.int64)
    start = w.start(np.random.default_rng(1), lo, hi)
    assert set(start.tolist()) == {0, 8, 16}  # the multiples of 8 that leave room for 7 frames before 30
    assert np.array_equal(start, w.start(np.random.default_rng(1), lo, hi))
    box = w.start(np.random.default_rng(1), np.array([5, 9]), np.array([12, 16]))
    assert box.tolist() == [5, 9]  # a box that is exactly one window keeps its start, aligned or not
    off = w.start(np.random.default_rng(2), np.full(200, 3), np.full(200, 40))
    assert set(off.tolist()) == {8, 16, 24, 32} and (off % 8 == 0).all()  # from the first multiple at or after lo


def test_aligned_windows_leave_unaligned_ones_alone_and_fix_the_fixed_modes():
    plain = ClipWindows(frames=4, stride=2)
    assert plain.grid == 1 and plain.resolve(16) is plain
    lo, hi = np.zeros(50, np.int64), np.full(50, 40, np.int64)
    assert np.array_equal(
        plain.start(np.random.default_rng(3), lo, hi),
        ClipWindows(4, 2, align=1).start(np.random.default_rng(3), lo, hi),
    )
    uniform = ClipWindows(frames=4, stride=2, mode="uniform", clips=3, align=8).index([40])  # span 7, room 33
    assert uniform.box[:, 0].tolist() == [0, 16, 32] and (uniform.box[:, 1] - uniform.box[:, 0] == 7).all()
    strided = ClipWindows(frames=4, mode="strided", hop=3, align=4).index([20])
    assert (strided.box[:, 0] % 4 == 0).all() and strided.box[:, 0].tolist() == [
        0,
        0,
        4,
        8,
        12,
        12,
    ]  # 0, 3, ..., 15 floored


def test_keyframe_alignment_needs_the_stores_keyint():
    w = ClipWindows(frames=4, align="keyframe")
    assert w.resolve(16).align == 16 and w.resolve(1).align is None and w.resolve(16).grid == 16
    with pytest.raises(ValueError, match="keyframe interval"):
        w.start(np.random.default_rng(0), np.zeros(1, np.int64), np.full(1, 40))
    with pytest.raises(ValueError, match="keyframe interval"):
        w.index([40])
    for bad in (0, -4, "gop", 2.5):
        with pytest.raises(ValueError, match="align"):
            ClipWindows(frames=4, align=bad)


def test_bad_windows_indexes_and_samplers():
    with pytest.raises(ValueError, match="no video has"):
        ClipWindows(frames=8).index([3, 4])
    with pytest.raises(ValueError, match="mode"):
        ClipWindows(frames=2, mode="all")
    with pytest.raises(ValueError, match="rows"):
        SamplingIndex(np.arange(3), label=np.arange(2))
    with pytest.raises(ValueError, match=">= 0"):
        SamplingIndex(np.arange(2), weight=np.array([1.0, -1.0]))
    with pytest.raises(ValueError, match="weight column"):
        Weighted().draw(np.random.default_rng(0), SamplingIndex.whole(3), 1)
