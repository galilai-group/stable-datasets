import numpy as np
import pytest

from stable_datasets.loading import ClassBalanced, ClipWindows, SamplingIndex, Uniform, Weighted


def test_weighted_follows_weights():
    index = SamplingIndex(np.arange(4), weight=np.array([0.0, 1.0, 3.0, 0.0]))
    rows = Weighted().draw(np.random.default_rng(0), index, 40_000)
    counts = np.bincount(rows, minlength=4) / len(rows)
    assert counts[0] == 0 and counts[3] == 0 and abs(counts[2] - 0.75) < 0.01


def test_class_balanced_draws_each_label_equally():
    label = np.array([0] * 90 + [1] * 9 + [2])
    rows = ClassBalanced().draw(np.random.default_rng(0), SamplingIndex(np.arange(100), label=label), 30_000)
    freq = np.bincount(label[rows]) / len(rows)
    assert np.allclose(freq, 1 / 3, atol=0.015)


def test_uniform_is_seeded():
    index = SamplingIndex.whole(10)
    a = Uniform().draw(np.random.default_rng(5), index, 50)
    assert np.array_equal(a, Uniform().draw(np.random.default_rng(5), index, 50)) and a.max() < 10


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


def test_clip_windows_errors():
    with pytest.raises(ValueError, match="no video has"):
        ClipWindows(frames=8).index([3, 4])
    with pytest.raises(ValueError, match="mode"):
        ClipWindows(frames=2, mode="all")


def test_bad_indexes_and_samplers():
    with pytest.raises(ValueError, match="rows"):
        SamplingIndex(np.arange(3), label=np.arange(2))
    with pytest.raises(ValueError, match=">= 0"):
        SamplingIndex(np.arange(2), weight=np.array([1.0, -1.0]))
    with pytest.raises(ValueError, match="weight column"):
        Weighted().draw(np.random.default_rng(0), SamplingIndex.whole(3), 1)


def test_lance_round_trip(tmp_path):
    pytest.importorskip("lance")
    index = SamplingIndex(np.array([0, 2, 2]), box=np.array([[0, 0, 4, 4], [1, 1, 5, 5], [2, 3, 6, 7]]),
                          label=np.array([1, 0, 1]), weight=np.array([0.5, 1.0, 2.0]))  # fmt: skip
    index.write_lance(str(tmp_path / "s.lance"))
    back = SamplingIndex.read_lance(str(tmp_path / "s.lance"))
    for k in ("record", "box", "label", "weight"):
        assert np.array_equal(getattr(back, k), getattr(index, k))
