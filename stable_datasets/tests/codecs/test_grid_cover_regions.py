"""``grid_cover_regions``: the difference-array union equals the sort-and-dedupe union, on every grid it is used for."""

import numpy as np
import pytest

from stable_datasets.codecs.base import _grid_cover_regions_sorted, grid_cover_regions


def _brute_force(shape, unit, boxes, offsets):
    """Cells overlapped by any box of each sample, ascending row-major, by testing every cell of every box."""
    ids = []
    out_off = [0]
    for i in range(len(offsets) - 1):
        cells = -(-shape[i] // unit[i])
        covered = np.zeros(cells, bool)
        for box in boxes[offsets[i] : offsets[i + 1]]:
            nd = len(cells)
            lo, hi = np.clip(box[:nd], 0, shape[i]), np.clip(box[nd:], 0, shape[i])
            if (hi <= lo).any():
                continue
            sl = tuple(slice(int(a // u), int((b - 1) // u) + 1) for a, b, u in zip(lo, hi, unit[i]))
            covered[sl] = True
        ids.append(np.flatnonzero(covered.reshape(-1)))
        out_off.append(out_off[-1] + len(ids[-1]))
    return np.asarray(out_off), (np.concatenate(ids) if ids else np.zeros(0, np.int64))


def _random_case(rng, ndim, n):
    unit = rng.integers(1, 17, (n, ndim))
    shape = rng.integers(1, 200, (n, ndim))
    counts = rng.integers(0, 6, n)
    offsets = np.concatenate(([0], np.cumsum(counts)))
    m = int(offsets[-1])
    lo = rng.integers(-20, 220, (m, ndim))
    hi = lo + rng.integers(-5, 120, (m, ndim))
    return shape, unit, np.concatenate([lo, hi], 1), offsets


@pytest.mark.parametrize("ndim", [1, 2, 3])
def test_difference_array_union_matches_brute_force_and_the_sorted_union(ndim):
    rng = np.random.default_rng(ndim)
    for _ in range(25):
        shape, unit, boxes, offsets = _random_case(rng, ndim, int(rng.integers(1, 9)))
        got = grid_cover_regions(shape, unit, boxes, offsets)
        want_off, want_ids = _brute_force(shape, unit, boxes, offsets)
        np.testing.assert_array_equal(got.offsets, want_off)
        np.testing.assert_array_equal(got.ids, want_ids)
        sorted_union = _grid_cover_regions_sorted(shape, np.broadcast_to(unit, shape.shape), boxes, offsets)
        np.testing.assert_array_equal(got.offsets, sorted_union.offsets)
        np.testing.assert_array_equal(got.ids, sorted_union.ids)


def test_no_boxes_and_all_empty_boxes_cover_nothing():
    shape, unit = np.array([[64, 64], [32, 32]]), np.array([[16, 16], [8, 8]])
    for boxes, offsets in (
        (np.zeros((0, 4), np.int64), [0, 0, 0]),
        (np.array([[5, 5, 5, 40], [-9, -9, 0, 0]]), [0, 1, 2]),
    ):
        got = grid_cover_regions(shape, unit, boxes, np.asarray(offsets))
        assert got.ids.size == 0 and got.offsets.tolist() == [0, 0, 0]


def test_a_huge_grid_with_tiny_footprints_takes_the_sorted_path_and_agrees(monkeypatch):
    from stable_datasets.codecs import base

    calls = []
    real = base._grid_cover_regions_sorted
    monkeypatch.setattr(base, "_grid_cover_regions_sorted", lambda *a: calls.append(1) or real(*a))
    shape = np.array([[200_000, 200_000], [200_000, 150_000]])
    unit = np.array([[16, 16], [16, 16]])
    boxes = np.array(
        [[10, 10, 40, 50], [100_000, 90_000, 100_020, 90_030], [0, 0, 16, 16], [199_990, 149_990, 200_000, 150_000]]
    )
    offsets = np.array([0, 2, 4])
    got = grid_cover_regions(shape, unit, boxes, offsets)
    assert calls == [1]
    want = real(shape, unit, boxes, offsets)
    np.testing.assert_array_equal(got.offsets, want.offsets)
    np.testing.assert_array_equal(got.ids, want.ids)


def test_shape_and_box_validation():
    with pytest.raises(ValueError, match="does not match"):
        grid_cover_regions(np.array([[8, 8]]), np.array([[2, 2]]), np.array([[0, 0, 1, 1]]), np.array([0, 1, 2]))
    with pytest.raises(ValueError, match="boxes must be"):
        grid_cover_regions(np.array([[8, 8]]), np.array([[2, 2]]), np.array([[0, 0, 1]]), np.array([0, 1]))
