"""``SeriesPack``: a Series column as one flat file read by byte range."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from stable_datasets.core.schema import Features, Series, Value
from stable_datasets.storage.series_pack import _merge, series_pack
from stable_datasets.tests.loading.test_plan_loader_unified import _make_lance_dataset


@pytest.fixture(autouse=True)
def _index_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("SDS_INDEX_DIR", str(tmp_path / "index"))


def _dataset(tmp_path, arrays, dtype="float32"):
    features = Features({"x": Series(dtype=dtype), "label": Value("int64")})
    rows = [{"x": a, "label": i} for i, a in enumerate(arrays)]
    return _make_lance_dataset(tmp_path, features, rows)


def _arrays(n=6, c=3, dtype=np.float32, lengths=None):
    rng = np.random.default_rng(0)
    lengths = lengths if lengths is not None else [200 + 17 * i for i in range(n)]
    return [rng.standard_normal((t, c)).astype(dtype) for t in lengths]


def test_windows_equal_the_rows_steps(tmp_path):
    arrays = _arrays()
    pack = series_pack(_dataset(tmp_path, arrays), "x")
    rows = np.array([4, 0, 2, 5])
    starts = np.array([10, 0, 100, 90])
    window, stats = pack.read(rows, starts, 64)
    assert window.shape == (4, 64, 3) and window.dtype == torch.float32
    for i, (r, s) in enumerate(zip(rows, starts)):
        np.testing.assert_array_equal(window[i].numpy(), arrays[r][s : s + 64])
    assert stats.bytes_read == 4 * 64 * 3 * 4
    assert stats.row_bytes == sum(arrays[r].nbytes for r in rows)
    assert stats.reads == 4


def test_a_window_past_a_short_rows_end_is_padded(tmp_path):
    arrays = _arrays(lengths=[30, 80, 50])
    pack = series_pack(_dataset(tmp_path, arrays), "x")
    window, _ = pack.read(np.array([0, 1, 2]), np.array([0, 20, 10]), 64, pad_value=-7.0)
    np.testing.assert_array_equal(window[0, :30].numpy(), arrays[0])
    assert (window[0, 30:] == -7.0).all()
    np.testing.assert_array_equal(window[1, :60].numpy(), arrays[1][20:80])
    assert (window[1, 60:] == -7.0).all()
    np.testing.assert_array_equal(window[2, :40].numpy(), arrays[2][10:50])


def test_sparse_boxes_read_only_those_steps_and_leave_the_rest_zero(tmp_path):
    arrays = _arrays(n=3, lengths=[300, 300, 300])
    pack = series_pack(_dataset(tmp_path, arrays), "x")
    rows, starts = np.array([0, 1, 2]), np.array([5, 50, 0])
    boxes = (np.array([0, 0, 1, 2]), np.array([20, 100, 60, 0]), np.array([36, 116, 76, 300]))
    window, stats = pack.read(rows, starts, 128, boxes=boxes)
    expect = torch.zeros(3, 128, 3)
    for s, a, b in zip(*boxes):
        lo, hi = max(a, starts[s]), min(b, starts[s] + 128)
        expect[s, lo - starts[s] : hi - starts[s]] = torch.from_numpy(arrays[rows[s]][lo:hi])
    torch.testing.assert_close(window, expect, rtol=0, atol=0)
    assert stats.bytes_read == (16 + 16 + 16 + 128) * 3 * 4


def test_adjacent_patches_are_one_read(tmp_path):
    pack = series_pack(_dataset(tmp_path, _arrays(n=2, lengths=[256, 256])), "x")
    boxes = (np.zeros(4, np.int64), np.array([0, 16, 32, 100]), np.array([16, 32, 48, 116]))
    _, stats = pack.read(
        np.array([0, 1]), np.array([0, 0]), 128, boxes=(np.r_[boxes[0], 1], np.r_[boxes[1], 0], np.r_[boxes[2], 128])
    )
    assert stats.reads == 3


def test_merge_joins_overlapping_and_touching_ranges_within_a_row_only():
    sample = np.array([0, 0, 0, 1, 1])
    t0 = np.array([30, 0, 10, 0, 5])
    t1 = np.array([40, 10, 20, 5, 9])
    s, a, b = _merge(sample, t0, t1)
    assert (s.tolist(), a.tolist(), b.tolist()) == ([0, 0, 1], [0, 30, 0], [20, 40, 9])


def test_univariate_series_and_integer_dtype(tmp_path):
    rng = np.random.default_rng(1)
    arrays = [rng.integers(-5, 5, size=t).astype(np.int16) for t in (90, 120)]
    pack = series_pack(_dataset(tmp_path, arrays, dtype="int16"), "x")
    window, _ = pack.read(np.array([1, 0]), np.array([30, 10]), 40)
    assert window.dtype == torch.int16 and window.shape == (2, 40)
    np.testing.assert_array_equal(window[0].numpy(), arrays[1][30:70])
    np.testing.assert_array_equal(window[1].numpy(), arrays[0][10:50])


def test_the_pack_is_built_once_and_a_rewritten_store_gets_a_new_one(tmp_path):
    from loguru import logger

    messages = []
    sink = logger.add(messages.append, level="INFO")
    try:
        ds = _dataset(tmp_path, _arrays())
        series_pack(ds, "x")
        assert any("SERIES PACK" in str(m) for m in messages)
        messages.clear()
        series_pack(ds, "x")
        assert not any("SERIES PACK" in str(m) for m in messages)
    finally:
        logger.remove(sink)
    assert len(list((tmp_path / "cache").glob("_series.x.*.bin"))) == 1


def test_rows_of_different_trailing_shapes_are_refused(tmp_path):
    arrays = [np.zeros((50, 3), np.float32), np.zeros((50, 4), np.float32)]
    with pytest.raises(ValueError, match="trailing"):
        series_pack(_dataset(tmp_path, arrays), "x")


def test_pack_pickles_by_path(tmp_path):
    import pickle

    arrays = _arrays()
    pack = series_pack(_dataset(tmp_path, arrays), "x")
    again = pickle.loads(pickle.dumps(pack))
    window, _ = again.read(np.array([3]), np.array([7]), 20)
    np.testing.assert_array_equal(window[0].numpy(), arrays[3][7:27])


class _SharedProbe:
    def __len__(self):
        return 2

    def __getitem__(self, i):
        from stable_datasets.storage.series_pack import handoff_empty

        return handoff_empty((4, 3), torch.float32).is_shared(), handoff_empty(
            (4, 3), torch.float32, share=False
        ).is_shared()


def test_a_batch_is_allocated_in_shared_memory_only_inside_a_worker_and_only_when_asked():
    from stable_datasets.storage.series_pack import handoff_empty

    assert not handoff_empty((4, 3), torch.float32).is_shared()
    loader = torch.utils.data.DataLoader(_SharedProbe(), batch_size=None, num_workers=1)
    assert list(loader) == [[True, False]] * 2
