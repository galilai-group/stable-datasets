"""VideoStorage profiles: baseline and high, explicit keyint and crf, and H.264 GOP cover."""

from __future__ import annotations

import numpy as np
import pytest

from stable_datasets.codecs.video import H264, VideoPrep
from stable_datasets.loading.plan import RegionBoxes
from stable_datasets.storage import Storage
from stable_datasets.storage.video import PROFILE_DEFAULTS, VideoStorage, resolve_profile


def test_profiles_fill_the_unset_fields():
    baseline = VideoStorage()
    high = VideoStorage(profile="high")
    assert baseline.profile == "baseline" and baseline.keyint == 16 and baseline.crf == 23
    assert baseline.slice_index and baseline.resolved()["b_frames"] == 0
    assert high.profile == "high" and high.keyint == 32 and high.crf == 23
    assert not high.slice_index and high.resolved()["b_frames"] == 3
    assert set(PROFILE_DEFAULTS) == {"baseline", "high"}


def test_explicit_keyint_and_crf_override_the_profile():
    storage = VideoStorage(profile="high", keyint=16, crf=28)
    assert storage.keyint == 16 and storage.crf == 28 and storage.profile == "high"
    assert storage.resolved()["overrides"] == {"keyint": 16, "crf": 28}
    assert resolve_profile("baseline", keyint=8) == {"profile": "baseline", "keyint": 8, "crf": 23}
    assert VideoStorage(codec="jpeg").restart_interval == 1
    assert VideoStorage(codec="jpeg", restart_interval=4).restart_interval == 4


def test_aliases_and_rejects():
    assert Storage.coerce("baseline") == VideoStorage(profile="baseline")
    assert Storage.coerce("high") == VideoStorage(profile="high")
    assert Storage.coerce("mp4") == VideoStorage()
    assert Storage.coerce("jpeg") == VideoStorage(codec="jpeg")
    with pytest.raises(ValueError, match="profile"):
        VideoStorage(profile="fast")
    with pytest.raises(ValueError, match="short_edge_px"):
        VideoStorage(short_edge_px=0)
    assert VideoPrep(profile="high", keyint=8).keyint == 8
    assert "profile=high" in VideoStorage(profile="high", fps=7.5, short_edge_px=96).describe()
    assert "short_edge_px=96" in VideoStorage(fps=7.5, short_edge_px=96).describe()


def test_h264_cover_closes_over_the_gop_and_sparse_frames():
    meta = {
        "T": np.array([23]),
        "h": np.array([8]),
        "w": np.array([8]),
        "transposed": np.array([False]),
        "first": np.array([100]),
        "keyint": np.array([4]),
    }
    for box, want in [
        ((9, 0, 0, 10, 8, 8), [8, 9]),
        ((0, 0, 0, 23, 8, 8), list(range(23))),
        ((3, 0, 0, 5, 8, 8), [0, 1, 2, 3, 4]),
    ]:
        units = H264.cover(meta, np.array([0]), np.array([box]))
        assert units.ids.tolist() == want
    frames = np.array([[3, 0, 0, 4, 8, 8], [17, 0, 0, 18, 8, 8], [18, 0, 0, 19, 8, 8]])
    units = H264.cover(meta, np.array([0]), RegionBoxes(frames, np.array([0, 3])))
    assert units.ids.tolist() == [0, 1, 2, 3, 16, 17, 18]
    ragged = np.arange(1, 24)
    start, size = H264.unit_ranges(meta, ragged, np.array([0, 23]), np.array([0]), units)
    assert start.tolist() == [100 + int(ragged[:k].sum()) for k in units.ids]
    assert size.tolist() == ragged[units.ids].tolist()
