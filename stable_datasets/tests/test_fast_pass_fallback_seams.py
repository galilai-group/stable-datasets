"""Seams between the JPEG header fast pass / quarantine (H.3) and the zero-compile Pillow paths (H.2).

Each case runs on the normal path (C helpers when they build) and on a clean node with no compiler and no ``jpegtran``,
where ``ImagePrep`` passes through, re-codes with numba, encodes with Pillow's restart-marker support and warns once.
"""

from __future__ import annotations

import io
import json
from unittest import mock

import numpy as np
import pytest
from PIL import Image as PILImage

from stable_datasets import PerformanceWarning, load_dataset
from stable_datasets.codecs import ImagePrep, image_prep_stats, jpeg_header, jpeg_restart, reset_image_prep_stats
from stable_datasets.core import _native
from stable_datasets.core.fallbacks import active_fallbacks
from stable_datasets.core.quarantine import QUARANTINE_FILE
from stable_datasets.tests.test_quarantine_fast_pass import (
    Scrape,
    baseline,
    cmyk,
    decode,
    progressive,
    restart_coded,
    rotated,
)


@pytest.fixture(autouse=True)
def _fresh_stats():
    reset_image_prep_stats()


@pytest.fixture
def kw(tmp_path):
    return {"processed_cache_dir": str(tmp_path / "processed"), "download_dir": str(tmp_path / "downloads")}


@pytest.fixture(params=["c-helper", "pillow-fallback"])
def path(request, monkeypatch, tmp_path):
    """``"c-helper"``: the build as it is here. ``"pillow-fallback"``: no ``cc``, no ``jpegtran``, no cached helper."""
    if request.param == "pillow-fallback":
        pytest.importorskip("numba")
        empty = tmp_path / "empty-bin"
        empty.mkdir()
        cache = str(tmp_path / "native-cache")
        monkeypatch.setenv("PATH", str(empty))
        monkeypatch.setenv("SDS_NATIVE_CACHE", cache)
        monkeypatch.delenv("NATIVE_CFLAGS", raising=False)
        monkeypatch.setattr(_native, "prebuilt", lambda *a, **k: None)
        monkeypatch.setattr(_native, "cache_dirs", lambda: [cache])
        monkeypatch.setattr(jpeg_restart, "_restart_lib", None)
        monkeypatch.setattr(jpeg_restart, "_restart_err", None)
    return request.param


def _no_open():
    def boom(*args, **kwargs):
        raise AssertionError("the fast pass must not open the image with Pillow")

    return mock.patch.object(PILImage, "open", boom)


def test_passthrough_and_lossless_recode_never_decode_on_either_path(path):
    coded, plain = restart_coded(1), baseline(2)
    with _no_open():
        assert ImagePrep(max_side=64)(coded) == coded
        out = ImagePrep(max_side=64)(plain)
    header = jpeg_header(out)
    assert header.plain_rgb and header.restart_interval == 1
    assert image_prep_stats() == {"passthrough": 1, "recode": 1, "decoded": 0}
    np.testing.assert_array_equal(decode(out), decode(plain))


def test_exif_rotated_image_is_decoded_rotated_and_encoded_with_restart_markers(path):
    data = rotated(orientation=6, size=(48, 32))
    prep = ImagePrep(max_side=64, restart_interval=2)
    if path == "pillow-fallback":
        with pytest.warns(PerformanceWarning):
            out = prep(data)
    else:
        out = prep(data)
    header = jpeg_header(out)
    assert (header.width, header.height) == (32, 48)
    assert header.orientation is None and header.restart_interval == 2 and header.plain_rgb
    assert image_prep_stats() == {"passthrough": 0, "recode": 0, "decoded": 1}
    want = np.asarray(PILImage.open(io.BytesIO(data)).transpose(PILImage.Transpose.ROTATE_270).convert("RGB"))
    assert decode(out).shape == want.shape
    assert np.abs(decode(out).astype(int) - want.astype(int)).mean() < 40  # lossy, but upright


@pytest.mark.parametrize("make", [progressive, cmyk], ids=["progressive", "cmyk"])
def test_frames_that_need_a_decode_get_restart_markers_on_either_path(path, make):
    out = ImagePrep(max_side=64)(make())
    header = jpeg_header(out)
    assert header.plain_rgb and header.restart_interval == 1 and header.components == 3
    assert image_prep_stats()["decoded"] == 1


def test_truncated_image_is_rejected_not_passed_through_on_either_path(path):
    with pytest.raises(OSError):
        ImagePrep(max_side=64)(restart_coded()[:-30])
    assert image_prep_stats()["passthrough"] == 0


def test_header_pass_falls_back_to_a_decode_when_nothing_can_recode_losslessly(monkeypatch):
    plain = baseline(4)

    def cannot(*args, **kwargs):
        raise OSError("no C helper, numba or jpegtran")

    monkeypatch.setattr(jpeg_restart, "to_restart", cannot)
    with pytest.warns(PerformanceWarning, match="lossy"):
        out = ImagePrep(max_side=64)(plain)
    assert jpeg_header(out).plain_rgb and jpeg_header(out).restart_interval == 1
    assert image_prep_stats() == {"passthrough": 0, "recode": 0, "decoded": 1}
    assert "imageprep:lossy-recode" in active_fallbacks()
    assert np.abs(decode(out).astype(int) - decode(plain).astype(int)).mean() < 40


def test_materialize_quarantine_works_on_either_path(path, kw, monkeypatch, tmp_path):
    items = [restart_coded(0), baseline(1), b"junk", progressive(3), baseline(4)[:-60], rotated(5)]
    monkeypatch.setattr(Scrape, "items", items)
    canonical = load_dataset(Scrape, split="train", **kw).download()
    reset_image_prep_stats()
    ds = canonical.materialize(tmp_path / "q", max_side=64, on_error="quarantine")
    assert len(ds) == 4
    entries = [json.loads(line) for line in (tmp_path / "q" / QUARANTINE_FILE).read_text().splitlines()]
    assert [e["row"] for e in entries] == [2, 4] and {e["category"] for e in entries} == {"permanent"}
    assert image_prep_stats() == {"passthrough": 1, "recode": 1, "decoded": 2}
    assert ds.quarantine_report().total == 2
    for i in range(len(ds)):
        stored = ds._backend.take(np.array([i])).rows()[0]["image"]
        assert jpeg_header(stored).plain_rgb and jpeg_header(stored).restart_interval == 1
    if path == "pillow-fallback":
        assert {"native:jpeg_restart:encode", "native:jpeg_restart:recode"} <= set(active_fallbacks())
    else:
        assert not [k for k in active_fallbacks() if k.startswith("native:jpeg_restart")]
