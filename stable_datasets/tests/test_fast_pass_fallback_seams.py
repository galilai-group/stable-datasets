"""Seams between the JPEG header fast pass / quarantine and the ``jpeg_restart`` C helper.

``ImagePrep`` needs the helper to re-code or encode a frame. On a clean node without it, a frame that is already
restart-coded still passes through, and anything else raises ``HelperUnavailableError`` (even under
``on_error="skip"`` / ``"quarantine"``, which must not mistake a missing helper for corrupt data).
"""

from __future__ import annotations

import io
import json
from unittest import mock

import numpy as np
import pytest
from PIL import Image as PILImage

from stable_datasets import load_dataset
from stable_datasets.codecs import ImagePrep, image_prep_stats, jpeg_header, jpeg_restart, reset_image_prep_stats
from stable_datasets.core import _native
from stable_datasets.core._native import HelperUnavailableError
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


@pytest.fixture
def no_helper(monkeypatch, tmp_path):
    """Call it to turn this process into a clean node: no ``cc``, no prebuilt or cached ``jpeg_restart`` helper."""

    def activate():
        empty = tmp_path / "empty-bin"
        empty.mkdir(exist_ok=True)
        cache = str(tmp_path / "native-cache")
        monkeypatch.setenv("PATH", str(empty))
        monkeypatch.setenv("SDS_NATIVE_CACHE", cache)
        monkeypatch.delenv("NATIVE_CFLAGS", raising=False)
        monkeypatch.setattr(_native, "prebuilt", lambda *a, **k: None)
        monkeypatch.setattr(_native, "cache_dirs", lambda: [cache])
        monkeypatch.setattr(jpeg_restart, "_restart_lib", None)
        monkeypatch.setattr(jpeg_restart, "_restart_err", None)

    return activate


def _no_open():
    def boom(*args, **kwargs):
        raise AssertionError("the fast pass must not open the image with Pillow")

    return mock.patch.object(PILImage, "open", boom)


def test_passthrough_and_lossless_recode_never_decode():
    coded, plain = restart_coded(1), baseline(2)
    with _no_open():
        assert ImagePrep(max_side=64)(coded) == coded
        out = ImagePrep(max_side=64)(plain)
    header = jpeg_header(out)
    assert header.plain_rgb and header.restart_interval == 1
    assert image_prep_stats() == {"passthrough": 1, "recode": 1, "decoded": 0}
    np.testing.assert_array_equal(decode(out), decode(plain))


def test_exif_rotated_image_is_decoded_rotated_and_encoded_with_restart_markers():
    data = rotated(orientation=6, size=(48, 32))
    out = ImagePrep(max_side=64, restart_interval=2)(data)
    header = jpeg_header(out)
    assert (header.width, header.height) == (32, 48)
    assert header.orientation is None and header.restart_interval == 2 and header.plain_rgb
    assert image_prep_stats() == {"passthrough": 0, "recode": 0, "decoded": 1}
    want = np.asarray(PILImage.open(io.BytesIO(data)).transpose(PILImage.Transpose.ROTATE_270).convert("RGB"))
    assert decode(out).shape == want.shape
    assert np.abs(decode(out).astype(int) - want.astype(int)).mean() < 40  # lossy, but upright


@pytest.mark.parametrize("make", [progressive, cmyk], ids=["progressive", "cmyk"])
def test_frames_that_need_a_decode_get_restart_markers(make):
    out = ImagePrep(max_side=64)(make())
    header = jpeg_header(out)
    assert header.plain_rgb and header.restart_interval == 1 and header.components == 3
    assert image_prep_stats()["decoded"] == 1


def test_truncated_image_is_rejected_not_passed_through():
    with pytest.raises(OSError):
        ImagePrep(max_side=64)(restart_coded()[:-30])
    assert image_prep_stats()["passthrough"] == 0


def test_a_failing_recode_raises_instead_of_silently_re_encoding_lossily(monkeypatch):
    def cannot(*args, **kwargs):
        raise OSError("no C helper")

    monkeypatch.setattr(jpeg_restart, "to_restart", cannot)
    with pytest.raises(OSError, match="no C helper"):
        ImagePrep(max_side=64)(baseline(4))
    assert image_prep_stats() == {"passthrough": 0, "recode": 0, "decoded": 0}
    assert not active_fallbacks()


def test_materialize_quarantine_works(kw, monkeypatch, tmp_path):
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
    assert not [k for k in active_fallbacks() if k.startswith("native:jpeg_restart")]


def test_without_the_helper_passthrough_still_works_and_anything_else_raises_with_the_install_hint(no_helper):
    coded, plain, odd = restart_coded(1), baseline(2), rotated(orientation=6, size=(48, 32))
    no_helper()
    with _no_open():
        assert ImagePrep(max_side=64)(coded) == coded
    assert image_prep_stats() == {"passthrough": 1, "recode": 0, "decoded": 0}
    for data in (plain, odd, progressive()):
        with pytest.raises(OSError, match="install a C compiler"):
            ImagePrep(max_side=64)(data)


@pytest.mark.parametrize("on_error", ["skip", "quarantine"])
def test_a_missing_helper_stops_materialize_instead_of_dropping_every_image(
    on_error, kw, monkeypatch, tmp_path, no_helper
):
    monkeypatch.setattr(Scrape, "items", [baseline(i) for i in range(4)])
    canonical = load_dataset(Scrape, split="train", **kw).download()
    no_helper()
    with pytest.raises(HelperUnavailableError, match="install a C compiler"):
        canonical.materialize(tmp_path / "q", max_side=16, on_error=on_error)
