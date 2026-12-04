"""Production hardening H.3: the JPEG header-only fast pass, and ``on_error`` / ``quarantine.jsonl`` for builds and
``materialize`` (classification, the sidecar, ``quarantine_report``, ``retry_quarantined``, ``max_corrupt_ratio``)."""

from __future__ import annotations

import errno
import io
import json
from pathlib import Path
from typing import ClassVar
from unittest import mock

import numpy as np
import pytest
import requests
from PIL import Image as PILImage

from stable_datasets import (
    BaseDatasetBuilder,
    ClassLabel,
    DatasetInfo,
    Features,
    Image,
    Version,
    Video,
    load_dataset,
)
from stable_datasets.codecs import ImagePrep, image_prep_stats, jpeg_header, reset_image_prep_stats
from stable_datasets.core import quarantine as quarantine_module
from stable_datasets.core.quarantine import QUARANTINE_FILE, CorruptRatioExceeded, ErrorPolicy, classify
from stable_datasets.core.splits import SplitGenerator
from stable_datasets.storage import RowStorage


# -- fixtures: JPEGs of every kind the header pass has to tell apart ---------------------------------------------------


def _pixels(size=(32, 32), seed=0) -> np.ndarray:
    return (np.random.RandomState(seed).rand(size[1], size[0], 3) * 255).astype(np.uint8)


def _save(img: PILImage.Image, **kwargs) -> bytes:
    out = io.BytesIO()
    img.save(out, "JPEG", **kwargs)
    return out.getvalue()


def baseline(seed=0, size=(32, 32)) -> bytes:
    return _save(PILImage.fromarray(_pixels(size, seed)), quality=92)


def restart_coded(seed=0, size=(32, 32)) -> bytes:
    return ImagePrep(restart_interval=1).recode(baseline(seed, size))


def progressive(seed=0) -> bytes:
    return _save(PILImage.fromarray(_pixels(seed=seed)), quality=92, progressive=True)


def cmyk(seed=0) -> bytes:
    return _save(PILImage.fromarray(_pixels(seed=seed)).convert("CMYK"), quality=92)


def grayscale(seed=0) -> bytes:
    return _save(PILImage.fromarray(_pixels(seed=seed)).convert("L"), quality=92)


def rotated(seed=0, orientation=6, size=(48, 32)) -> bytes:
    exif = PILImage.Exif()
    exif[0x0112] = orientation
    return _save(PILImage.fromarray(_pixels(size, seed)), quality=92, exif=exif)


def decode(data: bytes) -> np.ndarray:
    return np.asarray(PILImage.open(io.BytesIO(data)).convert("RGB"))


@pytest.fixture(autouse=True)
def _fresh_stats():
    reset_image_prep_stats()


@pytest.fixture
def no_decode(monkeypatch):
    """Any attempt to open (decode) an image fails the test."""

    def boom(*args, **kwargs):
        raise AssertionError("the fast pass must not open the image with Pillow")

    monkeypatch.setattr(PILImage, "open", boom)


# -- header inspection ----------------------------------------------------------------------------------------------


def test_header_reads_a_baseline_rgb_jpeg():
    header = jpeg_header(baseline(size=(48, 32)))
    assert (header.width, header.height, header.components, header.precision) == (48, 32, 3, 8)
    assert header.baseline and header.upright and header.complete and header.plain_rgb
    assert header.restart_interval == 0 and header.orientation is None


def test_header_sees_restart_interval_exif_orientation_and_kind():
    assert jpeg_header(restart_coded()).restart_interval == 1
    assert jpeg_header(rotated(orientation=6)).orientation == 6 and not jpeg_header(rotated()).plain_rgb
    assert jpeg_header(rotated(orientation=1)).plain_rgb
    assert not jpeg_header(progressive()).baseline and not jpeg_header(progressive()).plain_rgb
    assert jpeg_header(cmyk()).components == 4 and not jpeg_header(cmyk()).plain_rgb
    assert jpeg_header(grayscale()).components == 1 and not jpeg_header(grayscale()).plain_rgb


def test_header_of_non_jpeg_and_truncated_data():
    png = io.BytesIO()
    PILImage.fromarray(_pixels()).save(png, "PNG")
    assert jpeg_header(png.getvalue()) is None and jpeg_header(b"") is None and jpeg_header(b"\xff\xd8") is None
    cut = baseline()[:-40]
    header = jpeg_header(cut)
    assert header is not None and not header.complete and not header.plain_rgb


# -- the fast pass ----------------------------------------------------------------------------------------------


def test_restart_coded_baseline_rgb_passes_through_with_zero_decode(no_decode):
    data = restart_coded()
    assert ImagePrep(max_side=64)(data) == data
    assert ImagePrep()(data) == data
    assert image_prep_stats() == {"passthrough": 2, "recode": 0, "decoded": 0}


def test_baseline_without_restarts_is_recoded_losslessly_without_decoding(no_decode):
    data = baseline()
    out = ImagePrep(max_side=64)(data)
    assert out != data and jpeg_header(out).restart_interval == 1 and jpeg_header(out).plain_rgb
    assert image_prep_stats() == {"passthrough": 0, "recode": 1, "decoded": 0}


def test_recoded_pixels_are_identical_to_the_source():
    data = baseline(seed=3)
    np.testing.assert_array_equal(decode(ImagePrep(max_side=64)(data)), decode(data))


def test_another_restart_interval_is_not_a_passthrough():
    out = ImagePrep(restart_interval=2)(restart_coded())
    assert jpeg_header(out).restart_interval == 2
    assert image_prep_stats()["passthrough"] == 0


@pytest.mark.parametrize(
    "make, prep",
    [
        pytest.param(progressive, ImagePrep(max_side=64), id="progressive"),
        pytest.param(cmyk, ImagePrep(max_side=64), id="cmyk"),
        pytest.param(grayscale, ImagePrep(max_side=64), id="grayscale"),
        pytest.param(restart_coded, ImagePrep(max_side=16), id="oversized"),
        pytest.param(rotated, ImagePrep(max_side=64), id="exif-rotated"),
        pytest.param(restart_coded, ImagePrep(max_side=64, quality=80), id="quality-set"),
    ],
)
def test_everything_else_is_decoded_and_reencoded(make, prep):
    data = make()
    with mock.patch.object(PILImage, "open", wraps=PILImage.open) as opened:
        out = prep(data)
    assert opened.called, "these images must be decoded"
    assert out != data
    assert image_prep_stats() == {"passthrough": 0, "recode": 0, "decoded": 1}
    header = jpeg_header(out)
    assert header.plain_rgb and header.restart_interval == prep.restart_interval


def test_exif_rotation_is_applied_to_the_pixels():
    out = ImagePrep(max_side=64)(rotated(orientation=6, size=(48, 32)))
    header = jpeg_header(out)
    assert (header.width, header.height) == (32, 48) and header.orientation is None


def test_oversized_is_resized_into_the_box_and_cmyk_becomes_rgb():
    header = jpeg_header(ImagePrep(max_side=16)(restart_coded()))
    assert max(header.width, header.height) == 16
    assert jpeg_header(ImagePrep(max_side=64)(cmyk())).components == 3


def test_a_truncated_jpeg_never_passes_through():
    cut = restart_coded()[:-30]
    with pytest.raises(OSError):
        ImagePrep(max_side=64)(cut)
    assert image_prep_stats()["passthrough"] == 0


# -- classification ---------------------------------------------------------------------------------------------


def _http(status):
    response = requests.Response()
    response.status_code = status
    return requests.HTTPError(f"{status}", response=response)


@pytest.mark.parametrize(
    "error, expected",
    [
        (_http(429), "retryable"),
        (_http(503), "retryable"),
        (_http(404), "permanent"),
        (requests.ConnectionError("reset"), "retryable"),
        (requests.Timeout("slow"), "retryable"),
        (TimeoutError("t"), "retryable"),
        (ConnectionResetError("peer"), "retryable"),
        (OSError(errno.ESTALE, "stale file handle"), "retryable"),
        (OSError(errno.ENOENT, "missing"), "permanent"),
        (FileNotFoundError("nope"), "permanent"),
        (ValueError("truncated JPEG"), "permanent"),
        (PILImage.UnidentifiedImageError("cannot identify"), "permanent"),
        (KeyError("schema"), "permanent"),
    ],
)
def test_classify(error, expected):
    assert classify(error) == expected


def test_classify_looks_through_the_cause_chain():
    try:
        try:
            raise requests.Timeout("slow")
        except requests.Timeout as inner:
            raise RuntimeError("fetching failed") from inner
    except RuntimeError as outer:
        assert classify(outer) == "retryable"


def test_policy_arguments_are_validated():
    with pytest.raises(ValueError, match="on_error"):
        ErrorPolicy("explode")
    with pytest.raises(ValueError, match="max_corrupt_ratio needs"):
        ErrorPolicy("raise", 0.1)
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        ErrorPolicy("skip", 1.5)


# -- a builder with items that fail -------------------------------------------------------------------------------------


def flaky(data: bytes, error: Exception, *, fails: int = 1, url: str = "https://host/img.jpg"):
    """An image value fetched on demand: it raises ``error`` ``fails`` times, then returns ``data``."""
    state = {"left": fails}

    def fetch():
        if state["left"] > 0:
            state["left"] -= 1
            raise error
        return data

    fetch.source = url
    return fetch


class Scrape(BaseDatasetBuilder):
    VERSION = Version("0.0.0")
    SOURCE: ClassVar[dict] = {"homepage": "https://example.com", "citation": "TBD", "assets": {}}
    items: ClassVar[list] = []

    def _info(self):
        return DatasetInfo(features=Features({"image": Image(), "label": ClassLabel(names=["a", "b"])}))

    def _split_generators(self):
        return [SplitGenerator("train", {})]

    def _iter_examples(self):
        for i, value in enumerate(type(self).items):
            yield f"item-{i}", {"image": value, "label": i % 2}


@pytest.fixture
def kw(tmp_path):
    return {"processed_cache_dir": str(tmp_path / "processed"), "download_dir": str(tmp_path / "downloads")}


@pytest.fixture
def small_sample(monkeypatch):
    monkeypatch.setattr(quarantine_module, "MIN_SAMPLES", 8)


def _mixed(monkeypatch):
    """4 good images, 1 corrupt, 1 truncated, 1 transient fetch error that works on a retry, 1 HTTP 404."""
    items = [
        baseline(0),
        restart_coded(1),
        b"this is not an image",
        baseline(2),
        baseline(3)[:-50],
        flaky(baseline(4), requests.ConnectionError("connection reset by peer")),
        baseline(5),
        flaky(baseline(6), _http(404), fails=99),
    ]
    monkeypatch.setattr(Scrape, "items", items)
    return items


def _sidecar(ds) -> list[dict]:
    path = ds._cache_dir / QUARANTINE_FILE
    return [json.loads(line) for line in path.read_text().splitlines()]


# -- builds: raise / skip / quarantine ---------------------------------------------------------------------------------


def test_build_raise_is_the_default_and_aborts_on_a_transient_error(kw, monkeypatch):
    _mixed(monkeypatch)
    with pytest.raises(requests.ConnectionError):
        load_dataset(Scrape, split="train", **kw).download()


def test_build_skip_drops_the_bad_items_and_writes_no_sidecar(kw, monkeypatch):
    _mixed(monkeypatch)
    ds = load_dataset(Scrape, split="train", on_error="skip", **kw)
    assert len(ds) == 4 and not (ds._cache_dir / QUARANTINE_FILE).exists()
    assert ds.quarantine_report().total == 0 and ds.quarantine_report().path is None


def test_build_quarantine_writes_the_sidecar(kw, monkeypatch):
    _mixed(monkeypatch)
    ds = load_dataset(Scrape, split="train", on_error="quarantine", **kw)
    assert len(ds) == 4
    assert [row["label"] for row in (ds[i] for i in range(len(ds)))] == [0, 1, 1, 0]
    entries = _sidecar(ds)
    assert [e["row"] for e in entries] == [2, 4, 5, 7]
    assert [e["key"] for e in entries] == ["item-2", "item-4", "item-5", "item-7"]
    assert [e["category"] for e in entries] == ["permanent", "permanent", "retryable", "permanent"]
    assert [e["error"] for e in entries] == ["UnidentifiedImageError", "ValueError", "ConnectionError", "HTTPError"]
    assert "truncated" in entries[1]["message"]
    for e in entries:
        assert e["column"] == "image" and e["stage"] == "build" and e["attempts"] == 1
        assert e["time"].endswith("+00:00") and e["example"] == {"label": e["row"] % 2}
    assert entries[2]["source"] == entries[3]["source"] == "https://host/img.jpg" and entries[0]["source"] is None


def test_build_quarantine_report(kw, monkeypatch):
    _mixed(monkeypatch)
    ds = load_dataset(Scrape, split="train", on_error="quarantine", **kw)
    report = ds.quarantine_report()
    assert (report.total, report.retryable, report.permanent) == (4, 1, 3)
    assert dict(report.reasons) == {"UnidentifiedImageError": 1, "ValueError": 1, "ConnectionError": 1, "HTTPError": 1}
    assert report.path == ds._cache_dir / QUARANTINE_FILE and "4 items (1 retryable, 3 permanent)" in str(report)
    assert ds.quarantine_report(top=2).reasons == report.reasons[:2]


def test_a_clean_build_with_quarantine_writes_no_sidecar(kw, monkeypatch):
    monkeypatch.setattr(Scrape, "items", [baseline(i) for i in range(5)])
    ds = load_dataset(Scrape, split="train", on_error="quarantine", **kw)
    assert len(ds) == 5 and ds.quarantine_report().total == 0


def test_only_the_stored_bytes_of_a_good_item_are_unchanged(kw, monkeypatch):
    items = [baseline(0), b"junk", restart_coded(1)]
    monkeypatch.setattr(Scrape, "items", items)
    ds = load_dataset(Scrape, split="train", on_error="skip", storage=RowStorage(), **kw)
    assert ds._backend.take(np.array([0, 1])).rows()[0]["image"] == items[0]
    assert ds._backend.take(np.array([0, 1])).rows()[1]["image"] == items[2]


def test_other_columns_of_a_failed_item_are_kept_for_the_retry(kw, monkeypatch):
    monkeypatch.setattr(Scrape, "items", [baseline(0), b"junk"])
    ds = load_dataset(Scrape, split="train", on_error="quarantine", **kw)
    assert _sidecar(ds)[0]["example"] == {"label": 1}


# -- materialize --------------------------------------------------------------------------------------------------------


def _canonical_with_a_stored_bad_image(kw, monkeypatch):
    """A canonical dataset (no screening, it is lossless) that holds good images and two bad ones."""
    monkeypatch.setattr(Scrape, "items", [baseline(0), restart_coded(1), b"junk", baseline(3), baseline(4)[:-60]])
    return load_dataset(Scrape, split="train", **kw).download()


def test_materialize_raise_aborts_on_a_corrupt_image(kw, monkeypatch, tmp_path):
    canonical = _canonical_with_a_stored_bad_image(kw, monkeypatch)
    with pytest.raises(Exception, match="cannot identify|image file is truncated"):
        canonical.materialize(tmp_path / "m", max_side=16)
    assert not (tmp_path / "m").exists() and not (tmp_path / "m.tmp").exists()


def test_materialize_skip_and_quarantine(kw, monkeypatch, tmp_path):
    canonical = _canonical_with_a_stored_bad_image(kw, monkeypatch)
    skipped = canonical.materialize(tmp_path / "skip", max_side=16, on_error="skip")
    assert len(skipped) == 3 and not (tmp_path / "skip" / QUARANTINE_FILE).exists()
    ds = canonical.materialize(tmp_path / "quarantine", max_side=16, on_error="quarantine")
    assert len(ds) == 3 and ds._cache_dir == tmp_path / "quarantine"
    assert (tmp_path / "quarantine" / "materialize.json").exists()
    entries = _sidecar(ds)
    assert [e["row"] for e in entries] == [2, 4] and all(e["stage"] == "materialize" for e in entries)
    assert {e["category"] for e in entries} == {"permanent"} and entries[0]["key"] == 2
    assert ds.quarantine_report().total == 2
    assert [ds[i]["label"] for i in range(3)] == [0, 1, 1]


def test_materialize_quarantine_through_load_dataset_streams(kw, monkeypatch, tmp_path):
    monkeypatch.setattr(Scrape, "items", [baseline(0), b"junk", baseline(2)])
    ds = load_dataset(
        Scrape, split="train", materialize={"max_side": 16}, on_error="quarantine", path=tmp_path / "m", **kw
    )
    assert len(ds) == 2 and [e["row"] for e in _sidecar(ds)] == [1]


def test_materialize_counts_fast_pass_hits(kw, monkeypatch, tmp_path):
    items = [restart_coded(i) for i in range(4)] + [baseline(4), progressive(5), rotated(6)]
    monkeypatch.setattr(Scrape, "items", items)
    canonical = load_dataset(Scrape, split="train", **kw).download()
    reset_image_prep_stats()
    ds = canonical.materialize(tmp_path / "m", max_side=64)
    assert image_prep_stats() == {"passthrough": 4, "recode": 1, "decoded": 2}
    assert ds._backend.take(np.array([0])).rows()[0]["image"] == items[0]


def test_materialize_transient_error_is_retryable(kw, monkeypatch, tmp_path):
    canonical = _canonical_with_a_stored_bad_image(kw, monkeypatch)
    real = ImagePrep.__call__
    seen = {"n": 0}

    def sometimes(self, raw):
        seen["n"] += 1
        if seen["n"] == 2:
            raise ConnectionResetError("storage backend dropped the connection")
        return real(self, raw)

    monkeypatch.setattr(ImagePrep, "__call__", sometimes)
    ds = canonical.materialize(tmp_path / "m", max_side=16, on_error="quarantine")
    categories = {e["row"]: e["category"] for e in _sidecar(ds)}
    assert categories == {1: "retryable", 2: "permanent", 4: "permanent"}


def test_video_stores_reject_on_error(kw, tmp_path):
    from stable_datasets.core.materialize import materialize_split

    with pytest.raises(ValueError, match="video store"):
        materialize_split(
            features=Features({"video": Video()}),
            info=None,
            source_id="x",
            rows=None,
            opts={"keyint": 4},
            target=tmp_path / "v",
            overwrite=False,
            workers=1,
            previous=None,
            canonical=lambda: None,
            stream=None,
            default_dir=tmp_path / "d",
            on_error="skip",
        )


# -- max_corrupt_ratio --------------------------------------------------------------------------------------------------


def test_max_corrupt_ratio_stops_a_build_without_a_half_built_cache(kw, monkeypatch, small_sample):
    monkeypatch.setattr(Scrape, "items", [baseline(i % 3) if i % 2 else b"junk" for i in range(40)])
    with pytest.raises(CorruptRatioExceeded, match="max_corrupt_ratio=10.0%"):
        load_dataset(Scrape, split="train", on_error="quarantine", max_corrupt_ratio=0.1, **kw).download()
    cache = next(p for p in Path(kw["processed_cache_dir"]).iterdir() if p.is_dir())
    assert not (cache / "_metadata.json").exists()
    lines = (cache / QUARANTINE_FILE).read_text().splitlines()
    assert len(lines) <= 12, "the build stops right after the minimum sample count, not at the end"


def test_a_later_clean_build_replaces_the_stale_sidecar(kw, monkeypatch, small_sample):
    monkeypatch.setattr(Scrape, "items", [b"junk"] * 20)
    with pytest.raises(CorruptRatioExceeded):
        load_dataset(Scrape, split="train", on_error="quarantine", max_corrupt_ratio=0.1, **kw).download()
    monkeypatch.setattr(Scrape, "items", [baseline(i) for i in range(6)])
    ds = load_dataset(Scrape, split="train", on_error="quarantine", max_corrupt_ratio=0.1, **kw)
    assert len(ds) == 6 and ds.quarantine_report().total == 0 and not (ds._cache_dir / QUARANTINE_FILE).exists()


def test_max_corrupt_ratio_does_not_trip_below_the_ratio_or_the_minimum(kw, monkeypatch):
    monkeypatch.setattr(Scrape, "items", [b"junk" if i % 20 == 0 else baseline(i % 4) for i in range(60)])
    ds = load_dataset(Scrape, split="train", on_error="skip", max_corrupt_ratio=0.1, **kw)
    assert len(ds) == 57


def test_a_short_stream_is_judged_at_the_end(kw, monkeypatch):
    monkeypatch.setattr(Scrape, "items", [b"junk", b"junk", baseline(0)])
    with pytest.raises(CorruptRatioExceeded, match="2 of 3 items failed"):
        load_dataset(Scrape, split="train", on_error="skip", max_corrupt_ratio=0.5, **kw).download()


def test_max_corrupt_ratio_stops_materialize(kw, monkeypatch, tmp_path, small_sample):
    monkeypatch.setattr(Scrape, "items", [baseline(i % 4) for i in range(10)] + [b"junk"] * 10 + [baseline(1)] * 10)
    canonical = load_dataset(Scrape, split="train", **kw)
    with pytest.raises(CorruptRatioExceeded):
        canonical.materialize(tmp_path / "m", max_side=16, on_error="quarantine", max_corrupt_ratio=0.2, workers=1)
    assert not (tmp_path / "m").exists() and not (tmp_path / "m.tmp").exists()


def test_the_sidecar_lists_failures_in_row_order_whatever_order_threads_finish(tmp_path):
    policy = ErrorPolicy("quarantine", stage="materialize")
    for row in (4, 1, 3):  # worker threads record failures as they finish
        policy.guard(lambda: 1 / 0, key=row, row=row, example={"label": row})
    policy.flush(tmp_path)
    assert [json.loads(line)["row"] for line in (tmp_path / QUARANTINE_FILE).read_text().splitlines()] == [1, 3, 4]


def test_the_policy_is_reusable_for_streams(small_sample):
    policy = ErrorPolicy("quarantine", 0.25, stage="stream")
    seen = 0
    with pytest.raises(CorruptRatioExceeded):
        for i in range(100):
            seen += 1
            policy.guard(lambda i=i: 1 / (i % 2), key=i, row=i)
    assert seen == 8 and policy.failed == 4 and policy.entries[0]["stage"] == "stream"
    assert policy.entries[0]["error"] == "ZeroDivisionError"


# -- retry --------------------------------------------------------------------------------------------------------------


def test_retry_recovers_the_retryable_and_keeps_the_rest(kw, monkeypatch):
    _mixed(monkeypatch)
    ds = load_dataset(Scrape, split="train", on_error="quarantine", **kw)
    fetched = []

    def fetch(entry):
        fetched.append(entry["key"])
        return {"image": baseline(4), **entry["example"]}

    again = ds.retry_quarantined(fetch)
    assert fetched == ["item-5"], "only retryable entries are fetched"
    assert len(ds) == 4 and len(again) == 5
    assert again[4]["label"] == 1 and again._cache_dir == ds._cache_dir
    assert [e["key"] for e in _sidecar(again)] == ["item-2", "item-4", "item-7"]
    assert again.quarantine_report().retryable == 0
    assert again.retry_quarantined(fetch) is again, "nothing retryable is left"
    reopened = load_dataset(Scrape, split="train", **kw)
    assert len(reopened) == 5


def test_retry_that_fails_again_updates_the_entry(kw, monkeypatch):
    _mixed(monkeypatch)
    ds = load_dataset(Scrape, split="train", on_error="quarantine", **kw)

    def fetch(entry):
        raise requests.Timeout("still down")

    again = ds.retry_quarantined(fetch)
    assert len(again) == 4
    entry = next(e for e in _sidecar(again) if e["key"] == "item-5")
    assert entry["attempts"] == 2 and entry["error"] == "Timeout" and entry["category"] == "retryable"
    assert entry["column"] == "image" and entry["source"] == "https://host/img.jpg"

    def not_found(entry):
        raise _http(404)

    last = again.retry_quarantined(not_found)
    assert next(e for e in _sidecar(last) if e["key"] == "item-5")["category"] == "permanent"
    assert last.quarantine_report().retryable == 0


def test_retry_from_the_recorded_file_path(kw, monkeypatch, tmp_path):
    file = tmp_path / "photo.jpg"
    file.write_bytes(baseline(7))
    monkeypatch.setattr(Scrape, "items", [baseline(0), str(file), baseline(1)])
    real = Image.encode
    state = {"down": True}

    def encode(self, value, **kwargs):
        if state["down"] and isinstance(value, str):
            raise OSError(errno.ESTALE, "stale file handle")
        return real(self, value, **kwargs)

    monkeypatch.setattr(Image, "encode", encode)
    ds = load_dataset(Scrape, split="train", on_error="quarantine", **kw)
    assert len(ds) == 2 and _sidecar(ds)[0]["source"] == str(file)
    assert ds.retry_quarantined() is ds and _sidecar(ds)[0]["attempts"] == 2
    state["down"] = False
    again = ds.retry_quarantined()
    assert len(again) == 3 and again.quarantine_report().total == 0
    recovered = again._backend.take(np.array([2])).rows()[0]["image"]
    assert jpeg_header(recovered).restart_interval == 1, "a row added to a restart-coded store is restart-coded"
    np.testing.assert_array_equal(np.asarray(PILImage.open(io.BytesIO(recovered))), np.asarray(PILImage.open(file)))


def test_retry_in_a_materialized_store_prepares_the_recovered_image(kw, monkeypatch, tmp_path):
    canonical = _canonical_with_a_stored_bad_image(kw, monkeypatch)
    ds = canonical.materialize(tmp_path / "m", max_side=16, on_error="quarantine")
    entries = _sidecar(ds)
    entries[0]["category"] = "retryable"
    (tmp_path / "m" / QUARANTINE_FILE).write_text("".join(json.dumps(e) + "\n" for e in entries))
    again = ds.retry_quarantined(lambda entry: {"image": baseline(9, size=(64, 40)), "label": 0})
    assert len(again) == 4 and [e["row"] for e in _sidecar(again)] == [4]
    header = jpeg_header(again._backend.take(np.array([3])).rows()[0]["image"])
    assert (header.width, header.height) == (16, 10) and header.restart_interval == 1


def test_retry_refuses_a_selection_of_rows(kw, monkeypatch):
    monkeypatch.setattr(Scrape, "items", [baseline(0), b"junk"])
    ds = load_dataset(Scrape, split="train", on_error="quarantine", **kw)
    with pytest.raises(ValueError, match="whole dataset"):
        ds.select([0]).retry_quarantined()


def test_sidecar_is_one_json_object_per_line(kw, monkeypatch):
    _mixed(monkeypatch)
    ds = load_dataset(Scrape, split="train", on_error="quarantine", **kw)
    text = (ds._cache_dir / QUARANTINE_FILE).read_text()
    assert text.endswith("\n") and len(text.splitlines()) == 4
    assert set(json.loads(text.splitlines()[0])) == {
        "key",
        "row",
        "column",
        "stage",
        "category",
        "error",
        "message",
        "source",
        "example",
        "attempts",
        "time",
    }
