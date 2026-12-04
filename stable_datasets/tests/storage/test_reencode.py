"""``ds.reencode``: Lance-native in-place re-encoding (Rewrite + cleanup, crash safe, peak disk store + one fragment)
and the resumable sibling-store conversion for schema changes."""

# ruff: noqa: E402  (the imports follow the importorskip checks)

from __future__ import annotations

import io
import json
import os
import subprocess
import sys
import textwrap
import warnings
from pathlib import Path

import numpy as np
import pytest


pytest.importorskip("numba")
pytest.importorskip("torch")
import lance
from PIL import Image as PILImage

import stable_datasets
from stable_datasets import MaterializeWarning
from stable_datasets.codecs import jpeg_restart
from stable_datasets.core.cache import open_cache
from stable_datasets.core.dataset import StableDataset
from stable_datasets.core.materialize import read_provenance
from stable_datasets.core.quarantine import CorruptRatioExceeded, read_entries
from stable_datasets.core.schema import ClassLabel, DatasetInfo, Features, Image, Text, Value
from stable_datasets.storage import ResizedImageStorage, RowStorage
from stable_datasets.storage import rewrite as rewrite_module
from stable_datasets.storage.rows import write_lance_cache


FEATURES = Features({"image": Image(), "label": ClassLabel(names=["a", "b", "c"]), "id": Value("int64")})
ROWS, PER_FRAGMENT = 24, 3
FRAGMENTS = ROWS // PER_FRAGMENT
BASELINE = textwrap.dedent(
    """
    import sys
    from stable_datasets.tests.storage import test_reencode as t
    ds = t.opened(sys.argv[1], t.FEATURES)
    ds.reencode(max_side=24)
    """
)


def jpeg(i: int, size=(64, 48), quality=95) -> bytes:
    arr = (np.random.RandomState(i).rand(size[1], size[0], 3) * 255).astype(np.uint8)
    out = io.BytesIO()
    PILImage.fromarray(arr).save(out, "JPEG", quality=quality)
    return out.getvalue()


def opened(path, features, info=None) -> StableDataset:
    result = open_cache(path, features)
    return StableDataset(
        features=features,
        info=info or DatasetInfo(features=features),
        backend=result.backend,
        num_rows=result.num_rows,
        storage=result.storage,
    )


def build(tmp_path, *, name="store", rows=None) -> StableDataset:
    rows = rows or [{"image": jpeg(i), "label": i % 3, "id": i} for i in range(ROWS)]
    write_lance_cache(enumerate(rows), FEATURES, tmp_path / name, max_rows_per_file=PER_FRAGMENT)
    return opened(tmp_path / name, FEATURES)


def store_bytes(path: Path) -> int:
    return sum(f.stat().st_size for f in Path(path).rglob("*") if f.is_file() and f.suffix != ".lock")


def fragments(path) -> list[int]:
    return [f.count_rows() for f in lance.dataset(str(path)).get_fragments()]


def ids(ds) -> list[int]:
    return [int(i) for i in ds.column("id")]


def restart_coded(data: bytes) -> bool:
    buf = np.frombuffer(data, np.uint8)
    off = np.array([0, len(buf)], np.int64)
    _, _, ok = jpeg_restart.segment_lengths(buf, off, jpeg_restart.probe(buf, off))
    return bool(ok.all())


def pixels(data: bytes) -> np.ndarray:
    return np.asarray(PILImage.open(io.BytesIO(data)).convert("RGB"))


@pytest.fixture(autouse=True)
def quiet():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", MaterializeWarning)
        yield


@pytest.fixture
def index_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("SDS_INDEX_DIR", str(tmp_path / "index"))
    return tmp_path / "index"


def crash_in_child(tmp_path, where: str, after: int) -> int:
    """Run the in-place re-encode of ``store`` in a child process that dies (``os._exit``, nothing is cleaned up) at
    the ``after``-th call of ``where``."""
    script = (
        textwrap.dedent(
            f"""
        import os, lance
        from stable_datasets.storage import rewrite
        calls = []
        def die(original):
            def wrapper(*a, **k):
                calls.append(1)
                if len(calls) == {after}:
                    os._exit(77)
                return original(*a, **k)
            return wrapper
        if {where!r} == "commit":
            lance.LanceDataset.commit = staticmethod(die(lance.LanceDataset.commit))
        else:
            setattr(rewrite, {where!r}, die(getattr(rewrite, {where!r})))
        """
        )
        + BASELINE
    )
    env = {**os.environ, "SDS_INDEX_DIR": str(tmp_path / "index")}
    result = subprocess.run(
        [sys.executable, "-c", script, str(tmp_path / "store")], capture_output=True, text=True, env=env
    )
    return result.returncode


# -- in place: same schema ----------------------------------------------------------------------------------------


def test_restart_jpeg_in_place_is_lossless_and_keeps_rows(tmp_path):
    ds = build(tmp_path)
    before = [bytes(b) for b in ds.column("image")]
    assert not restart_coded(before[0])
    new = ds.reencode(restart_interval=1)
    assert isinstance(new.storage, ResizedImageStorage) and len(new) == ROWS
    assert ids(new) == list(range(ROWS))
    assert new.column("label").tolist() == [i % 3 for i in range(ROWS)]
    after = [bytes(b) for b in new.column("image")]
    assert all(restart_coded(a) for a in after)
    for a, b in zip(before, after):
        np.testing.assert_array_equal(pixels(a), pixels(b))
    assert fragments(tmp_path / "store") == [PER_FRAGMENT] * FRAGMENTS
    meta = json.loads((tmp_path / "store" / "_metadata.json").read_text())
    assert meta["layout"] == "resized-images" and meta["resized-images"]["restart_interval"] == 1
    assert meta["num_rows"] == ROWS and meta["shard_row_counts"] == [PER_FRAGMENT] * FRAGMENTS
    assert meta["version"] == lance.dataset(str(tmp_path / "store")).version
    assert RowStorage.layout not in meta


def test_resize_and_quality_in_place(tmp_path):
    ds = build(tmp_path)
    new = ds.reencode(max_side=24, quality=60)
    sizes = [pixels(bytes(b)).shape for b in new.column("image")]
    assert all(max(h, w) == 24 for h, w, _ in sizes)
    assert new.storage.max_side == 24 and new.storage.quality == 60
    assert ids(new) == list(range(ROWS))


def test_reopened_store_is_the_reencoded_one(tmp_path):
    build(tmp_path).reencode(max_side=24)
    features = Features({**FEATURES, "image": Image(encode_format="JPEG")})
    again = opened(tmp_path / "store", features)
    assert isinstance(again.storage, ResizedImageStorage) and again.storage.max_side == 24
    assert len(again) == ROWS
    with pytest.raises(ValueError, match="re-encoded in place"):
        open_cache(tmp_path / "store", FEATURES)


def test_provenance_and_chain(tmp_path):
    ds = build(tmp_path)
    ds.reencode(max_side=48)
    doc = read_provenance(tmp_path / "store")
    assert doc["in_place"] is True and doc["num_rows"] == ROWS and doc["layout"] == "resized-images"
    assert doc["spec"] == {
        "image": {"kind": "Image", "max_side": 48, "max_size": None, "quality": None, "restart_interval": 1}
    }
    assert doc["source"] == {"id": "store", "rows": None} and doc["chain"] == []
    first_id = doc["id"]

    new = opened(tmp_path / "store", Features({**FEATURES, "image": Image(encode_format="JPEG")}))
    with pytest.warns(MaterializeWarning, match="upscal|already been|reduced"):
        new.reencode(max_side=96)
    doc = read_provenance(tmp_path / "store")
    assert doc["chain"] == [read_chain_spec(48)] and doc["source"]["id"] == first_id


def read_chain_spec(max_side: int) -> dict:
    return {"image": {"kind": "Image", "max_side": max_side, "max_size": None, "quality": None, "restart_interval": 1}}


def test_canonical_cache_warns_and_same_options_are_a_no_op(tmp_path):
    ds = build(tmp_path)
    with pytest.warns(MaterializeWarning, match="canonical cache"):
        new = ds.reencode(max_side=24)
    version = lance.dataset(str(tmp_path / "store")).version
    again = new.reencode(max_side=24)
    assert lance.dataset(str(tmp_path / "store")).version == version and len(again) == ROWS


def test_peak_disk_is_the_store_plus_one_fragment(tmp_path, monkeypatch):
    ds = build(tmp_path)
    start = store_bytes(tmp_path / "store")
    biggest = max(f.stat().st_size for f in (tmp_path / "store" / "data").iterdir())
    peaks = []
    original = rewrite_module._cleanup

    def measuring(dataset):
        peaks.append(store_bytes(tmp_path / "store"))
        return original(dataset)

    monkeypatch.setattr(rewrite_module, "_cleanup", measuring)
    new = ds.reencode(max_side=48, quality=80)
    assert len(peaks) >= FRAGMENTS
    assert max(peaks) <= start + biggest + 16_000, (max(peaks), start, biggest)
    # materialize would hold the source and the whole copy: about two stores
    assert max(peaks) < 1.3 * start
    after = store_bytes(tmp_path / "store")
    assert after < start
    assert len(list((tmp_path / "store" / "data").iterdir())) == FRAGMENTS
    assert len(new) == ROWS


def test_interrupted_run_leaves_a_readable_store_and_resumes_without_redoing_work(tmp_path, monkeypatch):
    ds = build(tmp_path)
    converted = []
    real = stable_datasets.core.reencode.convert

    def flaky(examples, features, spec, **kwargs):
        for key, example in real(examples, features, spec, **kwargs):
            converted.append(key)
            if len(converted) == 3 * PER_FRAGMENT + 1:
                raise RuntimeError("power cut")
            yield key, example

    monkeypatch.setattr(stable_datasets.core.reencode, "convert", flaky)
    with pytest.raises(Exception, match="power cut"):
        ds.reencode(max_side=24)

    from stable_datasets.storage.rewrite import is_pending

    assert is_pending(tmp_path / "store")
    half = opened(tmp_path / "store", FEATURES)
    assert len(half) == ROWS and sorted(ids(half)) == list(range(ROWS))
    encoded = [restart_coded(bytes(b)) for b in half.column("image")]
    assert sum(encoded) == 3 * PER_FRAGMENT  # three fragments are done, in a rotated order after the rest
    meta = json.loads((tmp_path / "store" / "_metadata.json").read_text())
    assert meta["version"] == lance.dataset(str(tmp_path / "store")).version

    converted.clear()
    monkeypatch.setattr(stable_datasets.core.reencode, "convert", real)
    counting = []

    def counted(examples, features, spec, **kwargs):
        for key, example in real(examples, features, spec, **kwargs):
            counting.append(key)
            yield key, example

    monkeypatch.setattr(stable_datasets.core.reencode, "convert", counted)
    new = opened(tmp_path / "store", FEATURES).reencode(max_side=24)
    assert len(counting) == ROWS - 3 * PER_FRAGMENT
    assert ids(new) == list(range(ROWS))  # the order is back
    assert all(restart_coded(bytes(b)) for b in new.column("image"))
    assert not is_pending(tmp_path / "store")
    assert read_provenance(tmp_path / "store")["in_place"] is True


def test_unfinished_run_refuses_other_options(tmp_path, monkeypatch):
    ds = build(tmp_path)
    real = stable_datasets.core.reencode.convert
    seen = []

    def flaky(examples, features, spec, **kwargs):
        for pair in real(examples, features, spec, **kwargs):
            seen.append(1)
            if len(seen) == PER_FRAGMENT + 1:
                raise RuntimeError("power cut")
            yield pair

    monkeypatch.setattr(stable_datasets.core.reencode, "convert", flaky)
    with pytest.raises(Exception, match="power cut"):
        ds.reencode(max_side=24)
    monkeypatch.setattr(stable_datasets.core.reencode, "convert", real)
    with pytest.raises(ValueError, match="unfinished re-encode with other options"):
        opened(tmp_path / "store", FEATURES).reencode(max_side=32)
    assert len(opened(tmp_path / "store", FEATURES).reencode(max_side=24)) == ROWS


@pytest.mark.parametrize(
    ("where", "after"),
    [("commit", 3), ("_refresh_counts", 2), ("_cleanup", 4)],
    ids=["before-commit", "after-commit-before-metadata", "after-metadata-before-cleanup"],
)
def test_killed_process_leaves_a_readable_resumable_store(tmp_path, where, after):
    build(tmp_path)
    code = crash_in_child(tmp_path, where, after)
    assert code == 77
    crashed = opened(tmp_path / "store", FEATURES)
    assert len(crashed) == ROWS and sorted(ids(crashed)) == list(range(ROWS))
    assert all(bytes(b)[:2] == b"\xff\xd8" for b in crashed.column("image"))

    new = crashed.reencode(max_side=24)
    assert ids(new) == list(range(ROWS))
    assert all(restart_coded(bytes(b)) for b in new.column("image"))
    assert len(list((tmp_path / "store" / "data").iterdir())) == FRAGMENTS
    assert fragments(tmp_path / "store") == [PER_FRAGMENT] * FRAGMENTS


# -- errors: the ``on_error`` policy ---------------------------------------------------------------------------------------


def rows_with_corrupt(bad: tuple[int, ...]):
    return [{"image": b"not an image" if i in bad else jpeg(i), "label": i % 3, "id": i} for i in range(ROWS)]


def test_corrupt_image_raises_and_leaves_the_store_readable(tmp_path):
    ds = build(tmp_path, rows=rows_with_corrupt((10,)))
    with pytest.raises(Exception, match="cannot identify|image"):
        ds.reencode(max_side=24)
    assert len(opened(tmp_path / "store", FEATURES)) == ROWS


def test_quarantine_drops_and_records_rows_with_store_row_numbers(tmp_path):
    ds = build(tmp_path, rows=rows_with_corrupt((4, 20)))
    new = ds.reencode(max_side=24, on_error="quarantine")
    assert len(new) == ROWS - 2 and 4 not in ids(new) and 20 not in ids(new)
    entries = read_entries(tmp_path / "store")
    assert [(e["key"], e["row"], e["column"], e["stage"]) for e in entries] == [
        (4, 4, "image", "reencode"),
        (20, 20, "image", "reencode"),
    ]
    assert [e["example"]["id"] for e in entries] == [4, 20]
    assert fragments(tmp_path / "store") == [3, 2, 3, 3, 3, 3, 2, 3]
    assert new.quarantine_report().total == 2
    meta = json.loads((tmp_path / "store" / "_metadata.json").read_text())
    assert meta["num_rows"] == ROWS - 2


def test_skip_drops_without_a_sidecar_and_the_ratio_guard_stops_a_bad_store(tmp_path):
    ds = build(tmp_path, rows=rows_with_corrupt((5,)))
    new = ds.reencode(max_side=24, on_error="skip")
    assert len(new) == ROWS - 1 and not (tmp_path / "store" / "quarantine.jsonl").exists()

    ds = build(tmp_path, name="other", rows=rows_with_corrupt((1, 2, 3, 4, 5, 6)))
    with pytest.raises(CorruptRatioExceeded):
        ds.reencode(max_side=24, on_error="quarantine", max_corrupt_ratio=0.1)


def test_empty_fragments_are_dropped(tmp_path):
    ds = build(tmp_path, rows=rows_with_corrupt((0, 1, 2)))
    new = ds.reencode(max_side=24, on_error="skip")
    assert len(new) == ROWS - 3 and fragments(tmp_path / "store") == [PER_FRAGMENT] * (FRAGMENTS - 1)


def test_tagged_versions_and_video_stores_are_refused_before_anything_changes(tmp_path):
    ds = build(tmp_path)
    lance.dataset(str(tmp_path / "store")).tags.create("keep", 1)
    version = lance.dataset(str(tmp_path / "store")).version
    with pytest.raises(ValueError, match="tagged Lance versions"):
        ds.reencode(max_side=24)
    assert lance.dataset(str(tmp_path / "store")).version == version

    from stable_datasets.core.schema import Video
    from stable_datasets.storage.rewrite import is_pending

    assert not is_pending(tmp_path / "store")
    features = Features({"video": Video(storage="bytes"), "id": Value("int64")})
    rows = [{"video": b"\x00\x00\x00\x18ftypmp42" + bytes(20), "id": i} for i in range(4)]
    write_lance_cache(enumerate(rows), features, tmp_path / "clips", max_rows_per_file=2)
    with pytest.raises(NotImplementedError, match="materialize"):
        opened(tmp_path / "clips", features).reencode(short_edge=64)


# -- the planner after a re-encode --------------------------------------------------------------------------------


def test_planloader_and_record_index_follow_the_new_bytes(tmp_path, index_dir):
    ds = build(tmp_path)
    first = ds.reencode(max_side=48)
    from stable_datasets.storage.packed import packed_records

    records = packed_records(first, "image")
    assert len(records) == ROWS and records.meta["h"].max() <= 36 and records.meta["w"].max() <= 48
    packs = sorted(p.name for p in (tmp_path / "store").glob("_pack.image.*.bin"))
    assert len(packs) == 1
    stale_indexes = {p.parent for p in index_dir.glob("*/meta.json")}
    assert len(stale_indexes) == 1

    second = first.reencode(max_side=24)
    assert not list((tmp_path / "store").glob("_pack.*.bin"))  # derived data of the old bytes is gone
    assert not list(index_dir.glob("*/meta.json"))

    loader = second.loader(8, shuffle=False)
    batches = list(loader)
    assert len(batches) == ROWS // 8
    assert batches[0]["image"].shape[-2:] == (18, 24)
    assert np.concatenate([b["label"].numpy() for b in batches]).tolist() == [i % 3 for i in range(ROWS)]
    assert len(list((tmp_path / "store").glob("_pack.image.*.bin"))) == 1
    assert len(list(index_dir.glob("*/meta.json"))) == 1
    records = packed_records(second, "image")
    assert len(records) == ROWS and records.meta["h"].max() == 18 and records.meta["w"].max() == 24


def test_dataset_options_are_validated_first(tmp_path):
    ds = build(tmp_path)
    with pytest.raises(ValueError, match="free_source"):
        ds.reencode(max_side=24, free_source=True)
    with pytest.raises(ValueError, match="whole store"):
        ds.select([0, 1, 2]).reencode(max_side=24)
    with pytest.raises(ValueError, match="needs options"):
        ds.reencode()
    with pytest.raises(TypeError, match="spec= or as keywords"):
        ds.reencode({"image": {"max_side": 24}}, max_side=24)
    with pytest.raises(ValueError, match="same store|different store"):
        ds.reencode(into=tmp_path / "store", max_side=24)
    assert len(ds.reencode(spec={"image": {"max_side": 24}})) == ROWS


# -- into: the resumable sibling store ----------------------------------------------------------------------------

TOKEN_FEATURES = Features({"text": Text(), "id": Value("int64")})
TEXTS = [f"document number {i} " * (3 + i % 4) for i in range(ROWS)]


def tokenize(text: str) -> list[int]:
    return [ord(c) % 251 for c in text]


def text_store(tmp_path, name="docs") -> StableDataset:
    rows = [{"text": t, "id": i} for i, t in enumerate(TEXTS)]
    write_lance_cache(enumerate(rows), TOKEN_FEATURES, tmp_path / name, max_rows_per_file=PER_FRAGMENT)
    return opened(tmp_path / name, TOKEN_FEATURES)


def test_in_place_refuses_a_schema_change_and_names_the_way_out(tmp_path):
    ds = text_store(tmp_path)
    with pytest.raises(ValueError, match="into=PATH"):
        ds.reencode(tokenizer=tokenize)


def test_sibling_store_changes_the_schema_fragment_by_fragment(tmp_path):
    ds = text_store(tmp_path)
    new = ds.reencode(into=tmp_path / "tokens", tokenizer=tokenize)
    assert len(new) == ROWS and ids(new) == list(range(ROWS)) and new.features["text"].__class__.__name__ == "Tokens"
    for i in (0, 7, ROWS - 1):
        np.testing.assert_array_equal(new[i]["text"], np.asarray(tokenize(TEXTS[i])))
    assert fragments(tmp_path / "tokens") == [PER_FRAGMENT] * FRAGMENTS
    doc = read_provenance(tmp_path / "tokens")
    assert doc["in_place"] is False and doc["source"] == {"id": "docs", "rows": None} and doc["num_rows"] == ROWS
    assert not (tmp_path / "tokens.tmp").exists()
    assert len(opened(tmp_path / "docs", TOKEN_FEATURES)) == ROWS  # the source is untouched
    again = ds.reencode(into=tmp_path / "tokens", tokenizer=tokenize)  # reused, not converted twice
    assert again._cache_dir == new._cache_dir
    with pytest.raises(ValueError, match="different materialized store"):
        ds.reencode(into=tmp_path / "tokens", tokenizer=tokenize, max_tokens=5)


def test_sibling_run_resumes_without_redoing_finished_fragments(tmp_path, monkeypatch):
    ds = text_store(tmp_path)
    real = stable_datasets.core.reencode.convert
    converted = []

    def flaky(examples, features, spec, **kwargs):
        for key, example in real(examples, features, spec, **kwargs):
            converted.append(key)
            if len(converted) == 4 * PER_FRAGMENT + 1:
                raise RuntimeError("power cut")
            yield key, example

    monkeypatch.setattr(stable_datasets.core.reencode, "convert", flaky)
    with pytest.raises(Exception, match="power cut"):
        ds.reencode(into=tmp_path / "tokens", tokenizer=tokenize)
    assert not (tmp_path / "tokens").exists()
    partial = lance.dataset(str(tmp_path / "tokens.tmp"))
    assert partial.count_rows() == 4 * PER_FRAGMENT

    resumed = []

    def counted(examples, features, spec, **kwargs):
        for key, example in real(examples, features, spec, **kwargs):
            resumed.append(key)
            yield key, example

    monkeypatch.setattr(stable_datasets.core.reencode, "convert", counted)
    new = ds.reencode(into=tmp_path / "tokens", tokenizer=tokenize)
    assert sorted(resumed) == list(range(4 * PER_FRAGMENT, ROWS))
    assert len(new) == ROWS and ids(new) == list(range(ROWS))
    assert fragments(tmp_path / "tokens") == [PER_FRAGMENT] * FRAGMENTS


def test_sibling_run_killed_between_commit_and_next_fragment_resumes(tmp_path):
    text_store(tmp_path)
    script = textwrap.dedent(
        """
        import os, sys
        import lance
        from stable_datasets.tests.storage import test_reencode as t
        original = lance.write_dataset
        calls = []
        def dying(*a, **k):
            out = original(*a, **k)
            calls.append(1)
            if len(calls) == 3:
                os._exit(77)
            return out
        lance.write_dataset = dying
        ds = t.opened(sys.argv[1], t.TOKEN_FEATURES)
        ds.reencode(into=sys.argv[2], tokenizer=t.tokenize)
        """
    )
    result = subprocess.run(
        [sys.executable, "-c", script, str(tmp_path / "docs"), str(tmp_path / "tokens")], capture_output=True
    )
    assert result.returncode == 77
    assert lance.dataset(str(tmp_path / "tokens.tmp")).count_rows() == 3 * PER_FRAGMENT
    new = opened(tmp_path / "docs", TOKEN_FEATURES).reencode(into=tmp_path / "tokens", tokenizer=tokenize)
    assert ids(new) == list(range(ROWS)) and fragments(tmp_path / "tokens") == [PER_FRAGMENT] * FRAGMENTS


def test_a_leftover_of_another_run_is_started_over(tmp_path):
    ds = text_store(tmp_path)
    ds.reencode(into=tmp_path / "other", tokenizer=tokenize, max_tokens=4)
    (tmp_path / "other").rename(tmp_path / "tokens.tmp")
    new = ds.reencode(into=tmp_path / "tokens", tokenizer=tokenize)
    assert len(new) == ROWS
    assert max(len(new[i]["text"]) for i in range(ROWS)) > 4


def test_free_source_keeps_both_stores_near_the_larger_one(tmp_path, monkeypatch):
    ds = text_store(tmp_path)
    source = tmp_path / "docs"
    start = store_bytes(source)
    biggest = max(f.stat().st_size for f in (source / "data").iterdir())
    peaks = []
    original = rewrite_module._cleanup

    def measuring(dataset):
        peaks.append(store_bytes(source) + store_bytes(tmp_path / "tokens.tmp"))
        return original(dataset)

    monkeypatch.setattr(rewrite_module, "_cleanup", measuring)
    new = ds.reencode(into=tmp_path / "tokens", free_source=True, tokenizer=tokenize)
    assert len(new) == ROWS and ids(new) == list(range(ROWS))
    assert lance.dataset(str(source)).count_rows() == 0
    target = store_bytes(tmp_path / "tokens")
    assert max(peaks) <= max(start, target) + 4 * biggest + 16_000, (max(peaks), start, target, biggest)


def test_free_source_run_killed_midway_resumes_from_the_shrunken_source(tmp_path, monkeypatch):
    ds = text_store(tmp_path)
    real = stable_datasets.core.reencode.convert
    seen = []

    def flaky(examples, features, spec, **kwargs):
        for pair in real(examples, features, spec, **kwargs):
            seen.append(1)
            if len(seen) == 2 * PER_FRAGMENT + 2:
                raise RuntimeError("power cut")
            yield pair

    monkeypatch.setattr(stable_datasets.core.reencode, "convert", flaky)
    with pytest.raises(Exception, match="power cut"):
        ds.reencode(into=tmp_path / "tokens", free_source=True, tokenizer=tokenize)
    left = opened(tmp_path / "docs", TOKEN_FEATURES)
    assert len(left) == ROWS - 2 * PER_FRAGMENT and ids(left) == list(range(2 * PER_FRAGMENT, ROWS))

    monkeypatch.setattr(stable_datasets.core.reencode, "convert", real)
    new = left.reencode(into=tmp_path / "tokens", free_source=True, tokenizer=tokenize)
    assert len(new) == ROWS and ids(new) == list(range(ROWS))
    assert lance.dataset(str(tmp_path / "docs")).count_rows() == 0


def test_sibling_of_images_keeps_the_source_and_quarantines(tmp_path):
    ds = build(tmp_path, rows=rows_with_corrupt((6,)))
    new = ds.reencode(into=tmp_path / "small", max_side=24, on_error="quarantine")
    assert len(new) == ROWS - 1 and ids(new) == [i for i in range(ROWS) if i != 6]
    assert [e["row"] for e in read_entries(tmp_path / "small")] == [6]
    assert isinstance(new.storage, ResizedImageStorage)
    assert len(opened(tmp_path / "store", FEATURES)) == ROWS


def test_split_dict_reencodes_every_split(tmp_path):
    from stable_datasets.core.dataset import StableDatasetDict

    first = build(tmp_path, name="train")
    second = build(tmp_path, name="test")
    out = StableDatasetDict({"train": first, "test": second}).reencode(max_side=24)
    assert set(out) == {"train", "test"} and all(len(ds) == ROWS for ds in out.values())
    assert all(isinstance(ds.storage, ResizedImageStorage) for ds in out.values())


def test_the_example_runs_offline():
    example = Path(stable_datasets.__file__).parent.parent / "examples" / "reencode.py"
    if not example.exists():
        pytest.skip("the examples are not installed with the package")
    result = subprocess.run([sys.executable, str(example)], capture_output=True, text=True, timeout=300)
    assert result.returncode == 0, result.stderr[-2000:]
    assert "layout resized-images" in result.stdout and "source rows left: 0" in result.stdout
