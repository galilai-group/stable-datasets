"""``materialize``: the three-step lookup, mismatch and overwrite, atomic staging, option forms and provenance warnings."""

from __future__ import annotations

import ast
import io
import json
import shutil
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest
from PIL import Image as PILImage

import stable_datasets
from stable_datasets import (
    Audio,
    BaseDatasetBuilder,
    ClassLabel,
    DatasetInfo,
    DatasetSource,
    Features,
    Image,
    MaterializeWarning,
    ResizedImageStorage,
    Series,
    Text,
    Value,
    Version,
    load_dataset,
)
from stable_datasets.codecs import ImagePrep
from stable_datasets.core.splits import SplitGenerator


ROOT = Path(stable_datasets.__file__).parent


def jpeg(i: int, size=(64, 48), quality=95) -> bytes:
    arr = (np.random.RandomState(i).rand(size[1], size[0], 3) * 255).astype(np.uint8)
    out = io.BytesIO()
    PILImage.fromarray(arr).save(out, "JPEG", quality=quality)
    return out.getvalue()


def image_size(value) -> tuple[int, int]:
    return value.size if hasattr(value, "size") else (value.shape[1], value.shape[0])


class _Builder(BaseDatasetBuilder):
    VERSION = Version("0.0.0")
    SOURCE = DatasetSource(homepage="https://example.com", assets={}, citation="TBD")
    calls: list = []

    def _split_generators(self):
        type(self).calls.append("generators")
        return [SplitGenerator("train", {"n": 10}), SplitGenerator("test", {"n": 4})]

    def _iter_examples(self, n):
        raise NotImplementedError


class Pictures(_Builder):
    def _info(self):
        return DatasetInfo(features=Features({"image": Image(), "label": ClassLabel(names=["a", "b"])}))

    def _iter_examples(self, n):
        type(self).calls.append("iterate")
        for i in range(n):
            yield i, {"image": jpeg(i), "label": i % 2}


class TwoPictures(_Builder):
    def _info(self):
        return DatasetInfo(features=Features({"left": Image(), "right": Image(), "y": Value("int32")}))

    def _iter_examples(self, n):
        for i in range(n):
            yield i, {"left": jpeg(i), "right": jpeg(i + 100, size=(40, 40)), "y": i}


class Sounds(_Builder):
    def _info(self):
        return DatasetInfo(features=Features({"audio": Audio(sample_rate=16000), "y": Value("int32")}))

    def _iter_examples(self, n):
        for i in range(n):
            wave = np.random.RandomState(i).randn(16000).astype(np.float32)
            yield i, {"audio": {"array": wave, "sample_rate": 16000}, "y": i}


class Signals(_Builder):
    def _info(self):
        return DatasetInfo(features=Features({"x": Series("float32"), "y": Value("int32")}))

    def _iter_examples(self, n):
        for i in range(n):
            yield i, {"x": np.random.RandomState(i).randn(100, 3).astype(np.float32), "y": i}


class Sentences(_Builder):
    def _info(self):
        return DatasetInfo(features=Features({"text": Text(), "y": Value("int32")}))

    def _iter_examples(self, n):
        for i in range(n):
            yield i, {"text": f"hello world {i}", "y": i}


@pytest.fixture
def kw(tmp_path):
    Pictures.calls.clear()
    return {"processed_cache_dir": str(tmp_path / "processed"), "download_dir": str(tmp_path / "downloads")}


# -- the three-step lookup ------------------------------------------------------------------------------------------


def test_plain_load_is_canonical_and_never_materialized(kw):
    ds = load_dataset(Pictures, split="train", **kw)
    assert ds.features["image"].encode_format == "PNG"
    assert len(ds) == 10 and image_size(ds[0]["image"]) == (64, 48)
    cache = ds._cache_dir
    assert not (cache / "materialize.json").exists()
    assert [p.name for p in cache.parent.iterdir() if ".m-" in p.name] == []


def test_load_dataset_finds_builders_by_name():
    from stable_datasets import images
    from stable_datasets.core.load import _find

    assert _find("cifar10") is images.CIFAR10 and _find("CIFAR10") is images.CIFAR10
    with pytest.raises(ValueError, match="no dataset builder named"):
        load_dataset("NoSuchDataset")


def test_step3_streams_download_convert_save_with_no_canonical_cache(kw):
    ds = load_dataset(Pictures, split="train", materialize={"max_side": 32}, **kw)
    assert len(ds) == 10 and image_size(ds[0]["image"]) == (32, 24)
    assert ds.features["image"].encode_format == "JPEG"
    assert Pictures.calls.count("iterate") == 1
    entries = sorted(p.name for p in Path(kw["processed_cache_dir"]).iterdir() if p.suffix not in {".json", ".lock"})
    assert len(entries) == 1 and ".m-" in entries[0] and not entries[0].endswith(".tmp")
    doc = json.loads((Path(kw["processed_cache_dir"]) / entries[0] / "materialize.json").read_text())
    assert doc["spec"]["image"]["max_side"] == 32 and doc["source"]["rows"] is None
    assert doc["num_rows"] == 10 and doc["layout"] == "resized-images" and doc["chain"] == []


def test_step1_reuses_the_target_without_downloading_or_iterating(kw):
    first = load_dataset(Pictures, split="train", materialize={"max_side": 32}, **kw)
    Pictures.calls.clear()
    again = load_dataset(Pictures, split="train", materialize={"max_side": 32}, **kw)
    assert Pictures.calls == [] and again._cache_dir == first._cache_dir
    assert image_size(again[3]["image"]) == image_size(first[3]["image"])


def test_step2_converts_from_the_canonical_cache_with_zero_redownload(kw, tmp_path):
    canonical = load_dataset(Pictures, split="train", **kw).download()
    Pictures.calls.clear()
    target = tmp_path / "small"
    ds = load_dataset(Pictures, split="train", materialize={"max_side": 16}, path=target, **kw)
    assert Pictures.calls == [], "the canonical cache must be read, not the builder"
    assert ds._cache_dir == target and image_size(ds[0]["image"]) == (16, 12)
    assert len(canonical) == len(ds)
    for i in range(len(ds)):
        assert ds[i]["label"] == canonical[i]["label"]


def test_materialize_method_matches_load_dataset_materialize(kw):
    canonical = load_dataset(Pictures, split="train", **kw)
    via_method = canonical.materialize(None, max_side=24)
    via_loader = load_dataset(Pictures, split="train", materialize={"max_side": 24}, **kw)
    assert via_method._cache_dir == via_loader._cache_dir


def test_all_splits_go_to_one_directory_each(kw, tmp_path):
    both = load_dataset(Pictures, materialize={"max_side": 24}, path=tmp_path / "both", **kw)
    assert set(both) == {"train", "test"}
    assert sorted(p.name for p in (tmp_path / "both").iterdir() if p.is_dir()) == ["test", "train"]
    assert len(both["train"]) == 10 and len(both["test"]) == 4
    assert both["test"]._cache_dir == tmp_path / "both" / "test"


def test_plain_and_materialized_loads_do_not_duplicate_caches(kw):
    load_dataset(Pictures, split="train", **kw).download()
    load_dataset(Pictures, split="train", materialize={"max_side": 8}, **kw)
    load_dataset(Pictures, split="train", **kw).download()
    names = [p.name for p in Path(kw["processed_cache_dir"]).iterdir() if p.is_dir()]
    assert len(names) == 2 and sum(".m-" in n for n in names) == 1


# -- mismatch, overwrite ---------------------------------------------------------------------------------------------


def test_mismatch_raises_then_overwrite_replaces(kw, tmp_path):
    target = tmp_path / "store"
    load_dataset(Pictures, split="train", materialize={"max_side": 32}, path=target, **kw)
    with pytest.raises(ValueError, match="different materialized store.*overwrite=True"):
        load_dataset(Pictures, split="train", materialize={"max_side": 16}, path=target, **kw)
    assert image_size(
        load_dataset(Pictures, split="train", materialize={"max_side": 32}, path=target, **kw)[0]["image"]
    )
    ds = load_dataset(Pictures, split="train", materialize={"max_side": 16}, path=target, overwrite=True, **kw)
    assert image_size(ds[0]["image"]) == (16, 12)
    assert not (tmp_path / "store.old").exists() and not (tmp_path / "store.tmp").exists()


def test_a_directory_that_is_not_a_store_is_never_clobbered(kw, tmp_path):
    target = tmp_path / "precious"
    target.mkdir()
    (target / "notes.txt").write_text("keep")
    with pytest.raises(ValueError, match="not a materialized store"):
        load_dataset(Pictures, split="train", materialize={"max_side": 16}, path=target, **kw)
    assert (target / "notes.txt").read_text() == "keep"


def test_empty_directory_is_a_fine_target(kw, tmp_path):
    (tmp_path / "empty").mkdir()
    ds = load_dataset(Pictures, split="train", materialize={"max_side": 16}, path=tmp_path / "empty", **kw)
    assert len(ds) == 10


def test_a_different_source_is_a_mismatch(kw, tmp_path):
    target = tmp_path / "store"
    load_dataset(Pictures, split="train", materialize={"max_side": 16}, path=target, **kw)
    with pytest.raises(ValueError, match="different materialized store"):
        load_dataset(Pictures, split="test", materialize={"max_side": 16}, path=target, **kw)


def test_view_rows_are_part_of_the_source(kw, tmp_path):
    canonical = load_dataset(Pictures, split="train", **kw)
    target = tmp_path / "evens"
    evens = canonical.select(range(0, 10, 2)).materialize(target, max_side=16)
    assert len(evens) == 5
    assert len(canonical.select(range(0, 10, 2)).materialize(target, max_side=16)) == 5
    with pytest.raises(ValueError, match="different materialized store"):
        canonical.select(range(0, 10, 3)).materialize(target, max_side=16)
    assert [r["label"] for r in (evens[i] for i in range(5))] == [i % 2 for i in range(0, 10, 2)]


# -- atomic staging ---------------------------------------------------------------------------------------------------


def test_an_interrupted_write_leaves_no_store_and_no_tmp(kw, tmp_path, monkeypatch):
    target = tmp_path / "store"

    def broken(self, n):
        for i in range(n):
            if i == 6:
                raise KeyboardInterrupt
            yield i, {"image": jpeg(i), "label": 0}

    monkeypatch.setattr(Pictures, "_iter_examples", broken)
    with pytest.raises(KeyboardInterrupt):
        load_dataset(Pictures, split="train", materialize={"max_side": 16}, path=target, **kw)
    assert not target.exists()
    assert not (tmp_path / "store.tmp").exists() and not (tmp_path / "store.tmp.lock").exists()
    monkeypatch.undo()
    assert len(load_dataset(Pictures, split="train", materialize={"max_side": 16}, path=target, **kw)) == 10


def test_a_stale_tmp_from_a_crashed_run_is_replaced(kw, tmp_path):
    target = tmp_path / "store"
    (tmp_path / "store.tmp").mkdir()
    (tmp_path / "store.tmp" / "garbage").write_text("half written")
    ds = load_dataset(Pictures, split="train", materialize={"max_side": 16}, path=target, **kw)
    assert len(ds) == 10 and not (tmp_path / "store.tmp").exists()


def test_failed_overwrite_keeps_the_old_store(kw, tmp_path, monkeypatch):
    target = tmp_path / "store"
    load_dataset(Pictures, split="train", materialize={"max_side": 32}, path=target, **kw)
    canonical_only = load_dataset(Pictures, split="train", **kw)

    def explode(*a, **k):
        raise RuntimeError("encoder died")

    monkeypatch.setattr(ImagePrep, "__call__", explode)
    with pytest.raises(RuntimeError, match="encoder died"):
        canonical_only.materialize(target, max_side=16, overwrite=True)
    monkeypatch.undo()
    assert image_size(
        load_dataset(Pictures, split="train", materialize={"max_side": 32}, path=target, **kw)[0]["image"]
    ) == (32, 24)


# -- options: flat kwargs vs per-column dict -------------------------------------------------------------------------------


def test_flat_options_need_exactly_one_media_column(kw):
    one = load_dataset(Pictures, split="train", materialize={"max_side": 16}, **kw)
    assert image_size(one[0]["image"]) == (16, 12)
    with pytest.raises(ValueError, match="2 media columns"):
        load_dataset(TwoPictures, split="train", materialize={"max_side": 16}, **kw)


def test_per_column_dict_converts_only_the_named_columns(kw):
    ds = load_dataset(TwoPictures, split="train", materialize={"left": {"max_side": 16}}, **kw)
    assert image_size(ds[0]["left"]) == (16, 12)
    assert image_size(ds[0]["right"]) == (40, 40)


def test_per_column_dict_with_different_options_per_column(kw):
    ds = load_dataset(
        TwoPictures, split="train", materialize={"left": {"max_side": 16}, "right": {"max_side": 8}}, **kw
    )
    assert image_size(ds[0]["left"]) == (16, 12) and image_size(ds[0]["right"]) == (8, 8)
    assert ds[2]["y"] == 2


def test_a_per_column_dict_works_for_a_single_column_too(kw):
    ds = load_dataset(Pictures, split="train", materialize={"image": {"max_side": 16}}, **kw)
    assert image_size(ds[0]["image"]) == (16, 12)


def test_unknown_columns_and_options_are_clear_errors(kw):
    with pytest.raises(ValueError, match="names column 'nope'"):
        load_dataset(Pictures, split="train", materialize={"nope": {"max_side": 16}}, **kw)
    with pytest.raises(ValueError, match="column 'label'.*nothing to materialize"):
        load_dataset(Pictures, split="train", materialize={"label": {"max_side": 16}}, **kw)
    with pytest.raises(ValueError, match=r"unknown Image option\(s\) \['max_sidee'\]; valid options"):
        load_dataset(Pictures, split="train", materialize={"max_sidee": 16}, **kw)
    with pytest.raises(ValueError, match="max_side"):
        load_dataset(Pictures, split="train", materialize={"max_side": -3}, **kw)


def test_materialize_options_without_materialize_are_rejected(kw):
    with pytest.raises(TypeError, match="materialize"):
        Pictures(split="train", path="/tmp/x", **kw)


def test_spec_and_keywords_are_exclusive(kw):
    ds = load_dataset(Pictures, split="train", **kw)
    with pytest.raises(TypeError, match="spec= or as keywords"):
        ds.materialize(None, {"image": {"max_side": 8}}, max_side=8)
    assert len(ds.materialize(None, {"image": {"max_side": 8}})) == 10


def test_dataset_without_a_cache_cannot_materialize():
    from stable_datasets.core.dataset import StableDataset

    features = Features({"x": Value("int32")})
    ds = StableDataset.from_dict({"x": [1, 2]}, features)
    with pytest.raises(ValueError, match="needs a dataset read from a cache"):
        ds.materialize(None, max_side=8)


# -- provenance and warnings ------------------------------------------------------------------------------------------------


def _warnings(fn):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = fn()
    return result, [str(w.message) for w in caught if issubclass(w.category, MaterializeWarning)]


def test_upscaling_when_chained_warns_and_never_enlarges(kw):
    small = load_dataset(Pictures, split="train", materialize={"max_side": 16}, **kw)
    bigger, messages = _warnings(lambda: small.materialize(None, max_side=64))
    assert len(messages) == 1 and "longest side of 64px" in messages[0] and "never upscaled" in messages[0]
    assert image_size(bigger[0]["image"]) == (16, 12)


def test_double_lossy_reencoding_when_chained_warns(kw):
    first = load_dataset(Pictures, split="train", materialize={"max_side": 32}, **kw)
    second, messages = _warnings(lambda: first.materialize(None, max_side=16, quality=70))
    assert any("JPEG" in m and "already" in m for m in messages), messages
    assert image_size(second[0]["image"]) == (16, 12)


def test_chain_is_recorded_in_materialize_json(kw):
    first = load_dataset(Pictures, split="train", materialize={"max_side": 32}, **kw)
    second, _ = _warnings(lambda: first.materialize(None, max_side=16))
    third, _ = _warnings(lambda: second.materialize(None, max_side=8))
    doc = json.loads((third._cache_dir / "materialize.json").read_text())
    assert [c["image"]["max_side"] for c in doc["chain"]] == [32, 16]
    assert doc["spec"]["image"]["max_side"] == 8


def test_no_warnings_from_a_clean_canonical_materialize(kw):
    canonical = load_dataset(Pictures, split="train", **kw)
    _, messages = _warnings(lambda: canonical.materialize(None, max_side=16))
    assert messages == []


def test_lossless_rewrap_of_a_jpeg_does_not_warn_about_double_encoding(kw):
    first = load_dataset(Pictures, split="train", materialize={"max_side": 32}, **kw)
    _, messages = _warnings(lambda: first.materialize(None, restart_interval=2))
    assert not any("already" in m for m in messages), messages


# -- other modalities ---------------------------------------------------------------------------------------------------------------


def test_audio_resample_and_mono(kw):
    ds = load_dataset(Sounds, split="train", materialize={"sample_rate": 8000}, **kw)
    assert ds.features["audio"].sample_rate == 8000
    assert ds[0]["audio"]["array"].shape == (8000,) and ds[0]["audio"]["sample_rate"] == 8000


def test_series_filter_and_windows(kw):
    ds = load_dataset(Signals, split="train", materialize={"window": 20, "stride": 10, "lowpass": 10, "fs": 100}, **kw)
    assert np.asarray(ds[0]["x"]).shape == (9, 20, 3) and ds[1]["y"] == 1


def test_text_tokenization(kw):
    ds = load_dataset(
        Sentences, split="train", materialize={"tokenizer": lambda s: [ord(c) for c in s], "vocab_size": 256}, **kw
    )
    assert ds[0]["text"].tolist() == [ord(c) for c in "hello world 0"]


def test_bad_option_for_a_modality_names_the_feature(kw):
    with pytest.raises(ValueError, match="unknown Audio option"):
        load_dataset(Sounds, split="train", materialize={"max_side": 4}, **kw)


# -- ResizedImageStorage spelled as storage= ---------------------------------------------------------------------------------


def test_storage_resized_is_the_same_store_as_materialize(kw):
    via_storage = Pictures(split="train", storage=ResizedImageStorage(max_side=20), **kw)
    via_materialize = Pictures(split="train", materialize={"image": {"max_side": 20}}, **kw)
    assert via_storage._cache_dir == via_materialize._cache_dir
    assert image_size(via_storage[0]["image"]) == (20, 15)


def test_resized_storage_cannot_be_combined_with_materialize(kw):
    with pytest.raises(TypeError, match="pass one or the other"):
        Pictures(split="train", storage=ResizedImageStorage(max_side=20), materialize={"max_side": 8}, **kw)


# -- the library keeps pyarrow behind its boundary -----------------------------------------------------------------------------


@pytest.mark.parametrize(
    "path",
    [
        "core/materialize.py",
        "core/load.py",
        "storage/resized.py",
        *sorted(p.relative_to(ROOT).as_posix() for p in (ROOT / "codecs").glob("*.py")),
    ],
)
def test_no_pyarrow_imports_outside_the_boundary(path):
    tree = ast.parse((ROOT / path).read_text())
    imported = {n.names[0].name for n in ast.walk(tree) if isinstance(n, ast.Import)}
    imported |= {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module}
    assert not any(m.split(".")[0] in {"pyarrow", "lance"} for m in imported)


def test_codecs_and_materialize_pass_the_pyarrow_ruff_rule():
    ruff = shutil.which("ruff") or str(Path(sys.executable).with_name("ruff"))
    if not Path(ruff).exists():
        pytest.skip("ruff is not installed")
    paths = [str(ROOT / "core" / "materialize.py"), str(ROOT / "core" / "load.py"), str(ROOT / "codecs")]
    result = subprocess.run(
        [ruff, "check", "--select", "TID251", *paths], capture_output=True, text=True, cwd=ROOT.parent
    )
    assert result.returncode == 0, result.stdout + result.stderr


# -- concurrency and bounded memory ---------------------------------------------------------------------------------------------


def test_concurrent_materializers_convert_once(kw, tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor

    canonical = load_dataset(Pictures, split="train", **kw).download()
    calls = []
    original = ImagePrep.__call__
    monkeypatch.setattr(ImagePrep, "__call__", lambda self, raw: calls.append(1) or original(self, raw))
    target = tmp_path / "shared"
    with ThreadPoolExecutor(4) as pool:
        results = list(pool.map(lambda _: canonical.materialize(target, max_side=16, workers=1), range(4)))
    assert [len(r) for r in results] == [10] * 4 and len(calls) == 10
    assert not (tmp_path / "shared.tmp").exists()


def test_convert_keeps_a_bounded_number_of_examples_in_flight():
    from stable_datasets.core.materialize import convert

    features = Features({"x": Value("int32")})
    pulled = 0

    def source():
        nonlocal pulled
        for i in range(200):
            pulled += 1
            yield i, {"x": i}

    class Slow:
        stored_format = "numpy"

        def __call__(self, raw):
            return raw

    out = convert(source(), features, {"x": Slow()}, workers=3)
    for done, (key, example) in enumerate(out, start=1):
        assert key == example["x"] == done - 1, "order is preserved"
        assert pulled - done <= 4 * 3 + 1
    assert pulled == 200


def test_worker_count_does_not_change_the_bytes(kw, tmp_path):
    canonical = load_dataset(Pictures, split="train", **kw)
    one = canonical.materialize(tmp_path / "w1", max_side=16, workers=1)
    many = canonical.materialize(tmp_path / "w4", max_side=16, workers=4)
    assert one.column("image") == many.column("image")
