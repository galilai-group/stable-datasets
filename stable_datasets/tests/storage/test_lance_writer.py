"""``write_lance``: any bounded iterable of sample dicts becomes a ``StableDataset`` Lance store."""

from __future__ import annotations

import itertools

import numpy as np
import pytest

from stable_datasets import StableDataset, write_lance
from stable_datasets.core.cache import open_cache
from stable_datasets.core.features import ClassLabel, Image, Value
from stable_datasets.core.schema import Features
from stable_datasets.loading import PlanLoader
from stable_datasets.storage.lance_writer import infer_features
from stable_datasets.tests._shards import png


def rows(n=10):
    return [{"image": png(i), "label": i, "name": f"s{i}", "score": i / 4, "ok": i % 2 == 0} for i in range(n)]


def test_inferred_features_and_values(tmp_path):
    ds = write_lance(rows(10), tmp_path / "a")
    assert isinstance(ds, StableDataset) and len(ds) == 10
    assert type(ds.features["image"]).__name__ == "Image"
    assert ds.features["label"].dtype == "int64" and ds.features["name"].dtype == "string"
    assert ds.features["score"].dtype == "float64" and ds.features["ok"].dtype == "bool"
    assert [ds[i]["label"] for i in range(10)] == list(range(10))
    assert ds[3]["name"] == "s3" and ds[4]["ok"] is True and ds[3]["score"] == 0.75
    assert ds[2]["image"].size == (16, 16)


def test_the_store_reopens_and_feeds_a_plan_loader(tmp_path):
    write_lance(rows(12), tmp_path / "a")
    opened = open_cache(tmp_path / "a", write_lance(rows(1), tmp_path / "b").features)
    assert opened.num_rows == 12
    ds = write_lance(rows(12), tmp_path / "a", overwrite=True)
    batches = list(PlanLoader.from_dataset(ds, 5, workers=0, columns=["label"]))
    assert [int(x) for b in batches for x in b["label"]] == list(range(12))


def test_key_value_pairs_and_explicit_features(tmp_path):
    feats = Features({"image": Image(), "label": ClassLabel(names=["a", "b", "c"])})
    pairs = ((f"k{i}", {"image": png(i), "label": i % 3}) for i in range(7))
    ds = write_lance(pairs, tmp_path / "p", features=feats)
    assert len(ds) == 7 and ds.features["label"].names == ["a", "b", "c"]
    assert [ds[i]["label"] for i in range(7)] == [i % 3 for i in range(7)]


def test_extra_keys_are_ignored_but_missing_ones_are_an_error(tmp_path):
    feats = Features({"label": Value("int64")})
    ds = write_lance([{"label": 1, "extra": 5}, {"label": 2}], tmp_path / "x", features=feats)
    assert len(ds) == 2 and list(ds.features) == ["label"]
    with pytest.raises(KeyError, match="label"):
        write_lance([{"label": 1}, {"other": 2}], tmp_path / "y", features=feats)


def test_generators_are_consumed_once_in_batches(tmp_path):
    consumed = []

    def gen():
        for i in range(2500):
            consumed.append(i)
            yield {"label": i}

    ds = write_lance(gen(), tmp_path / "g", batch_size=300, max_rows_per_file=1000)
    assert len(ds) == 2500 and len(consumed) == 2500
    assert ds[2499]["label"] == 2499


def test_bounded_slice_of_an_endless_iterator(tmp_path):
    ds = write_lance(itertools.islice(({"label": i} for i in itertools.count()), 33), tmp_path / "s")
    assert len(ds) == 33


def test_existing_store_needs_overwrite(tmp_path):
    write_lance(rows(3), tmp_path / "o")
    with pytest.raises(FileExistsError):
        write_lance(rows(2), tmp_path / "o")
    ds = write_lance(rows(2), tmp_path / "o", overwrite=True)
    assert len(ds) == 2


def test_empty_and_bad_inputs(tmp_path):
    with pytest.raises(ValueError, match="no samples"):
        write_lance([], tmp_path / "e")
    with pytest.raises(TypeError, match="dicts"):
        write_lance([1, 2, 3], tmp_path / "t")
    with pytest.raises(TypeError, match="cannot infer"):
        write_lance([{"x": np.zeros(3)}], tmp_path / "u")


def test_infer_features_recognises_image_magic():
    feats = infer_features({"a": png(1), "b": b"\x00raw", "c": np.int64(3), "d": np.float32(1.5)})
    assert type(feats["a"]).__name__ == "Image"
    assert feats["b"].dtype == "binary" and feats["c"].dtype == "int64" and feats["d"].dtype == "float64"


def test_uses_features_of_the_iterable(tmp_path):
    class Piece:
        features = Features({"label": Value("int32")})

        def __iter__(self):
            return iter([{"label": 1}, {"label": 2}])

    ds = write_lance(Piece(), tmp_path / "f")
    assert ds.features["label"].dtype == "int32"
