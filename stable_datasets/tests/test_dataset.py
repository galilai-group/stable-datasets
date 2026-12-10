"""StableDataset: lazy file-backed access, pickling, views (slice/select/shuffle/split), formats, column ops, map/filter."""

import pickle

import numpy as np
import pytest
from PIL import Image as PILImage

from stable_datasets.core.dataset import StableDataset
from stable_datasets.core.schema import (
    ClassLabel,
    DatasetInfo,
    DatasetSource,
    Features,
    Image,
    Sequence,
    Value,
    Version,
    infer_feature,
)
from stable_datasets.core.splits import Split, SplitGenerator
from stable_datasets.core.utils import BaseDatasetBuilder
from stable_datasets.tests._caches import cached_dataset


def _make_ds(tmp_path, name="cache", n=10, rows_per_fragment=5):
    """A small cached StableDataset (fragments of rows_per_fragment rows)."""
    features = Features({"x": Value("int32"), "label": ClassLabel(names=["a", "b"])})

    def gen():
        for i in range(n):
            yield i, {"x": i, "label": i % 2}

    return cached_dataset(gen(), features, tmp_path / name, rows_per_fragment=rows_per_fragment, batch_size=5)


class _TinyBuilder(BaseDatasetBuilder):
    VERSION = Version("0.0.0")
    SOURCE = DatasetSource(homepage="https://example.com", citation="TBD", assets={})

    def _info(self):
        return DatasetInfo(features=Features({"x": Value("int32")}))

    def _split_generators(self):
        return [SplitGenerator(name=Split.TRAIN, gen_kwargs={"n": 5})]

    def _iter_examples(self, n):
        for i in range(n):
            yield i, {"x": i}


def _make_image_cache(tmp_path, n=5):
    features = Features({"image": Image(), "label": Value("int32")})

    def gen():
        for i in range(n):
            yield i, {"image": PILImage.new("RGB", (4, 4), color=(i * 10, i * 10, i * 10)), "label": i}

    return cached_dataset(
        gen(), features, tmp_path / "img_cache", rows_per_fragment=5, batch_size=5, info=DatasetInfo(features=features)
    )


def _xs(ds):
    return [ds[i]["x"] for i in range(len(ds))]


def test_access_is_lazy_file_backed_and_bounds_checked(tmp_path):
    ds = _make_ds(tmp_path, n=5)
    assert ds._backend.is_file_backed and len(ds) == 5 and ds._backend.is_file_backed
    assert [ds[i]["x"] for i in range(5)] == list(range(5)) and ds[-1]["x"] == 4 and ds[-5]["x"] == 0
    assert [r["x"] for r in ds] == list(range(5))
    for bad in (5, -6):
        with pytest.raises(IndexError):
            ds[bad]
    assert _make_ds(tmp_path, "one", n=100, rows_per_fragment=None)._backend.num_shards == 1


def test_pickles_by_reference_and_keeps_views_features_and_laziness(tmp_path):
    ds = _make_ds(tmp_path, n=10)
    _ = ds[0]
    assert "table" not in ds.__getstate__() and len(pickle.dumps(ds)) < 4096
    clone = pickle.loads(pickle.dumps(ds))
    assert clone._backend.is_file_backed and len(clone) == 10 and clone[3]["x"] == 3
    assert clone.features["label"].names == ["a", "b"]
    sub = pickle.loads(pickle.dumps(ds.select([3, 1, 4])))
    assert sub._indices is not None and _xs(sub) == [3, 1, 4]


def test_views_slice_select_shuffle_filter_and_split_stay_indexed_and_compose(tmp_path):
    ds = _make_ds(tmp_path, n=10)
    sliced = ds[2:5]
    assert isinstance(sliced, StableDataset) and sliced._indices is not None and sliced._backend.is_file_backed
    assert _xs(sliced) == [2, 3, 4]
    assert _xs(ds.select([3, 1, 4, 1, 5]).select([0, 2])) == [3, 4]
    assert sorted(_xs(ds.shuffle(seed=42))) == list(range(10))
    assert _xs(ds.filter(lambda row: row["x"] % 2 == 0)) == [0, 2, 4, 6, 8]
    assert _xs(ds.filter(lambda b: [v > 5 for v in b["x"]], batched=True, batch_size=3)) == [6, 7, 8, 9]
    splits = ds.train_test_split(test_size=0.3, seed=42)
    parts = [set(_xs(splits[k])) for k in ("train", "test")]
    assert parts[0] & parts[1] == set() and parts[0] | parts[1] == set(range(10))
    assert all(splits[k]._backend.is_file_backed and splits[k]._indices is not None for k in splits)


def test_builder_produces_a_lazy_dataset(tmp_path):
    ds = _TinyBuilder(split="train", processed_cache_dir=str(tmp_path))
    assert ds._backend.is_file_backed and len(ds) == 5 and len(pickle.dumps(ds)) < 4096


def test_format_and_transform_survive_views_and_getitems(tmp_path):
    ds = _make_image_cache(tmp_path)
    assert ds.with_format("numpy")[0]["image"].shape == (4, 4, 3)
    assert isinstance(ds.with_format("raw")[0]["image"], bytes)
    numpy_ds = ds.with_format("numpy")
    for view in (numpy_ds.select([0, 2]), numpy_ds.shuffle(seed=42)):
        assert isinstance(view[0]["image"], np.ndarray)
    rows = ds.__getitems__([4, 1, 4, 0])
    assert [row["label"] for row in rows] == [4, 1, 4, 0] and all(hasattr(row["image"], "size") for row in rows)
    plain = _make_ds(tmp_path, n=5)
    assert plain.with_transform(lambda row: {**row, "x": row["x"] + 1})[4]["x"] == 5
    picked = _make_ds(tmp_path, "view", n=10).select([7, 2, 7, 0, 5])
    assert [row["x"] for row in picked.__getitems__([3, 0, 2, 4])] == [0, 7, 7, 5]


def test_torch_format_gives_chw_tensors_row_and_batch(tmp_path):
    torch = pytest.importorskip("torch")
    ds = _make_image_cache(tmp_path).with_format("torch")
    row = ds[0]
    assert isinstance(row["image"], torch.Tensor) and row["image"].shape == (3, 4, 4)
    assert isinstance(row["label"], torch.Tensor)
    assert [tuple(r["image"].shape) for r in ds.__getitems__([3, 1])] == [(3, 4, 4)] * 2


def test_column_mutations_leave_the_original_untouched_and_work_on_views(tmp_path):
    ds = _make_ds(tmp_path, n=10)
    assert ds.column_names == ["x", "label"] and ds.num_rows == 10
    assert ds.remove_columns("label").column_names == ds.remove_columns(["label"]).column_names == ["x"]
    assert "label" not in ds.remove_columns("label")[0] and ds.column_names == ["x", "label"]
    assert ds.rename_column("label", "target").column_names == ["x", "target"]
    assert ds.rename_columns({"x": "value", "label": "target"}).column_names == ["value", "target"]
    added = ds.add_column("idx", list(range(10)))
    assert added[4]["idx"] == 4 and isinstance(added.features["idx"], Value)
    view = ds.select([0, 2, 4]).add_column("idx", [10, 20, 30])
    assert len(view) == 3 and view[2]["idx"] == 30
    train = ds.train_test_split(test_size=0.3, seed=42)["train"]
    assert train.add_column("sample_idx", list(range(len(train))))[0]["sample_idx"] == 0


def test_map_row_batched_with_indices_and_on_views(tmp_path):
    ds = _make_ds(tmp_path, n=10)
    doubled = ds.map(lambda row: {"x": row["x"] * 2, "label": row["label"]})
    assert doubled._backend.is_file_backed and _xs(doubled) == [2 * i for i in range(10)]
    batched = ds.map(lambda b: {"x": [v + 10 for v in b["x"]], "label": b["label"]}, batched=True, batch_size=4)
    assert _xs(batched) == [10 + i for i in range(10)]
    indexed = ds.map(lambda row, idx: {"x": row["x"], "label": row["label"], "idx": idx}, with_indices=True)
    assert indexed[4]["idx"] == 4
    assert ds.map(lambda row: {"x": row["x"]}, remove_columns=["label"]).column_names == ["x"]
    view = ds.select([3, 1, 4])
    assert _xs(view.map(lambda row: {"x": row["x"] + 100, "label": row["label"]})) == [103, 101, 104]
    assert _xs(
        view.map(lambda b: {"x": [v * 3 for v in b["x"]], "label": b["label"]}, batched=True, batch_size=2)
    ) == [
        9,
        3,
        12,
    ]
    out_dir = tmp_path / "map_output"
    ds.map(lambda row: {"x": row["x"], "label": row["label"]}, cache_dir=out_dir)
    assert (out_dir / "_metadata.json").exists()


def test_feature_inference_from_added_columns():
    import pyarrow as pa

    assert isinstance(infer_feature(pa.list_(pa.int64())), Sequence)
    with pytest.raises(TypeError, match="Cannot infer"):
        infer_feature(pa.struct([pa.field("a", pa.int32())]))


def test_arrow_free_api(tmp_path):
    features = Features({"x": Value("float32"), "label": ClassLabel(names=["a", "b"])})
    ds = StableDataset.from_dict({"x": np.array([0.5, 1.5, 2.5]), "label": [1, 0, 1]}, features)
    assert len(ds) == 3 and ds[1] == {"x": 1.5, "label": 0}
    ds = _make_ds(tmp_path, n=10)
    x = ds.column("x")
    assert isinstance(x, np.ndarray) and x.tolist() == list(range(10))
    assert ds.select([7, 2, 7]).column("x").tolist() == [7, 2, 7]
    assert ds.shuffle(0).column("label").tolist() == [r["label"] for r in ds.shuffle(0)]
    with pytest.raises(KeyError):
        ds.column("nope")
    assert not hasattr(ds.select([3, 1]), "table")
    with pytest.raises(TypeError, match="table"):
        StableDataset(features, DatasetInfo(features=features), table=object())
    import stable_datasets.core.dataset as d
    import stable_datasets.core.formatting as f

    assert all("pa" not in vars(mod) and "pyarrow" not in vars(mod) for mod in (d, f))
