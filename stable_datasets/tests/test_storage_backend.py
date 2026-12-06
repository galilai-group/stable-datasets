"""StorageBackend protocol, run on both backends: an in-memory table and a Lance cache (``write_lance_cache``).

A test that passes on one and fails on the other is a protocol leak into :class:`StableDataset`."""

from __future__ import annotations

import json
import pickle
from collections.abc import Callable

import numpy as np
import pyarrow as pa
import pytest

from stable_datasets.core.dataset import StableDataset
from stable_datasets.core.schema import ClassLabel, DatasetInfo, DatasetSource, Features, Value
from stable_datasets.storage.backends import Columns
from stable_datasets.storage.backends.lance_rows import LanceBackend
from stable_datasets.storage.rows import write_lance_cache


BackendKind = str  # "table" | "lance"


@pytest.fixture(params=["table", "lance"], ids=["table", "lance"])
def make_ds(request, tmp_path) -> Callable[..., StableDataset]:
    """Builds a StableDataset of ``n`` rows (``x`` = row id, ``label`` = x % 2) on the parameterized backend."""
    kind: BackendKind = request.param

    def _make(n: int = 10, batch_size: int = 5) -> StableDataset:
        features = Features({"x": Value("int32"), "label": ClassLabel(names=["a", "b"])})
        info = DatasetInfo(features=features)

        def gen():
            for i in range(n):
                yield i, {"x": i, "label": i % 2}

        if kind == "table":
            from stable_datasets.core.cache import encode_example

            rows = [encode_example(ex, features) for _, ex in gen()]
            return StableDataset.from_dict({k: [r[k] for r in rows] for k in features}, features, info)
        elif kind == "lance":
            lance_dir = tmp_path / f"lance_cache_{n}"
            lance_meta = write_lance_cache(gen(), features, lance_dir, batch_size=batch_size)
            backend = LanceBackend(uri=lance_dir)
            num_rows = lance_meta.num_rows
        else:
            raise AssertionError(f"unknown backend {kind}")

        return StableDataset(features=features, info=info, backend=backend, num_rows=num_rows)

    _make.kind = kind  # type: ignore[attr-defined]
    return _make


def test_getitems_numpy_indices_and_full_pass(make_ds):
    ds = make_ds(n=17, batch_size=5)
    assert [r["x"] for r in ds.__getitems__([7, 2, 7, 0])] == [7, 2, 7, 0] and ds.__getitems__([]) == []
    assert sorted(row["x"] for row in ds) == list(range(17))
    assert ds[np.int64(3)]["x"] == 3 and ds[np.int32(-1)]["x"] == 16
    assert ds.select([5, 1])[np.uint8(1)]["x"] == 1
    with pytest.raises(TypeError, match="Unsupported index type"):
        ds[1.0]


def test_indexed_view_iteration_filter_and_map_read_chunks_not_rows(make_ds, monkeypatch, tmp_path):
    view = make_ds(n=2100).select(np.arange(2099, -1, -1))
    calls = {"get_row": 0, "take": 0}
    backend = view._backend
    get_row, take = backend.get_row, backend.take
    monkeypatch.setattr(backend, "get_row", lambda idx: calls.update(get_row=calls["get_row"] + 1) or get_row(idx))
    monkeypatch.setattr(backend, "take", lambda ix: calls.update(take=calls["take"] + 1) or take(ix))

    assert [r["x"] for r in view] == list(range(2099, -1, -1))
    assert calls == {"get_row": 0, "take": 3}
    calls.update(get_row=0, take=0)
    kept = view.filter(lambda row: row["x"] % 3 == 0)
    assert calls == {"get_row": 0, "take": 3} and [r["x"] for r in kept][:3] == [2097, 2094, 2091]
    calls.update(get_row=0, take=0)
    mapped = view.map(
        lambda row, i: {"x": row["x"] + i, "label": row["label"]}, with_indices=True, cache_dir=tmp_path / "mapped"
    )
    assert calls == {"get_row": 1, "take": 3}, "one probe row infers the output features"
    assert {r["x"] for r in mapped} == {2099}


def test_pickle_roundtrip_keeps_rows_and_features(make_ds):
    ds2 = pickle.loads(pickle.dumps(make_ds(n=12)))
    assert len(ds2) == 12 and ds2[3]["x"] == 3 and ds2[11]["x"] == 11
    assert isinstance(ds2.features["label"], ClassLabel) and ds2.features["label"].names == ["a", "b"]


def test_take_and_slice_preserve_order_and_duplicates_across_shards(make_ds):
    ds = make_ds(n=12, batch_size=4)
    b = ds._backend
    assert b.num_rows == 12 and set(b.column_names) == {"x", "label"}
    sub = b.take([0, 3, 9])
    assert isinstance(sub, Columns) and type(sub["x"]) is list and sub.num_rows == 3 and sub["x"] == [0, 3, 9]
    assert b.take(np.array([1, 4, 7], dtype=np.int64))["x"] == [1, 4, 7]
    assert b.take([8, 1, 8, 5, 0, 11])["x"] == [8, 1, 8, 5, 0, 11], "several shards"
    assert make_ds(n=8, batch_size=16)._backend.take([6, 2, 6, 1])["x"] == [6, 2, 6, 1], "one shard"
    assert b.take([4, 5, 6])["x"] == b.slice(4, 3)["x"] == [4, 5, 6]


def test_column_iter_batches_and_no_arrow_across_the_boundary(make_ds):
    b = make_ds(n=23, batch_size=7)._backend
    x = b.column("x")
    assert isinstance(x, np.ndarray) and x.tolist() == list(range(23))
    assert b.column("label", np.array([3, 0, 3])).tolist() == [1, 0, 1]
    batches = list(b.iter_batches())
    assert sum(batch.num_rows for batch in batches) == 23
    for out in [b.take([1, 2]), b.slice(0, 3), *batches]:
        assert type(out) is Columns and all(type(v) is list for v in out.values())
        assert not any(type(x).__module__.startswith("pyarrow") for v in out.values() for x in v)


def test_derived_datasets_do_not_open_the_backend_so_dataloader_fork_stays_safe(make_ds):
    ds = make_ds(n=13)
    ds2 = ds.set_decode(False)
    assert ds._num_rows == ds2._num_rows == 13 and ds2._decode_images is False and ds2._backend is ds._backend
    backend = ds._backend
    if not hasattr(backend, "_ds"):
        pytest.skip("only meaningful for LanceBackend")
    assert backend._ds is None, "an opened Lance dataset in the parent would segfault forked workers"
    ds.with_format(None)
    ds.with_transform(lambda x: x)
    assert backend._ds is None


def _make_lance_builder_class():
    from stable_datasets.core.schema import Version
    from stable_datasets.core.splits import Split, SplitGenerator
    from stable_datasets.core.utils import BaseDatasetBuilder

    class _LanceBuilder(BaseDatasetBuilder):
        VERSION = Version("0.0.0")
        SOURCE = DatasetSource(homepage="https://example.com", citation="TBD", assets={})

        def _info(self):
            return DatasetInfo(features=Features({"x": Value("int32"), "label": ClassLabel(names=["a", "b", "c"])}))

        def _split_generators(self):
            return [SplitGenerator(name=Split.TRAIN, gen_kwargs={"n": 15})]

        def _iter_examples(self, n):
            for i in range(n):
                yield i, {"x": i, "label": i % 3}

    return _LanceBuilder


def test_builder_writes_a_lance_cache_and_hits_it_on_the_second_call(tmp_path):
    Builder = _make_lance_builder_class()
    ds = Builder(processed_cache_dir=tmp_path, download_dir=tmp_path / "dl", split="train")
    assert isinstance(ds._backend, LanceBackend)
    cache_dirs = [p for p in tmp_path.iterdir() if p.is_dir() and (p / "_metadata.json").exists()]
    assert len(cache_dirs) == 1
    meta = json.loads((cache_dirs[0] / "_metadata.json").read_text())
    assert meta["format"] == "lance" and meta["num_rows"] == 15
    assert (cache_dirs[0] / "_versions").exists() or (cache_dirs[0] / "data").exists()
    assert [ds[i]["label"] for i in range(15)] == [i % 3 for i in range(15)]
    again = Builder(processed_cache_dir=tmp_path, download_dir=tmp_path / "dl", split="train")
    assert [r["x"] for r in again] == list(range(15))


class TestLanceVersionPinning:
    def _write_two_versions(self, tmp_path):
        import lance

        features = Features({"x": Value("int32")})
        write_lance_cache(((i, {"x": i}) for i in range(4)), features, tmp_path / "lance")
        lance.write_dataset(pa.table({"x": pa.array([7, 8], type=pa.int32())}), str(tmp_path / "lance"), mode="append")
        return features

    def test_open_cache_pins_metadata_version_without_opening(self, tmp_path):
        from stable_datasets.core.cache import open_cache

        features = self._write_two_versions(tmp_path)
        backend = open_cache(tmp_path / "lance", features).backend
        worker_copy = pickle.loads(pickle.dumps(backend))

        assert backend._ds is None
        assert worker_copy.num_rows == 4
        assert worker_copy.version == 1
        assert worker_copy.column("x").tolist() == [0, 1, 2, 3]

    def test_pickled_copy_reads_the_version_the_parent_opened(self, tmp_path):
        import lance

        features = Features({"x": Value("int32")})
        write_lance_cache(((i, {"x": i}) for i in range(4)), features, tmp_path / "lance")
        backend = LanceBackend(uri=tmp_path / "lance")
        assert backend.num_rows == 4
        lance.write_dataset(pa.table({"x": pa.array([7], type=pa.int32())}), str(tmp_path / "lance"), mode="append")

        worker_copy = pickle.loads(pickle.dumps(backend))
        assert worker_copy.version == backend.version == 1
        assert worker_copy.num_rows == worker_copy._dataset.count_rows() == 4
