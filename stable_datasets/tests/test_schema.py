"""Tests for schema containers and metadata helpers."""

from collections import OrderedDict

from stable_datasets.core.schema import Features, Value


def test_features_is_explicitly_ordered():
    features = Features()
    features["b"] = Value("int32")
    features["a"] = Value("int32")

    assert isinstance(features, OrderedDict)
    assert list(features.keys()) == ["b", "a"]
    assert features.fingerprint_data() == "{'b': Value('int32'), 'a': Value('int32')}"


def test_features_arrow_schema_preserves_insertion_order():
    features = Features({"image": Value("binary"), "label": Value("int32")})

    schema = features.to_arrow_schema()

    assert schema.names == ["image", "label"]


def test_class_label_fingerprint_keeps_every_name():
    from stable_datasets.core.schema import ClassLabel, Sequence

    names = [f"class_{i}" for i in range(10)]
    renamed = [*names[:-1], "other"]

    assert repr(ClassLabel(names=names)) == repr(ClassLabel(names=renamed))
    assert (
        Features({"y": ClassLabel(names=names)}).fingerprint_data()
        != Features({"y": ClassLabel(names=renamed)}).fingerprint_data()
    )
    assert (
        Features({"y": Sequence(ClassLabel(names=names))}).fingerprint_data()
        != Features({"y": Sequence(ClassLabel(names=renamed))}).fingerprint_data()
    )


def test_mask_audio_series_roundtrip_in_lance(tmp_path):
    import numpy as np
    import torch

    from stable_datasets import Audio, DatasetInfo, Mask, Sequence, Series, StableDataset
    from stable_datasets.core.cache import open_cache
    from stable_datasets.storage.rows import write_lance_cache

    features = Features(
        {
            "mask": Mask(dtype="uint8"),
            "masks16": Sequence(Mask(dtype="uint16")),
            "audio": Audio(sample_rate=16000),
            "series": Series(dtype="float32"),
        }
    )
    mask8 = np.array([[0, 1, 2], [2, 1, 0]], dtype=np.uint8)
    mask16_a = np.array([[1, 500], [999, 2]], dtype=np.uint16)
    mask16_b = np.array([[0, 1], [1, 0]], dtype=np.uint16)
    wave = np.linspace(-1.0, 1.0, 32, dtype=np.float32).reshape(16, 2)
    ts = np.arange(12, dtype=np.float32).reshape(4, 3)

    def gen():
        yield (
            0,
            {
                "mask": mask8,
                "masks16": [mask16_a, mask16_b],
                "audio": {"array": wave, "sample_rate": 16000},
                "series": ts,
            },
        )

    cache_dir = tmp_path / "features_cache"
    write_lance_cache(gen(), features, cache_dir)
    opened = open_cache(cache_dir, features)
    ds = StableDataset(
        features=features,
        info=DatasetInfo(features=features),
        backend=opened.backend,
        num_rows=opened.num_rows,
        storage=opened.storage,
    )

    row = ds[0]
    assert row["mask"].dtype == np.uint8
    np.testing.assert_array_equal(row["mask"], mask8)
    assert len(row["masks16"]) == 2
    assert row["masks16"][0].dtype == np.uint16
    np.testing.assert_array_equal(row["masks16"][0], mask16_a)
    np.testing.assert_array_equal(row["masks16"][1], mask16_b)
    assert row["audio"]["sample_rate"] == 16000
    np.testing.assert_array_equal(row["audio"]["array"], wave)
    np.testing.assert_array_equal(row["series"], ts)

    raw = ds.with_format("raw")[0]
    assert raw["mask"].startswith(b"\x89PNG\r\n\x1a\n")
    assert all(m.startswith(b"\x89PNG\r\n\x1a\n") for m in raw["masks16"])

    trow = ds.with_format("torch")[0]
    assert trow["mask"].dtype == torch.uint8
    np.testing.assert_array_equal(trow["mask"].numpy(), mask8)
    assert trow["masks16"][0].dtype == torch.uint16
    np.testing.assert_array_equal(trow["masks16"][0].numpy(), mask16_a)
    assert trow["audio"]["sample_rate"] == 16000
    assert trow["audio"]["array"].dtype == torch.float32
    np.testing.assert_array_equal(trow["audio"]["array"].numpy(), wave)
    assert trow["series"].dtype == torch.float32
    np.testing.assert_array_equal(trow["series"].numpy(), ts)
