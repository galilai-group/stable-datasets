"""Shared checks for the time-series builder tests (the generic offline helpers live in ``images/_contract.py``)."""

from __future__ import annotations

import numpy as np

from stable_datasets.tests.images._contract import (  # noqa: F401  (re-exported for the time-series tests)
    assert_cache_reopens_offline,
    builder_instance,
    offline_kwargs,
    patch_download,
)


PRICE_BAR_KEYS = {"date", "open", "high", "low", "close", "volume"}


def assert_chronological_splits(splits, sizes):
    """``splits`` maps a split name to its examples. Check each size, and that dates never overlap and strictly
    follow train < validation < test."""
    assert {name: len(examples) for name, examples in splits.items()} == sizes
    dates = {name: {example["date"] for _, example in examples} for name, examples in splits.items()}
    assert dates["train"].isdisjoint(dates["validation"]) and dates["train"].isdisjoint(dates["test"])
    assert dates["validation"].isdisjoint(dates["test"])
    assert max(dates["train"]) < min(dates["validation"]) and max(dates["validation"]) < min(dates["test"])


def assert_real_price_bars(cls, sizes, *, extra_keys):
    """Download ``cls`` and check split sizes, bar schema, sane prices, and chronological order across splits."""
    datasets = {split: cls(split=split) for split in sizes}
    for split, dataset in datasets.items():
        assert len(dataset) == sizes[split]
        example = dataset[0]
        assert set(example) == PRICE_BAR_KEYS | set(extra_keys)
        assert example["open"] > 0 and example["close"] > 0 and example["high"] >= example["low"]
        assert example["volume"] >= 0
    last = {name: max(row["date"] for row in ds) for name, ds in datasets.items()}
    first = {name: min(row["date"] for row in ds) for name, ds in datasets.items()}
    assert last["train"] < first["validation"] and last["validation"] < first["test"]


def assert_finite_float32_series(series, shape):
    series = np.asarray(series)
    assert series.shape == shape and series.dtype == np.float32 and np.isfinite(series).all()
