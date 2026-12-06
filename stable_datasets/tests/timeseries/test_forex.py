"""Forex: raw EURUSD bars with chronological train/validation/test splits."""

import numpy as np
import pandas as pd

from stable_datasets.core.splits import Split
from stable_datasets.tests.timeseries._contract import (
    assert_chronological_splits,
    assert_real_price_bars,
    builder_instance,
)
from stable_datasets.timeseries.Forex import Forex


def create_sample_data(tmp_path, n_days=100):
    dates = pd.date_range("2020-01-01", periods=n_days)
    df = pd.DataFrame(
        {
            "Time": dates,
            "Open": np.linspace(1.10, 1.20, n_days),
            "High": np.linspace(1.11, 1.21, n_days),
            "Low": np.linspace(1.09, 1.19, n_days),
            "Close": np.linspace(1.10, 1.20, n_days),
            "Volume": np.arange(1000, 1000 + n_days),
        }
    )
    path = tmp_path / "forex.parquet"
    df.to_parquet(path, index=False)
    return path


def test_forex_preserves_raw_values_and_splits_chronologically(tmp_path):
    path = create_sample_data(tmp_path)
    builder = builder_instance(Forex)
    splits = {
        name: list(builder._iter_examples(path, split))
        for name, split in [("train", Split.TRAIN), ("validation", Split.VALIDATION), ("test", Split.TEST)]
    }
    assert_chronological_splits(splits, {"train": 70, "validation": 15, "test": 15})
    first = splits["train"][0][1]
    assert first["date"].startswith("2020-01-01") and first["pair"] == "EURUSD" and first["volume"] == 1000
    for column, expected in [("open", 1.10), ("high", 1.11), ("low", 1.09), ("close", 1.10)]:
        assert np.isclose(first[column], expected), "the original values are not normalized"


def test_forex_real_data():
    assert_real_price_bars(Forex, {"train": 3512, "validation": 753, "test": 753}, extra_keys={"pair"})
