"""SP500: raw OHLCV bars with chronological train/validation/test splits."""

import numpy as np
import pandas as pd

from stable_datasets.core.splits import Split
from stable_datasets.tests.timeseries._contract import (
    assert_chronological_splits,
    assert_real_price_bars,
    builder_instance,
)
from stable_datasets.timeseries.SP500 import SP500


def create_sample_data(tmp_path, n_days=100):
    dates = pd.date_range("2020-01-01", periods=n_days)
    rows = [
        {
            "date": date,
            "Name": ticker,
            "open": 100.0 + i,
            "high": 102.0 + i,
            "low": 99.0 + i,
            "close": 101.0 + i,
            "volume": 1000 + i,
        }
        for ticker in ["AAPL", "MSFT"]
        for i, date in enumerate(dates)
    ]
    csv_path = tmp_path / "stocks.csv"
    pd.DataFrame(rows).to_csv(csv_path, index=False)
    return csv_path


def test_sp500_preserves_raw_values_and_splits_chronologically(tmp_path):
    csv_path = create_sample_data(tmp_path)
    builder = builder_instance(SP500)
    splits = {
        name: list(builder._iter_examples(csv_path, split))
        for name, split in [("train", Split.TRAIN), ("validation", Split.VALIDATION), ("test", Split.TEST)]
    }
    # 100 dates with 2 stocks per date, split 70/15/15 by date.
    assert_chronological_splits(splits, {"train": 140, "validation": 30, "test": 30})
    assert {example["ticker"] for _, example in splits["train"]} == {"AAPL", "MSFT"}
    first = splits["train"][0][1]
    assert first == {
        "date": "2020-01-01",
        "ticker": "AAPL",
        "open": 100.0,
        "high": 102.0,
        "low": 99.0,
        "close": 101.0,
        "volume": 1000,
    }, "the original values are not normalized"
    assert all(np.isfinite(example["close"]) for _, example in splits["train"])


def test_sp500_real_data():
    assert_real_price_bars(SP500, {"train": 429550, "validation": 94343, "test": 95136}, extra_keys={"ticker"})
