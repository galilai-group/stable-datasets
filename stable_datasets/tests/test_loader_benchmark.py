"""``benchmarks.loader`` runs end to end on the CPU at a tiny size and writes its three reports."""

# ruff: noqa: E402  (the imports follow the importorskip checks)

import csv
import json

import pytest


pytest.importorskip("numba")
pytest.importorskip("torchvision")

from benchmarks import loader


def test_the_benchmark_writes_json_csv_and_markdown_and_the_selective_decode_triggers(tmp_path):
    loader.main(
        [
            *("--out", str(tmp_path)),
            *("--arms", "p1", "materialized"),
            *("--devices", "cpu"),
            *("--n", "32"),
            *("--batch-size", "8"),
            *("--rounds", "1", "--warmup", "1", "--min-batches", "1", "--min-seconds", "0"),
            *("--workers", "0", "--materialized-workers", "0"),
        ]
    )
    cells = json.loads((tmp_path / "results.json").read_text())["cells"]
    assert [(c["arm"], c["impl"]) for c in cells] == [
        ("p1", "sds"),
        ("p1", "tv2"),
        ("materialized", "plain-rows"),
        ("materialized", "restart-overwrite"),
        ("materialized", "restart-keep-source"),
        ("materialized", "tv2"),
    ]
    by = {c["impl"]: c for c in cells if c["arm"] == "materialized"}
    assert by["plain-rows"]["unit_ratio"] == 1.0 and by["plain-rows"]["decode"] == "none"
    assert by["restart-overwrite"]["unit_ratio"] < by["restart-keep-source"]["unit_ratio"] < 1.0
    assert by["restart-overwrite"]["view"] == "img2d.sparse_patches.cpu"
    assert by["restart-keep-source"]["view"] == "img2d.dense_ssl.cpu"
    with open(tmp_path / "results.csv") as f:
        assert len(list(csv.DictReader(f))) == len(cells)
    assert "## materialized" in (tmp_path / "report.md").read_text()
