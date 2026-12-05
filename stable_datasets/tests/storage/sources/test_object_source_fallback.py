"""Without ``obstore`` an ``ObjectSource`` reads ``http(s)`` ranges through ``requests`` (one ``PerformanceWarning``) and
every other remote scheme says what to install."""

from __future__ import annotations

import warnings

import numpy as np
import pytest

import stable_datasets.storage.sources._store as store_module
from stable_datasets.core.fallbacks import PerformanceWarning, active_fallbacks
from stable_datasets.storage.sources import ObjectSource
from stable_datasets.tests.storage.sources.range_server import range_server


@pytest.fixture
def no_obstore(monkeypatch):
    def missing(*, required: bool = True):
        if required:
            raise ImportError(
                "remote object stores (s3://, gs://, az://, http(s)://) need obstore, which is not installed: "
                f"{store_module.INSTALL_HINT}"
            )
        return None

    monkeypatch.setattr(store_module, "obstore_module", missing)


@pytest.fixture(scope="module")
def blob():
    return np.random.default_rng(0).integers(0, 256, 50_000, dtype=np.uint8).tobytes()


def test_http_reads_fall_back_to_requests_with_one_warning(no_obstore, blob):
    with range_server({"pack.bin": blob}) as server:
        src = ObjectSource([f"{server.url}/pack.bin"], coalesce_gap=10)
        with warnings.catch_warnings(record=True) as rec:
            warnings.simplefilter("always")
            for _ in range(3):
                buf, start = src.read_ranges([0, 0, 0], [0, 5, 30_000], [4, 4, 100])
        warned = [w for w in rec if issubclass(w.category, PerformanceWarning)]
        assert len(warned) == 1 and "pip install 'stable-datasets[remote]'" in str(warned[0].message)
        assert "remote:obstore" in active_fallbacks()
        assert buf[start[0] : start[0] + 4].tobytes() == blob[:4]
        assert buf[start[2] : start[2] + 100].tobytes() == blob[30_000:30_100]
        assert sorted(server.requests[:2]) == ["bytes=0-8", "bytes=30000-30099"]
        assert src.file_size(0) == len(blob) and src.stats().requests == 6


def test_the_fallback_retries_a_server_error_and_rejects_a_server_that_ignores_ranges(no_obstore, blob):
    with range_server({"pack.bin": blob}) as server:
        src = ObjectSource([f"{server.url}/pack.bin"], backoff=0.001)
        server.fail_next = 2
        assert src.read_ranges([0], [10], [10])[0].tobytes() == blob[10:20] and src.stats().retries == 2
        with pytest.raises(FileNotFoundError):
            ObjectSource([f"{server.url}/missing.bin"]).read_ranges([0], [0], [1])
    with range_server({"pack.bin": blob}, honor_ranges=False) as server:
        with pytest.raises(ValueError, match="ignored the Range header"):
            ObjectSource([f"{server.url}/pack.bin"]).read_ranges([0], [10], [10])


@pytest.mark.parametrize("uri", ["s3://bucket/k", "gs://bucket/k", "az://container/k"])
def test_other_schemes_need_obstore(no_obstore, uri):
    with pytest.raises(ImportError, match=r"stable-datasets\[remote\]"):
        ObjectSource([uri]).read_ranges([0], [0], [1])


def test_staging_needs_obstore(no_obstore, tmp_path):
    from stable_datasets.storage.sources import stage_files

    with pytest.raises(ImportError, match=r"stable-datasets\[remote\]"):
        stage_files({"a": b"x"}, "https://host/ds")
