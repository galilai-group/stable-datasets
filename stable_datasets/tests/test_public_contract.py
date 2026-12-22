"""The names a training package imports from the public surface, without reaching into private modules."""

import inspect
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from stable_datasets.codecs import (
    _NVCOMP_ALGORITHMS,
    MODE_COPY,
    MODE_F32_NORM,
    MODE_LUT,
    NVCOMP_ALGORITHMS,
    CanvasPlan,
    DecodedCanvas,
    GatherSpec,
    chunk_boxes,
    close_pools,
    finish_deferred_h264,
    gather,
    native,
    nvcomp_alignment,
    nvcomp_available,
    nvcomp_codec,
    nvcomp_decode,
    nvcomp_decode_into,
    zstd_native,
)
from stable_datasets.codecs import decompressor as pkg_decompressor
from stable_datasets.codecs.chunks import _decompressor
from stable_datasets.codecs.chunks import chunk_boxes as chunk_boxes_chunks
from stable_datasets.codecs.chunks import decompressor as chunks_decompressor
from stable_datasets.codecs.volume import chunk_boxes as chunk_boxes_volume
from stable_datasets.codecs.volume import decompressor as volume_decompressor
from stable_datasets.codecs.volume_gather import GatherSpec as GatherSpecModule
from stable_datasets.core.cache import default_processed_cache_dir
from stable_datasets.core.dataset import StableDataset
from stable_datasets.loading import CanvasPlan as LoadingCanvasPlan
from stable_datasets.loading import DecodedCanvas as LoadingCanvas
from stable_datasets.loading import close_pools as loading_close_pools
from stable_datasets.loading import decode_batch
from stable_datasets.loading import finish_deferred_h264 as loading_finish
from stable_datasets.loading.plan import DecodePlan
from stable_datasets.storage import (
    FAILED,
    ErrorPolicy,
    Formatter,
    MiB,
    ReadStats,
    SeriesPack,
    ShardFile,
    ShardResolver,
    TarFormatError,
    TarSample,
    check_digest,
    compression_of,
    detect_format,
    iter_members,
    iter_tar_samples,
    open_tar,
    parquet_shards,
    report,
    split_name,
)
from stable_datasets.storage import series_pack as series_pack_mod


def test_canvas_and_pool_lifecycle_are_public():
    assert LoadingCanvas is DecodedCanvas
    assert LoadingCanvasPlan is CanvasPlan
    assert loading_close_pools is close_pools
    assert loading_finish is finish_deferred_h264
    assert inspect.signature(decode_batch).parameters["prepared"].default is None
    assert callable(close_pools) and callable(finish_deferred_h264)


def test_decode_batch_forwards_prepared(monkeypatch):
    seen = {}

    def decode(plan, binding, buf, starts, *, device="cpu", prepared=None):
        seen["prepared"] = prepared
        seen["device"] = device
        return "canvas"

    entry = SimpleNamespace(fn=decode, is_available=lambda: True)
    monkeypatch.setattr("stable_datasets.codecs.registry.lookup_decode", lambda *args, **kwargs: entry)
    reads = SimpleNamespace(size=np.zeros(0, np.int64), read=np.zeros(0, np.int64), delta=np.zeros(0, np.int64))
    plan = SimpleNamespace(reads=reads)
    marker = object()
    from stable_datasets.codecs import RestartJpeg

    out = decode_batch(
        plan,
        np.zeros(0, np.uint8),
        "cpu",
        records=object(),
        codec=RestartJpeg(),
        prepared=marker,
    )
    assert out == "canvas" and seen["prepared"] is marker and seen["device"] == "cpu"
    with pytest.raises(TypeError, match="prepared"):
        decode_batch(
            plan, np.zeros(0, np.uint8), records=object(), codec=RestartJpeg(), reference=True, prepared=marker
        )


def test_series_pack_names():
    from stable_datasets.storage.series_pack import ReadStats as ModStats
    from stable_datasets.storage.series_pack import SeriesPack as ModPack
    from stable_datasets.storage.series_pack import series_pack

    assert series_pack_mod.series_pack is series_pack
    assert callable(series_pack)
    assert SeriesPack is ModPack and ReadStats is ModStats


def test_volume_gather_and_nvcomp_names():
    assert (MODE_COPY, MODE_F32_NORM, MODE_LUT) == (0, 1, 2)
    assert GatherSpec is GatherSpecModule
    assert callable(native) and callable(gather) and isinstance(zstd_native(), bool)
    assert NVCOMP_ALGORITHMS is _NVCOMP_ALGORITHMS and NVCOMP_ALGORITHMS["zstd"] == "Zstd"
    assert callable(nvcomp_available) and callable(nvcomp_codec) and callable(nvcomp_alignment)
    assert callable(nvcomp_decode) and callable(nvcomp_decode_into)
    grid = chunk_boxes((4, 6), (2, 4))
    assert chunk_boxes_chunks is chunk_boxes is chunk_boxes_volume
    assert grid.shape == (4, 4)
    assert pkg_decompressor is chunks_decompressor is volume_decompressor
    assert _decompressor is chunks_decompressor
    assert chunks_decompressor("none")(b"\x01\x02") == b"\x01\x02"
    with pytest.raises(ValueError, match="compression"):
        chunks_decompressor("not-a-codec")


def test_shard_streaming_names():
    assert MiB == 1 << 20
    assert FAILED is not None
    assert Formatter.__name__ == "Formatter" and ErrorPolicy.__name__ == "ErrorPolicy"
    assert ShardFile.__name__ == "ShardFile" and ShardResolver.__name__ == "ShardResolver"
    assert callable(check_digest) and callable(detect_format) and callable(report)
    assert TarFormatError.__name__ == "TarFormatError" and TarSample.__name__ == "TarSample"
    assert callable(iter_tar_samples) and callable(open_tar) and callable(compression_of)
    assert callable(iter_members) and callable(split_name)
    assert hasattr(parquet_shards, "read_info") and hasattr(parquet_shards, "open_file")


def test_processed_cache_dir(monkeypatch, tmp_path):
    monkeypatch.delenv("STABLE_DATASETS_CACHE_DIR", raising=False)
    assert default_processed_cache_dir() == Path.home() / ".stable-datasets" / "processed"
    monkeypatch.setenv("STABLE_DATASETS_CACHE_DIR", str(tmp_path))
    assert default_processed_cache_dir() == tmp_path / "processed"


def test_materialize_takes_spec_or_storage():
    params = inspect.signature(StableDataset.materialize).parameters
    assert list(params)[:2] == ["self", "spec"]
    assert params["spec"].default is None and params["spec"].kind is inspect.Parameter.POSITIONAL_OR_KEYWORD
    assert params["storage"].kind is inspect.Parameter.KEYWORD_ONLY
    assert params["inplace"].default is False
    assert DecodePlan.__name__ == "DecodePlan"
