"""``ResizedImageStorage``: restart-coded reduced JPEG rows."""

# ruff: noqa: E402  (the imports follow the importorskip checks)

from __future__ import annotations

import io
import json

import numpy as np
import pytest


pytest.importorskip("numba")
from PIL import Image as PILImage

from stable_datasets.codecs import jpeg_restart
from stable_datasets.core.cache import open_cache
from stable_datasets.core.dataset import StableDataset
from stable_datasets.core.schema import ClassLabel, DatasetInfo, Features, Image, Value
from stable_datasets.storage import ResizedImageStorage


NAMES = ["a", "b", "c"]
FEATURES = Features({"image": Image(), "label": ClassLabel(names=NAMES), "id": Value("int64")})


def png(i: int, size: tuple[int, int]) -> bytes:
    """A smooth picture (so JPEG chroma upsampling differences stay small)."""
    yy, xx = np.mgrid[: size[1], : size[0]]
    arr = np.stack([xx * 3 + i * 8, yy * 4 + i * 6, (xx + yy) * 2 + i * 9], -1).clip(0, 255).astype(np.uint8)
    out = io.BytesIO()
    PILImage.fromarray(arr).save(out, "PNG")
    return out.getvalue()


def build(tmp_path, storage: ResizedImageStorage, *, n=12, size=(48, 36), features=FEATURES) -> StableDataset:
    rows = [{"image": png(i, size), "label": i % 3, "id": i} for i in range(n)]
    meta = storage.write(enumerate(rows), features, str(tmp_path / "store"))
    opened = open_cache(meta.cache_dir, features)
    return StableDataset(
        features=features,
        info=DatasetInfo(features=features),
        backend=opened.backend,
        num_rows=opened.num_rows,
        storage=opened.storage,
    )


def decode(data: bytes) -> np.ndarray:
    return np.asarray(PILImage.open(io.BytesIO(data)).convert("RGB"))


def restart_coded(data: bytes) -> bool:
    buf = np.frombuffer(data, np.uint8)
    off = np.array([0, len(buf)], np.int64)
    _, _, ok = jpeg_restart.segment_lengths(buf, off, jpeg_restart.probe(buf, off))
    return bool(ok.all())


# -- the layout -------------------------------------------------------------------------------------------------------


def test_write_and_open_round_trip(tmp_path):
    ds = build(tmp_path, ResizedImageStorage(max_side=24, quality=80))
    assert len(ds) == 12 and ds.storage == ResizedImageStorage(max_side=24, quality=80, columns=("image",))
    meta = json.loads((tmp_path / "store" / "_metadata.json").read_text())
    assert meta["layout"] == "resized-images"
    assert meta["resized-images"] == {"max_side": 24, "quality": 80, "restart_interval": 1, "columns": ["image"]}
    stored = ds.column("image")
    for i, data in enumerate(stored):
        assert restart_coded(data) and decode(data).shape == (18, 24, 3)
        assert ds[i]["label"] == i % 3 and ds[i]["id"] == i


def test_images_are_only_ever_made_smaller(tmp_path):
    ds = build(tmp_path, ResizedImageStorage(max_side=200), size=(48, 36))
    assert decode(ds.column("image")[0]).shape == (36, 48, 3)


def test_columns_option_converts_only_those(tmp_path):
    features = Features({"left": Image(), "right": Image(), "id": Value("int64")})
    rows = [{"left": png(i, (40, 40)), "right": png(i + 7, (40, 40)), "id": i} for i in range(4)]
    storage = ResizedImageStorage(max_side=10, columns=("left",))
    meta = storage.write(enumerate(rows), features, str(tmp_path / "two"))
    backend = open_cache(meta.cache_dir, features).backend
    row = backend.take(np.array([0])).rows()[0]
    assert decode(row["left"]).shape == (10, 10, 3) and restart_coded(row["left"])
    assert row["right"][:8] == b"\x89PNG\r\n\x1a\n" and decode(row["right"]).shape == (40, 40, 3), "untouched"


def test_the_image_column_is_a_blob_column_and_reads_back_as_bytes(tmp_path):
    ds = build(tmp_path, ResizedImageStorage(), size=(32, 32))
    assert ds._backend.blob_columns == ["image"]
    images = ds.column("image")
    assert len(images) == 12 and all(bytes(b)[:2] == b"\xff\xd8" for b in images)
    assert ds[5]["image"].size == (32, 32)
    assert [bytes(b) for b in ds.select([4, 1]).column("image")] == [bytes(images[4]), bytes(images[1])]


# -- one primitive: the storage and materialize write the same bytes -----------------------------------------------------------


def test_storage_and_materialize_share_the_same_transcode(tmp_path):
    from stable_datasets.codecs import ImagePrep

    ds = build(tmp_path, ResizedImageStorage(max_side=20, quality=75), size=(48, 36))
    for i, data in enumerate(ds.column("image")):
        assert data == ImagePrep.prepare(png(i, (48, 36)), max_side=20, quality=75)
