"""Small real stores (volumes at several chunk sizes, JPEG images at several sizes) built on local disk and the
measured cost of reading them, to check the simulator's predictions against."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
from PIL import Image as PILImage

from stable_datasets.core.cache import open_cache
from stable_datasets.core.dataset import StableDataset
from stable_datasets.core.schema import DatasetInfo, Features, Image, Value, Volume
from stable_datasets.storage import ResizedImageStorage, VolumeStorage


VOLUME_SHAPE = (64, 96, 96)
IMAGE_SHAPE = (384, 512)


def open_store(meta, features) -> StableDataset:
    opened = open_cache(meta.cache_dir, features)
    return StableDataset(
        features=features,
        info=DatasetInfo(features=features),
        backend=opened.backend,
        num_rows=opened.num_rows,
        storage=opened.storage,
        _cache_dir=Path(meta.cache_dir),
    )


def volumes(n: int = 24) -> list[np.ndarray]:
    rng = np.random.default_rng(0)
    z, y, x = np.mgrid[tuple(slice(0, s) for s in VOLUME_SHAPE)]
    return [
        (np.sin(x / 9 + i) * np.cos(y / 7) * 300 + z * 2 + rng.normal(size=VOLUME_SHAPE) * 20).astype(np.int16)
        for i in range(n)
    ]


def volume_store(root: Path, data: list[np.ndarray], chunk: int) -> tuple[StableDataset, int]:
    """``(dataset, bytes on disk)`` of ``data`` stored as ``chunk``-voxel chunks."""
    storage = VolumeStorage(chunk=chunk)
    features = storage.apply(Features({"image": Volume("int16", chunk=8)}))
    meta = storage.write(enumerate({"image": v} for v in data), features, str(root / f"chunk{chunk}"))
    size = sum(f.stat().st_size for f in (root / f"chunk{chunk}").rglob("*") if f.is_file())
    return open_store(meta, features), size


def images(n: int = 48) -> list[bytes]:
    rng = np.random.default_rng(0)
    h, w = IMAGE_SHAPE
    yy, xx = np.mgrid[:h, :w]
    out = []
    for i in range(n):
        arr = np.stack([np.sin(xx / 9 + i) * 90 + yy * 0.4, np.cos(yy / 11) * 80 + xx * 0.3, (xx + yy) * 0.5], -1)
        arr = (arr + 120 + rng.normal(size=(h, w, 3)) * 12).clip(0, 255).astype(np.uint8)
        buf = io.BytesIO()
        PILImage.fromarray(arr).save(buf, "PNG")
        out.append(buf.getvalue())
    return out


def image_store(root: Path, data: list[bytes], max_side: int) -> StableDataset:
    features = Features({"image": Image(), "id": Value("int64")})
    rows = ({"image": b, "id": i} for i, b in enumerate(data))
    meta = ResizedImageStorage(max_side=max_side).write(enumerate(rows), features, str(root / f"side{max_side}"))
    return open_store(meta, features)


def measure(dataset: StableDataset, transforms, batch_size: int, batches: int = 3, repeats: int = 3):
    """The loader and its fastest of ``repeats`` ``explain(analyze=True)`` runs (per-batch figures in ``.analyze``)."""
    loader = dataset.loader(batch_size, transforms=transforms, shuffle=True, seed=0)
    loader.explain(analyze=True, batches=batches)
    runs = [loader.explain(analyze=True, batches=batches).analyze for _ in range(repeats)]
    return loader, min(runs, key=lambda r: r.total_ms)
