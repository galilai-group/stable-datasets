"""Small WebDataset ``.tar`` and Parquet shards for the streaming tests. Sample ``i`` has label ``i`` and an image of its own."""

from __future__ import annotations

import gzip
import io
import tarfile
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import zstandard
from PIL import Image as PILImage


def png(i: int, size: int = 16, noise: bool = True) -> bytes:
    """A PNG whose pixels are a function of ``i`` (noise makes it incompressible, so shards have real size)."""
    rng = np.random.default_rng(i)
    arr = (
        rng.integers(0, 256, (size, size, 3), dtype=np.uint8) if noise else np.full((size, size, 3), i % 256, np.uint8)
    )
    buf = io.BytesIO()
    PILImage.fromarray(arr).save(buf, "PNG")
    return buf.getvalue()


def tar_bytes(ids, *, size: int = 16, extra: bool = False) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tf:
        for i in ids:
            members = [("png", png(i, size)), ("cls", str(i).encode())]
            if extra:
                members.append(("txt", f"sample {i}".encode()))
                members.append(("json", b'{"unused": true}'))
            for ext, data in members:
                info = tarfile.TarInfo(f"{i:06d}.{ext}")
                info.size = len(data)
                tf.addfile(info, io.BytesIO(data))
    return buf.getvalue()


def make_tar_shards(
    directory: Path, num_shards: int = 4, per_shard: int = 9, *, suffix: str = ".tar", size: int = 16, extra=False
) -> list[Path]:
    """``train-000.tar`` ... holding samples ``0 .. num_shards * per_shard - 1`` in order."""
    directory.mkdir(parents=True, exist_ok=True)
    paths = []
    for s in range(num_shards):
        raw = tar_bytes(range(s * per_shard, (s + 1) * per_shard), size=size, extra=extra)
        if suffix == ".tar.gz":
            raw = gzip.compress(raw)
        elif suffix == ".tar.zst":
            raw = zstandard.ZstdCompressor().compress(raw)
        path = directory / f"train-{s:03d}{suffix}"
        path.write_bytes(raw)
        paths.append(path)
    return paths


def parquet_bytes(ids, *, row_group_size: int = 5, size: int = 16) -> bytes:
    """A HuggingFace-style shard: ``image`` is a ``{bytes, path}`` struct, ``label`` / ``id`` int64, ``text`` a string."""
    ids = list(ids)
    image = pa.array(
        [{"bytes": png(i, size), "path": None} for i in ids],
        type=pa.struct([("bytes", pa.binary()), ("path", pa.string())]),
    )
    table = pa.table(
        {
            "image": image,
            "label": pa.array(ids, pa.int64()),
            "id": pa.array(ids, pa.int64()),
            "text": pa.array([f"sample {i}" for i in ids]),
        }
    )
    buf = io.BytesIO()
    pq.write_table(table, buf, row_group_size=row_group_size)
    return buf.getvalue()


def make_parquet_shards(
    directory: Path, num_shards: int = 3, per_shard: int = 12, *, row_group_size: int = 5, size: int = 16
) -> list[Path]:
    directory.mkdir(parents=True, exist_ok=True)
    paths = []
    for s in range(num_shards):
        path = directory / f"train-{s:03d}.parquet"
        path.write_bytes(
            parquet_bytes(range(s * per_shard, (s + 1) * per_shard), row_group_size=row_group_size, size=size)
        )
        paths.append(path)
    return paths


def labels(batches) -> list[int]:
    """The sample ids (``label``) of an iterable of batches, in order."""
    out: list[int] = []
    for batch in batches:
        out.extend(int(v) for v in batch["label"])
    return out
