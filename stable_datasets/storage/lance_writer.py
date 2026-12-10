"""``write_lance``: any bounded iterable of sample dicts into a Lance store that ``StableDataset`` opens.

    ds = write_lance(stream.take(10_000), "subset")                  # a bounded piece of a shard stream
    ds = write_lance((s for s in stream.take(50_000) if s["label"] < 10), "subset", features=stream.stored_features)
    ds = write_lance(rows, "rows", features=Features({"image": Image(), "label": ClassLabel(num_classes=10)}))

The iterable yields dicts of *stored* values (images as encoded bytes, labels as ints, text as ``str``; what
``stream.take(N)`` yields) or ``(key, dict)`` pairs as a dataset builder's example generator does. It is consumed once, in
order, in bounded memory: rows are encoded and flushed to Lance in batches. The result is a map-style
:class:`~stable_datasets.StableDataset`: raw shard streams stay iterable-only and never convert themselves, this is the
one explicit way to turn a bounded piece of one (or of any iterator) into an indexed store.
"""

from __future__ import annotations

import itertools
import os
from collections.abc import Iterable, Iterator, Mapping
from pathlib import Path
from typing import Any

from ..core import _uri
from ..core.cache import _METADATA_FILE, DEFAULT_MAX_ROWS_PER_FILE, open_cache
from ..core.schema import DatasetInfo, Features
from .rows import write_lance_cache


_MAGIC = (b"\xff\xd8\xff", b"\x89PNG\r\n\x1a\n", b"GIF87a", b"GIF89a", b"BM", b"II*\x00", b"MM\x00*")


def _is_image_bytes(value: bytes) -> bool:
    return value.startswith(_MAGIC) or (value[:4] == b"RIFF" and value[8:12] == b"WEBP")


def infer_features(sample: Mapping[str, Any]) -> Features:
    """Features for one stored sample: ``bool`` / ``int`` / ``float`` / ``str`` scalars, and ``bytes`` that start like an
    image (JPEG, PNG, GIF, WebP, BMP, TIFF) as ``Image``, other bytes as ``Value("binary")``. Anything else needs
    ``features=``."""
    from ..core.features import Image, Value

    out = Features()
    for name, value in sample.items():
        if hasattr(value, "item") and getattr(value, "ndim", None) == 0:
            value = value.item()
        if isinstance(value, bool):
            out[name] = Value("bool")
        elif isinstance(value, int):
            out[name] = Value("int64")
        elif isinstance(value, float):
            out[name] = Value("float64")
        elif isinstance(value, str):
            out[name] = Value("string")
        elif isinstance(value, bytes | bytearray):
            out[name] = Image() if _is_image_bytes(bytes(value[:16])) else Value("binary")
        else:
            raise TypeError(
                f"cannot infer a feature for {name!r} ({type(value).__name__}): pass features= to write_lance"
            )
    return out


def _rows(samples: Iterable, features: Features, first: Any) -> Iterator[tuple[int, dict]]:
    index = 0
    for item in itertools.chain([first], samples):
        sample = item[1] if isinstance(item, tuple) and len(item) == 2 and isinstance(item[1], Mapping) else item
        if not isinstance(sample, Mapping):
            raise TypeError(f"write_lance takes dicts of stored values, got {type(sample).__name__}")
        missing = [name for name in features if name not in sample]
        if missing:
            raise KeyError(f"sample {index} has no column(s) {missing!r}; features are {list(features)}")
        yield index, dict(sample)
        index += 1


def write_lance(
    samples: Iterable,
    path: str | os.PathLike,
    *,
    features: Mapping[str, Any] | None = None,
    overwrite: bool = False,
    batch_size: int = 1000,
    max_rows_per_file: int = DEFAULT_MAX_ROWS_PER_FILE,
    info: DatasetInfo | None = None,
    lineage: dict | None = None,
    storage_options: dict | None = None,
):
    """Write ``samples`` (a bounded iterable of dicts of stored values) to the Lance store at ``path`` and open it.

    ``features``: the feature of each column, taken from ``samples.features`` when it has them (``stream.take(N)`` does),
    else inferred from the first sample (:func:`infer_features`). ``path``: a local directory or a URI such as
    ``s3://bucket/prefix``; an existing store there is refused unless ``overwrite=True``. ``batch_size`` rows are
    encoded per write and ``max_rows_per_file`` bounds a Lance file, as in a dataset build.

    Returns the :class:`~stable_datasets.StableDataset` at ``path``. An empty iterable raises ``ValueError``; a column
    missing from a sample raises ``KeyError``. Writing is one Lance commit followed by ``_metadata.json``, so a store
    without that file is an interrupted write.
    """
    from ..core.dataset import StableDataset

    path = os.fspath(path)
    if not overwrite and _uri.exists(_uri.join(path, _METADATA_FILE), storage_options):
        raise FileExistsError(f"{path} already holds a store; pass overwrite=True to replace it")
    stored = features if features is not None else getattr(samples, "features", None)
    iterator = iter(samples)
    first = next(iterator, None)
    if first is None:
        raise ValueError("write_lance was given no samples")
    first_sample = (
        first[1] if isinstance(first, tuple) and len(first) == 2 and isinstance(first[1], Mapping) else first
    )
    if not isinstance(first_sample, Mapping):
        raise TypeError(f"write_lance takes dicts of stored values, got {type(first_sample).__name__}")
    feats = Features(stored) if stored is not None else infer_features(first_sample)
    if _uri.local_path(path) is not None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
    write_lance_cache(
        _rows(iterator, feats, first),
        feats,
        path,
        batch_size=batch_size,
        max_rows_per_file=max_rows_per_file,
        lineage={"operation": "write_lance", **(lineage or {})},
        storage_options=storage_options,
    )
    opened = open_cache(path, feats, storage_options=storage_options)
    return StableDataset(
        features=feats,
        info=info or DatasetInfo(features=feats),
        backend=opened.backend,
        num_rows=opened.num_rows,
        storage=opened.storage,
        _cache_dir=_uri.local_path(path),
    )
