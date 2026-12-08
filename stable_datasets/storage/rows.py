"""The row layout (``lance-rows``): one Lance row per example, columns encoded by the features."""

from __future__ import annotations

import itertools
import json
import os
from dataclasses import dataclass
from pathlib import Path

import pyarrow as pa
from loguru import logger as logging

from ..core import _uri
from ..core.cache import (
    _CACHE_FORMAT_VERSION,
    _METADATA_FILE,
    DEFAULT_MAX_ROWS_PER_FILE,
    DEFAULT_SHARD_SIZE_BYTES,
    CacheOpenResult,
    LanceCacheMeta,
    _check_schema_fingerprint,
    _encode_gen,
    _features_fingerprint,
    _read_metadata,
    _writer_lock,
    lance_cache_meta,
)
from ..core.schema import Features
from .base import Storage, register_layout
from .lance_files import blob_columns as stored_blob_columns
from .lance_files import mark_blobs


@register_layout
@dataclass(frozen=True)
class RowStorage(Storage):
    """One Lance row per example (the default)."""

    layout = "lance-rows"
    aliases = {"rows": {}}
    priority = 0

    @classmethod
    def from_features(cls, features: Features) -> RowStorage:
        return cls()

    def layout_meta(self, features: Features) -> dict | None:
        """The settings ``_metadata.json`` keeps for this layout (none for plain rows)."""
        return None

    def blob_columns(self, features: Features) -> tuple[str, ...]:
        """The binary columns this layout writes blob-encoded (Lance keeps each value's bytes at a known position of
        its data files, which the planner reads in place); none for plain rows."""
        return ()

    def write(
        self, generator, features, cache_dir, *, lineage=None, storage_options=None, append=False
    ) -> LanceCacheMeta:
        """``append``: add the rows to the store at ``cache_dir`` instead of replacing it."""
        return write_lance_cache(
            generator,
            features,
            cache_dir,
            num_encode_workers=4,
            lineage=lineage,
            storage_options=storage_options,
            append=append,
        )

    @classmethod
    def open(cls, cache_dir, features, metadata, *, backend_kwargs, storage_options=None) -> CacheOpenResult:
        from .backends.lance_rows import LanceBackend

        meta = lance_cache_meta(metadata, cache_dir)
        _check_schema_fingerprint(meta.schema_fingerprint, features, cache_dir)
        defaults = {
            "shard_row_counts": meta.shard_row_counts,
            "storage_options": storage_options,
            "version": meta.version,
        }
        other_version = backend_kwargs.get("version", meta.version) != meta.version
        if other_version:
            # The row counts in the metadata belong to the metadata version.
            defaults["shard_row_counts"] = None
        backend = LanceBackend(uri=cache_dir, **{**defaults, **backend_kwargs})
        num_rows = backend.num_rows if other_version else meta.num_rows
        return CacheOpenResult(backend=backend, num_rows=num_rows, layout=cls.layout, metadata=meta)

    def loader(self, dataset, batch_size: int, **kwargs):
        """Return a unified :class:`~stable_datasets.loading.PlanLoader` over this row-stored dataset."""
        from ..loading import PlanLoader

        return PlanLoader.from_dataset(dataset, batch_size, **kwargs)


def write_lance_cache(
    generator,
    features: Features,
    cache_dir: str | Path,
    *,
    batch_size: int = 1000,
    num_encode_workers: int = 0,
    max_rows_per_file: int = DEFAULT_MAX_ROWS_PER_FILE,
    max_bytes_per_file: int = DEFAULT_SHARD_SIZE_BYTES,
    lineage: dict | None = None,
    storage_options: dict | None = None,
    layout: str = "lance-rows",
    layout_meta: dict | None = None,
    append: bool = False,
    blob_columns: tuple[str, ...] = (),
) -> LanceCacheMeta:
    """Consume a generator and write directly to a Lance dataset.

    The generator yields ``(key, example)`` pairs; examples are encoded by
    the features and stream into ``lance.write_dataset`` through a
    :class:`pa.RecordBatchReader`.

    ``cache_dir`` is a local path or a URI such as ``s3://bucket/prefix``.
    A Lance commit publishes the dataset atomically, and the writer then
    writes ``_metadata.json``. A cache without ``_metadata.json`` is
    incomplete. The completed cache directory contains:

    * Lance dataset files (``_versions/``, ``data/``, manifest)
    * ``_metadata.json`` -- row count, row count of each fragment, format
      marker, schema fingerprint

    Parameters
    ----------
    batch_size : int
        Rows per ``pa.RecordBatch`` flushed to the Lance writer. Larger
        batches reduce per-call overhead; smaller batches reduce peak
        memory during writing.
    num_encode_workers : int
        When > 0, encode examples in parallel using a thread pool
        .
    max_rows_per_file : int
        Maximum number of rows in one Lance fragment.
    max_bytes_per_file : int
        Approximate target size of one Lance fragment. The writer
        converts it to a row limit from the size of the first batch.
    lineage : dict, optional
        Optional metadata blob written into ``_metadata.json``.
    storage_options : dict, optional
        Object store options for Lance and for the metadata file.
    layout, layout_meta : optional
        The layout name written to ``_metadata.json`` (a layout that is rows underneath names itself) and the
        settings it keeps there.
    append : bool
        Add the rows to the Lance dataset at ``cache_dir`` (a new version; its ``_metadata.json`` keeps its layout
        and lineage and gets the new counts) instead of replacing it. The new rows are encoded as the store's are.
    blob_columns : tuple of str
        Binary columns written blob-encoded (``lance-encoding:blob``), so that Lance keeps each value's bytes whole at
        a position of its data files that :mod:`~stable_datasets.storage.lance_files` finds again. Readers
        (:class:`~stable_datasets.storage.backends.LanceBackend`) still return the bytes.
    """
    cache_dir = os.fspath(cache_dir)
    if append:
        blob_columns = _stored_blobs(cache_dir, storage_options)
    batches = encoded_batches(
        generator,
        features,
        batch_size=batch_size,
        num_encode_workers=num_encode_workers,
        cache_dir=cache_dir,
        blob_columns=blob_columns,
    )

    return _write_lance_batches(
        batches,
        features,
        cache_dir,
        max_rows_per_file=max_rows_per_file,
        max_bytes_per_file=max_bytes_per_file,
        lineage=lineage,
        storage_options=storage_options,
        layout=layout,
        layout_meta=layout_meta,
        append=append,
        blob_columns=blob_columns,
    )


def _stored_blobs(cache_dir: str, storage_options: dict | None) -> tuple[str, ...]:
    """The blob columns of the Lance dataset at ``cache_dir`` (none if there is no dataset yet)."""
    import lance

    try:
        return tuple(stored_blob_columns(lance.dataset(cache_dir, storage_options=storage_options).schema))
    except (ValueError, OSError):
        return ()


def encoded_batches(
    generator,
    features: Features,
    *,
    batch_size: int = 1000,
    num_encode_workers: int = 0,
    cache_dir: str | Path | None = None,
    blob_columns: tuple[str, ...] = (),
):
    """Record batches of the ``(key, example)`` pairs of ``generator``, encoded by the features (``blob_columns`` of
    them declared blob-encoded)."""
    schema = mark_blobs(features.to_arrow_schema(), blob_columns)
    # Video(storage="path") stages assets in a local cache directory only.
    local = None if cache_dir is None else _uri.local_path(os.fspath(cache_dir))
    encoded_gen = _encode_gen(generator, features, batch_size, num_encode_workers, cache_dir=local)
    rows = {name: [] for name in features}
    count = 0
    for _key, encoded in encoded_gen:
        for name in features:
            rows[name].append(encoded.get(name))
        count += 1
        if count % batch_size == 0:
            yield _record_batch(rows, features, schema)
            rows = {name: [] for name in features}
    if rows[next(iter(rows))]:
        yield _record_batch(rows, features, schema)


def _record_batch(rows: dict, features: Features, schema) -> pa.RecordBatch:
    arrays = [pa.array(rows[name], type=features[name].to_arrow_type()) for name in features]
    return pa.record_batch(arrays, schema=schema)


def cache_metadata(
    dataset,
    features: Features,
    *,
    layout: str = "lance-rows",
    layout_meta: dict | None = None,
    lineage: dict | None = None,
) -> dict:
    """The ``_metadata.json`` of a Lance cache: format markers, schema fingerprint and counts, the layout and the
    settings it keeps, and the lineage."""
    meta = {
        "cache_format_version": _CACHE_FORMAT_VERSION,
        "format": "lance",
        "layout": layout,
        "schema_fingerprint": _features_fingerprint(features),
        **lance_counts(dataset),
    }
    if lineage:
        meta["lineage"] = lineage
    if layout_meta:
        meta[layout] = layout_meta
    return meta


def lance_counts(dataset) -> dict:
    """The row and fragment counts and the version of a Lance dataset, as ``_metadata.json`` keeps them."""
    return {
        "num_rows": dataset.count_rows(),
        "shard_row_counts": [fragment.count_rows() for fragment in dataset.get_fragments()],
        "version": dataset.version,
    }


def _write_lance_batches(
    batches,
    features: Features,
    cache_dir: str,
    *,
    max_rows_per_file: int = DEFAULT_MAX_ROWS_PER_FILE,
    max_bytes_per_file: int = DEFAULT_SHARD_SIZE_BYTES,
    lineage: dict | None = None,
    storage_options: dict | None = None,
    layout: str = "lance-rows",
    layout_meta: dict | None = None,
    append: bool = False,
    blob_columns: tuple[str, ...] = (),
) -> LanceCacheMeta:
    """Write record batches as the Lance dataset at ``cache_dir``, then its ``_metadata.json``."""
    import lance

    schema = mark_blobs(features.to_arrow_schema(), blob_columns)
    with _writer_lock(cache_dir):
        first = next(batches, None)
        rows_per_file = max_rows_per_file
        if first is not None:
            batches = itertools.chain([first], batches)
            if first.nbytes > 0:
                # Lance v2 files do not apply max_bytes_per_file. Derive a row limit instead.
                rows_per_file = min(rows_per_file, max(1, max_bytes_per_file * first.num_rows // first.nbytes))
        rbr = pa.RecordBatchReader.from_batches(schema, batches)
        dataset = lance.write_dataset(
            rbr,
            cache_dir,
            mode="append" if append else "overwrite",
            max_rows_per_file=rows_per_file,
            max_bytes_per_file=max_bytes_per_file,
            storage_options=storage_options,
        )
        rows = dataset.count_rows()
        if append:
            meta = {**_read_metadata(cache_dir, storage_options), **lance_counts(dataset)}
        else:
            meta = cache_metadata(dataset, features, layout=layout, layout_meta=layout_meta, lineage=lineage)
        _uri.write_text(_uri.join(cache_dir, _METADATA_FILE), json.dumps(meta, indent=2), storage_options)

    logging.info(f"Cached {rows} examples in Lance format to {cache_dir}")

    return LanceCacheMeta(
        cache_dir=cache_dir,
        num_rows=rows,
        schema_fingerprint=meta["schema_fingerprint"],
        shard_row_counts=meta["shard_row_counts"],
        version=meta["version"],
    )
