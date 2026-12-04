"""Parquet shards for raw shard streaming: footers, row groups and rows. Arrow stays in this module.

    info = read_info(shard)                      # row counts per row group, from the footer only (no data pages)
    pf = open_file(shard, info)                  # a pyarrow ParquetFile whose reads are byte-range reads
    table = read_row_group(pf, 3, ["image", "label"])
    rows = take_rows(table, [0, 5, 9])           # python dicts of stored values (HF ``{bytes, path}`` structs unwrapped)

What leaves the module is numbers, bytes, strings and lists: ``stable_datasets.loading.shards`` never sees an Arrow
object. A shard on local disk is opened by path; one in an object store through a ``RangeFile``, so a row group costs
the byte ranges of the column chunks it holds and the footer one request.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from ..core.features import ClassLabel, Image, Sequence, Value
from ..core.schema import Features, infer_feature
from .sources.shards import RangeFile, ShardFile


def write_parquet_shard(
    path: str,
    columns: dict[str, list],
    *,
    image_columns: tuple[str, ...] = (),
    row_group_size: int = 1000,
    compression: str = "snappy",
) -> None:
    """Write one Parquet shard the way HuggingFace ``datasets`` does: ``columns`` maps names to equal-length lists of
    Python values, ``image_columns`` name the ones holding encoded image bytes (stored as ``{bytes, path}`` structs, which
    :func:`infer_features` reads back as ``Image``). For making small shards in examples, docs and tests."""
    image = pa.struct([("bytes", pa.binary()), ("path", pa.string())])
    arrays = {
        name: pa.array([{"bytes": v, "path": None} for v in values], type=image)
        if name in image_columns
        else pa.array(values)
        for name, values in columns.items()
    }
    pq.write_table(pa.table(arrays), path, row_group_size=int(row_group_size), compression=compression)


@dataclass(frozen=True)
class ParquetInfo:
    """What a footer says: rows per row group, the column names and the features HuggingFace metadata (or the Arrow
    types) declare for them (``None`` when a column's type needs an explicit ``features=``)."""

    num_rows: int
    row_group_rows: tuple[int, ...]
    columns: tuple[str, ...]
    features: Features | None
    unsupported: tuple[str, ...]
    metadata: Any  # pyarrow FileMetaData, kept so a row-group read does not parse the footer again


def _open_source(shard: ShardFile):
    local = shard.local
    return local if local is not None else RangeFile(shard)


def read_info(shard: ShardFile) -> ParquetInfo:
    """The footer of ``shard`` (one tail read for a remote shard), never a data page."""
    source = _open_source(shard)
    try:
        md = pq.read_metadata(source)
        schema = md.schema.to_arrow_schema()
    finally:
        if isinstance(source, RangeFile):
            source.close()
    features, bad = infer_features(schema)
    return ParquetInfo(
        num_rows=int(md.num_rows),
        row_group_rows=tuple(int(md.row_group(i).num_rows) for i in range(md.num_row_groups)),
        columns=tuple(schema.names),
        features=features if not bad else None,
        unsupported=tuple(bad),
        metadata=md,
    )


def open_file(shard: ShardFile, info: ParquetInfo) -> pq.ParquetFile:
    """A ``ParquetFile`` over ``shard`` that reuses the footer ``info`` holds."""
    return pq.ParquetFile(_open_source(shard), metadata=info.metadata, pre_buffer=shard.local is None)


def read_row_group(pf: pq.ParquetFile, index: int, columns: list[str] | None) -> pa.Table:
    return pf.read_row_group(index, columns=columns, use_threads=False)


def table_bytes(table: pa.Table) -> int:
    return int(table.nbytes)


def _unwrap(value):
    """HuggingFace stores Image and Audio as ``{"bytes": ..., "path": ...}``: the stored value is the bytes (or, with
    none inlined, the file at ``path``)."""
    if isinstance(value, dict) and set(value) == {"bytes", "path"}:
        if value["bytes"] is not None:
            return value["bytes"]
        if value["path"]:
            with open(value["path"], "rb") as f:
                return f.read()
        return None
    return value


def take_rows(table: pa.Table, rows: list[int]) -> list[dict[str, Any]]:
    """The rows ``rows`` (indices into ``table``, any order, repeats allowed) as dicts of stored values."""
    picked = table.take(pa.array(rows, type=pa.int64())).to_pylist()
    return [{k: _unwrap(v) for k, v in row.items()} for row in picked]


# ---- features -------------------------------------------------------------------------------------------------------


def _hf_feature(spec) -> Any:
    """The stable-datasets feature of one entry of HuggingFace's ``info.features`` JSON, ``None`` when unsupported."""
    if isinstance(spec, list) and len(spec) == 1:
        inner = _hf_feature(spec[0])
        return None if inner is None else Sequence(inner)
    if not isinstance(spec, dict):
        return None
    kind = spec.get("_type")
    if kind == "Image":
        return Image()
    if kind == "ClassLabel":
        if spec.get("names"):
            return ClassLabel(names=list(spec["names"]))
        return ClassLabel(num_classes=int(spec["num_classes"])) if spec.get("num_classes") else None
    if kind == "Value":
        dtype = {"large_string": "string", "large_binary": "binary"}.get(spec.get("dtype"), spec.get("dtype"))
        return Value(dtype) if dtype in Value._DTYPE_MAP else None
    return None


def infer_features(schema: pa.Schema) -> tuple[Features, list[str]]:
    """``(features, unsupported column names)`` for an Arrow schema: HuggingFace's ``huggingface`` metadata when the
    shard carries it (Image, ClassLabel, Value, lists of those), else the Arrow types (a ``{bytes, path}`` struct is an
    Image)."""
    hf: dict[str, Any] = {}
    raw = (schema.metadata or {}).get(b"huggingface")
    if raw:
        try:
            hf = json.loads(raw).get("info", {}).get("features", {}) or {}
        except (ValueError, AttributeError):
            hf = {}
    out = Features()
    bad: list[str] = []
    for field in schema:
        feat = _hf_feature(hf[field.name]) if field.name in hf else None
        if feat is None:
            t = field.type
            if pa.types.is_struct(t) and {f.name for f in t} == {"bytes", "path"}:
                feat = Image()
            else:
                try:
                    feat = infer_feature(t)
                except TypeError:
                    bad.append(field.name)
                    continue
        out[field.name] = feat
    return out, bad
