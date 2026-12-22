"""The volume layout (``volume-chunks``): 3D volumes as grids of compressed chunks, read back crop by crop.

::

    ds = KiTS23(split="train", storage=VolumeStorage(chunk=64, spacing=1.5, compression="zstd"))
    loader = ds.decode_loader(4, sampler=Foreground([2], p=0.33, size=(96, 96, 96)))

It is the row layout (one Lance row per example, so ``ds[i]`` and every other reader work) with each
:class:`~stable_datasets.core.features.Volume` column stored as a chunk grid: volumes are resampled to ``spacing``, cast to
``dtype``, cut into ``chunk``-voxel cubes and compressed with zstd or lz4, and label volumes record foreground voxel
coordinates. ``decode_loader`` reads the store through ``VolumeChunks``, so a crop reads and decompresses only the
chunks it touches, and ``Foreground`` oversamples foreground-centred crops.

Chunks are addressed by byte offset, so the first decode packs the Volume columns of each row (a volume and its mask
side by side, one chunk grid) into ``_pack.<columns>.bin`` next to the Lance dataset and indexes their chunk sizes in
a per-node :class:`~stable_datasets.storage.record_index.RecordIndex`.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .base import register_layout
from .rows import RowStorage, write_lance_cache


@register_layout
@dataclass(frozen=True)
class VolumeStorage(RowStorage):
    """The settings every Volume column is stored with (None: keep the column's own). chunk: chunk edge, or (D, H, W),
    in voxels. spacing: voxel spacing in mm along (D, H, W) (a number for all three) volumes are resampled to.
    compression: ``"zstd"``, ``"lz4"``, ``"zlib"`` or ``"none"`` (``level``: its level). dtype: the stored dtype of
    image volumes. foreground_points: foreground voxel coordinates recorded per class and label volume."""

    layout = "volume-chunks"
    aliases = {"volumes": {}}
    priority = 5

    chunk: int | tuple[int, int, int] | None = None
    spacing: float | tuple[float, float, float] | None = None
    compression: str | None = None
    level: int | None = None
    dtype: str | None = None
    foreground_points: int | None = None

    def __post_init__(self):
        from ..codecs.chunks import COMPRESSIONS
        from ..codecs.volume import VolumePrep, chunk_shape

        for name in ("chunk", "spacing"):
            if isinstance(getattr(self, name), list):
                object.__setattr__(self, name, tuple(getattr(self, name)))
        if self.chunk is not None:
            chunk_shape(self.chunk)
        if self.compression is not None and self.compression not in COMPRESSIONS:
            raise ValueError(f"compression must be one of {COMPRESSIONS}, got {self.compression!r}")
        VolumePrep(spacing=self.spacing, dtype=self.dtype)

    @classmethod
    def from_features(cls, features):
        from ..core.features.volume import Volume

        return cls() if any(isinstance(f, Volume) for f in features.values()) else None

    def spec(self, features) -> dict:
        """The ``materialize`` options that mean this layout: ``{volume column: VolumePrep options}``."""
        options = {k: getattr(self, k) for k in ("chunk", "compression", "level", "spacing", "dtype")}
        columns = volume_columns(features)
        if not columns:
            raise ValueError("VolumeStorage needs at least one Volume column")
        return {
            name: {
                k: v
                for k, v in options.items()
                if v is not None and not (k == "dtype" and features[name].kind == "label")
            }
            for name in columns
        }

    def apply(self, features):
        from ..core.features.volume import Volume
        from ..core.schema import Features

        settings = {k: v for k, v in self.__dict__.items() if v is not None}

        def one(f):
            if not isinstance(f, Volume):
                return f
            kw = {k: v for k, v in settings.items() if not (k == "dtype" and f.kind == "label")}
            return f.replace(**kw) if kw else f

        return Features((name, one(f)) for name, f in features.items())

    def write(self, generator, features, cache_dir, *, lineage=None, storage_options=None):
        if not volume_columns(features):
            raise ValueError("VolumeStorage needs at least one Volume column")
        return write_lance_cache(
            generator,
            features,
            cache_dir,
            num_encode_workers=4,
            lineage=lineage,
            storage_options=storage_options,
            layout=self.layout,
            layout_meta={k: v for k, v in self.__dict__.items() if v is not None},
        )

    @classmethod
    def open(cls, cache_dir, features, metadata, *, backend_kwargs, storage_options=None):
        opened = super().open(
            cache_dir, features, metadata, backend_kwargs=backend_kwargs, storage_options=storage_options
        )
        opened.storage = cls(**metadata.get(cls.layout, {}))
        return opened

    def decode_session(
        self,
        dataset,
        *,
        shuffle: bool | str = False,
        seed: int = 0,
        epoch: int = 0,
        sampler=None,
        rank: int | None = None,
        world_size: int | None = None,
        drop_last: bool = False,
        shuffle_options: dict | None = None,
        columns=None,
        label: str | None = "label",
        **kwargs,
    ):
        """A decode session over the Volume ``columns`` (default: all of them).

        ``sampler=Foreground(classes, p, size=...)`` oversamples crops centred on a foreground voxel. The box size is
        ``Foreground.size``. A crop decodes only the chunks it touches.
        """
        from ..codecs.volume import VolumeChunks
        from ..loading.decode_loader import DecodeSession
        from ..loading.locality import layout_from_records, source_bytes
        from ..loading.sampling import Foreground, SamplingIndex, coerce_sampler
        from .sources import open_source

        del kwargs
        features = dataset.features
        available = volume_columns(features)
        columns = tuple(available if columns is None else columns)
        bad = [c for c in columns if c not in available]
        if bad or not columns:
            raise ValueError(
                f"VolumeStorage.decode_session needs Volume columns; {bad or 'none given'} are not: {available}"
            )
        records = _packed_records(dataset, columns)
        record = np.arange(len(records)) if dataset._indices is None else dataset._indices
        if isinstance(sampler, Foreground):
            index = _foreground_index(dataset, columns, records, record, sampler)
        else:
            labels = None
            if label is not None and label in features:
                labels = np.asarray(dataset.column(label))
                if labels.dtype.kind not in "iuf":
                    labels = None
            index = SamplingIndex(np.asarray(record, np.int64), label=labels)
        options = dict(shuffle_options or {})
        shard_bytes = options.pop("shard_bytes", 64 << 20)
        source = open_source(records.files)
        resolved = coerce_sampler(
            sampler,
            num_samples=len(index),
            shuffle=shuffle,
            seed=seed,
            epoch=epoch,
            rank=rank,
            world_size=world_size,
            drop_last=drop_last,
            shards=lambda: layout_from_records(records, index.record, shard_bytes),
            source=source,
            dataset_bytes=lambda: source_bytes(source),
            **options,
        )
        return DecodeSession(VolumeChunks(columns), records, index, source, resolved, columns[0])


def volume_columns(features) -> tuple[str, ...]:
    from ..core.features.volume import Volume

    return tuple(name for name, f in features.items() if isinstance(f, Volume))


def _cache_of(dataset) -> Path:
    cache = dataset._cache_dir
    if cache is None or not (Path(cache) / "_metadata.json").exists():
        raise ValueError("VolumeStorage.decode_session needs a dataset read from a store on local disk")
    return Path(cache)


def _packed_records(dataset, columns: tuple[str, ...]):
    """The planner's :class:`Records` of the Volume ``columns``: each row's chunks (column after column) back to back in
    ``_pack.<columns>.bin``, their sizes and each row's shape and chunk in a node-wide ``RecordIndex``."""
    from ..loading import Records
    from .record_index import RecordIndex

    cache = _cache_of(dataset)
    name = ".".join(columns)
    blob = cache / f"_pack.{name}.bin"
    stat = os.stat(cache / "_metadata.json")
    key = f"volumes:{cache.resolve()}:{stat.st_mtime_ns}:{stat.st_size}:{name}"
    chunks = {dataset.features[c].chunk for c in columns}
    if len(chunks) != 1:
        raise ValueError(f"aligned volumes {list(columns)} must share one chunk grid, got chunks {sorted(chunks)}")
    rows = dataset._backend.num_rows
    nchunks = len(dataset._backend.take([0])[columns[0]][0]["chunk_sizes"]) if rows else 0
    index = RecordIndex.shared(
        key,
        lambda root: _build_index(dataset, columns, next(iter(chunks)), blob, root),
        rows * (96 + 8 * len(columns) * nchunks),
        owner=str(blob),
    )
    specs = [dataset.features[c].array_spec for c in columns]
    return Records.from_index(index, ("shape", "chunk"), {"arrays": specs})


def _build_index(dataset, columns, chunk, blob: Path, root: str) -> None:
    from filelock import FileLock

    from .record_index import RecordIndex

    shapes, sizes, pos = [], [], []
    tmp, at = blob.with_name(f"{blob.name}.tmp.{os.getpid()}"), 0
    try:
        with FileLock(f"{blob}.lock"), open(tmp, "wb") as out:
            for batch in dataset._backend.iter_batches():
                for i in range(batch.num_rows):
                    vols = [batch[c][i] for c in columns]
                    for c, v in zip(columns[1:], vols[1:]):
                        if list(v["shape"]) != list(vols[0]["shape"]):
                            raise ValueError(
                                f"row {len(shapes)}: volumes {columns[0]!r} and {c!r} are not aligned: shapes "
                                f"{list(vols[0]['shape'])} and {list(v['shape'])}"
                            )
                    data = b"".join(v["chunks"] for v in vols)
                    out.write(data)
                    pos.append(at)
                    at += len(data)
                    shapes.append(vols[0]["shape"])
                    sizes.append(np.concatenate([np.asarray(v["chunk_sizes"], np.int64) for v in vols]))
            out.flush()
        tmp.replace(blob)
    finally:
        tmp.unlink(missing_ok=True)
    n = len(shapes)
    RecordIndex.write(
        root,
        [str(blob)],
        {
            "fid": np.zeros(n, np.int32),
            "pos": np.asarray(pos, np.int64),
            "shape": np.asarray(shapes, np.int32).reshape(n, 3),
            "chunk": np.tile(np.asarray(chunk, np.int32), (n, 1)),
        },
        ragged=(
            "sizes",
            np.concatenate(([0], np.cumsum([len(s) for s in sizes]))),
            np.concatenate(sizes) if sizes else np.zeros(0, np.int64),
        ),  # fmt: skip
    )


def _foreground_table(dataset, column: str) -> dict[str, np.ndarray]:
    """``{row, cls, coord}`` of every foreground voxel a label volume recorded when it was written (rows are physical
    rows of the store), scanned once from the label column into ``_foreground.<column>.npz``."""
    from filelock import FileLock

    cache = _cache_of(dataset)
    path = cache / f"_foreground.{column}.npz"
    if not path.exists():
        with FileLock(f"{path}.lock"):
            if not path.exists():
                keep = dataset.features[column].foreground_points
                rows, classes, coords, at = [], [], [], 0
                for batch in dataset._backend.iter_batches():
                    for i in range(batch.num_rows):
                        v = batch[column][i]
                        counts = np.asarray(v["fg_counts"], np.int64)
                        xyz = np.asarray(v["fg_coords"], np.int32).reshape(-1, 3)
                        kept = np.minimum(counts, keep)
                        if kept.sum() != len(xyz):
                            raise ValueError(f"row {at + i}: {column!r} recorded foreground for a different setting")
                        rows.append(np.full(len(xyz), at + i, np.int64))
                        classes.append(np.repeat(np.asarray(v["fg_classes"], np.int64), kept))
                        coords.append(xyz)
                    at += batch.num_rows
                tmp = path.with_name(f"{path.stem}.tmp.npz")
                np.savez(
                    tmp,
                    row=np.concatenate(rows) if rows else np.zeros(0, np.int64),
                    cls=np.concatenate(classes) if classes else np.zeros(0, np.int64),
                    coord=np.concatenate(coords) if coords else np.zeros((0, 3), np.int32),
                )
                tmp.replace(path)
    with np.load(path) as a:
        return {k: a[k] for k in ("row", "cls", "coord")}


def _foreground_index(dataset, columns, records, record, sampler):
    """A sampling index of one whole-volume row per record (label -1) and one ``size`` window centred on every recorded
    foreground voxel of ``sampler.classes`` (label: its class)."""
    from ..loading.sampling import SamplingIndex

    labels = [c for c in columns if dataset.features[c].kind == "label"]
    column = sampler.column or (labels[0] if labels else None)
    if column not in columns or dataset.features[column].kind != "label":
        raise ValueError(f"Foreground needs a label Volume among the decoded columns {list(columns)}; got {column!r}")
    size = sampler.size
    if size is None:
        raise ValueError("Foreground needs the crop size: Foreground(size=(D, H, W))")
    size = np.asarray(size, np.int64)
    record = np.asarray(record, np.int64)
    table = _foreground_table(dataset, column)
    keep = np.isin(table["row"], record) & np.isin(table["cls"], np.asarray(sampler.classes))
    row, cls, coord = table["row"][keep], table["cls"][keep], table["coord"][keep].astype(np.int64)
    shape = np.asarray(records.meta["shape"], np.int64)
    lo = np.clip(coord - size // 2, 0, np.maximum(shape[row] - size, 0))
    window = np.concatenate([lo, np.minimum(lo + size, shape[row])], 1)
    whole = np.concatenate([np.zeros((len(record), 3), np.int64), shape[record]], 1)
    return SamplingIndex(
        np.concatenate([record, row]),
        box=np.concatenate([whole, window]),
        label=np.concatenate([np.full(len(record), -1, np.int64), cls]),
    )
