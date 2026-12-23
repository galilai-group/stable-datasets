"""The planner's view of a store's restart-coded JPEG column: where each image's bytes are, and a per-node
:class:`~stable_datasets.storage.record_index.RecordIndex` of the images' header facts and MCU units.

    records = packed_records(dataset, "image")
    session = image_session(dataset, "image")

Images are addressed by byte offset. A blob-encoded column (what ``ResizedImageStorage`` and ``TileStorage``
write) keeps every image whole at a known position of the Lance data files, so the records point into those files and
nothing is copied: the first call only reads the images once, to build the index (header facts, MCU segment lengths).
A plain binary column has no such addresses, so its first call also packs the images, back to back, into
``_pack.<column>.<id>.bin`` next to the Lance dataset (a second copy of the column; ``<id>`` names the Lance data
files, so a rewritten store gets a new pack); write the store with ``ResizedImageStorage`` to avoid it. The index is
built once per node and memory-mapped by every process (``$SDS_INDEX_DIR``, else ``/dev/shm`` when it fits).
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

import numpy as np

from .record_index import RecordIndex


_META = ("h", "w", "mcu_h", "mcu_w", "sos_end")
_SCAN_ROWS = 512  # images read at a time to build an index over blobs
INDEX_OWNER = "_records."  # a node index over blobs is owned by "<store>/_records.<column>"


def image_session(
    dataset,
    column: str,
    *,
    rows=None,
    tissue=None,
    label: str | None = "label",
    sampler=None,
    shuffle: bool | str = False,
    seed: int = 0,
    epoch: int = 0,
    rank: int | None = None,
    world_size: int | None = None,
    drop_last: bool = False,
    dct_scale: str | None = None,
    remote: str | None = None,
    store=None,
    storage_options: dict | None = None,
    source_options: dict | None = None,
    cache_dir: str | None = None,
    cache_limit: int | str | None = None,
    block_size: int | str | None = None,
    cache_eviction: str | None = None,
    cache_options: dict | None = None,
    shuffle_options: dict | None = None,
    **kwargs,
):
    """A decode session over the restart-coded JPEG ``column``.

    It samples ``rows`` (physical rows; default every row of the dataset's view) with their ``tissue`` fractions, if
    given. ``remote`` is where :func:`stage_pack` put the pack. ``cache_dir`` is a node-local block cache, tuned by
    ``cache_limit``, ``block_size``, ``cache_eviction`` (``"auto"``, ``"lru"``, or ``"pin"``), and ``cache_options``.
    ``shuffle`` is ``False``, ``True`` / ``"uniform"``, ``"windowed"`` or ``"auto"``.
    """
    from ..codecs import RestartJpeg
    from ..loading.decode_loader import DecodeSession
    from ..loading.locality import (
        DEFAULT_WINDOW,
        check_windowed_cache_fit,
        default_shard_bytes,
        layout_from_records,
        source_bytes,
    )
    from ..loading.sampling import EpochSampler, SamplingIndex, coerce_sampler
    from .sources import CachedSource, open_source

    del kwargs
    if remote is None:
        records = packed_records(dataset, column)
    else:
        from ..loading.plan import Records

        index = RecordIndex.open_remote(remote, store=store, storage_options=storage_options)
        records = Records.from_index(index, _META)
    physical = np.arange(len(records)) if dataset._indices is None else dataset._indices
    positions = np.arange(len(physical)) if rows is None else np.asarray(rows, np.int64)
    labels = None
    if label is not None and label in dataset.features:
        labels = np.asarray(dataset.column(label))
        if labels.dtype.kind not in "iuf":
            labels = None
    index = SamplingIndex(
        np.asarray(physical[positions], np.int64),
        label=None if labels is None else labels[positions],
        tissue=None if tissue is None else np.asarray(tissue, np.float32)[positions],
    )
    remote_args = {} if remote is None else {"store": store, "storage_options": storage_options}
    source = open_source(records.files, **remote_args, **(source_options or {}))
    explicit_cache = {
        k: v
        for k, v in (("cache_limit", cache_limit), ("block_size", block_size), ("eviction", cache_eviction))
        if v is not None
    }
    if cache_dir is not None:
        merged_cache = dict(cache_options or {})
        overlap = set(explicit_cache) & set(merged_cache)
        if overlap:
            raise TypeError(f"pass {', '.join(sorted(overlap))} directly or in cache_options, not both")
        merged_cache.update(explicit_cache)
        source = CachedSource(source, cache_dir, **merged_cache)
    elif cache_options or explicit_cache:
        raise TypeError("cache_limit, block_size, cache_eviction and cache_options need cache_dir")
    options = dict(shuffle_options or {})
    shard_bytes = options.pop("shard_bytes", None)
    if shard_bytes is None:
        shard_bytes = default_shard_bytes(
            source,
            num_streams=options.get("num_streams"),
            window=options.get("window", DEFAULT_WINDOW),
        )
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
    if isinstance(resolved, EpochSampler) and resolved.order == "windowed":
        check_windowed_cache_fit(
            source,
            resolved.layout,
            shard_bytes,
            num_streams=resolved.num_streams,
            window=resolved.window,
            world_size=resolved.world_size,
            ranks_per_node=resolved.ranks_per_node,
        )
    return DecodeSession(
        RestartJpeg(dct_scale=dct_scale or "1/1"),
        records,
        index,
        source,
        resolved,
        column,
        shard_bytes=shard_bytes,
    )


def stage_pack(dataset, column: str, dest: str, *, store=None, storage_options: dict | None = None, **options):
    """Upload the restart-coded JPEG ``column`` and its index to ``dest`` (``"s3://bucket/ds"``, ``"gs://..."``,
    ``"az://..."``, or a key prefix inside an ``obstore`` ``store``), the index's ``meta.json`` last, and return what
    was written (:class:`~stable_datasets.storage.sources.Staged`). The bytes are the Lance data files the index points
    into (``dest/data/...``), or the pack of a plain column; the index is built first if the node has none. Read it back
    with ``image_session(dataset, column, remote=dest)``. ``options``: :func:`~stable_datasets.storage.sources.stage_files`'
    ``chunk_size``, ``max_concurrency``, ``retries`` ... ."""
    index = packed_records(dataset, column).source[0]
    root = index.meta.get("lance")
    if root is not None:
        options.setdefault("names", [os.path.relpath(f, root) for f in index.files])
    return index.upload(dest, store=store, storage_options=storage_options, **options)


def packed_records(dataset, column: str):
    """The :class:`~stable_datasets.loading.plan.Records` of the restart-coded JPEG ``column`` of every physical
    row of the Lance store ``dataset`` reads: pointing into its Lance data files when the column is blob-encoded,
    else into a pack of it."""
    from ..loading import Records

    cache = dataset._cache_dir
    dataset_of = getattr(dataset._backend, "_dataset", None)
    if cache is None or dataset_of is None:
        raise ValueError("a packed image session needs a dataset read from a store on local disk")
    files = ",".join(d.path for f in dataset_of.get_fragments() for d in f.data_files())
    stamp = hashlib.sha1(f"{dataset_of.version}:{files}".encode()).hexdigest()[:12]
    nbytes = dataset._backend.num_rows * (80 + 2 * _units_per_row(dataset, column))
    root = os.path.abspath(cache)
    if column in getattr(dataset._backend, "blob_columns", ()):
        index = RecordIndex.shared(
            f"blobs:{root}:{column}:{stamp}",
            lambda out: _build_blobs(dataset_of, root, column, out),
            nbytes=nbytes,
            owner=f"{root}/{INDEX_OWNER}{column}",
        )
    else:
        blob = Path(cache) / f"_pack.{column}.{stamp}.bin"
        index = RecordIndex.shared(
            f"pack:{os.path.abspath(blob)}",
            lambda out: _build_pack(dataset, column, blob, out),
            nbytes=nbytes,
            owner=os.path.abspath(blob),
        )
    return Records.from_index(index, _META)


def drop_indexes(cache_dir) -> None:
    """Remove the node's indexes over the image columns of the store at ``cache_dir`` (rebuilt by the next loader)."""
    from .record_index import remove_owned

    root = os.path.abspath(cache_dir)
    remove_owned(f"{root}/{INDEX_OWNER}")
    remove_owned(f"{root}/_pack.")


def _units_per_row(dataset, column: str) -> int:
    """MCUs of the first image: the index's per-row size estimate."""
    from ..codecs import jpeg_restart as jr

    batch = next(dataset._backend.iter_batches(), None)
    if batch is None or not len(batch[column]):
        return 0
    first = np.frombuffer(batch[column][0], np.uint8)
    info = jr.probe(first, np.array([0, len(first)], np.int64))
    return int(info["rows"][0] * info["cols"][0])


class _Scan:
    """The index columns of restart-coded images, from the chunks of images (a buffer of images back to back and their
    offsets) it is fed."""

    def __init__(self, column: str):
        self.column = column
        self.parts: dict[str, list] = {k: [] for k in (*_META, "size", "seg", "nseg")}

    def add(self, buf: np.ndarray, off: np.ndarray) -> None:
        from ..codecs import jpeg_restart as jr

        info = jr.probe(buf, off)
        seg, seg_off, ok = jr.segment_lengths(buf, off, info)
        if not ok.all():
            raise ValueError(f"column {self.column!r} holds images that are not restart-coded (one marker per MCU)")
        for k in ("h", "w", "mcu_h", "mcu_w"):
            self.parts[k].append(info[k])
        self.parts["sos_end"].append(info["sos_end"] - off[:-1])
        self.parts["size"].append(np.diff(off))
        self.parts["seg"].append(seg)
        self.parts["nseg"].append(np.diff(seg_off))

    def write(self, root: str, files: list[str], fid: np.ndarray | None, pos: np.ndarray | None, **fields) -> None:
        """The index at ``root``; ``fid`` and ``pos`` where each image is (default: one file, images back to back)."""
        n = sum(len(s) for s in self.parts["size"])
        size = np.concatenate(self.parts["size"]) if n else np.zeros(0, np.int64)
        nseg = np.concatenate(self.parts["nseg"]) if n else np.zeros(0, np.int64)
        columns = {k: np.concatenate(self.parts[k]) if n else np.zeros(0, np.int64) for k in _META}
        columns["fid"] = np.zeros(n, np.int64) if fid is None else fid
        if pos is None:
            pos = np.concatenate(([0], np.cumsum(size)[:-1])).astype(np.int64) if n else np.zeros(0, np.int64)
        columns["pos"] = pos
        seg = np.concatenate(self.parts["seg"]) if n else np.zeros(0, np.uint16)
        RecordIndex.write(root, files, columns, ragged=("seg", np.concatenate(([0], np.cumsum(nseg))), seg), **fields)


def _build_blobs(dataset_of, cache: str, column: str, root: str) -> None:
    """Index the blob-encoded ``column`` where Lance keeps it: reads every image once, writes none."""
    from .lance_files import blob_rows
    from .sources import LocalSource

    files, fid, pos, size = blob_rows(dataset_of, cache, column)
    source, scan = LocalSource(files), _Scan(column)
    try:
        for a in range(0, len(fid), _SCAN_ROWS):
            b = min(a + _SCAN_ROWS, len(fid))
            off = np.concatenate(([0], np.cumsum(size[a:b])))
            buf = np.empty(int(off[-1]), np.uint8)
            source.read_into(fid[a:b], pos[a:b], size[a:b], buf, off[:-1])
            scan.add(buf, off)
    finally:
        source.close()
    scan.write(root, files, fid, pos, lance=cache)


def _build_pack(dataset, column: str, blob: Path, root: str) -> None:
    from filelock import FileLock

    scan = _Scan(column)
    tmp = blob.with_name(blob.name + ".tmp")
    with FileLock(f"{blob}.lock"):
        write = not blob.exists()
        out = open(tmp, "wb") if write else None
        try:
            for batch in dataset._backend.iter_batches():
                images = batch[column]
                sizes = np.array([len(b) for b in images], np.int64)
                off = np.concatenate(([0], np.cumsum(sizes)))
                buf = np.frombuffer(b"".join(images), np.uint8)
                scan.add(buf, off)
                if out is not None:
                    out.write(buf)
            if out is not None:
                out.close()
                tmp.replace(blob)
                for stale in blob.parent.glob(f"_pack.{column}.*.bin"):
                    if stale != blob:
                        stale.unlink(missing_ok=True)
        finally:
            if out is not None:
                out.close()
            tmp.unlink(missing_ok=True)
    scan.write(root, [str(blob)], None, None)
