"""The planner's view of a store's restart-coded JPEG column: its images back to back in one file, and a per-node
:class:`~stable_datasets.storage.record_index.RecordIndex` of where each image is and where its MCU units are.

    records = packed_records(dataset, "image")      # loading.Records for Planner(RestartJpeg(), records, ...)
    loader = pack_loader(dataset, "image", 64, transforms=chain)       # a PlanLoader over them

The planner addresses an image by byte offset, so the first call packs the column once into ``_pack.<column>.<id>.bin``
next to the Lance dataset (the same bytes, in one file; ``<id>`` names the Lance data files, so a rewritten store
gets a new pack). The index (header facts, MCU segment lengths) is built once per node and memory-mapped by every
loader process (``$SDS_INDEX_DIR``, else ``/dev/shm`` when it fits).
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

import numpy as np

from .record_index import RecordIndex


_META = ("h", "w", "mcu_h", "mcu_w", "sos_end")


def pack_loader(
    dataset,
    column: str,
    batch_size: int,
    *,
    transforms=None,
    rows=None,
    tissue=None,
    label: str | None = "label",
    sampler=None,
    shuffle: bool = False,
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
    cache_options: dict | None = None,
    shuffle_options: dict | None = None,
    **kwargs,
):
    """A :class:`~stable_datasets.loading.PlanLoader` over the restart-coded JPEG ``column`` through the planner
    (``Planner`` + ``RestartJpeg``), so the fused decode and view fast paths and partial-MCU decoding apply. It samples
    ``rows`` (physical rows; default every row of the dataset's view) with their ``tissue`` fractions, if given.
    Batches hold the image (key ``column``), ``label`` (that column of the dataset, if it is numeric) and the physical
    row, ``sample_idx``.

    ``remote``: where :func:`stage_pack` put the pack (``"s3://bucket/ds"``, or a key prefix inside ``store``). The
    pack's bytes are then read with range GETs by an :class:`~stable_datasets.storage.sources.ObjectSource`
    (``source_options``: its arguments; ``store``, ``storage_options``: see there) instead of from local disk; the
    node still reads the dataset's own (small) label columns.

    ``cache_dir``: a node-local directory (NVMe, ``/dev/shm``) for a :class:`~stable_datasets.storage.sources.CachedSource` block
    cache between the loader and the pack (``cache_options``: its arguments, e.g. ``cache_limit``, ``block_size``,
    ``mode``); every process of the node shares it. ``shuffle`` is ``False``, ``True`` / ``"uniform"`` (a uniform
    permutation of each epoch), ``"windowed"`` (locality-aware: each node reads about ``1 / nodes`` of the pack and a few
    shards at a time) or ``"auto"`` (windowed when the pack is bigger than the cache); ``shuffle_options``: ``shard_bytes``
    (the pack's byte range one shard covers), ``num_streams``, ``window``, ``ranks_per_node``."""
    from ..codecs import RestartJpeg
    from ..loading import PlanLoader, Planner, SamplingIndex, coerce_sampler
    from ..loading.locality import layout_from_records, source_bytes
    from .sources import CachedSource, open_source

    if remote is None:
        records = packed_records(dataset, column)
    else:
        from ..loading import Records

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
    if cache_dir is not None:
        source = CachedSource(source, cache_dir, **(cache_options or {}))
    elif cache_options:
        raise TypeError("cache_options needs cache_dir")
    options = dict(shuffle_options or {})
    shard_bytes = options.pop("shard_bytes", None)
    if shard_bytes is None:
        shard_bytes = (
            1 << 62
            if getattr(source, "mode", None) == "fragment"
            else 8 * getattr(source, "block_size", 8 << 20)
            if isinstance(source, CachedSource)
            else 64 << 20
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
    chain = dataset._transform if transforms is None else transforms
    planner = Planner(RestartJpeg(dct_scale=dct_scale or "1/1"), records, chain, index=index, sampler=resolved)
    return PlanLoader(
        planner,
        source,
        batch_size,
        seed=seed,
        epoch=epoch,
        key=column,
        drop_last=drop_last,
        **kwargs,
    )


def stage_pack(dataset, column: str, dest: str, *, store=None, storage_options: dict | None = None, **options):
    """Upload the restart-coded JPEG pack of ``column`` and its index to ``dest`` (``"s3://bucket/ds"``, ``"gs://..."``,
    ``"az://..."``, or a key prefix inside an ``obstore`` ``store``), the index's ``meta.json`` last, and return what
    was written (:class:`~stable_datasets.storage.sources.Staged`). The pack is built first if the node has none. Read it back
    with ``pack_loader(dataset, column, ..., remote=dest)``. ``options``: :func:`~stable_datasets.storage.sources.stage_files`'
    ``chunk_size``, ``max_concurrency``, ``retries`` ... ."""
    records = packed_records(dataset, column)
    return records.source[0].upload(dest, store=store, storage_options=storage_options, **options)


def packed_records(dataset, column: str):
    """The planner's :class:`~stable_datasets.loading.Records` of the restart-coded JPEG ``column`` of every physical
    row of the Lance store ``dataset`` reads."""
    from ..loading import Records

    cache = dataset._cache_dir
    dataset_of = getattr(dataset._backend, "_dataset", None)
    if cache is None or dataset_of is None:
        raise ValueError("the planner loader needs a dataset read from a store on local disk")
    files = ",".join(d.path for f in dataset_of.get_fragments() for d in f.data_files())
    stamp = hashlib.sha1(f"{dataset_of.version}:{files}".encode()).hexdigest()[:12]
    blob = Path(cache) / f"_pack.{column}.{stamp}.bin"
    index = RecordIndex.shared(
        f"pack:{os.path.abspath(blob)}",
        lambda root: _build(dataset, column, blob, root),
        nbytes=dataset._backend.num_rows * (80 + 2 * _units_per_row(dataset, column)),
        owner=os.path.abspath(blob),
    )
    return Records.from_index(index, _META)


def _units_per_row(dataset, column: str) -> int:
    """MCUs of the first image: the index's per-row size estimate."""
    from ..codecs import jpeg_restart as jr

    batch = next(dataset._backend.iter_batches(), None)
    if batch is None or not len(batch[column]):
        return 0
    first = np.frombuffer(batch[column][0], np.uint8)
    info = jr.probe(first, np.array([0, len(first)], np.int64))
    return int(info["rows"][0] * info["cols"][0])


def _build(dataset, column: str, blob: Path, root: str) -> None:
    from filelock import FileLock

    from ..codecs import jpeg_restart as jr

    parts: dict[str, list] = {k: [] for k in (*_META, "size", "seg", "nseg")}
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
                info = jr.probe(buf, off)
                seg, seg_off, ok = jr.segment_lengths(buf, off, info)
                if not ok.all():
                    raise ValueError(f"column {column!r} holds images that are not restart-coded (one marker per MCU)")
                if out is not None:
                    out.write(buf)
                for k in ("h", "w", "mcu_h", "mcu_w"):
                    parts[k].append(info[k])
                parts["sos_end"].append(info["sos_end"] - off[:-1])
                parts["size"].append(sizes)
                parts["seg"].append(seg)
                parts["nseg"].append(np.diff(seg_off))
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
    n = sum(len(s) for s in parts["size"])
    size = np.concatenate(parts["size"]) if n else np.zeros(0, np.int64)
    nseg = np.concatenate(parts["nseg"]) if n else np.zeros(0, np.int64)
    columns = {k: np.concatenate(parts[k]) if n else np.zeros(0, np.int64) for k in _META}
    columns["fid"] = np.zeros(n, np.int64)
    columns["pos"] = np.concatenate(([0], np.cumsum(size)[:-1])).astype(np.int64) if n else np.zeros(0, np.int64)
    seg = np.concatenate(parts["seg"]) if n else np.zeros(0, np.uint16)
    RecordIndex.write(root, [str(blob)], columns, ragged=("seg", np.concatenate(([0], np.cumsum(nseg))), seg))
