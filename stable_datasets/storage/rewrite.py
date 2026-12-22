"""Re-encoding a Lance store fragment by fragment, with Lance owning atomicity: no journal of our own.

    rewrite_in_place(cache_dir, features, convert, ...)    # same schema: every fragment replaced by a rewritten one
    convert_into(source, target, features, convert, ...)   # any schema: a sibling store, one source fragment at a time

**In place.** Each fragment is read, converted and written as a new fragment file; one Lance ``Rewrite`` transaction
swaps it for the old one (the manifest is the commit point, so a crash leaves the old fragment or the new, never a
mix); then ``cleanup_old_versions`` deletes the superseded fragment's file. At most one fragment is rewritten at a
time, so the store never grows by more than about one fragment on top of its size. A ``Rewrite`` puts the new
fragment last, so until the run finishes the rows are in a rotated order (the original order is back after the last
fragment; a crashed run is finished by running it again). The run's progress is a table metadata entry in the Lance
manifest itself: the fragments that existed when it started are the ones still to do, and every rewritten fragment
has a newer id, so a resumed run skips them.

**Sibling store.** Each source fragment is converted and appended to a new Lance dataset in one commit that carries the
source fragment's id as a transaction property; a resumed run reads which fragments are in the sibling from those
properties and skips them. ``free_source=True`` deletes each source fragment once its rows are in the sibling, so the
two stores together never hold much more than the larger one (the source is left empty).

``_metadata.json`` follows every commit (the cleanup removes the version it named), so the store opens at every step.
"""

from __future__ import annotations

import datetime
import itertools
import json
import os
import shutil
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path

import pyarrow as pa
from loguru import logger as logging

from ..core import _uri
from ..core.cache import _METADATA_FILE, _features_fingerprint, _read_metadata, _writer_lock
from ..core.schema import Features
from .backends._arrow import columns_of
from .lance_files import blob_columns, mark_blobs
from .rows import cache_metadata, encoded_batches, lance_counts


PENDING = "stable_datasets.core.reencode"
TOKEN = "stable_datasets.core.reencode.token"
FRAGMENT = "stable_datasets.core.reencode.fragment"

# (first row, the fragment's (key, stored example) pairs, whether it is the last fragment) -> (key, example) pairs
ConvertFragment = Callable[[int, Iterable, bool], Iterable]


def rewrite_in_place(
    cache_dir: str | os.PathLike,
    features: Features,
    convert: ConvertFragment,
    *,
    token: str,
    layout: str,
    layout_meta: dict | None,
    lineage: dict | None,
    publish: Callable[[dict], None],
) -> dict:
    """Replace every fragment of the store at ``cache_dir`` by ``convert``'d rows (same Arrow schema, ``features``
    may describe it differently: an ``Image`` stored as JPEG), one commit each.

    The store keeps its encodings: blob-encoded columns stay blob-encoded, plain ones plain.

    ``token`` names the conversion: a run that was interrupted continues only with the same token. ``publish(meta)``
    writes the store's provenance, given its ``_metadata.json``, once every fragment is done (before the run is marked
    finished, so an interruption in between only repeats the tail). Returns the store's ``_metadata.json``."""
    import lance

    cache_dir = os.fspath(cache_dir)
    with _writer_lock(cache_dir):
        dataset = lance.dataset(cache_dir)
        pending = json.loads(dataset.metadata.get(PENDING, "null"))
        _check_untagged(dataset)
        if pending is None:
            first_new = max((f.fragment_id for f in dataset.get_fragments()), default=-1) + 1
            pending = {"token": token, "first_new": first_new}
            dataset.update_metadata({PENDING: json.dumps(pending)})
            _settle(cache_dir)
            dataset = lance.dataset(cache_dir)
        elif pending["token"] != token:
            raise ValueError(
                f"{cache_dir} has an unfinished re-encode with other options: run it again with those options to "
                "finish it (its rows are in a mix of both encodings until then)"
            )
        todo = [f for f in dataset.get_fragments() if f.fragment_id < pending["first_new"]]
        first_rows = list(itertools.accumulate((f.count_rows() for f in todo), initial=0))
        blobs = tuple(blob_columns(dataset.schema))
        schema = mark_blobs(features.to_arrow_schema(), blobs)
        try:
            for i, old in enumerate(todo):
                dataset = _rewrite_fragment(
                    cache_dir,
                    dataset,
                    old.fragment_id,
                    features,
                    schema,
                    convert,
                    first_rows[i],
                    i == len(todo) - 1,
                    blobs,
                )
        finally:
            _settle(cache_dir)
        meta = _read_metadata(cache_dir)
        meta = _with_layout(meta, features, layout, layout_meta, lineage)
        _uri.write_text(_uri.join(cache_dir, _METADATA_FILE), json.dumps(meta, indent=2))
        publish(meta)
        lance.dataset(cache_dir).update_metadata({PENDING: None})
        meta = _settle(cache_dir)
    logging.info(f"Re-encoded {len(todo)} fragments of {cache_dir} in place")
    return meta


def is_pending(cache_dir: str | os.PathLike) -> bool:
    """Whether an in-place re-encode of the store at ``cache_dir`` was started and not finished."""
    import lance

    return PENDING in lance.dataset(os.fspath(cache_dir)).metadata


def _rewrite_fragment(
    cache_dir, dataset, fragment_id, features, schema, convert, first_row: int, last: bool, blobs: tuple[str, ...]
):
    import lance
    from lance import LanceOperation as Op
    from lance.fragment import LanceFragment

    old = next(f for f in dataset.get_fragments() if f.fragment_id == fragment_id)
    batches = encoded_batches(
        convert(first_row, _examples(old, first_row), last),
        features,
        num_encode_workers=4,
        cache_dir=cache_dir,
        blob_columns=blobs,
    )
    first = next(batches, None)
    new = []
    if first is not None:
        reader = pa.RecordBatchReader.from_batches(schema, itertools.chain([first], batches))
        new = [
            LanceFragment.create(
                cache_dir, reader, schema=schema, mode="create", data_storage_version=dataset.data_storage_version
            )
        ]
    operation = Op.Rewrite(groups=[Op.RewriteGroup([old.metadata], new)], rewritten_indices=[])
    dataset = lance.LanceDataset.commit(cache_dir, operation, read_version=dataset.version)
    _refresh_counts(cache_dir, dataset)
    _cleanup(dataset)
    return dataset


def convert_into(
    source_dir: str | os.PathLike,
    target_dir: str | os.PathLike,
    features: Features,
    convert: ConvertFragment,
    *,
    token: str,
    layout: str,
    layout_meta: dict | None,
    lineage: dict | None,
    free_source: bool = False,
    blobs: tuple[str, ...] = (),
) -> dict:
    """Convert the store at ``source_dir`` into a new Lance store at ``target_dir`` (``features`` are the new
    schema, ``blobs`` its blob-encoded columns), one source fragment per commit. ``target_dir`` holds a finished store when this returns; if the run is
    interrupted, calling it again with the same ``token`` and ``target_dir`` continues where it stopped (a
    ``target_dir`` of another token is started over). ``free_source`` deletes each source fragment once converted."""
    import lance

    source_dir, target_dir = os.fspath(source_dir), os.fspath(target_dir)
    source = lance.dataset(source_dir)
    if free_source:
        _check_untagged(source)
    done = _converted(target_dir, token)
    schema = mark_blobs(features.to_arrow_schema(), blobs)
    todo = list(source.get_fragments())
    first_rows = list(itertools.accumulate((f.count_rows() for f in todo), initial=0))
    for i, fragment in enumerate(todo):
        if fragment.fragment_id not in done:
            examples = _examples(fragment, first_rows[i])
            batches = encoded_batches(
                convert(first_rows[i], examples, i == len(todo) - 1),
                features,
                num_encode_workers=4,
                cache_dir=target_dir,
                blob_columns=blobs,
            )
            first = next(batches, None)
            if first is not None:
                lance.write_dataset(
                    pa.RecordBatchReader.from_batches(schema, itertools.chain([first], batches)),
                    target_dir,
                    mode="append",
                    max_rows_per_file=max(1, fragment.count_rows()),
                    transaction_properties={TOKEN: token, FRAGMENT: str(fragment.fragment_id)},
                )
        if free_source:
            _drop_fragment(source_dir, fragment.fragment_id)
    if not os.path.exists(target_dir):
        lance.write_dataset(schema.empty_table(), target_dir, mode="create", transaction_properties={TOKEN: token})
    meta = cache_metadata(lance.dataset(target_dir), features, layout=layout, layout_meta=layout_meta, lineage=lineage)
    _uri.write_text(_uri.join(target_dir, _METADATA_FILE), json.dumps(meta, indent=2))
    logging.info(f"Converted {len(todo)} fragments of {source_dir} into {target_dir}")
    return meta


def _converted(target_dir: str, token: str) -> set[int]:
    """The ids of the source fragments already in the sibling store at ``target_dir``; a store of another run is
    removed."""
    import lance

    if not os.path.exists(target_dir):
        return set()
    try:
        dataset = lance.dataset(target_dir)
        transactions = [t for t in dataset.get_transactions(dataset.latest_version) if t is not None]
        properties = [t.transaction_properties or {} for t in transactions]
        if properties and all(p.get(TOKEN) == token for p in properties):
            return {int(p[FRAGMENT]) for p in properties if FRAGMENT in p}
    except Exception as error:
        logging.warning(f"{target_dir} is not a store to continue ({error}); starting over")
    shutil.rmtree(target_dir)
    return set()


def _examples(fragment, first_row: int) -> Iterator:
    """``(row, stored example)`` of every row of a fragment, a record batch at a time."""
    row = first_row
    scan = {"blob_handling": "all_binary"} if blob_columns(fragment.schema) else {}
    for batch in fragment.to_batches(**scan):
        for example in columns_of(batch).rows():
            yield row, example
            row += 1


def _drop_fragment(cache_dir: str, fragment_id: int) -> None:
    import lance
    from lance import LanceOperation as Op

    dataset = lance.dataset(cache_dir)
    if any(f.fragment_id == fragment_id for f in dataset.get_fragments()):
        operation = Op.Delete(updated_fragments=[], deleted_fragment_ids=[fragment_id], predicate="true")
        dataset = lance.LanceDataset.commit(cache_dir, operation, read_version=dataset.version)
        _refresh_counts(cache_dir, dataset)
        _cleanup(dataset)


def _check_untagged(dataset) -> None:
    if dataset.tags.list():
        raise ValueError(
            f"{dataset.uri} has tagged Lance versions {sorted(dataset.tags.list())}, which would keep the files this "
            "run exists to free: delete the tags first"
        )


def _cleanup(dataset) -> None:
    """Delete every file no version but the latest uses (the writer lock is held, so none is in flight)."""
    dataset.cleanup_old_versions(older_than=datetime.timedelta(0), delete_unverified=True)


def _refresh_counts(cache_dir: str, dataset) -> dict:
    meta = {**_read_metadata(cache_dir), **lance_counts(dataset)}
    _uri.write_text(_uri.join(cache_dir, _METADATA_FILE), json.dumps(meta, indent=2))
    return meta


def _settle(cache_dir: str) -> dict:
    """Point ``_metadata.json`` at the latest version, then delete the files of the older ones."""
    import lance

    dataset = lance.dataset(cache_dir)
    meta = _refresh_counts(cache_dir, dataset)
    _cleanup(dataset)
    return meta


def _with_layout(meta: dict, features: Features, layout: str, layout_meta: dict | None, lineage: dict | None) -> dict:
    previous = meta.get("layout")
    meta = {k: v for k, v in meta.items() if k != previous}
    meta["layout"] = layout
    meta["schema_fingerprint"] = _features_fingerprint(features)
    if layout_meta:
        meta[layout] = layout_meta
    if lineage:
        meta["lineage"] = lineage
    return meta


def drop_packs(cache_dir: str | os.PathLike) -> None:
    """Remove what the planner derived from the store's image columns: the node indexes built over them and, for a
    column that is not blob-encoded, its packed copy (``_pack.<column>.<id>.bin``). They are rebuilt by the next
    ``loader`` call."""
    from .packed import drop_indexes

    drop_indexes(cache_dir)
    for blob in Path(cache_dir).glob("_pack.*.bin"):
        blob.unlink(missing_ok=True)
        Path(f"{blob}.lock").unlink(missing_ok=True)
