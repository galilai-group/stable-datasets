"""Re-encode: change how a store's media are encoded without a second copy of it.

    fast = ds.reencode(max_side=256)                      # in place: every fragment rewritten, one commit each
    fast = ds.reencode(into="/scratch/tok", tokenizer=t)  # a sibling store, resumable, for a changed schema
    fast = ds.reencode(into="/scratch/c10", free_source=True, max_side=64)  # ... freeing each source fragment as it goes

Options are those of :meth:`StableDataset.materialize` (the codec's prep: ``max_side`` / ``quality`` /
``restart_interval`` for images, ...). Where ``materialize`` writes a whole new store next to the source, so the disk
holds both, ``reencode`` works one Lance fragment at a time (:mod:`stable_datasets.storage.rewrite`):

* **in place** (the default): Lance's ``Rewrite`` transaction swaps each fragment for its re-encoded self and
  ``cleanup_old_versions`` deletes the old file, so the store never grows by more than about one fragment, and a crash
  leaves it readable, at some fragment's old or new bytes. Run again with the same options to finish. It needs the
  schema to stay the same (a re-encoded JPEG is still a JPEG): the preps that change it say so and want ``into=``.
* **into** a sibling store, for anything else (a new layout or columns): each source fragment is converted and appended
  in one commit that records which fragment it was, so an interrupted run continues without redoing finished work.
  ``free_source=True`` deletes each source fragment once its rows are in the sibling, for a disk too small for both.

Nothing here is a journal of its own: Lance's manifest is the commit point, and the progress is metadata Lance keeps
(a table entry in place, a transaction property in the sibling). ``materialize.json`` records the new options and
the previous ones in its chain, so chained ``materialize`` / ``reencode`` calls warn about upscaling and double lossy
encodes.

``reencode`` on a canonical cache makes that cache the re-encoded one (a warning says so); datasets and loaders open on
the old version should be opened again.
"""

from __future__ import annotations

import contextlib
import json
import os
import warnings
from pathlib import Path

from . import _uri
from .cache import _writer_lock
from .materialize import (
    _FORMAT,
    MATERIALIZE_FILE,
    MaterializeWarning,
    _check_target,
    _digest,
    _layout,
    _publish,
    _spec_json,
    _warn_chain,
    convert,
    open_store,
    read_provenance,
    resolve_spec,
)
from .quarantine import ErrorPolicy, read_entries, write_entries
from .schema import Video


def reencode_dataset(
    ds,
    opts,
    *,
    into=None,
    free_source: bool = False,
    overwrite: bool = False,
    workers: int | None = None,
    on_error: str = "raise",
    max_corrupt_ratio: float | None = None,
):
    """``ds.reencode``: ``ds`` re-encoded in place, or into the store ``into`` (see the module docstring)."""
    from ..codecs.video import VideoPrep
    from ..storage.resized import ResizedImageStorage
    from ..storage.rewrite import convert_into, drop_packs, is_pending, rewrite_in_place
    from ..storage.rows import RowStorage

    cache = None if ds._cache_dir is None else _uri.local_path(ds._cache_dir)
    if cache is None:
        raise ValueError("reencode needs a dataset read from a store on local disk")
    if ds._indices is not None:
        raise ValueError("reencode works on the whole store, not on a selection of its rows")
    if type(ds.storage) not in (RowStorage, ResizedImageStorage):
        raise NotImplementedError(
            f"reencode works on Lance row stores, not {ds.storage.layout!r}; use ds.materialize(...) to make a new store"
        )
    if free_source and into is None:
        raise ValueError("free_source deletes the source as a sibling store is written: it needs into=")
    features = ds.features
    spec = resolve_spec(features, opts)
    if any(isinstance(p, VideoPrep) for p in spec.values()) or any(isinstance(f, Video) for f in features.values()):
        raise NotImplementedError("a video store is not a Lance row store: use ds.materialize(...) to re-encode it")
    storage, _, out_features = _layout(features, spec)
    spec_json = _spec_json(spec)
    previous = read_provenance(cache)
    source = {"id": previous["id"] if previous is not None else cache.name, "rows": None}
    policy = ErrorPolicy(on_error, max_corrupt_ratio, stage="reencode")
    chain = [*(previous or {}).get("chain", []), *([previous["spec"]] if previous else [])]

    def provenance(rows: int, in_place: bool) -> dict:
        return {
            "format": _FORMAT,
            "id": _digest(source, spec_json),
            "source": source,
            "spec": spec_json,
            "chain": chain,
            "num_rows": rows,
            "layout": storage.layout,
            "in_place": in_place,
        }

    if into is None:
        if not out_features.to_arrow_schema().equals(features.to_arrow_schema()):
            raise ValueError(
                "these options change the schema of the store, which an in-place rewrite keeps: "
                "pass into=PATH to convert it into a sibling store"
            )
        if previous is not None and previous["spec"] == spec_json and not is_pending(cache):
            return open_store(cache, out_features, ds.info)
        _warn(previous, spec, cache)
        drop_packs(cache)
        convert_fragment = _convert_fragment(features, spec, policy, workers, cache)

        def publish(meta: dict) -> None:
            _write_json(cache / MATERIALIZE_FILE, provenance(meta["num_rows"], True))

        try:
            rewrite_in_place(
                cache,
                out_features,
                convert_fragment,
                token=_digest(source, spec_json),
                layout=storage.layout,
                layout_meta=storage.layout_meta(out_features),
                lineage={"materialize": spec_json},
                publish=publish,
            )
        except BaseException as error:
            if policy.tripped is not None and error is not policy.tripped:
                raise policy.tripped from error
            raise
        drop_packs(cache)
        return open_store(cache, out_features, ds.info)

    target = Path(into)
    if target.resolve() == cache.resolve():
        raise ValueError("into= is a different store than the one being re-encoded; omit it to re-encode in place")
    if _check_target(target, source, spec_json, overwrite):
        return open_store(target, out_features, ds.info)
    _warn(previous, spec, None)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(target.name + ".tmp")
    with _writer_lock(target), _writer_lock(cache) if free_source else contextlib.nullcontext():
        if _check_target(target, source, spec_json, overwrite):
            return open_store(target, out_features, ds.info)
        try:
            meta = convert_into(
                cache,
                tmp,
                out_features,
                _convert_fragment(features, spec, policy, workers, tmp),
                token=_digest(source, spec_json),
                layout=storage.layout,
                layout_meta=storage.layout_meta(out_features),
                lineage={"materialize": spec_json},
                free_source=free_source,
                blobs=storage.blob_columns(out_features),
            )
        except BaseException as error:
            if policy.tripped is not None and error is not policy.tripped:
                raise policy.tripped from error
            raise
        _write_json(tmp / MATERIALIZE_FILE, provenance(meta["num_rows"], False))
        _publish(tmp, target)
    return open_store(target, out_features, ds.info)


def _warn(previous: dict | None, spec, cache: Path | None) -> None:
    if previous is not None:
        _warn_chain(previous, spec)
    elif cache is not None:
        warnings.warn(
            f"{cache} has no materialize.json, so it is a canonical cache: re-encoding it in place leaves it holding "
            "the re-encoded copy, which a later plain load_dataset refuses (use into= to keep the canonical one)",
            MaterializeWarning,
            stacklevel=4,
        )


def _convert_fragment(features, spec, policy: ErrorPolicy, workers, sidecar: Path):
    """The per-fragment conversion of :mod:`stable_datasets.storage.rewrite`: ``spec``'s preps over the rows, rows that
    fail dropped by the policy (recorded in ``quarantine.jsonl`` of ``sidecar`` as they happen, with the row numbers
    of the whole store), the policy's final ratio check after the last fragment."""
    before = read_entries(sidecar)

    def convert_fragment(first_row: int, examples, last: bool):
        start = len(policy.entries)
        yield from convert(examples, features, spec, workers=workers, policy=policy, finish=False)
        for entry in policy.entries[start:]:
            entry["row"] += first_row
        if last:
            policy.finish()
        if policy.on_error == "quarantine" and policy.entries:
            merged = {(e["key"], e["column"]): e for e in [*before, *policy.entries]}
            write_entries(sidecar, sorted(merged.values(), key=lambda e: (e["row"] is None, e["row"] or 0)))

    return convert_fragment


def _write_json(path: Path, doc: dict) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(doc, indent=2))
    os.replace(tmp, path)
