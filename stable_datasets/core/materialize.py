"""Materialize: a task's lossy or task-specific copy of a dataset, made once and reused.

    ds = CIFAR10(split="train")                                      # canonical, lossless; downloads once
    fast = CIFAR10(split="train", materialize={"max_side": 128})     # a materialized copy (a path is picked)
    fast = ds.materialize("/scratch/c10-128", max_side=128)          # the same, from a loaded dataset
    fast = ds.materialize(None, image={"max_side": 128})             # one dict per media column (several columns)

Options are the fields of the codec's prep (``stable_datasets.codecs``): ``max_side`` / ``quality`` for images,
``sample_rate`` / ``mono`` for audio, ``window`` / ``lowpass`` for 1D series, ``tokenizer`` for text, ``short_edge`` /
``keyint`` for video. Plain ``load_dataset`` (no ``materialize``) is never changed by any of this.

A bad item (corrupt bytes, a transient read error) aborts the run unless ``on_error="skip"`` drops it or
``on_error="quarantine"`` drops it and records it in the store's ``quarantine.jsonl`` (``max_corrupt_ratio`` stops a run
that drops too many); see :mod:`stable_datasets.core.quarantine`.

Three-step lookup, nothing is converted twice and nothing is downloaded when it can be avoided:

1. the target exists with a matching ``materialize.json``: it is opened (a different source or options raise
   ``ValueError`` unless ``overwrite=True``);
2. the canonical cache is on disk: it is converted from there;
3. otherwise download, convert and save are one streaming pass (``examples -> converter threads -> Lance writer``);
   no canonical cache is written and no intermediate files are kept.

A store is written to ``<target>.tmp`` and renamed when complete, so an interrupted run leaves no half store, and
its ``materialize.json`` (source, options, earlier options when chained) is what chained ``materialize`` calls warn
from: asking for more pixels than a reduced copy has, or re-encoding a JPEG twice.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import warnings
from collections import deque
from collections.abc import Callable, Iterable, Iterator, Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np
from loguru import logger as logging

from ..codecs.prepare import Prep, prep_class
from . import _uri
from .cache import _writer_lock, open_cache
from .quarantine import FAILED, ColumnError, ErrorPolicy
from .schema import Features, Video


MATERIALIZE_FILE = "materialize.json"
_FORMAT = 1
_ROWS_PER_READ = 1024


class MaterializeWarning(UserWarning):
    """A materialize that is allowed but probably not what was meant (upscaling, a second lossy encode)."""


# -- options -----------------------------------------------------------------------------------------------------


def resolve_spec(features: Features, opts: Mapping) -> dict[str, Prep]:
    """The prep of each column the options name: a ``{column: options}`` dict, or flat options when the dataset has
    one media column."""
    media = [name for name, f in features.items() if prep_class(f) is not None]
    if not opts:
        raise ValueError(f"materialize needs options, e.g. {{'max_side': 256}}; media columns: {media}")
    if all(isinstance(v, Mapping) for v in opts.values()):
        per_column = {name: dict(v) for name, v in opts.items()}
    elif len(media) == 1:
        per_column = {media[0]: dict(opts)}
    else:
        raise ValueError(
            f"{len(media)} media columns {media}: say which one gets which options, "
            f"materialize={{{media[0]!r}: {{...}}, ...}}"
        )
    spec = {}
    for name, column_opts in per_column.items():
        if name not in features:
            raise ValueError(f"materialize names column {name!r}; the dataset has {list(features)}")
        cls = prep_class(features[name])
        if cls is None:
            raise ValueError(
                f"column {name!r} ({features[name]!r}) has nothing to materialize; media columns: {media}"
            )
        spec[name] = cls.build(**column_opts)
    return spec


def store_features(features: Features, doc: dict) -> Features:
    """The features of a store whose ``materialize.json`` is ``doc``: ``features`` (those the builder declares) with the
    recorded options applied, for a canonical cache that an in-place materialize replaced."""
    opts = {name: {k: v for k, v in prep.items() if k != "kind"} for name, prep in doc["spec"].items()}
    return _layout(features, resolve_spec(features, opts))[2]


def _spec_json(spec: Mapping[str, Prep]) -> dict:
    return json.loads(json.dumps({name: prep.describe() for name, prep in sorted(spec.items())}))


def _digest(*parts) -> str:
    return hashlib.sha1(json.dumps(parts, sort_keys=True).encode()).hexdigest()[:16]


# -- converting ---------------------------------------------------------------------------------------------------


def ordered_map(fn: Callable, items: Iterable, *, workers: int | None = None) -> Iterator:
    """``fn(item)`` for every item, in order, on ``workers`` threads (decoding, resizing and encoding release the
    GIL). At most ``4 * workers`` items are in flight, so memory stays flat."""
    if workers is None:
        from ._native import usable_cpus

        workers = min(8, usable_cpus())
    if workers <= 1:
        yield from map(fn, items)
        return
    pool = ThreadPoolExecutor(workers)
    pending: deque = deque()
    try:
        for item in items:
            pending.append(pool.submit(fn, item))
            if len(pending) >= 4 * workers:
                yield pending.popleft().result()
        while pending:
            yield pending.popleft().result()
    finally:
        pool.shutdown(wait=True, cancel_futures=True)


def convert(
    examples: Iterable,
    features: Features,
    plan: Mapping[str, Prep],
    *,
    workers: int | None = None,
    policy: ErrorPolicy | None = None,
    count_ok: bool = True,
    finish: bool = True,
) -> Iterator:
    """``(key, example)`` pairs with every column of ``plan`` prepared, in order, by ``workers`` threads. With a
    ``policy`` that keeps going, an item whose prep fails is left out (and recorded); ``count_ok=False`` leaves the
    successes out of its ratio when another guard counts the same items; ``finish=False`` leaves the policy's final ratio
    check to the caller (a stream converted in several parts)."""
    guarded = policy is not None and policy.active

    def prepare(key, example):
        out = dict(example)
        for name, prep in plan.items():
            value = example.get(name)
            if value is not None:
                try:
                    stored = features[name].encode(value)
                    out[name] = prep(features[name].format(stored, format_type=prep.stored_format))
                except Exception as error:
                    if not guarded:
                        raise
                    raise ColumnError(name) from error
        return key, out

    def one(item):
        row, (key, example) = item
        if not guarded:
            return prepare(key, example)
        return policy.guard(prepare, key, example, key=key, row=row, example=example, count_ok=count_ok)

    for result in ordered_map(one, enumerate(examples), workers=workers):
        if result is not FAILED:
            yield result
    if guarded and count_ok and finish:
        policy.finish()


def _stored_rows(ds) -> Iterator:
    """``(row, stored example)`` of every row of a dataset (its view's rows, in order), as the cache keeps them."""
    for start in range(0, len(ds), _ROWS_PER_READ):
        positions = np.arange(start, min(start + _ROWS_PER_READ, len(ds)), dtype=np.int64)
        physical = ds._indices[positions] if ds._indices is not None else positions
        yield from zip(positions.tolist(), ds._backend.take(physical).rows())


# -- layouts ------------------------------------------------------------------------------------------------------


def _layout(features: Features, spec: Mapping[str, Prep]):
    """``(storage, plan, output features)``: the layout that writes the store, the preps it leaves to the caller
    (``convert``), and the features of the result. Images go through ``ResizedImageStorage`` (restart-coded JPEG,
    loadable with the planner's FAST decode); a video column is a ``VideoStorage``; the rest is plain rows."""
    from ..codecs.image import ImagePrep
    from ..codecs.video import VideoPrep
    from ..codecs.volume import VolumePrep
    from ..storage.resized import ResizedImageStorage
    from ..storage.rows import RowStorage
    from ..storage.volume import VolumeStorage

    out = Features({name: spec[name].output_feature(f) if name in spec else f for name, f in features.items()})
    videos = [name for name, prep in spec.items() if isinstance(prep, VideoPrep)]
    if videos:
        if len(spec) > 1:
            raise ValueError("a video column is materialized on its own: it becomes a VideoStorage store")
        storage = spec[videos[0]].storage()
        return storage, {}, storage.apply(out)
    volumes = {name: prep for name, prep in spec.items() if isinstance(prep, VolumePrep)}
    if volumes:
        if len(volumes) != len(spec):
            raise ValueError("volume columns are materialized on their own: they become a VolumeStorage store")
        layouts = {(p.chunk, p.compression, p.level, p.spacing) for p in volumes.values()}
        if len(layouts) != 1:
            raise ValueError("every volume column of a store is chunked and compressed alike: give them one layout")
        chunk, compression, level, spacing = layouts.pop()
        return VolumeStorage(chunk=chunk, compression=compression, level=level, spacing=spacing), spec, out
    images = {name: prep for name, prep in spec.items() if isinstance(prep, ImagePrep)}
    first = next(iter(images.values()), None)
    if first is not None and all(p.describe() == first.describe() for p in images.values()):
        prep = first
        storage = ResizedImageStorage(
            max_side=prep.max_side,
            max_size=prep.max_size,
            quality=prep.quality,
            restart_interval=prep.restart_interval,
            columns=tuple(images),
        )
        return storage, {n: p for n, p in spec.items() if n not in images}, out
    return RowStorage(), dict(spec), out


# -- the store on disk ---------------------------------------------------------------------------------------------


def read_provenance(path: str | os.PathLike) -> dict | None:
    """The ``materialize.json`` of a materialized store, or None."""
    file = Path(path) / MATERIALIZE_FILE
    return json.loads(file.read_text()) if file.exists() else None


def _check_target(path: Path, source: dict, spec: dict, overwrite: bool) -> bool:
    """True when ``path`` holds the store these options ask for; False when there is nothing to reuse; raises when
    something else is there and ``overwrite`` is not set."""
    if not path.exists() or (path.is_dir() and not any(path.iterdir())):
        return False
    doc = read_provenance(path)
    if doc is not None and doc.get("source") == source and doc.get("spec") == spec:
        return True
    if overwrite:
        return False
    if doc is None:
        raise ValueError(f"{path} exists and is not a materialized store: choose another path or pass overwrite=True")
    raise ValueError(
        f"{path} holds a different materialized store (source {doc.get('source')}, options {doc.get('spec')}) than "
        f"the one asked for (source {source}, options {spec}): choose another path or pass overwrite=True"
    )


def open_store(path: str | os.PathLike, features: Features, info):
    """The dataset of the store at ``path``, whose columns are ``features``."""
    from .dataset import StableDataset

    result = open_cache(path, features)
    return StableDataset(
        features=features,
        info=replace(info, features=features),
        backend=result.backend,
        num_rows=result.num_rows,
        storage=result.storage,
    )


def _publish(tmp: Path, path: Path) -> None:
    """Rename a finished store into place (an old one at ``path`` is replaced; it is gone or intact, never half)."""
    if path.exists():
        old = path.with_name(path.name + ".old")
        shutil.rmtree(old, ignore_errors=True)
        os.rename(path, old)
        os.rename(tmp, path)
        shutil.rmtree(old, ignore_errors=True)
    else:
        os.rename(tmp, path)


def materialize_split(
    *,
    features: Features,
    info,
    source_id: str,
    rows: str | None,
    opts: Mapping,
    target: Path | None,
    overwrite: bool,
    workers: int | None,
    previous: dict | None,
    canonical: Callable[[], object | None],
    stream: Callable[[], Iterable] | None,
    default_dir: Path,
    on_error: str = "raise",
    max_corrupt_ratio: float | None = None,
    in_place: bool = False,
):
    """One split's materialized dataset by the three-step lookup (see the module docstring). ``in_place`` records that
    the store replaces (or is) the canonical cache of its source, so a builder opens it as that split.

    ``source_id`` names the source (a canonical cache directory, or a materialized store's id); ``rows`` is a hash of
    a view's rows. ``canonical()`` is the dataset when it is cached locally, else None; ``stream()`` is the builder's
    download-and-yield for the case where it is not. ``previous`` is the source's own ``materialize.json``. ``on_error`` and ``max_corrupt_ratio`` are
    :class:`~stable_datasets.core.quarantine.ErrorPolicy`'s.
    """
    from ..codecs.video import VideoPrep
    from ..storage.resized import ResizedImageStorage

    policy = ErrorPolicy(on_error, max_corrupt_ratio, stage="materialize")
    spec = resolve_spec(features, opts)
    if policy.active and any(isinstance(p, VideoPrep) for p in spec.values()):
        raise ValueError(
            "on_error applies to image, audio, series and text columns: a video store is written in one pass"
        )
    spec_json = _spec_json(spec)
    source = {"id": source_id, "rows": rows}
    storage, plan, out_features = _layout(features, spec)
    if target is None:
        target = default_dir.with_name(f"{default_dir.name}.m-{_digest(source, spec_json)[:10]}")
    target = Path(target)

    def opened():
        return open_store(target, out_features, info)

    if _check_target(target, source, spec_json, overwrite):
        return opened()
    if previous is not None:
        _warn_chain(previous, spec)
    target.parent.mkdir(parents=True, exist_ok=True)
    with _writer_lock(target):
        if _check_target(target, source, spec_json, overwrite):
            return opened()
        local = canonical()
        if local is not None:
            _reject_stores(local.features)
            examples: Iterable = _stored_rows(local)
        elif stream is not None:
            examples = stream()
        else:
            raise ValueError("nothing to materialize from: no canonical cache and no builder to download from")
        tmp = target.with_name(target.name + ".tmp")
        shutil.rmtree(tmp, ignore_errors=True)
        try:
            images = isinstance(storage, ResizedImageStorage)
            if plan:
                examples = convert(examples, features, plan, workers=workers, policy=policy, count_ok=not images)
            extra = {"errors": policy} if images else {}
            meta = storage.write(examples, out_features, str(tmp), lineage={"materialize": spec_json}, **extra)
            policy.flush(tmp)
            doc = {
                "format": _FORMAT,
                "id": _digest(source, spec_json),
                "source": source,
                "spec": spec_json,
                "chain": [*(previous or {}).get("chain", []), *([previous["spec"]] if previous else [])],
                "num_rows": meta.num_rows,
                "layout": storage.layout,
                **({"in_place": True} if in_place else {}),
            }
            (tmp / MATERIALIZE_FILE).write_text(json.dumps(doc, indent=2))
            _publish(tmp, target)
        except BaseException as error:
            shutil.rmtree(tmp, ignore_errors=True)
            if policy.tripped is not None and error is not policy.tripped:
                raise policy.tripped from error
            raise
        finally:
            Path(f"{tmp}.lock").unlink(missing_ok=True)
    logging.info(f"Materialized {meta.num_rows} rows to {target}")
    return opened()


def _reject_stores(features: Features) -> None:
    for name, f in features.items():
        if isinstance(f, Video) and f.storage in (*Video.STORES, "frames"):
            raise NotImplementedError(
                f"column {name!r} is already a video store; materialize from the canonical dataset instead"
            )


def _warn_chain(previous: dict, spec: Mapping[str, Prep]) -> None:
    for name, prep in spec.items():
        before = previous.get("spec", {}).get(name)
        if before is not None:
            for message in prep.check_chain(before):
                warnings.warn(f"materialize of column {name!r}: {message}", MaterializeWarning, stacklevel=4)


def materialize_dataset(
    ds,
    path,
    opts: Mapping,
    *,
    overwrite: bool = False,
    workers: int | None = None,
    on_error: str = "raise",
    max_corrupt_ratio: float | None = None,
    in_place: bool = False,
):
    """``ds.materialize``: the dataset (or its selected rows) materialized at ``path`` (None: next to its cache)."""
    cache = ds._cache_dir
    if cache is None:
        raise ValueError("materialize needs a dataset read from a cache; an in-memory dataset has no source to record")
    previous = read_provenance(cache)
    source_id = previous["id"] if previous is not None else Path(cache).name
    rows = None if ds._indices is None else hashlib.sha1(np.ascontiguousarray(ds._indices).tobytes()).hexdigest()[:16]
    return materialize_split(
        features=ds.features,
        info=ds.info,
        source_id=source_id,
        rows=rows,
        opts=opts,
        target=None if path is None else Path(path),
        overwrite=overwrite,
        workers=workers,
        previous=previous,
        canonical=lambda: ds,
        stream=None,
        default_dir=Path(cache),
        on_error=on_error,
        max_corrupt_ratio=max_corrupt_ratio,
        in_place=in_place,
    )


def materialize_builder(
    *,
    instance,
    features: Features,
    split: str | None,
    split_names: list[str] | None,
    opts: Mapping,
    path,
    overwrite: bool,
    workers: int | None,
    shard_dir: Callable[[str], str],
    is_built: Callable[[str], bool],
    open_split: Callable[[str], object],
    generators: Callable[[], list],
    on_error: str = "raise",
    max_corrupt_ratio: float | None = None,
    in_place: bool = False,
) -> dict:
    """``{split name: dataset}`` for ``load_dataset(..., materialize=opts)``. ``path`` is the store of ``split``, or
    the directory of ``<split>`` stores when every split is wanted; None picks a directory next to the canonical
    cache. ``generators()`` downloads and lists the builder's splits; it is called only when a split has neither a
    matching target nor a canonical cache."""
    _reject_stores(features)
    listed: list | None = None

    def listing() -> list:
        nonlocal listed
        if listed is None:
            listed = generators()
        return listed

    names = [split] if split is not None else split_names
    if names is None:
        names = [sg.name for sg in listing()]
    out = {}
    for name in names:
        canonical_dir = shard_dir(name)
        local = _uri.local_path(canonical_dir)
        if local is None and path is None:
            raise ValueError("materialize of a remote processed_cache_dir needs a local path=")
        target = None if path is None else Path(path) if split is not None else Path(path) / name

        def stream(name=name):
            generator = next((sg for sg in listing() if sg.name == name), None)
            if generator is None:
                raise ValueError(f"Split '{name}' not found. Available: {[sg.name for sg in listing()]}")
            return instance._iter_examples(**generator.gen_kwargs)

        out[name] = materialize_split(
            features=features,
            info=instance._dataset_info,
            source_id=canonical_dir.rstrip("/").rsplit("/", 1)[-1],
            rows=None,
            opts=opts,
            target=target,
            overwrite=overwrite,
            workers=workers,
            previous=None,
            canonical=lambda name=name: open_split(name) if is_built(name) else None,
            stream=stream,
            default_dir=local or target,
            on_error=on_error,
            max_corrupt_ratio=max_corrupt_ratio,
            in_place=in_place,
        )
    return out
