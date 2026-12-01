"""Staging a dataset on an object store: upload fragments, packs and index files, commit marker last.

    staged = stage_files(["pack.bin", "pack2.bin"], "s3://bucket/ds")              # -> s3://bucket/ds/pack.bin ...
    staged = stage_tree("cache/train.lance", "gs://bucket/ds/train.lance")         # a Lance dataset directory
    staged = stage_files({"a.bin": "/tmp/a.bin"}, "ds/v1", store=MemoryStore())    # any obstore store, key prefix

Every upload is a single-shot ``put`` or a multipart upload (``chunk_size`` parts, ``max_concurrency`` of them in
flight), so an object appears whole or not at all. Objects are uploaded in two phases: first everything, in parallel,
then the ``commit_last`` names (a Lance ``_versions/`` manifest, an index's ``meta.json``), so a reader that finds the
commit marker finds everything it points to. Transient errors are retried like ``ObjectSource``'s; with
``verify=True`` each object's size is checked afterwards with a HEAD request.
"""

from __future__ import annotations

import asyncio
import os
import random
import time
from collections.abc import Awaitable, Callable, Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from . import _store
from ._store import open_store, split_uri, wrap_store
from .object import MiB, is_transient


COMMIT_LAST = ("_versions/", "meta.json", "_metadata.json", "_SUCCESS")


@dataclass(frozen=True)
class Staged:
    """What a staging call wrote: ``files`` maps each name to its location (a URI, or ``dest/name`` with a ``store=``)."""

    dest: str
    files: dict[str, str]
    bytes: int
    seconds: float

    @property
    def mb_per_sec(self) -> float:
        return self.bytes / 1e6 / self.seconds if self.seconds > 0 else 0.0

    def __str__(self) -> str:
        return f"staged {len(self.files)} object(s), {self.bytes / 1e6:,.1f} MB to {self.dest} ({self.mb_per_sec:,.0f} MB/s)"


def _run_sync(coro: Awaitable):
    """Run ``coro`` to completion from sync code, also when the caller's thread already has a running event loop."""
    with ThreadPoolExecutor(1, thread_name_prefix="sds-stage") as pool:
        return pool.submit(asyncio.run, coro).result()


def resolve(dest: str, store: Any, storage_options: Mapping[str, Any] | None):
    """``(async store, key prefix)`` of a destination: a URI, or a key prefix inside ``store``."""
    _store.obstore_module()
    if store is None:
        if "://" not in dest:
            raise ValueError(f"{dest!r} is not a URI (s3://, gs://, az://, ...): pass store= or a URI")
        root, key = split_uri(dest)
        return open_store(root, storage_options), key.strip("/")
    wrapped = open_store(store, storage_options) if isinstance(store, str) else wrap_store(store)
    key = split_uri(dest)[1] if "://" in dest else dest
    return wrapped, key.strip("/")


def _join(prefix: str, name: str) -> str:
    return f"{prefix}/{name}" if prefix else name


async def with_retries(
    fn: Callable[[], Awaitable],
    *,
    retries: int,
    backoff: float,
    transient: Callable[[BaseException], bool] = is_transient,
):
    """``await fn()``, repeated after a transient error up to ``retries`` times with exponential backoff."""
    attempt = 0
    while True:
        try:
            return await fn()
        except Exception as e:
            if attempt >= retries or not transient(e):
                raise
            await asyncio.sleep(min(5.0, backoff * 2**attempt) * (0.5 + random.random() / 2))
            attempt += 1


def _rank(name: str, commit_last: Sequence[str]) -> int:
    """Index of the ``commit_last`` entry that ``name`` is (or sits under), else ``len(commit_last)``."""
    for i, c in enumerate(commit_last):
        if name == c or name.endswith("/" + c) or (c.endswith("/") and ("/" + c) in ("/" + name)):
            return i
    return len(commit_last)


def _order(names: Iterable[str], commit_last: Sequence[str]) -> tuple[list[str], list[str]]:
    """Names split into the first phase and the commit phase (in ``commit_last`` order)."""
    names = list(names)
    late = sorted(
        (n for n in names if _rank(n, commit_last) < len(commit_last)), key=lambda n: (_rank(n, commit_last), n)
    )
    return [n for n in names if _rank(n, commit_last) == len(commit_last)], late


async def _upload(
    store, prefix: str, items: Mapping[str, Any], *, chunk_size, max_concurrency, retries, backoff, commit_last, verify
) -> int:
    sem = asyncio.Semaphore(max_concurrency)
    total = 0

    async def one(name: str):
        nonlocal total
        src = items[name]
        data = Path(src) if isinstance(src, str | os.PathLike) else bytes(src)
        size = os.path.getsize(data) if isinstance(data, Path) else len(data)
        key = _join(prefix, name)
        async with sem:
            await with_retries(
                lambda: store.put(key, data, chunk_size=chunk_size, max_concurrency=max_concurrency),
                retries=retries,
                backoff=backoff,
            )
            if verify:
                got = await with_retries(lambda: store.head(key), retries=retries, backoff=backoff)
                if got != size:
                    raise OSError(f"{key}: uploaded {size} bytes but the store has {got}")
        total += size

    first, late = _order(list(items), commit_last)
    await asyncio.gather(*(one(n) for n in first))
    for name in late:  # in commit order: the marker is the last object to appear
        await one(name)
    return total


def _stage(
    items: Mapping[str, Any],
    dest: str,
    store,
    storage_options,
    *,
    chunk_size: int,
    max_concurrency: int,
    retries: int,
    backoff: float,
    commit_last: Sequence[str],
    verify: bool,
) -> Staged:
    st, prefix = resolve(dest, store, storage_options)
    t0 = time.perf_counter()
    total = _run_sync(
        _upload(
            st,
            prefix,
            items,
            chunk_size=int(chunk_size),
            max_concurrency=int(max_concurrency),
            retries=int(retries),
            backoff=float(backoff),
            commit_last=commit_last,
            verify=verify,
        )
    )
    base = dest.rstrip("/")
    return Staged(dest, {n: f"{base}/{n}" for n in items}, total, time.perf_counter() - t0)


def stage_files(
    files: Mapping[str, str | os.PathLike | bytes] | Sequence[str | os.PathLike],
    dest: str,
    *,
    store: Any = None,
    storage_options: Mapping[str, Any] | None = None,
    names: Sequence[str] | None = None,
    chunk_size: int = 8 * MiB,
    max_concurrency: int = 8,
    retries: int = 4,
    backoff: float = 0.1,
    commit_last: Sequence[str] = (),
    verify: bool = True,
) -> Staged:
    """Upload files (or bytes) to ``dest``.

    Args:
        files: local paths (named by ``names``, default their file names) or ``{name: path or bytes}``.
        dest: a URI prefix (``s3://bucket/ds``), or a key prefix inside ``store``.
        store: an ``obstore`` store instance, or a URL string, every object is written in.
        storage_options: credentials and settings for the store made from ``dest`` (see ``ObjectSource``).
        chunk_size, max_concurrency: multipart part size, and parts (and objects) in flight.
        commit_last: names (or ``"dir/"`` prefixes) uploaded after everything else, in this order.
        verify: check each object's size after its upload.
    """
    if isinstance(files, Mapping):
        items = dict(files)
    else:
        paths = [os.fspath(f) for f in files]
        given = list(names) if names is not None else [os.path.basename(p) for p in paths]
        if len(given) != len(paths):
            raise ValueError("stage_files needs one name per file")
        items = dict(zip(given, paths))
        if len(items) != len(paths):
            raise ValueError("stage_files: two files have the same name; pass names=")
    for name, src in items.items():
        if isinstance(src, str | os.PathLike) and not os.path.isfile(src):
            raise FileNotFoundError(f"{src} (to be staged as {name!r}) is not a file")
    return _stage(
        items,
        dest,
        store,
        storage_options,
        chunk_size=chunk_size,
        max_concurrency=max_concurrency,
        retries=retries,
        backoff=backoff,
        commit_last=commit_last,
        verify=verify,
    )


def stage_tree(
    root: str | os.PathLike,
    dest: str,
    *,
    store: Any = None,
    storage_options: Mapping[str, Any] | None = None,
    chunk_size: int = 8 * MiB,
    max_concurrency: int = 8,
    retries: int = 4,
    backoff: float = 0.1,
    commit_last: Sequence[str] = COMMIT_LAST,
    verify: bool = True,
) -> Staged:
    """Upload a directory tree (a Lance dataset's fragments and manifests, an index) under ``dest``, the manifests and
    markers of ``commit_last`` (default: ``_versions/``, ``meta.json``, ``_metadata.json``, ``_SUCCESS``) last."""
    root = Path(root)
    if not root.is_dir():
        raise NotADirectoryError(str(root))
    items = {p.relative_to(root).as_posix(): p for p in sorted(root.rglob("*")) if p.is_file()}
    return _stage(
        items,
        dest,
        store,
        storage_options,
        chunk_size=chunk_size,
        max_concurrency=max_concurrency,
        retries=retries,
        backoff=backoff,
        commit_last=commit_last,
        verify=verify,
    )


async def _download(store, prefix: str, names: Sequence[str], to: Path, *, max_concurrency, retries, backoff):
    sem = asyncio.Semaphore(max_concurrency)

    async def one(name: str):
        async with sem:
            data = await with_retries(lambda: store.get(_join(prefix, name)), retries=retries, backoff=backoff)
        (to / name).parent.mkdir(parents=True, exist_ok=True)
        (to / name).write_bytes(data)

    await asyncio.gather(*(one(n) for n in names))


def fetch_files(
    dest: str,
    names: Sequence[str],
    to: str | os.PathLike,
    *,
    store: Any = None,
    storage_options: Mapping[str, Any] | None = None,
    max_concurrency: int = 8,
    retries: int = 4,
    backoff: float = 0.1,
) -> None:
    """Download the objects ``dest/<name>`` into the local directory ``to`` (small files: indexes, manifests)."""
    st, prefix = resolve(dest, store, storage_options)
    _run_sync(
        _download(
            st,
            prefix,
            list(names),
            Path(to),
            max_concurrency=int(max_concurrency),
            retries=int(retries),
            backoff=float(backoff),
        )
    )


def head_sizes(
    dest: str, names: Sequence[str], *, store: Any = None, storage_options: Mapping[str, Any] | None = None
) -> list[int]:
    """Sizes in bytes of the objects ``dest/<name>``."""
    st, prefix = resolve(dest, store, storage_options)

    async def run():
        return await asyncio.gather(*(st.head(_join(prefix, n)) for n in names))

    return list(_run_sync(run()))
