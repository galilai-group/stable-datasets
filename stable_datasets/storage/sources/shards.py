"""Raw shard files: the bytes of WebDataset ``.tar`` and Parquet shards on a local disk or in an object store.

    resolver = ShardResolver(storage_options={...})
    shards = resolver.resolve("s3://bucket/train/{000000..000099}.tar")        # braces, globs, prefixes and lists
    shards = ShardResolver(store=LocalStore("/data")).resolve(["a.tar", "b.tar"])   # keys inside an obstore store
    f = shards[0]
    f.size(), f.read_range(0, 1024)          # a HEAD and a Range GET (a seek and a read on a local file)
    ChunkReader(f, offset=4096)              # sequential reader over ranged GETs, one chunk ahead
    RangeFile(f)                             # seekable file object (what the Parquet reader gets)

A shard is never downloaded whole: a tar is read front to back in ``chunk_size`` ranges (and a plain tar can start at a
byte offset, which is how a stream resumes mid-shard), a Parquet shard is read by the byte ranges of the footer and of
the column chunks a row group needs. ``ShardSpec`` carries the size, ETag and SHA-256 a shard must have;
``ShardFile.verify`` checks them (and ``check_digest`` does, as the readers stream).
"""

from __future__ import annotations

import fnmatch
import glob as _glob
import hashlib
import os
import re
import threading
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ._store import ObStore, is_remote_uri, open_store, split_uri, wrap_store
from ._util import MiB


TAR_SUFFIXES = (".tar", ".tar.gz", ".tgz", ".tar.zst", ".tar.zstd", ".tar.bz2", ".tar.xz")
PARQUET_SUFFIXES = (".parquet", ".pq")
_BRACES = re.compile(r"\{(\d+)\.\.(\d+)\}")


class ShardIntegrityError(RuntimeError):
    """A shard's size, ETag or SHA-256 is not what its :class:`ShardSpec` says."""


@dataclass(frozen=True)
class ShardSpec:
    """A shard and what it must be: ``size`` in bytes, ``etag`` (the store's, as ``head`` reports it) and ``sha256``
    (hex digest of the whole object). Any may be ``None``. A bare path or URI stands for a spec with no expectations."""

    path: str
    size: int | None = None
    etag: str | None = None
    sha256: str | None = None

    @staticmethod
    def coerce(value) -> ShardSpec:
        if isinstance(value, ShardSpec):
            return value
        if isinstance(value, Mapping):
            return ShardSpec(**value)
        return ShardSpec(os.fspath(value))


def expand_braces(pattern: str) -> list[str]:
    """``"a{00..02}.tar"`` -> ``["a00.tar", "a01.tar", "a02.tar"]`` (WebDataset's shard-list syntax; zero padding kept)."""
    m = _BRACES.search(pattern)
    if m is None:
        return [pattern]
    lo, hi = m.group(1), m.group(2)
    if int(hi) < int(lo):
        raise ValueError(f"empty brace range {m.group(0)!r} in {pattern!r}")
    width = len(lo) if lo.startswith("0") or len(lo) == len(hi) else 0
    out: list[str] = []
    for n in range(int(lo), int(hi) + 1):
        out.extend(expand_braces(pattern[: m.start()] + str(n).zfill(width) + pattern[m.end() :]))
    return out


def _local_path(location: str) -> str:
    if location.startswith("file://"):
        from urllib.parse import unquote, urlparse

        return unquote(urlparse(location).path)
    return location


def _retry(fn: Callable[[], Any], retries: int, backoff: float = 0.2, on_retry: Callable[[], None] | None = None):
    from ...core.quarantine import classify

    attempt = 0
    while True:
        try:
            return fn()
        except Exception as e:
            if attempt >= retries or classify(e) != "retryable":
                raise
            if on_retry is not None:
                on_retry()
            time.sleep(min(5.0, backoff * 2**attempt))
            attempt += 1


class ShardFile:
    """One shard: ``size()``, ``etag()`` and ``read_range(offset, length)``, over a local file or a store key."""

    def __init__(self, spec: ShardSpec, *, retries: int = 3):
        self.spec = spec
        self.retries = int(retries)
        self._meta: dict[str, Any] | None = None
        self.requests = 0  # ranged reads that returned, and the bytes they carried
        self.fetched = 0
        self.retried = 0
        self._count_lock = threading.Lock()

    @property
    def uri(self) -> str:
        return self.spec.path

    @property
    def local(self) -> str | None:
        """The path on local disk, ``None`` for a store key."""
        return None

    def _head(self) -> dict[str, Any]:
        raise NotImplementedError

    def _read(self, offset: int, length: int) -> bytes:
        raise NotImplementedError

    def meta(self) -> dict[str, Any]:
        if self._meta is None:
            self._meta = _retry(self._head, self.retries)
        return self._meta

    def size(self) -> int:
        return int(self.meta()["size"])

    def etag(self) -> str | None:
        return self.meta().get("etag")

    def read_range(self, offset: int, length: int) -> bytes:
        """Up to ``length`` bytes from ``offset`` (fewer at the end of the object, none past it)."""
        if length <= 0:
            return b""
        data = _retry(lambda: self._read(int(offset), int(length)), self.retries, on_retry=self._count_retry)
        with self._count_lock:
            self.requests += 1
            self.fetched += len(data)
        return data

    def _count_retry(self) -> None:
        with self._count_lock:
            self.retried += 1

    def verify(self, *, sha256: bool = True) -> None:
        """Raise :class:`ShardIntegrityError` unless the size and ETag match the spec's (and, with ``sha256``, the whole
        object's digest: that reads it all)."""
        spec = self.spec
        if spec.size is not None and self.size() != spec.size:
            raise ShardIntegrityError(f"{self.uri}: size is {self.size()} bytes, expected {spec.size}")
        if spec.etag is not None:
            have = self.etag()
            if have is None:
                raise ShardIntegrityError(f"{self.uri}: the store reports no ETag, expected {spec.etag!r}")
            if have.strip('"') != spec.etag.strip('"'):
                raise ShardIntegrityError(f"{self.uri}: ETag is {have!r}, expected {spec.etag!r}")
        if sha256 and spec.sha256 is not None:
            h = hashlib.sha256()
            reader = ChunkReader(self, hasher=h)
            try:
                reader.drain()
            finally:
                reader.close()
            check_digest(self, h)

    def __repr__(self) -> str:
        return f"{type(self).__name__}({self.uri!r})"


def check_digest(shard: ShardFile, hasher) -> None:
    want = shard.spec.sha256
    if want is not None and hasher.hexdigest() != want.lower():
        raise ShardIntegrityError(f"{shard.uri}: sha256 is {hasher.hexdigest()}, expected {want}")


class LocalShard(ShardFile):
    def __init__(self, spec: ShardSpec, **kw):
        super().__init__(spec, **kw)
        self.path = _local_path(spec.path)

    @property
    def local(self) -> str | None:
        return self.path

    def _head(self) -> dict[str, Any]:
        return {"size": os.path.getsize(self.path), "etag": None}

    def _read(self, offset: int, length: int) -> bytes:
        with open(self.path, "rb") as f:
            f.seek(offset)
            return f.read(length)


class StoreShard(ShardFile):
    """A key in an object store (``ObStore`` / ``HttpFallbackStore``), read by blocking ranged GETs."""

    def __init__(self, spec: ShardSpec, store, key: str, *, uri: str | None = None, **kw):
        super().__init__(spec, **kw)
        self.store = store
        self.key = key
        self._uri = uri or spec.path

    @property
    def uri(self) -> str:
        return self._uri

    def _head(self) -> dict[str, Any]:
        return self.store.head_sync(self.key)

    def _read(self, offset: int, length: int) -> bytes:
        return self.store.get_range_sync(self.key, offset, length)


class ChunkReader:
    """A forward-only file object over a shard: ``read(n)``, ``skip(n)`` and ``tell()``, fetched in ``chunk_size`` ranged
    reads with the next chunk requested in the background while the caller works on this one.

    ``offset`` starts the stream there (a resumed plain tar). ``skip`` moves without fetching, unless a ``hasher`` is
    given (a digest needs every byte, so skipped bytes are read and hashed). Reading to the end of the object is how the
    digest completes: the reader reports ``eof`` once a read came back short.
    """

    def __init__(
        self, shard: ShardFile, *, offset: int = 0, chunk_size: int = 8 * MiB, hasher=None, lookahead: bool = True
    ):
        self.shard = shard
        self.chunk_size = max(1, int(chunk_size))
        self.hasher = hasher
        self.pos = int(offset)  # position of the next byte the caller reads
        self.eof = False
        self.fetched = 0
        self._buf = b""
        self._buf_at = self.pos  # object offset of _buf[0]
        self._next: tuple[int, Future] | None = None
        self._pool = ThreadPoolExecutor(1, thread_name_prefix="sds-shard") if lookahead else None
        self._lock = threading.Lock()
        if self.hasher is not None and self.pos:
            raise ValueError("a digest needs the whole object: start at offset 0")

    def tell(self) -> int:
        return self.pos

    def _request(self, at: int) -> Future | bytes:
        if self._pool is None:
            return self.shard.read_range(at, self.chunk_size)
        return self._pool.submit(self.shard.read_range, at, self.chunk_size)

    def _fill(self) -> bool:
        """Load the chunk at ``self.pos`` into the buffer; False at the end of the object."""
        at = self.pos
        got = None
        if self._next is not None:
            nat, fut = self._next
            self._next = None
            if nat == at:
                got = fut.result()
            else:
                fut.cancel()
        if got is None:
            req = self._request(at)
            got = req.result() if isinstance(req, Future) else req
        self.fetched += len(got)
        if not got:
            self.eof = True
            return False
        self._buf, self._buf_at = got, at
        if len(got) == self.chunk_size and self._pool is not None:
            self._next = (at + len(got), self._pool.submit(self.shard.read_range, at + len(got), self.chunk_size))
        elif len(got) < self.chunk_size:
            self.eof = True
        return True

    def read(self, n: int = -1) -> bytes:
        if n is None or n < 0:
            parts = []
            while True:
                part = self.read(self.chunk_size)
                if not part:
                    return b"".join(parts)
                parts.append(part)
        out: list[bytes] = []
        want = int(n)
        while want > 0:
            lo = self.pos - self._buf_at
            if not 0 <= lo < len(self._buf):
                if self.eof and self._buf_at + len(self._buf) <= self.pos:
                    break
                if not self._fill():
                    break
                lo = self.pos - self._buf_at
            piece = self._buf[lo : lo + want]
            out.append(piece)
            self.pos += len(piece)
            want -= len(piece)
        data = b"".join(out)
        if self.hasher is not None:
            self.hasher.update(data)
        return data

    def skip(self, n: int) -> int:
        """Move ``n`` bytes forward; returns how many the object had left to move over."""
        n = int(n)
        if n <= 0:
            return 0
        if self.hasher is not None:
            got = 0
            while got < n:
                chunk = self.read(min(MiB, n - got))
                if not chunk:
                    break
                got += len(chunk)
            return got
        self.pos += n
        return n

    def drain(self) -> None:
        """Read (and hash) to the end of the object."""
        while self.read(MiB):
            pass

    def close(self) -> None:
        if self._next is not None:
            self._next[1].cancel()
            self._next = None
        if self._pool is not None:
            self._pool.shutdown(wait=False, cancel_futures=True)
            self._pool = None


class RangeFile:
    """A read-only seekable file object over a shard (``read``, ``seek``, ``tell``): every ``read`` is one ranged read.

    Parquet readers ask for a few large ranges (the footer, then the column chunks of a row group), so no read-ahead is
    kept beyond a small tail cache that makes the footer one request."""

    def __init__(self, shard: ShardFile, *, tail: int = 256 << 10):
        self.shard = shard
        self._size = shard.size()
        self._pos = 0
        self.closed = False
        self.fetched = 0
        self._tail_at = max(0, self._size - int(tail))
        self._tail: bytes | None = None

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def writable(self) -> bool:
        return False

    def tell(self) -> int:
        return self._pos

    def seek(self, offset: int, whence: int = 0) -> int:
        if whence == 0:
            self._pos = int(offset)
        elif whence == 1:
            self._pos += int(offset)
        elif whence == 2:
            self._pos = self._size + int(offset)
        else:
            raise ValueError(f"bad whence {whence}")
        self._pos = max(0, self._pos)
        return self._pos

    def read(self, n: int = -1) -> bytes:
        if n is None or n < 0:
            n = self._size - self._pos
        n = min(int(n), max(0, self._size - self._pos))
        if n <= 0:
            return b""
        if self._pos >= self._tail_at:
            if self._tail is None:
                self._tail = self.shard.read_range(self._tail_at, self._size - self._tail_at)
                self.fetched += len(self._tail)
            lo = self._pos - self._tail_at
            data = self._tail[lo : lo + n]
            if len(data) == n:
                self._pos += n
                return data
        data = self.shard.read_range(self._pos, n)
        self.fetched += len(data)
        self._pos += len(data)
        return data

    def readinto(self, buffer) -> int:
        data = self.read(len(buffer))
        buffer[: len(data)] = data
        return len(data)

    def size(self) -> int:
        return self._size

    def close(self) -> None:
        self.closed = True

    def __enter__(self) -> RangeFile:
        return self

    def __exit__(self, *exc) -> None:
        self.close()


# ---- resolving what the user passed ---------------------------------------------------------------------------------


def _suffixes(format: str | None) -> tuple[str, ...]:
    if format == "tar":
        return TAR_SUFFIXES
    if format == "parquet":
        return PARQUET_SUFFIXES
    return TAR_SUFFIXES + PARQUET_SUFFIXES


def detect_format(names: Iterable[str]) -> str:
    """``"tar"`` or ``"parquet"`` from the extensions of the shard names (they must agree)."""
    kinds = set()
    for name in names:
        low = name.lower().split("?")[0]
        if low.endswith(TAR_SUFFIXES):
            kinds.add("tar")
        elif low.endswith(PARQUET_SUFFIXES):
            kinds.add("parquet")
        else:
            raise ValueError(f"cannot tell the shard format of {name!r}: pass format='tar' or format='parquet'")
    if len(kinds) != 1:
        raise ValueError(f"the shards mix formats {sorted(kinds)}; one stream reads one format")
    return kinds.pop()


class ShardResolver:
    """Turns the ``shards`` argument into :class:`ShardFile` objects, opening one store per ``scheme://host`` root."""

    def __init__(self, store: Any = None, storage_options: Mapping[str, Any] | None = None, retries: int = 3):
        self.store_arg = store
        self.storage_options = None if storage_options is None else dict(storage_options)
        self.retries = retries
        self._stores: dict[str, Any] = {}
        self._lock = threading.Lock()

    def _store_for(self, root: str):
        with self._lock:
            store = self._stores.get(root)
            if store is None:
                if root == "":
                    arg = self.store_arg
                    store = open_store(arg, self.storage_options) if isinstance(arg, str) else wrap_store(arg)
                else:
                    store = open_store(root, self.storage_options)
                self._stores[root] = store
            return store

    def describe(self) -> str:
        if self.store_arg is not None:
            return self._store_for("").describe() if hasattr(self._store_for(""), "describe") else repr(self.store_arg)
        return "local files and object-store URIs"

    def make(self, spec: ShardSpec) -> ShardFile:
        path = spec.path
        if self.store_arg is not None:
            key = split_uri(path)[1] if "://" in path else path.lstrip("/")
            return StoreShard(spec, self._store_for(""), key, uri=path, retries=self.retries)
        if is_remote_uri(path):
            root, key = split_uri(path)
            return StoreShard(spec, self._store_for(root), key, uri=path, retries=self.retries)
        return LocalShard(spec, retries=self.retries)

    def list_prefix(self, prefix: str, suffixes: tuple[str, ...]) -> list[str]:
        """The shard paths under a directory (local) or a store prefix, sorted."""
        if self.store_arg is not None or is_remote_uri(prefix):
            if self.store_arg is not None:
                store, key = self._store_for(""), (split_uri(prefix)[1] if "://" in prefix else prefix.strip("/"))
                head = ""
            else:
                root, key = split_uri(prefix)
                store, head = self._store_for(root), root + "/"
            if not isinstance(store, ObStore) and not hasattr(store, "list_sync"):
                raise ValueError("listing a prefix needs obstore; pass the shard URLs explicitly")
            found = store.list_sync(key.strip("/") or None)
            return sorted(head + m["path"] for m in found if m["path"].lower().endswith(suffixes))
        local = _local_path(prefix)
        return sorted(
            str(p)
            for p in Path(local).rglob("*")
            if p.is_file() and p.name.lower().endswith(suffixes) and not p.name.startswith(".")
        )

    def glob(self, pattern: str, suffixes: tuple[str, ...]) -> list[str]:
        if self.store_arg is None and not is_remote_uri(pattern):
            return sorted(_glob.glob(_local_path(pattern)))
        cut = re.search(r"[*?\[]", pattern).start()
        base = pattern[:cut].rsplit("/", 1)[0] + "/"
        found = self.list_prefix(base, suffixes)
        return [f for f in found if fnmatch.fnmatchcase(f, pattern)]

    def resolve(self, shards, format: str | None = None) -> list[ShardFile]:
        """``shards``: a string (a brace pattern, a glob, a directory or store prefix, or one shard), a path, a
        :class:`ShardSpec`, or a list of those."""
        suffixes = _suffixes(format)
        items: Sequence = [shards] if isinstance(shards, str | os.PathLike | ShardSpec | Mapping) else list(shards)
        specs: list[ShardSpec] = []
        for item in items:
            if isinstance(item, ShardSpec | Mapping):
                specs.append(ShardSpec.coerce(item))
                continue
            text = os.fspath(item)
            for one in expand_braces(text):
                if re.search(r"[*?\[]", one):
                    found = self.glob(one, suffixes)
                    if not found:
                        raise FileNotFoundError(f"no shard matches {one!r}")
                    specs.extend(ShardSpec(f) for f in found)
                elif (
                    one.endswith("/")
                    or (self.store_arg is not None and not one)
                    or (self.store_arg is None and not is_remote_uri(one) and os.path.isdir(_local_path(one)))
                ):
                    found = self.list_prefix(one, suffixes)
                    if not found:
                        raise FileNotFoundError(f"no {format or 'tar or parquet'} shards under {one!r}")
                    specs.extend(ShardSpec(f) for f in found)
                else:
                    specs.append(ShardSpec(one))
        if not specs:
            raise ValueError("no shards given")
        return [self.make(s) for s in specs]
