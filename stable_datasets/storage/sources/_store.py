"""Object-store plumbing shared by ``ObjectSource`` and the staging helpers: which locations are remote, the optional
``obstore`` import, and one small async interface over a store (``obstore``'s, or ``requests`` for ``http(s)`` when
``obstore`` is not installed).

    uri_scheme("s3://bucket/key")       # "s3"
    is_remote_uri("gs://b/k")           # True;  False for paths, ``file://`` URIs and Windows drive letters
"""

from __future__ import annotations

import asyncio
import os
import threading
from collections.abc import Mapping
from typing import Any
from urllib.parse import urlparse

from ...core.fallbacks import warn_once


REMOTE_SCHEMES = frozenset({"s3", "s3a", "gs", "gcs", "az", "azure", "abfs", "abfss", "adl", "http", "https"})
HTTP_SCHEMES = frozenset({"http", "https"})
INSTALL_HINT = "pip install 'stable-datasets[remote]'  (installs obstore)"


def uri_scheme(location) -> str | None:
    """The URI scheme of a ``str`` location (lower case), ``None`` for a path or anything that is not a string."""
    if not isinstance(location, str) or "://" not in location:
        return None
    scheme = urlparse(location).scheme.lower()
    return scheme if len(scheme) > 1 else None  # a one-letter scheme is a Windows drive


def is_remote_uri(location) -> bool:
    """True for ``s3://``, ``gs://``, ``az://``, ``http://`` and ``https://`` locations (and their aliases)."""
    return uri_scheme(location) in REMOTE_SCHEMES


def split_uri(uri: str) -> tuple[str, str]:
    """``("scheme://netloc", key)`` of an object URI: the store root and the key inside it."""
    p = urlparse(uri)
    root = f"{p.scheme}://{p.netloc}"
    key = p.path.lstrip("/")
    if p.query and p.scheme in HTTP_SCHEMES:
        key = f"{key}?{p.query}"
    return root, key


def obstore_module(*, required: bool = True):
    """The ``obstore`` module, or (when not ``required``) ``None`` if it is not installed."""
    try:
        import obstore
    except ImportError as e:
        if not required:
            return None
        raise ImportError(
            f"remote object stores (s3://, gs://, az://, http(s)://) need obstore, which is not installed: {INSTALL_HINT}"
        ) from e
    return obstore


# obstore runs every request on one Tokio runtime per process. A child made by fork() inherits the parent's runtime
# state without its threads, so any obstore call there waits forever: remember that the parent used it, and fail loudly.
_used_in_pid: int | None = None
_forked_after_use = False


def _after_fork_in_child() -> None:
    global _forked_after_use
    _forked_after_use = _used_in_pid is not None


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_after_fork_in_child)


def _runtime_check() -> None:
    global _used_in_pid
    if _forked_after_use:
        raise RuntimeError(
            "this process was forked after its parent used obstore, whose async runtime does not survive fork(): "
            "start worker processes with multiprocessing's 'spawn' or 'forkserver' context (PlanLoader workers do), "
            "or fork before the first remote read"
        )
    _used_in_pid = os.getpid()


class ObStore:
    """A store (``obstore``'s) behind the few coroutines the sources use."""

    def __init__(self, store: Any):
        self.store = store
        self.ob = obstore_module()

    async def get_range(self, key: str, start: int, length: int):
        _runtime_check()
        return await self.ob.get_range_async(self.store, key, start=start, length=length)

    async def head(self, key: str) -> int:
        _runtime_check()
        return int((await self.ob.head_async(self.store, key))["size"])

    async def head_info(self, key: str) -> tuple[int, str]:
        """``(size, version)`` of an object: a token that changes whenever its bytes may have (ETag, else mtime)."""
        _runtime_check()
        meta = await self.ob.head_async(self.store, key)
        modified = meta.get("last_modified")
        version = f"{meta['size']}:{meta.get('e_tag') or ''}:{modified.isoformat() if modified else ''}"
        return int(meta["size"]), version

    async def get(self, key: str) -> bytes:
        _runtime_check()
        res = await self.ob.get_async(self.store, key)
        return bytes(await res.bytes_async())

    async def put(self, key: str, data, **kw) -> None:
        _runtime_check()
        await self.ob.put_async(self.store, key, data, **kw)

    # Blocking calls for readers that stream on the caller's thread (raw shard streams).

    def get_range_sync(self, key: str, start: int, length: int) -> bytes:
        _runtime_check()
        return bytes(self.ob.get_range(self.store, key, start=start, length=length))

    def head_sync(self, key: str) -> dict[str, Any]:
        """``{"size": int, "etag": str | None}`` of an object."""
        _runtime_check()
        meta = self.ob.head(self.store, key)
        return {"size": int(meta["size"]), "etag": meta.get("e_tag")}

    def list_sync(self, prefix: str | None = None) -> list[dict[str, Any]]:
        """``{"path", "size", "etag"}`` of every object under ``prefix``, in key order."""
        _runtime_check()
        out: list[dict[str, Any]] = []
        for batch in self.ob.list(self.store, prefix or None):
            out.extend({"path": m["path"], "size": int(m["size"]), "etag": m.get("e_tag")} for m in batch)
        return sorted(out, key=lambda m: m["path"])

    def describe(self) -> str:
        return repr(self.store)


class HttpFallbackStore:
    """``requests`` range reads of one ``http(s)://host`` root, run on a thread pool (no ``obstore``)."""

    def __init__(self, root: str, *, headers: Mapping[str, str] | None = None, workers: int = 16):
        import requests

        self.root = root.rstrip("/")
        self._requests = requests
        self._headers = dict(headers or {})
        self._local = threading.local()
        from concurrent.futures import ThreadPoolExecutor

        self._pool = ThreadPoolExecutor(workers, thread_name_prefix="sds-http")

    def _session(self):
        s = getattr(self._local, "session", None)
        if s is None:
            s = self._local.session = self._requests.Session()
        return s

    def _range(self, key: str, start: int, length: int) -> bytes:
        r = self._session().get(
            f"{self.root}/{key}", headers={**self._headers, "Range": f"bytes={start}-{start + length - 1}"}, timeout=60
        )
        if r.status_code == 404:
            raise FileNotFoundError(f"{self.root}/{key}")
        if r.status_code in (401, 403):
            raise PermissionError(f"{r.status_code} for {self.root}/{key}")
        if r.status_code == 416:
            raise ValueError(f"range {start}+{length} is past the end of {self.root}/{key}")
        if r.status_code == 200 and (start or int(r.headers.get("Content-Length", len(r.content))) != length):
            raise ValueError(f"{self.root} ignored the Range header: it cannot serve byte ranges")
        if r.status_code >= 500 or r.status_code == 429:
            raise ConnectionError(f"{r.status_code} from {self.root}/{key}")
        r.raise_for_status()
        return r.content

    async def get_range(self, key: str, start: int, length: int):
        return await asyncio.get_running_loop().run_in_executor(self._pool, self._range, key, start, length)

    async def head(self, key: str) -> int:
        def run():
            r = self._session().head(f"{self.root}/{key}", headers=self._headers, timeout=60, allow_redirects=True)
            if r.status_code == 404:
                raise FileNotFoundError(f"{self.root}/{key}")
            r.raise_for_status()
            return int(r.headers["Content-Length"])

        return await asyncio.get_running_loop().run_in_executor(self._pool, run)

    async def head_info(self, key: str) -> tuple[int, str]:
        def run():
            info = self.head_sync(key)
            return int(info["size"]), f"{info['size']}:{info['etag'] or ''}:{info['modified'] or ''}"

        return await asyncio.get_running_loop().run_in_executor(self._pool, run)

    async def get(self, key: str) -> bytes:
        def run():
            r = self._session().get(f"{self.root}/{key}", headers=self._headers, timeout=60)
            if r.status_code == 404:
                raise FileNotFoundError(f"{self.root}/{key}")
            r.raise_for_status()
            return r.content

        return await asyncio.get_running_loop().run_in_executor(self._pool, run)

    async def put(self, key: str, data, **kw) -> None:
        raise NotImplementedError("writing to an object store needs obstore: " + INSTALL_HINT)

    def get_range_sync(self, key: str, start: int, length: int) -> bytes:
        return self._range(key, start, length)

    def head_sync(self, key: str) -> dict[str, Any]:
        r = self._session().head(f"{self.root}/{key}", headers=self._headers, timeout=60, allow_redirects=True)
        if r.status_code == 404:
            raise FileNotFoundError(f"{self.root}/{key}")
        r.raise_for_status()
        return {
            "size": int(r.headers["Content-Length"]),
            "etag": r.headers.get("ETag"),
            "modified": r.headers.get("Last-Modified"),
        }

    def list_sync(self, prefix: str | None = None) -> list[dict[str, Any]]:
        raise NotImplementedError("listing an http(s):// root needs obstore (and a store that lists): " + INSTALL_HINT)

    def describe(self) -> str:
        return f"HttpFallbackStore({self.root!r})"


def open_store(root: str, storage_options: Mapping[str, Any] | None = None):
    """The async store of ``root`` (``"s3://bucket"``, ``"https://host"``, ``"file:///"``, any ``obstore`` URL).

    ``storage_options`` are ``obstore``'s ``config`` (credentials, region, endpoint ...); the keys ``client_options``,
    ``retry_config`` and ``credential_provider`` are passed to ``obstore.store.from_url`` as such. Without
    ``obstore``, ``http(s)`` roots read through ``requests`` (one ``PerformanceWarning``); other schemes raise.
    """
    ob = obstore_module(required=False)
    scheme = uri_scheme(root)
    if ob is None:
        if scheme not in HTTP_SCHEMES:
            obstore_module()  # raises with the install hint
        warn_once(
            "remote:obstore",
            "obstore is not installed: http(s) range reads run on a requests thread pool, one request per read, "
            "with no s3://, gs:// or az:// support",
            fix=INSTALL_HINT,
        )
        return HttpFallbackStore(root, headers=(storage_options or {}).get("headers"))
    from obstore.store import from_url

    opts = dict(storage_options or {})
    kwargs: dict[str, Any] = {}
    for special in ("client_options", "retry_config", "credential_provider"):
        if special in opts:
            kwargs[special] = opts.pop(special)
    if opts:
        kwargs["config"] = opts
    if scheme == "http":
        kwargs["client_options"] = {"allow_http": True, **kwargs.get("client_options", {})}
    return ObStore(from_url(root, **kwargs))


def wrap_store(store: Any):
    """An ``obstore`` store instance (``LocalStore``, ``MemoryStore``, ``S3Store`` ...) as the async interface."""
    return store if isinstance(store, ObStore | HttpFallbackStore) else ObStore(store)
