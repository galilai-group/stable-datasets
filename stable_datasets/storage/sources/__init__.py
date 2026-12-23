"""Byte sources: where the bytes of a cache come from.

    source = LocalSource(files)
    buf, start = source.read_ranges(fid, offset, size)    # range i: buf[start[i] : start[i] + size[i]]

Every read in stable_datasets that is not a Lance scan goes through a ByteSource, so the storage location (local
disk, NFS, an object store, a node cache) is one implementation of this interface.

    source = open_source(records.files)      # LocalSource for paths, ObjectSource for s3:// gs:// az:// http(s):// URIs

A source may also offer what a remote one can use, and the decode loader calls it when it is there: ``read_into(fid, offset,
size, buf, dst)`` (read straight into the caller's buffer), ``prefetch(fid, offset, size)`` and ``clear_prefetch()``,
``stats() -> SourceStats`` (``explain(analyze=True)`` prints its change over the batches it read) and ``describe()``.
A wrapper such as :class:`CachedSource` (a node-wide block cache) implements the same methods on top of the source it wraps.
"""

from __future__ import annotations

import os
from typing import Protocol, runtime_checkable
from urllib.parse import unquote, urlparse

import numpy as np

from ._store import is_remote_uri
from .cached import CachedSource
from .local import LocalSource
from .object import ObjectSource
from .ranges import Coalesced, coalesce, coalesce_capped
from .stage import Staged, stage_files, stage_tree
from .stats import CacheStats, SourceStats


@runtime_checkable
class ByteSource(Protocol):
    """Reads byte ranges ``(file id, offset, size)`` of a fixed list of files."""

    files: list[str]

    def read_ranges(self, fid, offset, size, *, gap: int = 0) -> tuple[np.ndarray, np.ndarray]:
        """The ranges' bytes in one uint8 buffer, and where each range starts in it."""
        ...


def open_source(files, *, store=None, storage_options=None, **kwargs) -> ByteSource:
    """The ByteSource of a store's ``files``: an :class:`ObjectSource` when ``store`` is given or any file is an
    ``s3://``, ``gs://``, ``az://``, ``http://`` or ``https://`` URI, else a :class:`LocalSource` (so local paths and
    ``file://`` locations behave exactly as before). ``kwargs`` go to the class chosen."""
    files = [os.fspath(f) for f in files]
    remote = [f for f in files if is_remote_uri(f)]
    if store is None and not remote:
        if storage_options:
            raise ValueError("storage_options apply to remote files; these are all local")
        return LocalSource([_local(f) for f in files], **kwargs)
    if store is None and len(remote) != len(files):
        raise ValueError("files mix remote URIs and local paths; one store holds one kind")
    return ObjectSource(files, store, storage_options=storage_options, **kwargs)


def _local(path: str) -> str:
    return unquote(urlparse(path).path) if path.startswith("file://") else path


__all__ = [
    "ByteSource",
    "CacheStats",
    "CachedSource",
    "Coalesced",
    "LocalSource",
    "ObjectSource",
    "SourceStats",
    "Staged",
    "coalesce",
    "coalesce_capped",
    "is_remote_uri",
    "open_source",
    "stage_files",
    "stage_tree",
]
