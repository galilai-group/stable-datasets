"""Quarantine: keep going past the few bad items of a real-world dataset, and keep a record of them.

    ds = load_dataset("MyScrape", split="train", on_error="quarantine", max_corrupt_ratio=0.02)
    fast = ds.materialize(None, max_side=256, on_error="quarantine")
    ds.quarantine_report()                  # total / retryable / permanent, top reasons, path of quarantine.jsonl
    ds = ds.retry_quarantined()             # tries the retryable ones again; the ones that work are appended

``on_error`` says what a failing item does: ``"raise"`` (default) aborts the build, ``"skip"`` drops the item and
counts it, ``"quarantine"`` drops it and records it in ``quarantine.jsonl`` next to the store. Each failure is classified:

- ``retryable``: the next attempt can work (HTTP 429 / 5xx, timeouts, connection resets, transient I/O such as a stale
  NFS handle);
- ``permanent``: it will fail again (corrupt or truncated image bytes, a format nothing reads, a schema error).

``max_corrupt_ratio`` stops the run (:class:`CorruptRatioExceeded`) when the fraction of failed items exceeds it, once
:data:`MIN_SAMPLES` items have been seen and again at the end of the stream. :class:`ErrorPolicy` is the whole
mechanism (``guard`` one item, ``flush`` the sidecar); streaming ingest can use it as is.

What is guarded: a build screens every ``Image`` column (a value may be bytes, a path, an array, or a zero-argument
callable that fetches it, so a transient fetch error is a failure of that item and not of the stream) and checks the
bytes without decoding them; ``materialize`` guards every column's prep. An error raised by the builder's own example
generator ends the generator, so it still aborts the build.
"""

from __future__ import annotations

import errno
import json
import os
import threading
from collections import Counter
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from loguru import logger as logging

from . import _uri
from ._native import HelperUnavailableError


QUARANTINE_FILE = "quarantine.jsonl"
MIN_SAMPLES = 32
ON_ERROR = ("raise", "quarantine", "skip")

_TRANSIENT_ERRNO = {
    errno.EAGAIN,
    errno.EINTR,
    errno.ETIMEDOUT,
    errno.ECONNRESET,
    errno.ECONNABORTED,
    errno.ECONNREFUSED,
    errno.EPIPE,
    errno.ENETDOWN,
    errno.ENETUNREACH,
    errno.EHOSTUNREACH,
    errno.ESTALE,
}


class CorruptRatioExceeded(RuntimeError):
    """More than ``max_corrupt_ratio`` of the items failed."""


class ColumnError(Exception):
    """An item failed in one column; the cause is ``__cause__``."""

    def __init__(self, column: str, source: str | None = None):
        super().__init__(column)
        self.column = column
        self.source = source


def classify(error: BaseException) -> str:
    """``"retryable"`` when another attempt can succeed (HTTP 429 / 5xx, timeouts, connection resets, transient
    I/O), else ``"permanent"``. Looks through ``__cause__`` / ``__context__``."""
    seen = set()
    while error is not None and id(error) not in seen:
        seen.add(id(error))
        if _transient(error):
            return "retryable"
        error = error.__cause__ or error.__context__
    return "permanent"


def _transient(error: BaseException) -> bool:
    from .utils import _is_transient

    if _is_transient(error) or isinstance(error, TimeoutError | ConnectionError):
        return True
    return isinstance(error, OSError) and error.errno in _TRANSIENT_ERRNO


# -- the policy ---------------------------------------------------------------------------------------------------


class _Failed:
    def __repr__(self):
        return "FAILED"


FAILED = _Failed()


class ErrorPolicy:
    """What failing items do, and the record of them. Thread safe (materialize converts on worker threads)."""

    def __init__(self, on_error: str = "raise", max_corrupt_ratio: float | None = None, *, stage: str = "build"):
        if on_error not in ON_ERROR:
            raise ValueError(f"on_error must be one of {ON_ERROR}, got {on_error!r}")
        if max_corrupt_ratio is not None:
            if on_error == "raise":
                raise ValueError(
                    "max_corrupt_ratio needs on_error='skip' or 'quarantine'; 'raise' stops at the first error"
                )
            if not 0 <= max_corrupt_ratio <= 1:
                raise ValueError(f"max_corrupt_ratio must be in [0, 1], got {max_corrupt_ratio!r}")
        self.on_error = on_error
        self.max_corrupt_ratio = max_corrupt_ratio
        self.stage = stage
        self.entries: list[dict] = []
        self.seen = 0
        self.failed = 0
        self.tripped: CorruptRatioExceeded | None = None
        self._lock = threading.Lock()

    @property
    def active(self) -> bool:
        return self.on_error != "raise"

    def guard(
        self,
        fn: Callable,
        *args,
        key=None,
        row: int | None = None,
        example: dict | None = None,
        count_ok: bool = True,
    ):
        """``fn(*args)``, or :data:`FAILED` when it raised and the policy keeps going. ``count_ok=False`` leaves a
        success out of the ratio (a second guard over the same items)."""
        try:
            out = fn(*args)
        except Exception as error:
            cause = error.__cause__ if isinstance(error, ColumnError) and error.__cause__ is not None else error
            # A missing package or C helper fails every item alike: it stops the run instead of emptying the dataset.
            if not self.active or isinstance(cause, ImportError | HelperUnavailableError):
                if cause is error:
                    raise
                raise cause from None
            self._fail(error, key, row, example)
            return FAILED
        if count_ok:
            with self._lock:
                self.seen += 1
                self._check(final=False)
        return out

    def _fail(self, error: Exception, key, row, example) -> None:
        column = source = None
        if isinstance(error, ColumnError):
            column, source = error.column, error.source
            error = error.__cause__ or error
        with self._lock:
            self.seen += 1
            self.failed += 1
            if self.on_error == "quarantine":
                self.entries.append(
                    {
                        "key": _json_safe(key),
                        "row": row,
                        "column": column,
                        "stage": self.stage,
                        "category": classify(error),
                        "error": type(error).__name__,
                        "message": str(error)[:500],
                        "source": source,
                        "example": _json_columns(example, skip=column),
                        "attempts": 1,
                        "time": _now(),
                    }
                )
            self._check(final=False)

    def finish(self) -> None:
        """The check at the end of the stream (a short stream never reached :data:`MIN_SAMPLES`)."""
        with self._lock:
            self._check(final=True)

    def _check(self, *, final: bool) -> None:
        if self.max_corrupt_ratio is None or not self.failed:
            return
        if (final or self.seen >= MIN_SAMPLES) and self.failed / self.seen > self.max_corrupt_ratio:
            self.tripped = CorruptRatioExceeded(
                f"{self.failed} of {self.seen} items failed ({self.failed / self.seen:.1%}), more than "
                f"max_corrupt_ratio={self.max_corrupt_ratio:.1%}"
                + (f"; see {QUARANTINE_FILE}" if self.on_error == "quarantine" else "")
            )
            raise self.tripped

    def flush(self, directory: str | os.PathLike, storage_options: dict | None = None) -> None:
        """Write the sidecar of a ``"quarantine"`` policy into ``directory`` (none when nothing failed, and a stale
        one is removed); log what was dropped."""
        if self.failed:
            logging.warning(
                f"{self.stage}: {self.failed} of {self.seen} items failed and were dropped ({self.on_error})"
            )
        if self.on_error == "quarantine":
            # worker threads record failures as they finish: the sidecar lists them in row order
            ordered = sorted(self.entries, key=lambda e: (e["row"] is None, e["row"] or 0))
            write_entries(directory, ordered, storage_options)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _json_safe(value):
    try:
        json.dumps(value)
        return value
    except (TypeError, ValueError):
        return repr(value)


def _json_columns(example: dict | None, skip: str | None) -> dict | None:
    """The columns of ``example`` that are plain JSON (labels, ids, ...), minus the failing one."""
    if example is None:
        return None
    out = {}
    for name, value in example.items():
        if name == skip or isinstance(value, bytes | bytearray | Callable):
            continue
        if hasattr(value, "tolist"):
            value = value.tolist()
        try:
            json.dumps(value)
        except (TypeError, ValueError):
            continue
        out[name] = value
    return out


# -- the sidecar ---------------------------------------------------------------------------------------------------


def read_entries(directory: str | os.PathLike, storage_options: dict | None = None) -> list[dict]:
    uri = _uri.join(directory, QUARANTINE_FILE)
    if not _uri.exists(uri, storage_options):
        return []
    return [json.loads(line) for line in _uri.read_text(uri, storage_options).splitlines() if line.strip()]


def write_entries(directory: str | os.PathLike, entries: list[dict], storage_options: dict | None = None) -> None:
    """Replace the sidecar of ``directory`` by ``entries`` (no entries: no file)."""
    uri = _uri.join(directory, QUARANTINE_FILE)
    local = _uri.local_path(uri)
    if not entries:
        if local is not None:
            local.unlink(missing_ok=True)
        return
    text = "".join(json.dumps(e, sort_keys=True) + "\n" for e in entries)
    if local is None:
        _uri.write_text(uri, text, storage_options)
        return
    local.parent.mkdir(parents=True, exist_ok=True)
    tmp = local.with_name(local.name + ".tmp")
    tmp.write_text(text)
    os.replace(tmp, local)


@dataclass(frozen=True)
class QuarantineReport:
    """Summary of a ``quarantine.jsonl``: counts by category, the most frequent errors, and where it is."""

    total: int
    retryable: int
    permanent: int
    reasons: tuple[tuple[str, int], ...]  # (error class, count), most frequent first
    path: Path | None  # the sidecar, None when there is none

    def __str__(self) -> str:
        top = ", ".join(f"{name} x{n}" for name, n in self.reasons) or "none"
        return (
            f"quarantine: {self.total} items ({self.retryable} retryable, {self.permanent} permanent); "
            f"top errors: {top}; file: {self.path}"
        )


def report(directory: str | os.PathLike, *, top: int = 5, storage_options: dict | None = None) -> QuarantineReport:
    entries = read_entries(directory, storage_options)
    categories = Counter(e["category"] for e in entries)
    errors = Counter(e["error"] for e in entries)
    uri = _uri.join(directory, QUARANTINE_FILE)
    return QuarantineReport(
        total=len(entries),
        retryable=categories["retryable"],
        permanent=categories["permanent"],
        reasons=tuple(errors.most_common(top)),
        path=_uri.local_path(uri) if entries else None,
    )


# -- screening a build ---------------------------------------------------------------------------------------------


def screen(examples: Iterable, features, policy: ErrorPolicy, images: bool = True) -> Iterator:
    """``(key, example)`` pairs whose ``Image`` columns are bytes (a callable value is called, a path is read). With a
    ``policy`` that keeps going, the bytes must also look intact (checked without decoding them) and an item that
    fails goes to the policy. ``images=False`` leaves the ``Image`` columns as the builder yielded them (for a layout
    that reads them itself). Ends with the policy's final ratio check, before the writer commits."""
    from .features.image import Image

    images = [name for name, f in features.items() if images and isinstance(f, Image)]
    for row, (key, example) in enumerate(examples):
        out = policy.guard(_screen_one, example, features, images, policy.active, key=key, row=row, example=example)
        if out is not FAILED:
            yield key, out
    policy.finish()


def _screen_one(example: dict, features, images: list[str], check: bool = True) -> dict:
    out = dict(example)
    for name in images:
        value = example.get(name)
        source = str(value) if isinstance(value, str | Path) else getattr(value, "source", None)
        try:
            if callable(value):
                value = value()
            if value is None:
                continue
            data = features[name].encode(value)
            if check and isinstance(value, bytes | bytearray | str | Path):
                check_image(data)
        except Exception as error:
            raise ColumnError(name, source) from error
        out[name] = data
    return out


def check_image(data: bytes) -> None:
    """Raise ``ValueError`` for image bytes that are plainly not an intact image: a JPEG without a frame header or
    its closing marker, and for any other format what Pillow's ``verify`` finds. Nothing is decoded."""
    import io

    from PIL import Image as PILImage

    from ..codecs.jpeg_header import jpeg_header

    if data[:2] == b"\xff\xd8":
        header = jpeg_header(data)
        if header is None:
            raise ValueError("corrupt JPEG: no frame header")
        if not header.complete:
            raise ValueError("truncated JPEG: no end-of-image marker")
        return
    with PILImage.open(io.BytesIO(data)) as img:
        img.verify()


# -- retrying ------------------------------------------------------------------------------------------------------


def retry(ds, fetch: Callable[[dict], dict | None] | None = None) -> int:
    """Try the ``retryable`` entries of ``ds``'s sidecar again; returns how many worked.

    ``fetch(entry)`` returns the full example of an entry (it may be fetched again from a URL, say), or None to leave
    the entry alone. Without it, an entry is retried from its recorded ``source`` (a file path) and the plain columns
    it kept. The examples that now work are screened (and prepared, in a materialized store) like a build does and
    appended to the store; the entries that work leave the sidecar, the ones that fail again stay with their
    ``attempts`` raised and the new error. Row order is not kept: recovered rows come last."""
    from ..storage.resized import ResizedImageStorage
    from ..storage.rows import RowStorage

    if ds._indices is not None:
        raise ValueError("retry_quarantined works on the whole dataset, not on a selection of its rows")
    directory = None if ds._cache_dir is None else _uri.local_path(ds._cache_dir)
    if directory is None:
        raise ValueError("retry_quarantined needs a dataset read from a store on local disk")
    storage = ds.storage
    if type(storage) not in (RowStorage, ResizedImageStorage):
        raise NotImplementedError(f"retry_quarantined does not append to a {storage.layout!r} store")
    entries = read_entries(directory)
    todo = [e for e in entries if e["category"] == "retryable"]
    fetch = fetch or _fetch_from_source(ds.features)
    features = ds.features
    images = [name for name, f in features.items() if type(f).__name__ == "Image"]
    policy = ErrorPolicy("quarantine", stage="retry")

    def one(entry):
        example = fetch(entry)
        if example is None:
            return None
        return _screen_one(example, features, images)

    ready, attempted = [], []
    for entry in todo:
        out = policy.guard(one, entry, key=entry["key"], row=entry["row"], example=entry["example"])
        if out is None:
            continue
        attempted.append(entry)
        if out is not FAILED:
            ready.append((entry["key"], out))
    if ready:
        kwargs = {"errors": policy} if isinstance(storage, ResizedImageStorage) else {}
        storage.write(iter(ready), features, str(directory), append=True, **kwargs)
    failures: dict[str, list[dict]] = {}
    for new in policy.entries:
        failures.setdefault(json.dumps(new["key"]), []).append(new)
    kept, recovered = [], 0
    attempted_ids = {id(e) for e in attempted}
    for entry in entries:
        if id(entry) not in attempted_ids:
            kept.append(entry)
            continue
        queue = failures.get(json.dumps(entry["key"]))
        if not queue:
            recovered += 1
            continue
        new = queue.pop(0)
        entry.update({k: new[k] for k in ("category", "error", "message", "time")})
        for k in ("column", "source"):
            entry[k] = new[k] or entry.get(k)
        entry["attempts"] = entry.get("attempts", 1) + 1
        kept.append(entry)
    write_entries(directory, kept)
    logging.info(f"retry_quarantined: {recovered} of {len(attempted)} recovered, {len(kept)} still quarantined")
    return recovered


def _fetch_from_source(features) -> Callable[[dict], dict | None]:
    def fetch(entry: dict) -> dict | None:
        column, source, example = entry.get("column"), entry.get("source"), entry.get("example")
        if column is None or source is None or example is None:
            return None
        out = {**example, column: source}
        return out if set(out) == set(features) else None

    return fetch
