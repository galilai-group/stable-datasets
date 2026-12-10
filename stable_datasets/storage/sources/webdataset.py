"""A streaming WebDataset ``.tar`` reader: samples are runs of members that share a key (``0001.jpg``, ``0001.cls``).

::

    reader, plain = open_tar(shard, offset=0)                      # plain tars start anywhere: a byte offset resumes
    for sample in iter_tar_samples(reader, want=lambda ext: ext in {"jpg", "cls"}):
        sample.key, sample.fields, sample.offset                   # offset: where the next sample's first header starts

The parser is the 512-byte ustar header (with GNU long names and the ``path`` / ``size`` records of pax headers) over any
object with ``read(n)`` and ``skip(n)``: a :class:`~stable_datasets.storage.sources.shards.ChunkReader`, whose ``skip`` fetches
nothing, or a decompressing wrapper for ``.tar.gz`` / ``.bz2`` / ``.xz`` / ``.zst``. Members no column wants are skipped
without being read, so a plain tar on an object store costs the bytes of the fields a stream uses. A damaged header or a
truncated archive raises :class:`TarFormatError`; the samples before it were already yielded intact.
"""

from __future__ import annotations

import bz2
import lzma
import zlib
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import Any

from .shards import ChunkReader, MiB, ShardFile


BLOCK = 512
_REGULAR = (b"0", b"\0", b"7")


class TarFormatError(ValueError):
    """The bytes are not a readable tar archive (a bad header checksum, a truncated member)."""


@dataclass
class TarSample:
    """One sample: its ``key``, the ``fields`` (extension -> bytes) a stream asked for, ``members`` (how many files it
    had) and ``offset``, the stream position of the first header after it (the byte a plain tar resumes at)."""

    key: str
    fields: dict[str, bytes]
    members: int
    offset: int


def _octal(field: bytes) -> int:
    if field and field[0] & 0x80:  # GNU base-256 for sizes over 8 GiB
        n = 0
        for b in field[1:]:
            n = (n << 8) | b
        return n
    text = field.split(b"\0")[0].strip()
    return int(text, 8) if text else 0


def _checksum_ok(block: bytes) -> bool:
    try:
        want = int(block[148:156].split(b"\0")[0].strip() or b"0", 8)
    except ValueError:
        return False
    body = block[:148] + b" " * 8 + block[156:]
    return want in (sum(body), sum(b if b < 128 else b - 256 for b in body))


def _pax(data: bytes) -> dict[str, str]:
    out: dict[str, str] = {}
    i = 0
    while i < len(data):
        sp = data.find(b" ", i)
        if sp < 0:
            break
        try:
            n = int(data[i:sp])
        except ValueError:
            break
        record = data[sp + 1 : i + n - 1].decode("utf-8", "replace")
        key, _, value = record.partition("=")
        out[key] = value
        i += n
    return out


def _read_exact(reader, n: int, what: str) -> bytes:
    data = reader.read(n)
    if len(data) != n:
        raise TarFormatError(f"truncated tar: {what} ends {n - len(data)} bytes early")
    return data


def _pad(size: int) -> int:
    return -size % BLOCK


def iter_members(reader, *, want: Callable[[str], bool] | None = None) -> Iterator[tuple[str, bytes | None, int, int]]:
    """``(name, data, header_offset, next_offset)`` of every regular file. ``data`` is ``None`` for a member ``want``
    (called with its path) declined: its bytes are skipped, not read. Offsets are ``reader.tell()`` positions."""
    longname: str | None = None
    pax: dict[str, str] = {}
    chain_start: int | None = None
    while True:
        at = reader.tell()
        block = reader.read(BLOCK)
        if len(block) == 0:
            return
        if len(block) < BLOCK:
            raise TarFormatError(f"truncated tar: a header at byte {at} has {len(block)} of {BLOCK} bytes")
        if block == b"\0" * BLOCK:
            return
        if not _checksum_ok(block):
            raise TarFormatError(f"bad tar header checksum at byte {at}")
        if chain_start is None:
            chain_start = at
        flag = block[156:157]
        try:
            size = _octal(block[124:136])
        except ValueError as e:
            raise TarFormatError(f"bad member size in the tar header at byte {at}") from e
        if flag == b"L":
            longname = _read_exact(reader, size, "a GNU long name").split(b"\0")[0].decode("utf-8", "replace")
            reader.skip(_pad(size))
            continue
        if flag in (b"x", b"g"):
            records = _pax(_read_exact(reader, size, "a pax header"))
            reader.skip(_pad(size))
            if flag == b"x":
                pax.update(records)
            continue
        name = block[:100].split(b"\0")[0].decode("utf-8", "replace")
        if block[257:262] == b"ustar":
            prefix = block[345:500].split(b"\0")[0].decode("utf-8", "replace")
            if prefix:
                name = f"{prefix}/{name}"
        name = pax.get("path", longname or name)
        if "size" in pax:
            size = int(pax["size"])
        header_offset, chain_start = chain_start, None
        longname, pax = None, {}
        if flag not in _REGULAR:
            reader.skip(size + _pad(size))
            continue
        data = None
        if want is None or want(name):
            data = _read_exact(reader, size, f"member {name!r}")
            reader.skip(_pad(size))
        else:
            if reader.skip(size + _pad(size)) < size + _pad(size):
                raise TarFormatError(f"truncated tar: member {name!r}")
        yield name, data, header_offset, reader.tell()


def split_name(name: str) -> tuple[str, str]:
    """``("dir/0001", "jpg")`` of ``"dir/0001.jpg"``: the key is the path up to the first dot of the file name."""
    head, _, base = name.rpartition("/")
    stem, dot, ext = base.partition(".")
    key = f"{head}/{stem}" if head else stem
    return key, ext.lower() if dot else ""


def iter_tar_samples(
    reader, *, want: Callable[[str], bool] | None = None, skip_samples: int = 0
) -> Iterator[TarSample]:
    """The samples of a tar: consecutive members with one key. ``want(ext)`` picks the extensions to read (default
    all). The first ``skip_samples`` samples are walked over and not yielded (resuming a compressed shard)."""
    key: str | None = None
    fields: dict[str, bytes] = {}
    members = 0
    seen = 0

    def wanted(name: str) -> bool:
        k, ext = split_name(name)
        if not ext:
            return False
        index = seen + (1 if key is not None and k != key else 0)  # the sample this member belongs to
        return index >= skip_samples and (want is None or want(ext))

    for name, data, header_offset, _next in iter_members(reader, want=wanted):
        k, ext = split_name(name)
        if not ext:
            continue
        if key is not None and k != key:
            if seen >= skip_samples:
                yield TarSample(key, fields, members, header_offset)
            seen += 1
            fields, members = {}, 0
        key = k
        members += 1
        if data is not None:
            fields[ext] = data
    if key is not None:
        if seen >= skip_samples:
            yield TarSample(key, fields, members, reader.tell())


# ---- compression ----------------------------------------------------------------------------------------------------


class _Decompressed:
    """A forward-only reader of a compressed object: ``read``, ``skip`` and ``tell`` (positions are in the decompressed
    stream, which is why a compressed tar resumes by skipping samples instead of seeking)."""

    def __init__(self, raw: ChunkReader, factory: Callable[[], Any]):
        self.raw = raw
        self._factory = factory
        self._dec = factory()
        self._out = b""
        self.pos = 0

    def tell(self) -> int:
        return self.pos

    def _more(self) -> bool:
        """Decompress some more into ``_out``; False at the end of the stream."""
        while True:
            if self._dec.eof:  # a member ended: another one may follow (concatenated archives)
                rest = self._dec.unused_data or self.raw.read(MiB)
                if not rest:
                    return False
                self._dec = self._factory()
                try:
                    data = self._dec.decompress(rest)
                except (zlib.error, OSError, EOFError, lzma.LZMAError):
                    return False  # trailing padding after the last member
            else:
                chunk = self.raw.read(MiB)
                if not chunk:
                    return False
                data = self._dec.decompress(chunk)
            if data:
                self._out += data
                return True

    def read(self, n: int) -> bytes:
        while len(self._out) < n and self._more():
            pass
        out, self._out = self._out[:n], self._out[n:]
        self.pos += len(out)
        return out

    def skip(self, n: int) -> int:
        got = 0
        while got < n:
            piece = self.read(min(MiB, n - got))
            if not piece:
                break
            got += len(piece)
        return got

    def drain(self) -> None:
        self.raw.drain()

    def close(self) -> None:
        self.raw.close()


class _ZstdReader:
    def __init__(self, raw: ChunkReader):
        try:
            import zstandard
        except ImportError as e:
            raise ImportError("reading .tar.zst shards needs zstandard: pip install 'stable-datasets[chunks]'") from e
        self.raw = raw
        self._r = zstandard.ZstdDecompressor().stream_reader(raw, read_across_frames=True)
        self.pos = 0

    def tell(self) -> int:
        return self.pos

    def read(self, n: int) -> bytes:
        parts, want = [], n
        while want > 0:
            piece = self._r.read(want)
            if not piece:
                break
            parts.append(piece)
            want -= len(piece)
        out = b"".join(parts)
        self.pos += len(out)
        return out

    def skip(self, n: int) -> int:
        got = 0
        while got < n:
            piece = self.read(min(MiB, n - got))
            if not piece:
                break
            got += len(piece)
        return got

    def drain(self) -> None:
        self.raw.drain()

    def close(self) -> None:
        self.raw.close()


def compression_of(name: str) -> str | None:
    low = name.lower().split("?")[0]
    for suffix, kind in (
        (".tar.gz", "gz"),
        (".tgz", "gz"),
        (".tar.bz2", "bz2"),
        (".tar.xz", "xz"),
        (".tar.zst", "zst"),
        (".tar.zstd", "zst"),
    ):
        if low.endswith(suffix):
            return kind
    return None


def open_tar(
    shard: ShardFile, *, offset: int = 0, chunk_size: int = 8 * MiB, hasher=None, lookahead: bool = True
) -> tuple[Any, bool]:
    """``(reader, plain)``: a forward reader of the tar in ``shard`` and whether its ``tell()`` is a byte offset of the
    object (a plain ``.tar``; a compressed one cannot start at an offset, so ``offset`` must be 0)."""
    kind = compression_of(shard.uri)
    if kind is not None and offset:
        raise ValueError("a compressed tar cannot start at a byte offset; skip samples instead")
    raw = ChunkReader(shard, offset=offset, chunk_size=chunk_size, hasher=hasher, lookahead=lookahead)
    if kind is None:
        return raw, True
    if kind == "gz":
        return _Decompressed(raw, lambda: zlib.decompressobj(31)), False
    if kind == "bz2":
        return _Decompressed(raw, bz2.BZ2Decompressor), False
    if kind == "xz":
        return _Decompressed(raw, lzma.LZMADecompressor), False
    return _ZstdReader(raw), False
