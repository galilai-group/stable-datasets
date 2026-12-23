"""A frame store opened for reading: one JPEG (or one video) per row in a lance dataset, its bytes located by their blob
descriptors and read without copies.

    store = FrameStore("/vol/frames.lance")
    fid, pos, size, h, w = store.descriptors(rows)     # where each frame's bytes are (store.frame(fid, pos, size))
    off, h, w = store.copy_frames(rows, out)           # whole frames back to back into out
"""

import json
import os

import numpy as np


# The store format, in the schema metadata under FORMAT_KEY (JSON; _video_build.py writes it). Readers refuse a newer
# format than FORMAT.
#   1  frames blob-encoded, re-coded with one MCU per restart interval; seg_len: each frame's per-MCU entropy segment
#      lengths, uint16 little-endian, markers not counted.
FORMAT_KEY, FORMAT = b"stable_datasets.frame_store", 1
# lance's rows-per-file limit for writers that want one file per write: 32 bits (1 << 40 wraps, and every batch became
# a file of its own: a fragment per video in a built store)
MAX_ROWS_PER_FILE = (1 << 31) - 1


def committed(path):
    """Whether the lance store at `path` has a committed version (write_dataset makes the directory first)."""
    v = os.path.join(path, "_versions")
    return os.path.isdir(v) and any(f.endswith(".manifest") for f in os.listdir(v))


def format_metadata(column):
    """The schema metadata entry a store build writes."""
    return {FORMAT_KEY: json.dumps({"format": FORMAT, "column": column, "seg_len": "uint16le"}).encode()}


def store_format(schema):
    """A lance store's format from its (arrow) schema: None if it has no seg_len (an MP4 store), else its version; raises
    ValueError on a format newer than this version reads."""
    if "seg_len" not in schema.names:
        return None
    meta = (schema.metadata or {}).get(FORMAT_KEY)
    v = 1 if meta is None else int(json.loads(meta)["format"])
    if v > FORMAT:
        raise ValueError(
            f"store format {v} is newer than this version reads (up to {FORMAT}): upgrade stable_datasets"
        )
    return v


try:
    import numba
except ImportError:
    numba = None

if numba is not None:
    from numba.core import cgutils, types
    from numba.extending import intrinsic

    @intrinsic
    def _memcpy(typingctx, dst, dst_at, src, src_at, n):
        """dst[dst_at : dst_at + n] = src[src_at : src_at + n] for uint8 arrays, as one memcpy (numba's slice
        assignment copies ~5x slower); no bounds checks: callers check."""

        def codegen(context, builder, sig, args):
            d = context.make_array(sig.args[0])(context, builder, args[0])
            s = context.make_array(sig.args[2])(context, builder, args[2])
            at = [context.cast(builder, args[i], sig.args[i], types.int64) for i in (1, 3, 4)]
            cgutils.raw_memcpy(builder, builder.gep(d.data, [at[0]]), builder.gep(s.data, [at[1]]), at[2], 1)
            return context.get_dummy_value()

        return types.void(dst, dst_at, src, src_at, n), codegen

    @numba.njit(cache=True, nogil=True)
    def copy_bytes(dst, dst_at, src, src_at, n):
        """dst[dst_at : dst_at + n] = src[src_at : src_at + n] (uint8 arrays), bounds checked, as one memcpy."""
        if n < 0 or dst_at < 0 or src_at < 0 or dst_at + n > len(dst) or src_at + n > len(src):
            raise IndexError("copy_bytes: range out of bounds")
        _memcpy(dst, dst_at, src, src_at, n)

    @numba.njit(cache=True, nogil=True)
    def _copy_frames(bufs, fid, pos, size, off, out):
        for f in range(len(pos)):
            copy_bytes(out, off[f], bufs[fid[f]], pos[f], size[f])


def _allow_open_files(n):
    """Raise this process's open-file limit so n more files can be opened (up to the hard limit): a store keeps a
    descriptor per data file, and lance writes a side file per frame over 64 KB, so a store can hold thousands -- past
    the usual soft limit of 1,024 (and a process may open several stores)."""
    try:
        import resource

        soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
        n += len(os.listdir("/dev/fd"))  # the ones already open
        if soft != resource.RLIM_INFINITY and soft < n:
            resource.setrlimit(resource.RLIMIT_NOFILE, (n if hard == resource.RLIM_INFINITY else min(n, hard), hard))
    except (ImportError, ValueError, OSError):  # not POSIX, or not allowed: opening the files says so
        pass


def _readonly(a):
    a = a.view(np.ndarray)  # plain read-only ndarrays, so numba sees one array type for every buffer
    a.setflags(write=False)
    return a


class FrameStore:
    """A blob-encoded frame store opened for zero-copy reads: frame bytes come from np.memmap of the lance files,
    located by the blob descriptors (kind, position, size, blob_id). Every fragment has one data file holding its
    frames under 64 KB (kind 0); larger frames live in its side files data/<data file>/<blob_id>.blob (kind 1: packed;
    kind 2: one blob per file, over ~4 MB, e.g. an MP4 store's videos). Each file is memory-mapped once; a frame is
    addressed as (file id, position).

    Every row's descriptor (and seg_len, for stores that have it) is read once into numpy, so a batch touches lance
    not at all."""

    def __init__(self, path, column="frame", episode_column="episode_idx"):
        import lance
        import pyarrow as pa
        from numba.typed import List

        from .lance_files import blob_files

        self.ds = lance.dataset(path)
        self.column = column
        # a blob column's take returns (kind, position, size, ...) descriptors instead of the bytes
        if not pa.types.is_struct(self.ds.take([0], columns=[column]).schema.field(column).type):
            raise ValueError(f"{path}: column {column!r} is not blob-encoded")
        self.format = store_format(self.ds.schema)
        self.has_seg = self.format is not None
        ep = self.ds.to_table(columns=[episode_column]).column(episode_column).to_numpy()
        cut = np.flatnonzero(np.diff(ep)) + 1
        self.ep_start = np.concatenate(([0], cut))
        self.ep_len = np.diff(np.concatenate((self.ep_start, [len(ep)])))

        frags = self.ds.get_fragments()
        self.frag_start = np.cumsum([0] + [f.count_rows() for f in frags])
        files, self.data_fid, self.side_fid = blob_files(path, frags)
        _allow_open_files(len(files) + 256)  # one descriptor per file (maps hold one too)
        self.bufs = List([_readonly(np.memmap(f, np.uint8, mode="r")) for f in files])
        rows = np.arange(len(ep))
        self.index = self._columns(self.ds.take(rows, columns=self._cols()), rows)

    def _cols(self):
        return [self.column, "h", "w"] + (["seg_len"] if self.has_seg else [])

    def _columns(self, t, rows):
        from .lance_files import blob_locations

        frag = np.searchsorted(self.frag_start, rows, side="right") - 1
        fid, pos, size = blob_locations(t.column(self.column).combine_chunks(), frag, self.data_fid, self.side_fid)
        out = {"fid": fid, "pos": pos, "size": size, "h": t.column("h").to_numpy(), "w": t.column("w").to_numpy()}
        if "seg_len" in t.column_names:
            sl = t.column("seg_len").combine_chunks()
            _, off, buf = sl.buffers()
            o = np.frombuffer(off, np.int32)[sl.offset : sl.offset + len(sl) + 1].astype(np.int64)
            out["seg"] = np.frombuffer(buf, np.uint8)[o[0] : o[-1]].copy().view(np.uint16)
            out["seg_off"] = (o - o[0]) // 2
        return out

    def descriptors(self, rows):
        """file id, position, size, h, w per row."""
        c = {k: self.index[k][rows] for k in ("fid", "pos", "size", "h", "w")}
        return c["fid"], c["pos"], c["size"], c["h"], c["w"]

    def take_meta(self, rows):
        """Descriptors (fid, pos, size, h, w) and seg_len (seg, nseg, seg_start) of rows, without reading any frame."""
        a, b = self.index["seg_off"][rows], self.index["seg_off"][rows + 1]
        c = {k: self.index[k][rows] for k in ("fid", "pos", "size", "h", "w")}
        nseg = b - a
        c.update(seg=_gather_ranges(self.index["seg"], a, b), nseg=nseg, seg_start=np.cumsum(nseg) - nseg)
        return c

    def copy_frames(self, rows, out):
        """Whole frames' bytes, back to back, into out; returns offsets (len(rows) + 1). ValueError if they do not
        fit."""
        fid, pos, size, h, w = self.descriptors(rows)
        off = np.concatenate(([0], np.cumsum(size)))
        if off[-1] > len(out):
            raise ValueError(f"{len(rows)} frames take {off[-1]:,} bytes; the buffer holds {len(out):,}")
        _copy_frames(self.bufs, fid, pos, size, off, out)
        return off, h, w

    def frame(self, fid, pos, size):
        """One frame's bytes (a view of the memory map)."""
        return self.bufs[fid][pos : pos + size]


def _gather_ranges(x, a, b):
    idx = np.repeat(a - np.cumsum(np.concatenate(([0], (b - a)[:-1]))), b - a) + np.arange(int((b - a).sum()))
    return x[idx]
