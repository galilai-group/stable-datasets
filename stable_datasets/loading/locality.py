"""Locality-aware epoch ordering: ``shuffle="windowed"``, and the rule that picks an order for ``shuffle=True | "auto"``.

A uniform epoch permutation is the best shuffle and the worst access pattern for data bigger than a node's cache: every
rank draws from the whole dataset, so every node touches every shard every epoch. A *windowed* order keeps the shuffle
inside bounded windows of shards instead, in the style of MosaicML's ``py1e`` with "canonical nodes":

1. Shards are dealt once per run (``seed`` only, never the epoch) into ``num_streams`` contiguous *streams* of equal
   sample count, so a stream always covers the same shards and a node's cache stays warm across epochs.
2. Each epoch, every stream visits its shards in a fresh random order and shuffles the samples of ``window`` consecutive
   shards together, so a stream has at most ``window`` shards in flight.
3. Position ``p`` of the epoch order is the ``p // num_streams``-th sample of stream ``p % num_streams``.

The order is one array fixed by ``(seed, epoch, shard sizes, num_streams, window)``; ``samples_consumed`` stays a global
cursor into it, and any world size deals ``order[cursor:]`` exactly as ``EpochSampler`` deals any order, so elastic resume works
at any world size. Locality comes from how ranks are dealt (see :func:`rank_slot`): the ranks of one node take positions of the
same ``num_streams / num_nodes`` streams, so a node reads about ``1 / num_nodes`` of the shards each epoch and keeps at
most ``window * num_streams / num_nodes`` of them in flight.

:func:`windowed_epoch_order` is a pure function of shard sizes: the sampler uses it for Lance fragments and packed byte
ranges, and raw ``.tar`` / Parquet streaming (shard sample counts from the footers) calls the same function.
"""

from __future__ import annotations

import hashlib
import math
import os
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

from ..core.fallbacks import warn_once


SHUFFLE_MODES = ("uniform", "windowed", "auto")
DEFAULT_WINDOW = 4
MAX_DEFAULT_STREAMS = 8

# File systems every node mounts from one server: reads of one dataset by several nodes share no node-local cache
# beyond the page cache (the RAM of the node).
SHARED_FILESYSTEMS = frozenset(
    {
        "nfs",
        "nfs4",
        "lustre",
        "gpfs",
        "cephfs",
        "beegfs",
        "wekafs",
        "panfs",
        "glusterfs",
        "ocfs2",
        "gfs2",
        "fuse.sshfs",
    }
)


# ---- the order ----------------------------------------------------------------------------------------------------


def default_num_streams(num_shards: int) -> int:
    """Streams when the caller gives none: the largest power of two that is at most ``MAX_DEFAULT_STREAMS`` and the
    number of shards, so 1, 2, 4 and 8 nodes divide it. It depends on the shards alone: changing the number of nodes
    must not change the order a saved ``samples_consumed`` points into."""
    top = max(1, min(int(num_shards), MAX_DEFAULT_STREAMS))
    return 1 << (top.bit_length() - 1)


def windowed_epoch_order(
    shard_sizes,
    seed: int,
    epoch: int,
    *,
    num_streams: int | None = None,
    window: int = DEFAULT_WINDOW,
) -> np.ndarray:
    """The windowed epoch order of ``sum(shard_sizes)`` items: a permutation of ``range(n)`` in which the items of shard
    ``s`` are the ids ``cumsum(sizes)[s] ... cumsum(sizes)[s + 1] - 1``.

    ``num_streams`` (default :func:`default_num_streams`): how many contiguous groups of shards are interleaved; use a
    multiple of the node counts you will run on (and at least the largest). ``window``: consecutive shards of a stream
    whose items are shuffled together (1 reads each shard through before the next; larger mixes more and keeps more
    shards in flight). The result depends on ``(shard_sizes, seed, epoch, num_streams, window)`` only: it is the same on
    every rank and in every process, whatever the number of ranks or workers.
    """
    sizes = np.asarray(shard_sizes, np.int64).reshape(-1)
    if len(sizes) and sizes.min() < 0:
        raise ValueError("shard sizes must be >= 0")
    window = int(window)
    if window < 1:
        raise ValueError(f"window must be at least 1 shard, got {window}")
    n = int(sizes.sum())
    sizes_nz = np.flatnonzero(sizes)
    if n == 0:
        return np.empty(0, np.int64)
    streams = default_num_streams(len(sizes_nz)) if num_streams is None else int(num_streams)
    if streams < 1:
        raise ValueError(f"num_streams must be at least 1, got {streams}")
    streams = min(streams, n)

    starts = np.concatenate(([0], np.cumsum(sizes)[:-1]))
    # 1. the run-fixed shard order and its split into streams (the first n % streams are one item longer, so item p of
    # the interleave below always comes from stream p % streams)
    run_rng = np.random.default_rng(np.random.SeedSequence([int(seed), 0x57AB1E]))
    shard_run = sizes_nz[run_rng.permutation(len(sizes_nz))]
    run_start = np.concatenate(([0], np.cumsum(sizes[shard_run])[:-1]))
    run_ids = np.repeat(starts[shard_run] - run_start, sizes[shard_run]) + np.arange(n, dtype=np.int64)
    q, r = divmod(n, streams)
    bound = np.arange(streams + 1, dtype=np.int64) * q + np.minimum(np.arange(streams + 1), r)
    cuts = np.unique(np.concatenate((run_start, bound, [n])))  # pieces: a shard cut at stream boundaries
    piece_lo, piece_hi = cuts[:-1], cuts[1:]
    piece_stream = np.searchsorted(bound, piece_lo, side="right") - 1

    # 2. per epoch: each stream's pieces in a new order, the items of each window of consecutive pieces shuffled
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), int(epoch), 0xE70C]))
    flat = np.empty(n, np.int64)
    at = 0
    for c in range(streams):
        mine = np.flatnonzero(piece_stream == c)
        mine = mine[rng.permutation(len(mine))]
        lengths = piece_hi[mine] - piece_lo[mine]
        body = np.concatenate([run_ids[lo:hi] for lo, hi in zip(piece_lo[mine].tolist(), piece_hi[mine].tolist())])
        edges = np.concatenate(([0], np.cumsum(lengths)))[::window]
        edges = np.unique(np.append(edges, len(body)))
        for lo, hi in zip(edges[:-1].tolist(), edges[1:].tolist()):
            body[lo:hi] = body[lo:hi][rng.permutation(hi - lo)]
        flat[at : at + len(body)] = body
        at += len(body)

    # 3. interleave: position p is item p // streams of stream p % streams
    stream_start = bound[:-1]
    p = np.arange(n, dtype=np.int64)
    return flat[stream_start[p % streams] + p // streams]


def rank_slot(rank: int, world_size: int, ranks_per_node: int) -> int:
    """The dealing slot of ``rank``: it takes positions ``cursor + slot, cursor + slot + world_size, ...`` of the order.

    Ranks are numbered node by node (``rank = node * ranks_per_node + local``), so this transposes them: the ranks of
    node ``j`` take the slots ``j, j + nodes, j + 2 * nodes, ...``, all of the same residue modulo the number of nodes,
    hence (the order interleaves its streams by position) the same streams. With one rank per node it is the rank itself.
    A bijection of ``range(world_size)``, so the ranks still partition ``order[cursor:]``."""
    g = int(ranks_per_node)
    nodes = world_size // g
    return (rank % g) * nodes + rank // g


@dataclass(frozen=True)
class ShardLayout:
    """Which shard each row belongs to: ``sizes`` rows per shard, and ``row_of_id`` (the row of each id of
    :func:`windowed_epoch_order`) when rows of a shard are not already consecutive."""

    sizes: np.ndarray
    row_of_id: np.ndarray | None = None

    @staticmethod
    def from_sizes(sizes) -> ShardLayout:
        """Rows ``0 ... sizes[0] - 1`` are shard 0, the next ``sizes[1]`` shard 1, and so on."""
        return ShardLayout(np.asarray(sizes, np.int64).reshape(-1))

    @staticmethod
    def from_ids(shard_ids) -> ShardLayout:
        """``shard_ids[row]`` names the shard of each row (any integers; shards are ordered by id)."""
        ids = np.asarray(shard_ids).reshape(-1)
        _, inverse, sizes = np.unique(ids, return_inverse=True, return_counts=True)
        order = np.argsort(inverse, kind="stable").astype(np.int64)
        if (np.diff(inverse) >= 0).all():
            return ShardLayout(sizes.astype(np.int64))
        return ShardLayout(sizes.astype(np.int64), order)

    @property
    def num_rows(self) -> int:
        return int(self.sizes.sum())

    @property
    def num_shards(self) -> int:
        return int((self.sizes > 0).sum())

    def shard_of_row(self) -> np.ndarray:
        """``(num_rows,)`` the shard (0-based, in id order) of each row."""
        shard = np.repeat(np.arange(len(self.sizes), dtype=np.int64), self.sizes)
        if self.row_of_id is None:
            return shard
        out = np.empty(len(shard), np.int64)
        out[self.row_of_id] = shard
        return out

    def digest(self) -> str:
        h = hashlib.sha1(np.ascontiguousarray(self.sizes).tobytes())
        if self.row_of_id is not None:
            h.update(np.ascontiguousarray(self.row_of_id).tobytes())
        return h.hexdigest()[:16]


def layout_from_records(records, rows, shard_bytes: int) -> ShardLayout:
    """Shards of a packed store: the records of the sampling-index ``rows`` grouped by file and ``shard_bytes``-sized
    byte range of it, i.e. by what a cache would hold together (so a shard is a run of consecutive blocks)."""
    shard_bytes = int(shard_bytes)
    if shard_bytes < 1:
        raise ValueError(f"shard_bytes must be at least 1, got {shard_bytes}")
    rows = np.asarray(rows, np.int64)
    fid = np.asarray(records.fid, np.int64)[rows]
    pos = np.asarray(records.pos, np.int64)[rows]
    span = int(pos.max()) // shard_bytes + 1 if len(pos) else 1
    return ShardLayout.from_ids(fid * span + pos // shard_bytes)


def layout_from_fragments(dataset, rows) -> ShardLayout | None:
    """Shards of a Lance dataset: its fragments (``rows``: the physical rows sampled). ``None`` when the dataset has no
    fragments to read (a non-Lance backend)."""
    lance = getattr(getattr(dataset, "_backend", None), "_dataset", None)
    if lance is None:
        return None
    counts = np.asarray([f.count_rows() for f in lance.get_fragments()], np.int64)
    if len(counts) == 0 or int(counts.sum()) == 0:
        return None
    edges = np.cumsum(counts)
    rows = np.asarray(rows, np.int64)
    if len(rows) and int(rows.max()) >= int(edges[-1]):
        return None
    return ShardLayout.from_ids(np.searchsorted(edges, rows, side="right"))


def order_key(layout: ShardLayout | None, num_streams: int | None, window: int) -> str:
    """A short digest of everything besides ``(seed, epoch)`` that a windowed order depends on, saved in a loader's
    ``state_dict()`` so a resume into a different layout is refused instead of silently reading another order."""
    if layout is None:
        return "-"
    streams = default_num_streams(layout.num_shards) if num_streams is None else int(num_streams)
    return f"{layout.digest()}:{streams}:{int(window)}"


# ---- how many ranks share a node, and which filesystem holds the data ----------------------------------------------


def detect_ranks_per_node(world_size: int) -> int | None:
    """Ranks on each node, from ``LOCAL_WORLD_SIZE`` (torchrun) or ``SLURM_NTASKS_PER_NODE``; ``None`` when unknown or
    when it does not divide ``world_size``."""
    for name in ("LOCAL_WORLD_SIZE", "SLURM_NTASKS_PER_NODE"):
        text = os.environ.get(name, "").split("(")[0].split(",")[0].strip()
        if text.isdigit() and 1 <= int(text) <= world_size and world_size % int(text) == 0:
            return int(text)
    return None


def node_ram() -> int:
    """Bytes of memory this process may use on the node: the machine's, capped by the container's limit."""
    try:
        total = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (ValueError, OSError, AttributeError):
        total = 0
    for path in ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"):
        try:
            with open(path) as f:
                text = f.read().strip()
            if text.isdigit() and 0 < int(text) < (1 << 60):
                total = min(total, int(text)) if total else int(text)
        except OSError:
            continue
    return total


def filesystem_type(path: str) -> str | None:
    """The file system type of the mount holding ``path`` (Linux ``/proc/self/mountinfo``), or ``None`` if unknown."""
    try:
        real = os.path.realpath(path)
        best, kind = "", None
        with open("/proc/self/mountinfo") as f:
            for line in f:
                head, _, tail = line.partition(" - ")
                fields = head.split()
                if len(fields) < 5 or not tail:
                    continue
                mount = fields[4].replace("\\040", " ")
                if (real == mount or real.startswith(mount.rstrip("/") + "/")) and len(mount) > len(best):
                    best, kind = mount, tail.split()[0]
        return kind
    except OSError:
        return None


def is_shared_filesystem(path: str) -> bool:
    return filesystem_type(path) in SHARED_FILESYSTEMS


def directory_bytes(path: str) -> int:
    """Bytes of the files under ``path`` (a file: its size)."""
    if os.path.isfile(path):
        return os.path.getsize(path)
    total = 0
    for root, _, names in os.walk(path):
        for name in names:
            try:
                total += os.path.getsize(os.path.join(root, name))
            except OSError:
                pass
    return total


# ---- choosing the order -------------------------------------------------------------------------------------------


def _cache_of(source: Any):
    from ..storage.sources.cached import CachedSource

    return source if isinstance(source, CachedSource) else None


def _nbytes(value) -> int | None:
    n = value() if callable(value) else value
    return None if n is None or int(n) <= 0 else int(n)


class PathSource:
    """The files a loader reads straight from disk, for :func:`resolve_shuffle` (``source.files``)."""

    def __init__(self, files):
        self.files = [os.fspath(f) for f in files]


def source_bytes(source: Any) -> int | None:
    """Bytes of every file of a ByteSource (from ``file_size``, else from disk), ``None`` if they cannot be read."""
    try:
        ask = getattr(source, "file_size", None)
        if callable(ask):
            return sum(int(ask(i)) for i in range(len(source.files)))
        return sum(os.path.getsize(f) for f in source.files)
    except Exception:
        return None


def _human(n: int) -> str:
    for unit, size in (("TB", 10**12), ("GB", 10**9), ("MB", 10**6), ("KB", 10**3)):
        if n >= size:
            return f"{n / size:,.1f} {unit}"
    return f"{n} B"


def _pressure(
    source: Any,
    dataset_bytes,
    *,
    world_size: int,
    ranks_per_node: int | None,
) -> str | None:
    """Why a uniform epoch order would thrash (a sentence), or ``None`` when it would not or cannot be known: the dataset
    is bigger than the node cache of a ``CachedSource``, or than the memory of each of several nodes reading one shared
    file system. A source with no cache (``ObjectSource``, a local disk) has nothing to protect. ``dataset_bytes`` is a
    number or a function returning one, called only once the other conditions hold."""
    cache = _cache_of(source)
    if cache is not None:
        size = _nbytes(dataset_bytes)
        if size is not None and size > cache.cache_limit:
            return (
                f"the dataset is {_human(size)} and the node cache holds {_human(cache.cache_limit)}"
                ": every rank draws from all of it each epoch, so every node re-reads what it evicted"
            )
        return None
    files = [f for f in getattr(source, "files", ()) if isinstance(f, str) and "://" not in f]
    if not files or ranks_per_node is None or world_size // ranks_per_node < 2:
        return None
    if not is_shared_filesystem(files[0]):
        return None
    size, ram = _nbytes(dataset_bytes), node_ram()
    if size is not None and ram and size > ram:
        nodes = world_size // ranks_per_node
        return (
            f"the dataset is {_human(size)} on a shared file system and each of {nodes} nodes has "
            f"{_human(ram)} of memory for its page cache: every node re-reads the whole dataset each epoch"
        )
    return None


def resolve_shuffle(
    shuffle: bool | str | None,
    *,
    source: Any = None,
    dataset_bytes: int | Callable[[], int | None] | None = None,
    world_size: int = 1,
    ranks_per_node: int | None = None,
    stacklevel: int = 3,
) -> str:
    """The epoch order a ``shuffle`` argument means: ``"sequential"``, ``"uniform"`` or ``"windowed"``.

    ``False`` is sequential. ``"uniform"`` and ``"windowed"`` are themselves. ``True`` is uniform, and warns once (a
    ``PerformanceWarning``) when a uniform order would thrash: the dataset is bigger than the ``CachedSource`` cache of
    the node, or bigger than the memory of each of several nodes reading one shared file system; ``"uniform"`` asks for
    the same order and stays silent. ``"auto"`` is uniform when the data fits and windowed when it does not (uniform
    when the size or the source is unknown).
    """
    if shuffle is None or shuffle is False:
        return "sequential"
    if shuffle is True:
        why = _pressure(source, dataset_bytes, world_size=world_size, ranks_per_node=ranks_per_node)
        if why is not None:
            warn_once(
                "shuffle:uniform-exceeds-cache",
                f"shuffle=True is a uniform shuffle, and {why}",
                fix='pass shuffle="windowed" (or "auto") for a locality-aware order that keeps each node to about '
                '1/nodes of the shards, or shuffle="uniform" to keep this order and silence this warning',
                stacklevel=stacklevel,
            )
        return "uniform"
    if not isinstance(shuffle, str) or shuffle not in SHUFFLE_MODES:
        raise ValueError(f"shuffle must be a bool or one of {SHUFFLE_MODES}, got {shuffle!r}")
    if shuffle == "auto":
        pressure = _pressure(source, dataset_bytes, world_size=world_size, ranks_per_node=ranks_per_node)
        return "uniform" if pressure is None else "windowed"
    return shuffle


def default_shard_bytes(
    source: Any,
    *,
    num_streams: int | None = None,
    window: int = DEFAULT_WINDOW,
) -> int:
    """Default byte size of a virtual shard for :func:`layout_from_records`.

    For a block-mode :class:`~stable_datasets.storage.sources.CachedSource`, sizes each shard as a whole multiple of
    ``block_size`` (capped at ``8 * block_size``) so that ``num_streams * window`` active shards fit in half of
    ``cache_limit`` — keeping the windowed working set resident even on a single node while staying invariant to
    ``world_size`` for elastic resume.
    """
    cache = _cache_of(source)
    if cache is None:
        return 64 << 20
    if cache.mode == "fragment":
        return 1 << 62
    bs = cache.block_size
    streams = MAX_DEFAULT_STREAMS if num_streams is None else max(1, int(num_streams))
    active = max(1, streams * max(1, int(window)))
    budget = (cache.cache_limit // 2) // active
    aligned = (budget // bs) * bs
    return max(bs, min(8 * bs, aligned))


def window_working_set_bytes(
    layout: ShardLayout | None,
    shard_bytes: int | None,
    *,
    num_streams: int | None = None,
    window: int = DEFAULT_WINDOW,
    world_size: int = 1,
    ranks_per_node: int | None = None,
) -> int | None:
    """Active working set in bytes on one node for a windowed order, or ``None`` when unknown."""
    if layout is None or shard_bytes is None or shard_bytes <= 0 or layout.num_shards <= 0:
        return None
    streams = default_num_streams(layout.num_shards) if num_streams is None else max(1, int(num_streams))
    r_per_node = ranks_per_node if ranks_per_node is not None else (detect_ranks_per_node(world_size) or 1)
    nodes = max(1, int(world_size) // max(1, int(r_per_node)))
    streams_per_node = math.ceil(streams / nodes)
    active = min(layout.num_shards, streams_per_node * max(1, int(window)))
    return active * int(shard_bytes)


def check_windowed_cache_fit(
    source: Any,
    layout: ShardLayout | None,
    shard_bytes: int | None,
    *,
    dataset_bytes: int | Callable[[], int | None] | None = None,
    num_streams: int | None = None,
    window: int = DEFAULT_WINDOW,
    world_size: int = 1,
    ranks_per_node: int | None = None,
    warn: bool = True,
    stacklevel: int = 3,
) -> str | None:
    """Diagnostic message when a windowed order's active working set exceeds a ``CachedSource``'s ``cache_limit``
    (and the dataset itself does not fit in cache), else ``None``."""
    cache = _cache_of(source)
    if cache is None or cache.mode != "block":
        return None
    size = _nbytes(dataset_bytes) if dataset_bytes is not None else source_bytes(source)
    if size is not None and size <= cache.cache_limit:
        return None
    working = window_working_set_bytes(
        layout,
        shard_bytes,
        num_streams=num_streams,
        window=window,
        world_size=world_size,
        ranks_per_node=ranks_per_node,
    )
    if working is None or working <= cache.cache_limit:
        return None
    msg = (
        f'shuffle="windowed" active working set ({_human(working)}) exceeds the node cache '
        f"({_human(cache.cache_limit)} with {_human(cache.block_size)} blocks)"
    )
    fix = "lower block_size, shard_bytes, window, or num_streams, or raise cache_limit"
    if warn:
        warn_once("shuffle:window-exceeds-cache", msg, fix=fix, stacklevel=stacklevel)
    return f"{msg}; {fix}"


ShardsArg = ShardLayout | Callable[[], ShardLayout | None] | None


def resolve_layout(shards: ShardsArg) -> ShardLayout | None:
    return shards() if callable(shards) else shards


__all__ = [
    "SHUFFLE_MODES",
    "ShardLayout",
    "check_windowed_cache_fit",
    "default_num_streams",
    "default_shard_bytes",
    "detect_ranks_per_node",
    "directory_bytes",
    "filesystem_type",
    "is_shared_filesystem",
    "layout_from_fragments",
    "layout_from_records",
    "node_ram",
    "PathSource",
    "source_bytes",
    "order_key",
    "rank_slot",
    "resolve_shuffle",
    "window_working_set_bytes",
    "windowed_epoch_order",
]
