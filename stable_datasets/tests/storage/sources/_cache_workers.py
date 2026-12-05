"""Importable pieces of the ``CachedSource`` multi-process tests (spawned processes import this module)."""

from __future__ import annotations

import os
import signal
import time

import numpy as np

from stable_datasets.storage.sources import CachedSource


class LoggedFiles:
    """A picklable ByteSource over local files that appends one line per range it is asked for to a shared log
    (``O_APPEND``: lines of different processes never interleave), and can be slow, to widen races."""

    def __init__(self, files, log, delay: float = 0.0, hang_marker: str | None = None):
        self.files = list(files)
        self.log, self.delay, self.hang_marker = log, float(delay), hang_marker

    def file_size(self, fid: int) -> int:
        return os.path.getsize(self.files[fid])

    def read_ranges(self, fid, offset, size, *, gap=0):
        fid, offset, size = (np.asarray(x, np.int64).reshape(-1) for x in (fid, offset, size))
        fd = os.open(self.log, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
        try:
            for f, o, n in zip(fid.tolist(), offset.tolist(), size.tolist()):
                os.write(fd, f"{os.getpid()} {f} {o} {n}\n".encode())
        finally:
            os.close(fd)
        if self.hang_marker:  # tell the test this process is inside a download, then never finish it
            open(self.hang_marker, "w").close()
            time.sleep(600)
        if self.delay:
            time.sleep(self.delay)
        out = np.empty(int(size.sum()), np.uint8)
        start = np.concatenate(([0], np.cumsum(size)[:-1])).astype(np.int64)
        for f, o, n, s in zip(fid.tolist(), offset.tolist(), size.tolist(), start.tolist()):
            with open(self.files[f], "rb") as fh:
                fh.seek(o)
                out[s : s + n] = np.frombuffer(fh.read(n), np.uint8)
        return out, start

    def read_into(self, fid, offset, size, buf, dst):
        """Like ``LocalSource.read_into``: the caller's buffer, so concurrent downloads do not serialize."""
        data, start = self.read_ranges(fid, offset, size)
        for s, n, d in zip(
            np.asarray(start).tolist(), np.asarray(size).reshape(-1).tolist(), np.asarray(dst).tolist()
        ):
            buf[d : d + n] = data[s : s + n]

    def stats(self):
        return None


def read_log(path) -> list[tuple[int, int, int, int]]:
    with open(path) as f:
        return [tuple(int(x) for x in line.split()) for line in f if line.strip()]


def every_block(files, block_size):
    """Ranges that touch each block of each file exactly once (one byte per block), as (fid, offset, size)."""
    fid, off = [], []
    for i, f in enumerate(files):
        for b in range(-(-os.path.getsize(f) // block_size)):
            fid.append(i)
            off.append(b * block_size)
    return np.array(fid, np.int64), np.array(off, np.int64), np.ones(len(fid), np.int64)


def race_worker(files, cache_dir, log, seed, block_size, limit, delay, result_queue):
    """Read every block of every file (in this process's own order) through the shared cache; report the mismatches."""
    try:
        rng = np.random.default_rng(seed)
        source = CachedSource(
            LoggedFiles(files, log, delay), cache_dir, cache_limit=limit, block_size=block_size, touch_interval=0
        )
        fid, off, _ = every_block(files, block_size)
        bad = 0
        for round_ in range(3 if limit else 1):
            order = rng.permutation(len(fid))
            for lo in range(0, len(order), 7):
                pick = order[lo : lo + 7]
                size = np.minimum(
                    block_size // 2 + 1, np.array([os.path.getsize(files[f]) for f in fid[pick]]) - off[pick]
                )
                buf, start = source.read_ranges(fid[pick], off[pick], size)
                for k, p in enumerate(pick):
                    with open(files[fid[p]], "rb") as fh:
                        fh.seek(int(off[p]))
                        bad += fh.read(int(size[k])) != buf[start[k] : start[k] + size[k]].tobytes()
        result_queue.put((os.getpid(), bad, source.stats().fills))
    except BaseException as e:  # reported to the parent instead of hanging it
        result_queue.put((os.getpid(), repr(e), -1))


def killed_filler(files, cache_dir, log, block_size, die_at, ready_path):
    """Start filling a block and die by SIGKILL (``die_at='write'``: with a half-written ``.tmp`` on disk) or ``os._exit``
    (``'download'``: inside the upstream call, with the block's lock held)."""

    class Dying(CachedSource):
        def _write_tmp(self, fid, idx, data):
            tmp = os.path.join(self._file_dir(fid), f"{self._name(idx)}.{os.getpid()}.dead.tmp")
            with open(tmp, "wb") as f:
                f.write(data[: len(data) // 2])
                f.flush()
            open(ready_path, "w").close()
            os.kill(os.getpid(), signal.SIGKILL)

    class DyingUpstream(LoggedFiles):
        def read_ranges(self, fid, offset, size, *, gap=0):
            open(ready_path, "w").close()
            os._exit(9)

    upstream = (DyingUpstream if die_at == "download" else LoggedFiles)(files, log)
    source = Dying(upstream, cache_dir, cache_limit=1 << 30, block_size=block_size, rebuild=False)
    source.read_ranges([0], [0], [1])


def hold_download(files, cache_dir, log, block_size, hang_marker):
    """Claim block 0 of file 0 and hang inside its download until killed."""
    source = CachedSource(
        LoggedFiles(files, log, hang_marker=hang_marker), cache_dir, cache_limit=1 << 30, block_size=block_size
    )
    source.read_ranges([0], [0], [1])


def read_batches(source, fid, off, size):
    """Read ranges through a (pickled) source in a worker process; return the bytes."""
    buf, start = source.read_ranges(fid, off, size)
    return [buf[s : s + n].tobytes() for s, n in zip(start.tolist(), np.asarray(size).tolist())]
