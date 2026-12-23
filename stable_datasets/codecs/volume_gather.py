"""ctypes front of ``csrc/volume_gather.c``: one call fills the output boxes of one sample's array from its chunk grid.

    lib = native()                                  # None where the C helper cannot be built
    gather(lib, out, blob, cell_off, cell_len, spec, box_org, box_dst)

zstd chunks are decompressed by libzstd (loaded with ctypes) inside that call, each chunk once, into a per-thread arena
the next call reuses; without libzstd (or a C compiler) callers use the Python decoders instead.
"""

from __future__ import annotations

import ctypes
import ctypes.util
import os
import subprocess
import threading
from dataclasses import dataclass
from functools import lru_cache

import numpy as np


MODE_COPY, MODE_F32_NORM, MODE_LUT = 0, 1, 2
_NP = 25


@dataclass(frozen=True)
class GatherSpec:
    """The geometry of one array of one sample: its volume ``shape``, ``chunk`` and chunk ``grid``, ``channels``, source
    and destination element sizes, the box shape ``box`` (every box has it), the source voxel ``A`` of output coordinate
    0 and direction ``S`` (+1 / -1) per axis, the elements between a box's channels in the output, the ``mode`` and
    whether chunk bytes are ``zstd`` frames."""

    shape: tuple[int, int, int]
    chunk: tuple[int, int, int]
    channels: int
    item: int
    ditem: int
    box: tuple[int, int, int]
    A: tuple[int, int, int]
    S: tuple[int, int, int]
    cstride: int
    mode: int = MODE_COPY
    zstd: bool = False

    def params(self, boxes: int) -> np.ndarray:
        grid = tuple(-(-s // c) for s, c in zip(self.shape, self.chunk))
        p = np.zeros(_NP, np.int64)
        p[0:3], p[3:6], p[6:9] = self.shape, self.chunk, grid
        p[9], p[10], p[11], p[12] = self.channels, self.item, self.ditem, boxes
        p[13:16], p[16:19], p[19:22] = self.box, self.A, self.S
        p[22], p[23], p[24] = self.mode, int(self.zstd), self.cstride
        return p

    @property
    def grid(self) -> tuple[int, int, int]:
        return tuple(-(-s // c) for s, c in zip(self.shape, self.chunk))

    def arena_bytes(self, present: int) -> int:
        """Worst-case arena size for ``present`` decompressed chunks."""
        return present * self.channels * int(np.prod(self.chunk)) * self.item


@lru_cache(maxsize=1)
def native():
    """The loaded helper, or None (one ``PerformanceWarning``) where it cannot be built."""
    from ..core import _native

    here = os.path.dirname(os.path.abspath(__file__))
    try:
        lib = _native.load("volume_gather.c", csrc_dir=os.path.join(here, "csrc"), prebuilt_dir=here)
    except (OSError, subprocess.CalledProcessError) as e:
        _native.fallback(
            "volume crops decode and crop in Python (a C helper could not be built)",
            str(e).splitlines()[0],
            key="native:volume_gather",
            fix="install a C compiler (apt install build-essential; conda install -c conda-forge compilers), then run again",
        )
        return None
    lib.sds_vol_gather.restype = ctypes.c_int64
    lib.sds_vol_gather.argtypes = [
        ctypes.c_void_p,  # params
        ctypes.c_void_p,  # norm
        ctypes.c_void_p,  # blob
        ctypes.c_void_p,  # cell offsets
        ctypes.c_void_p,  # cell lengths
        ctypes.c_void_p,  # arena
        ctypes.c_int64,  # arena size
        ctypes.c_void_p,  # slot
        ctypes.c_void_p,  # zstd function
        ctypes.c_void_p,  # zstd context
        ctypes.c_void_p,  # box origins
        ctypes.c_void_p,  # box destinations
        ctypes.c_void_p,  # lut
        ctypes.c_void_p,  # out
    ]
    return lib


class _DCtx:
    """One libzstd decompression context, freed when its thread exits (the thread-local holding it is dropped)."""

    def __init__(self, lib):
        lib.ZSTD_freeDCtx.argtypes = [ctypes.c_void_p]
        lib.ZSTD_freeDCtx.restype = ctypes.c_size_t
        self.lib = lib
        self.ctx = lib.ZSTD_createDCtx()

    def __del__(self):
        try:
            self.lib.ZSTD_freeDCtx(ctypes.c_void_p(self.ctx))
        except Exception:
            pass


class _Zstd:
    """libzstd's one-shot decompress-with-context, and a decompression context per thread."""

    def __init__(self):
        self.lib = None
        for name in (ctypes.util.find_library("zstd"), "libzstd.so.1", "libzstd.dylib", "libzstd.so"):
            if not name:
                continue
            try:
                lib = ctypes.CDLL(name)
                lib.ZSTD_createDCtx.restype = ctypes.c_void_p
                lib.ZSTD_decompressDCtx.restype = ctypes.c_size_t
                self.fn = ctypes.cast(lib.ZSTD_decompressDCtx, ctypes.c_void_p).value
                self.lib = lib
                break
            except (OSError, AttributeError):
                continue
        self.local = threading.local()

    def context(self) -> int:
        holder = getattr(self.local, "holder", None)
        if holder is None:
            holder = self.local.holder = _DCtx(self.lib)
        return holder.ctx


_zstd = _Zstd()
_arena = threading.local()


def zstd_native() -> bool:
    return _zstd.lib is not None


def _arena_for(size: int) -> np.ndarray:
    a = getattr(_arena, "buf", None)
    if a is None or a.size < size:
        a = _arena.buf = np.empty(max(size, 1 << 20), np.uint8)
    return a


def gather(lib, out, blob: np.ndarray | int, off: np.ndarray, length: np.ndarray, spec: GatherSpec, box_org: np.ndarray,
           box_dst: np.ndarray, *, norm=(0.0, 1.0), lut: np.ndarray | None = None) -> int:  # fmt: skip
    """Fill ``out`` (a CPU tensor or array) with the boxes ``box_org`` ``(K, 3)`` (crop coordinates) written at element
    offsets ``box_dst`` ``(K,)``, from the chunks ``off`` / ``length`` (bytes in ``blob`` of every chunk of the grid, -1
    when absent; ``blob=0`` means ``off`` holds absolute addresses, e.g. of memory-mapped files). Returns how many distinct chunks it read (decompressed, when they are zstd frames)."""
    box_org = np.ascontiguousarray(box_org, np.int64)
    box_dst = np.ascontiguousarray(box_dst, np.int64)
    off = np.ascontiguousarray(off, np.int64)
    length = np.ascontiguousarray(length, np.int64)
    p = spec.params(len(box_dst))
    nrm = np.asarray(norm, np.float64)
    slot = np.full(len(off), -1, np.int64)
    zstd = spec.zstd
    blob_ptr = blob if isinstance(blob, int) else blob.ctypes.data
    arena = _arena_for(spec.arena_bytes(int((off >= 0).sum()))) if zstd else None
    out_ptr = out.ctypes.data if isinstance(out, np.ndarray) else out.data_ptr()
    err = lib.sds_vol_gather(
        p.ctypes.data,
        nrm.ctypes.data,
        blob_ptr,
        off.ctypes.data,
        length.ctypes.data,
        arena.ctypes.data if zstd else None,
        arena.size if zstd else 0,
        slot.ctypes.data,
        _zstd.fn if zstd else None,
        _zstd.context() if zstd else None,
        box_org.ctypes.data,
        box_dst.ctypes.data,
        None if lut is None else lut.ctypes.data,
        out_ptr,
    )
    if err < 0:
        raise RuntimeError(
            {
                -1: "libzstd could not decompress a volume chunk",
                -2: "volume chunk arena too small",
                -4: "a raw volume chunk is shorter than its decoded size",
            }.get(int(err), f"volume gather failed ({err})")
        )
    return int(err)


__all__ = [
    "MODE_COPY",
    "MODE_F32_NORM",
    "MODE_LUT",
    "GatherSpec",
    "gather",
    "native",
    "zstd_native",
]
