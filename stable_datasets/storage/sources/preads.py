"""Many preads per call, from C, so a thread issues its share of a batch's reads without the GIL.

    reader = PreadMany(threads=16)
    reader(fds, src, dst, n, buf)   # buf[dst[i]:dst[i] + n[i]] = file fds[i] bytes src[i]:src[i] + n[i]

The C loop (csrc/pread_many.c) is compiled once (_native.py; needs a C compiler). Without one (a clean node with no
gcc), the same thread pool issues one ``os.preadv`` per range from Python: the GIL is released inside each syscall, so
reads still overlap, and the pool bounds the concurrency. It reads the same bytes, and warns once (PerformanceWarning).
"""

import ctypes
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor

import numpy as np


def _lib():
    from ...core import _native

    pkg_dir = os.path.dirname(os.path.abspath(__file__))
    lib = _native.load("pread_many.c", csrc_dir=os.path.join(pkg_dir, "csrc"), prebuilt_dir=pkg_dir)
    lib.pread_many.restype = ctypes.c_int64
    lib.pread_many.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int64, ctypes.c_void_p]
    return lib


def _pread_py(fd, src, dst, n, buf, a, b):
    """Reads ``a`` to ``b`` in Python: ``os.preadv`` straight into ``buf`` (no copy), looping over short reads."""
    mv = memoryview(buf)
    for i, f, p, d, size in zip(range(a, b), fd[a:b].tolist(), src[a:b].tolist(), dst[a:b].tolist(), n[a:b].tolist()):
        end = d + size
        while d < end:
            k = os.preadv(f, [mv[d:end]], p)
            if k <= 0:
                raise OSError(f"pread ended early at read {i}")
            d, p = d + k, p + k


class PreadMany:
    def __init__(self, threads=16):
        try:
            self.lib = _lib()
        except (OSError, subprocess.CalledProcessError) as e:
            from ...core._native import fallback

            fallback(
                "batched reads run on a Python os.pread thread pool (the GIL is held between reads) because the C "
                "helper could not be built",
                str(e).splitlines()[0],
                key="native:pread_many",
                fix="for the fast path install a C compiler (apt install build-essential; conda install -c "
                "conda-forge compilers), then run again",
            )
            self.lib = None
        self.pool = ThreadPoolExecutor(threads)
        self.threads = threads

    def __call__(self, fd, src, dst, n, buf):
        fd, src, dst, n = (np.ascontiguousarray(x, np.int64) for x in (fd, src, dst, n))
        parts = np.array_split(np.arange(len(fd)), min(self.threads, max(len(fd), 1)))

        def run(idx):
            if len(idx) == 0:
                return
            a, b = idx[0], idx[-1] + 1
            if self.lib is not None:
                r = self.lib.pread_many(
                    fd[a:].ctypes.data,
                    src[a:].ctypes.data,
                    dst[a:].ctypes.data,
                    n[a:].ctypes.data,
                    b - a,
                    buf.ctypes.data,
                )
                if r < 0:
                    raise OSError(f"pread failed or ended early at read {a - 1 - r}")
                return
            _pread_py(fd, src, dst, n, buf, a, b)

        list(self.pool.map(run, parts))
