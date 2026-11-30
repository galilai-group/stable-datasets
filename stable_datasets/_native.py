"""Small C helpers (``csrc/*.c``), loaded with ctypes, which releases the GIL for every call so threads run in parallel.

A wheel ships them prebuilt (``_<name>.so`` next to their package, libjpeg-turbo linked in); otherwise, or if that copy
was built from another version of the source, they are compiled once into ``~/.cache/stable-datasets`` (needs a C
compiler).

    lib = _native.load("pread_many.c", csrc_dir=..., prebuilt_dir=...)
    lib = _native.load("jpeg_restart.c", libs=["jpeg"], csrc_dir=..., prebuilt_dir=...)

``NATIVE_CFLAGS`` replaces ``-O2``, e.g. ``"-O1 -g -fsanitize=address"`` for the fuzz tests (a separate build in the
cache). Where they cannot be built, callers fall back to slower paths and warn once (``fallback()``).
"""

import ctypes
import hashlib
import os
import subprocess
import warnings


def _flags(libs):
    flags = []
    for prefix in ("/opt/homebrew", "/usr/local"):  # macOS package managers keep headers outside the default path
        if libs and os.path.exists(f"{prefix}/include"):
            flags += [f"-I{prefix}/include", f"-L{prefix}/lib"]
    return flags + [f"-l{lib}" for lib in libs]


def source_key(path):
    """What a build of the C file at ``path`` is known by (``setup.py`` stamps it into the wheel's copy)."""
    with open(path, "rb") as f:
        return hashlib.sha1(f.read()).hexdigest()[:12]


def prebuilt(name, path, *, prebuilt_dir=None):
    """The wheel's build of ``csrc/<name>.c``, if there is one and it was built from this source; else None."""
    base = prebuilt_dir or os.path.dirname(os.path.dirname(os.path.abspath(path)))
    so = os.path.join(base, f"_{name}.so")
    if not os.path.exists(so):
        return None
    try:
        lib = ctypes.CDLL(so)
        lib.sds_native_key.restype = ctypes.c_char_p
        return lib if lib.sds_native_key().decode() == source_key(path) else None
    except (OSError, AttributeError):
        return None


def load(source, libs=(), *, csrc_dir=None, prebuilt_dir=None):
    """The shared library built from ``source``: the wheel's prebuilt one, else compiled once into cache.

    ``NATIVE_CFLAGS`` always compiles a fresh cached copy.
    """
    if os.path.isabs(source):
        path = source
    elif csrc_dir is not None:
        path = os.path.join(csrc_dir, source)
    else:
        raise ValueError(f"Relative C source {source!r} requires csrc_dir")
    name = os.path.splitext(os.path.basename(path))[0]
    if not os.environ.get("NATIVE_CFLAGS"):
        lib = prebuilt(name, path, prebuilt_dir=prebuilt_dir)
        if lib is not None:
            return lib
    with open(path) as f:
        src = f.read()
    d = os.path.expanduser(os.environ.get("SDS_NATIVE_CACHE", "~/.cache/stable-datasets"))
    cflags = os.environ.get("NATIVE_CFLAGS", "-O2").split()
    key = hashlib.sha1((src + " ".join(libs) + " ".join(cflags)).encode()).hexdigest()[:12]
    so = f"{d}/{name}-{key}.so"
    if not os.path.exists(so):
        os.makedirs(d, exist_ok=True)
        tmp = f"{so}.{os.getpid()}"
        try:
            subprocess.run(
                ["cc", *cflags, "-shared", "-fPIC", "-o", tmp, path] + _flags(libs),
                check=True,
                capture_output=True,
                text=True,
            )
        except subprocess.CalledProcessError as e:
            raise OSError(f"building {name} failed:\n{e.stderr}") from None
        os.replace(tmp, so)  # atomic: concurrent processes may build at once
    return ctypes.CDLL(so)


HOW = (
    "for the fast path install a C compiler and libjpeg-turbo's headers (apt install build-essential "
    "libjpeg-turbo8-dev; brew install jpeg-turbo; conda install -c conda-forge compilers libjpeg-turbo), then run again"
)
_warned = set()


def fallback(what, err):
    """Warn once per process that ``what`` runs a slower path because a C helper could not be built (``err``)."""
    if what not in _warned:
        _warned.add(what)
        warnings.warn(f"stable_datasets: {what} ({err}); {HOW}", RuntimeWarning, stacklevel=3)


def usable_cpus():
    """CPUs this process may use: its affinity, capped by a cgroup CPU quota."""
    n = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()
    for read in (
        lambda: open("/sys/fs/cgroup/cpu.max").read().split(),  # cgroup v2
        lambda: [open(f"/sys/fs/cgroup/cpu/cpu.cfs_{k}_us").read().strip() for k in ("quota", "period")],
    ):
        try:
            quota, period = read()
        except (OSError, ValueError):
            continue
        if quota not in ("max", "-1"):
            n = min(n, max(1, int(quota) // int(period)))
        break
    return n
