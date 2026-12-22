"""Small C helpers (``csrc/*.c``), loaded with ctypes, which releases the GIL for every call so threads run in parallel.

A wheel ships them prebuilt (``_<name>.so`` next to their package, libjpeg-turbo linked in); otherwise, or if that copy
was built from another version of the source, they are compiled once into ``~/.cache/stable-datasets`` or, when that is
read-only, over quota or ``noexec``, into ``<tempdir>/stable-datasets-<uid>`` (needs a C compiler).

    lib = _native.load("pread_many.c", csrc_dir=..., prebuilt_dir=...)
    lib = _native.load("jpeg_restart.c", libs=["jpeg"], csrc_dir=..., prebuilt_dir=...)

``NATIVE_CFLAGS`` replaces ``-O2``, e.g. ``"-O1 -g -fsanitize=address"`` for the fuzz tests (a separate build in the
cache). Where they cannot be built (no C compiler or libjpeg headers), callers with a slower path that needs neither
(``pread_many``) use it and emit one ``PerformanceWarning`` per reason (``fallback()``); the others raise
:class:`HelperUnavailableError`, which says what to install.
"""

import ctypes
import hashlib
import os
import re
import subprocess
import tempfile

from .fallbacks import warn_once


class HelperUnavailableError(OSError):
    """A C helper with no slower equivalent could not be loaded: an environment problem, never a bad item."""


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
    cflags = os.environ.get("NATIVE_CFLAGS", "-O2").split()
    key = hashlib.sha1((src + " ".join(libs) + " ".join(cflags)).encode()).hexdigest()[:12]
    last = None
    for d in cache_dirs():
        try:
            return ctypes.CDLL(_build(name, path, libs, cflags, f"{d}/{name}-{key}.so"))
        except OSError as e:
            last = e
            if not _unusable_dir(e):
                raise
    raise last


def cache_dirs():
    """Where compiled helpers are cached, in order: ``SDS_NATIVE_CACHE`` (default ``~/.cache/stable-datasets``), then a
    per-user directory under the system temp dir for homes that are read-only, over quota or mounted ``noexec``."""
    home = os.path.expanduser(os.environ.get("SDS_NATIVE_CACHE", "~/.cache/stable-datasets"))
    uid = os.getuid() if hasattr(os, "getuid") else "user"
    tmp = os.path.join(tempfile.gettempdir(), f"stable-datasets-{uid}")
    return [home] if home == tmp else [home, tmp]


_UNUSABLE_DIR = re.compile(
    r"permission denied|read-only file system|no space left|quota exceeded|cannot (?:create|open output)|failed to map|"
    r"operation not permitted",
    re.IGNORECASE,
)


def _unusable_dir(err):
    """True when ``err`` says the cache directory (not the C source or compiler) is the problem."""
    return isinstance(err, (PermissionError, NotADirectoryError)) or bool(_UNUSABLE_DIR.search(str(err)))


def _first_error(stderr):
    lines = [x.strip() for x in (stderr or "").splitlines() if x.strip()]
    return next((x for x in lines if "error" in x.lower()), lines[0] if lines else "compiler failed")


def _build(name, path, libs, cflags, so):
    if not os.path.exists(so):
        os.makedirs(os.path.dirname(so), exist_ok=True)
        tmp = f"{so}.{os.getpid()}"
        try:
            subprocess.run(
                ["cc", *cflags, "-shared", "-fPIC", "-o", tmp, path] + _flags(libs),
                check=True,
                capture_output=True,
                text=True,
            )
        except FileNotFoundError:
            raise OSError(f"building {name} failed: no C compiler (cc) on PATH") from None
        except subprocess.CalledProcessError as e:
            if os.path.exists(tmp):
                os.unlink(tmp)
            raise OSError(f"building {name} failed: {_first_error(e.stderr)}\n{e.stderr}") from None
        os.replace(tmp, so)  # atomic: concurrent processes may build at once
    return so


HOW = (
    "for the fast path install a C compiler and libjpeg-turbo's headers (apt install build-essential "
    "libjpeg-turbo8-dev; brew install jpeg-turbo; conda install -c conda-forge compilers libjpeg-turbo), then run again"
)


def fallback(what, err, *, key=None, fix=HOW):
    """Warn once per process (``PerformanceWarning``) that ``what`` runs a slower path because a C helper could not be
    built (``err``); ``fix`` says what to install."""
    warn_once(key or what, f"{what} ({err})", fix=fix, stacklevel=3)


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
