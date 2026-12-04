"""Check an installed stable-datasets wheel's prebuilt C helpers, without its dependencies or a compiler:
all three (``pread_many``, ``jpeg_restart``, ``volume_gather``) load as the wheel's own copies, and the re-coder
(libjpeg-turbo linked in) re-codes a JPEG losslessly with a restart marker after every MCU.

    pip install --no-deps dist/stable_datasets-*.whl numpy pillow && python .github/scripts/wheel_smoke.py
"""

import ctypes
import importlib.util
import io
import os
import sys
import types

import numpy as np
from PIL import Image


pkg = importlib.util.find_spec("stable_datasets").submodule_search_locations[0]  # without importing the package
# _native imports its sibling fallbacks relatively, so load it under its real name with the two packages stubbed
# (importing stable_datasets itself would need the dependencies this check runs without).
for stub, path in (("stable_datasets", pkg), ("stable_datasets.core", os.path.join(pkg, "core"))):
    sys.modules[stub] = types.ModuleType(stub)
    sys.modules[stub].__path__ = [path]
spec = importlib.util.spec_from_file_location("stable_datasets.core._native", os.path.join(pkg, "core", "_native.py"))
native = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = native
spec.loader.exec_module(native)

for package, name in (("storage/sources", "pread_many"), ("codecs", "jpeg_restart"), ("codecs", "volume_gather")):
    pkg_dir = os.path.join(pkg, *package.split("/"))
    src = os.path.join(pkg_dir, "csrc", f"{name}.c")
    lib = native.prebuilt(name, src, prebuilt_dir=pkg_dir)
    assert lib is not None, f"the wheel's _{name}.so is missing, or was built from other source"
    print(f"{name}: prebuilt, key {native.source_key(src)}")

codecs_dir = os.path.join(pkg, "codecs")
lib = native.prebuilt("jpeg_restart", os.path.join(codecs_dir, "csrc", "jpeg_restart.c"), prebuilt_dir=codecs_dir)
rng = np.random.default_rng(0)
img = (rng.random((48, 64, 3)) * 255).astype(np.uint8)
b = io.BytesIO()
Image.fromarray(img).save(b, "JPEG", quality=90)
src = np.frombuffer(b.getvalue(), np.uint8)
off = np.array([0, len(src)], np.int64)
for fn, extra in (("fast_restart_many", ()), ("restart_many", (ctypes.c_int32(1),))):
    out, out_off, status = np.empty(4 * len(src) + 4096, np.uint8), np.zeros(2, np.int64), np.zeros(1, np.int32)
    if fn == "fast_restart_many":
        lib.fast_init()
    f = getattr(lib, fn)
    f.restype = ctypes.c_int64
    n = f(
        ctypes.c_void_p(src.ctypes.data),
        ctypes.c_void_p(off.ctypes.data),
        ctypes.c_int64(1),
        *extra,
        ctypes.c_void_p(out.ctypes.data),
        ctypes.c_int64(len(out)),
        ctypes.c_void_p(out_off.ctypes.data),
        ctypes.c_void_p(status.ctypes.data),
    )
    assert n > 0 and status[0] == 0, (fn, n, status)
    dst = out[:n].tobytes()
    assert b"\xff\xdd\x00\x04\x00\x01" in dst, f"{fn}: no restart interval of one MCU"
    same = np.array_equal(np.asarray(Image.open(io.BytesIO(dst))), np.asarray(Image.open(io.BytesIO(src.tobytes()))))
    assert same, f"{fn}: re-coding changed the pixels"
    print(f"{fn}: {len(src)} -> {n} bytes, pixels unchanged")
print(f"OK {sys.platform}")
