"""``_native.load``: compile into the cache, fall back to a writable temp cache, and fail loudly only when the build does."""

import ctypes
import shutil
import warnings

import pytest

from stable_datasets import PerformanceWarning
from stable_datasets.core import _native


pytestmark = pytest.mark.skipif(shutil.which("cc") is None, reason="needs a C compiler")

SOURCE = "int sds_test_answer(void) { return 42; }\n"


@pytest.fixture
def source(tmp_path):
    path = tmp_path / "csrc" / "sds_test_answer.c"
    path.parent.mkdir()
    path.write_text(SOURCE)
    return str(path)


def _call(lib):
    lib.sds_test_answer.restype = ctypes.c_int
    return lib.sds_test_answer()


@pytest.fixture
def temp_root(tmp_path, monkeypatch):
    root = tmp_path / "tmp-root"
    root.mkdir()
    monkeypatch.setattr("tempfile.gettempdir", lambda: str(root))
    return root


def test_compiles_into_the_configured_cache(tmp_path, monkeypatch, source, temp_root):
    cache = tmp_path / "home-cache"
    monkeypatch.setenv("SDS_NATIVE_CACHE", str(cache))
    assert _call(_native.load(source)) == 42
    assert list(cache.glob("sds_test_answer-*.so")) and not list(temp_root.rglob("*.so"))


def test_unwritable_cache_falls_back_to_the_temp_dir_without_warning(tmp_path, monkeypatch, source, temp_root):
    blocker = tmp_path / "not-a-dir"
    blocker.write_text("x")
    monkeypatch.setenv("SDS_NATIVE_CACHE", str(blocker / "cache"))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert _call(_native.load(source)) == 42
    assert list(temp_root.rglob("sds_test_answer-*.so"))


def test_read_only_cache_falls_back_to_the_temp_dir(tmp_path, monkeypatch, source, temp_root):
    import os

    if hasattr(os, "geteuid") and os.geteuid() == 0:
        pytest.skip("root ignores directory permissions")
    cache = tmp_path / "ro"
    cache.mkdir()
    cache.chmod(0o500)
    monkeypatch.setenv("SDS_NATIVE_CACHE", str(cache / "sub"))
    try:
        assert _call(_native.load(source)) == 42
    finally:
        cache.chmod(0o700)
    assert list(temp_root.rglob("sds_test_answer-*.so"))


def test_an_existing_build_in_the_cache_is_reused(tmp_path, monkeypatch, source, temp_root):
    cache = tmp_path / "home-cache"
    monkeypatch.setenv("SDS_NATIVE_CACHE", str(cache))
    _native.load(source)
    (built,) = cache.glob("sds_test_answer-*.so")
    stamp = built.stat().st_mtime_ns
    assert _call(_native.load(source)) == 42 and built.stat().st_mtime_ns == stamp


def test_a_compile_error_raises_and_does_not_retry_in_the_temp_dir(tmp_path, monkeypatch, temp_root):
    bad = tmp_path / "csrc" / "sds_test_bad.c"
    bad.parent.mkdir()
    bad.write_text("this is not C\n")
    monkeypatch.setenv("SDS_NATIVE_CACHE", str(tmp_path / "home-cache"))
    with pytest.raises(OSError, match="building sds_test_bad failed"):
        _native.load(str(bad))
    assert not list(temp_root.rglob("*"))


def test_fallback_warns_once_per_what():
    with pytest.warns(PerformanceWarning, match="test-what"):
        _native.fallback("test-what", OSError("boom"))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _native.fallback("test-what", OSError("boom"))


def test_cache_dirs_are_the_home_cache_then_a_per_user_temp_dir(monkeypatch, temp_root):
    monkeypatch.setenv("SDS_NATIVE_CACHE", "~/somewhere")
    home, tmp = _native.cache_dirs()
    assert home.endswith("somewhere") and tmp.startswith(str(temp_root)) and "stable-datasets-" in tmp
    monkeypatch.setenv("SDS_NATIVE_CACHE", tmp)
    assert _native.cache_dirs() == [tmp]
