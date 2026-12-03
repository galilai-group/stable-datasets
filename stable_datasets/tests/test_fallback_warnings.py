"""``PerformanceWarning`` (H.2): every fallback warns once per reason with a fix, shows up in ``explain()``, and the
zero-compile CPU paths (``os.pread`` thread pool, Pillow JPEG encoding, numba re-coding) work on a node with no
compiler, no libjpeg headers and no ``jpegtran``."""

from __future__ import annotations

import io
import os
import threading
import time
import types
import warnings

import numpy as np
import pytest
import torch
from PIL import Image

import stable_datasets
from stable_datasets import PerformanceWarning, _native
from stable_datasets.codecs import ImagePrep, image_prep_stats, jpeg_restart, reset_image_prep_stats
from stable_datasets.codecs import volume as volume_codec
from stable_datasets.fallbacks import active_fallbacks, reset_fallbacks, warn_once
from stable_datasets.fast import registry, trailing, video_decode
from stable_datasets.fast.views import runners
from stable_datasets.loading import EpochSampler, PlanLoader, Planner
from stable_datasets.sources import LocalSource, preads
from stable_datasets.transforms import Compose, Normalize, RandomCrop


def messages(rec):
    return [str(w.message) for w in rec if issubclass(w.category, PerformanceWarning)]


@pytest.fixture
def no_compiler(monkeypatch, tmp_path):
    """Call it to turn this process into a clean SLURM node: no ``cc``, no ``jpegtran``, no prebuilt or cached helper."""

    def activate():
        empty = tmp_path / "empty-bin"
        empty.mkdir(exist_ok=True)
        cache = str(tmp_path / "native-cache")
        monkeypatch.setenv("PATH", str(empty))
        monkeypatch.setenv("SDS_NATIVE_CACHE", cache)
        monkeypatch.delenv("NATIVE_CFLAGS", raising=False)
        monkeypatch.setattr(_native, "prebuilt", lambda *a, **k: None)
        monkeypatch.setattr(_native, "cache_dirs", lambda: [cache])
        monkeypatch.setattr(jpeg_restart, "_restart_lib", None)
        monkeypatch.setattr(jpeg_restart, "_restart_err", None)

    return activate


def c_helpers_built() -> bool:
    try:
        jpeg_restart._restart()
        preads._lib()
    except OSError:
        return False
    return True


# ---- the helper -------------------------------------------------------------------------------------------------


def test_performance_warning_is_a_user_warning_exported_at_the_top_level():
    assert stable_datasets.PerformanceWarning is PerformanceWarning
    assert issubclass(PerformanceWarning, UserWarning) and not issubclass(PerformanceWarning, RuntimeWarning)
    assert issubclass(stable_datasets.transforms.CompileFallbackWarning, PerformanceWarning)


def test_warn_once_fires_once_per_key_with_the_fix():
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        assert warn_once("k1", "thing is slow", fix="pip install fast-thing") is True
        assert warn_once("k1", "thing is slow", fix="pip install fast-thing") is False
        assert warn_once("k2", "other thing is slow") is True
    text = messages(rec)
    assert len(text) == 2
    assert text[0] == "stable_datasets: thing is slow; pip install fast-thing"
    assert "other thing is slow" in text[1] and ";" not in text[1]


def test_reset_makes_every_reason_warn_again():
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        warn_once("k", "m")
        reset_fallbacks()
        assert active_fallbacks() == {}
        warn_once("k", "m")
    assert len(messages(rec)) == 2


def test_fallbacks_are_recorded_even_when_the_warning_is_filtered():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", PerformanceWarning)
        warn_once("quiet", "silenced but listed", fix="do x")
    assert active_fallbacks() == {"quiet": "stable_datasets: silenced but listed; do x"}


def test_warn_once_from_many_threads_warns_once():
    results, barrier = [], threading.Barrier(16)

    def run():
        barrier.wait()
        results.append(warn_once("racy", "m"))

    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        threads = [threading.Thread(target=run) for _ in range(16)]
        [t.start() for t in threads]
        [t.join() for t in threads]
    assert sum(results) == 1 and len(messages(rec)) == 1


def test_warning_points_at_the_caller():
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        warn_once("where", "m")
    assert rec[0].filename == __file__


# ---- no _native: the os.pread thread pool -------------------------------------------------------------------------


@pytest.fixture
def blobs(tmp_path):
    rng = np.random.default_rng(0)
    files, data = [], []
    for i, size in enumerate((50_000, 8_000, 120_000)):
        d = rng.integers(0, 256, size, dtype=np.uint8)
        (tmp_path / f"f{i}.bin").write_bytes(d.tobytes())
        files.append(str(tmp_path / f"f{i}.bin"))
        data.append(d)
    return files, data


def gather(buf, at, size):
    return np.concatenate([buf[a : a + n] for a, n in zip(at, size)])


def random_ranges(data, n, seed=1):
    rng = np.random.default_rng(seed)
    fid = rng.integers(0, len(data), n)
    size = np.array([rng.integers(1, min(4000, len(data[f]))) for f in fid])
    offset = np.array([rng.integers(0, len(data[f]) - s + 1) for f, s in zip(fid, size)])
    return fid, offset, size


def test_pread_fallback_matches_the_c_helper_byte_for_byte(blobs, no_compiler):
    files, data = blobs
    fid, offset, size = random_ranges(data, 200)
    want = np.concatenate([data[f][o : o + s] for f, o, s in zip(fid, offset, size)])
    c_buf = None
    if c_helpers_built():
        src_c = LocalSource(files, threads=4)
        c_buf = gather(*src_c.read_ranges(fid, offset, size), size)
        src_c.close()
        assert not active_fallbacks()
    no_compiler()
    src = LocalSource(files, threads=4)
    with pytest.warns(PerformanceWarning, match="os.pread thread pool") as rec:
        buf, at = src.read_ranges(fid, offset, size)
    assert src._preads.lib is None
    np.testing.assert_array_equal(gather(buf, at, size), want)
    if c_buf is not None:
        np.testing.assert_array_equal(gather(buf, at, size), c_buf)
    assert len(messages(rec)) == 1
    assert "install a C compiler" in messages(rec)[0] and "build-essential" in messages(rec)[0]
    src.close()


def test_cpu_canvas_decode_falls_back_to_numpy_with_a_warning(no_compiler):
    no_compiler()
    canvas = np.zeros((8, 8, 3), np.uint8)
    one = np.zeros(1, np.int64)
    with pytest.warns(PerformanceWarning, match="about 20x slower") as rec:
        assert not jpeg_restart.decode_mcus(np.zeros(4, np.uint8), np.zeros(4, np.uint8), one, one, one, canvas, 24, 3)
    assert "install a C compiler" in messages(rec)[0]
    assert "native:jpeg_restart:decode" in active_fallbacks()
    assert not canvas.any()


def test_pread_fallback_warns_once_per_process_not_per_source(blobs, no_compiler):
    files, data = blobs
    no_compiler()
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        for _ in range(3):
            src = LocalSource(files, threads=2)
            src.read_ranges([0], [0], [10])
            src.close()
    assert len(messages(rec)) == 1
    assert list(active_fallbacks()) == ["native:pread_many"]


def test_pread_fallback_releases_the_gil_and_bounds_its_threads(blobs, no_compiler, monkeypatch):
    files, data = blobs
    no_compiler()
    real, seen = os.preadv, set()

    def slow(fd, bufs, offset):
        seen.add(threading.get_ident())
        time.sleep(0.02)
        return real(fd, bufs, offset)

    monkeypatch.setattr(os, "preadv", slow)
    fid, offset, size = random_ranges(data, 32)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", PerformanceWarning)
        src = LocalSource(files, threads=8)
        t0 = time.perf_counter()
        buf, at = src.read_ranges(fid, offset, size, gap=-1)
        elapsed = time.perf_counter() - t0
    want = np.concatenate([data[f][o : o + s] for f, o, s in zip(fid, offset, size)])
    np.testing.assert_array_equal(gather(buf, at, size), want)
    assert elapsed < 0.4, f"32 reads of 20 ms on 8 threads took {elapsed:.2f}s: they ran one after another"
    assert 2 <= len(seen) <= 8
    src.close()


def test_pread_fallback_handles_short_reads_and_short_files(blobs, no_compiler, monkeypatch):
    files, data = blobs
    no_compiler()
    real = os.preadv

    def dribble(fd, bufs, offset):
        return real(fd, [memoryview(bufs[0])[:7]], offset)

    monkeypatch.setattr(os, "preadv", dribble)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", PerformanceWarning)
        src = LocalSource(files, threads=3)
        buf, at = src.read_ranges([2, 2], [100, 5000], [300, 41])
        np.testing.assert_array_equal(
            gather(buf, at, [300, 41]), np.concatenate([data[2][100:400], data[2][5000:5041]])
        )
        with pytest.raises(OSError, match="ended early"):
            src.read_ranges([1], [7_990], [100])
        src.close()


def test_pread_fallback_is_correct_under_concurrent_callers(blobs, no_compiler):
    files, data = blobs
    no_compiler()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", PerformanceWarning)
        reader = preads.PreadMany(threads=4)
    fds = np.array([os.open(f, os.O_RDONLY) for f in files], np.int64)
    errors = []

    def worker(seed):
        try:
            for r in range(10):
                fid, offset, size = random_ranges(data, 40, seed=seed * 100 + r)
                dst = np.concatenate(([0], np.cumsum(size)))[:-1]
                buf = np.zeros(int(size.sum()), np.uint8)
                reader(fds[fid], offset, dst, size, buf)
                want = np.concatenate([data[f][o : o + s] for f, o, s in zip(fid, offset, size)])
                np.testing.assert_array_equal(buf, want)
        except BaseException as e:  # noqa: BLE001 - reported on the main thread
            errors.append(e)

    threads = [threading.Thread(target=worker, args=(s,)) for s in range(6)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    [os.close(int(fd)) for fd in fds]
    assert not errors, errors[0]


# ---- no libjpeg / no gcc: the zero-compile JPEG paths -------------------------------------------------------------


def photo(seed, h=48, w=64):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:h, :w]
    base = np.stack([xx * 255 // w, yy * 255 // h, (xx + yy) * 255 // (h + w)], -1)
    return np.clip(base + rng.normal(0, 6, (h, w, 3)), 0, 255).astype(np.uint8)


def jpeg_bytes(a, **kw):
    b = io.BytesIO()
    Image.fromarray(a).save(b, "JPEG", **kw)
    return b.getvalue()


def restart_interval(data):
    at = data.find(b"\xff\xdd")
    return int.from_bytes(data[at + 4 : at + 6], "big") if 0 <= at < data.find(b"\xff\xda") else 0


@pytest.mark.parametrize("interval", [1, 3])
def test_encode_without_a_compiler_is_bit_identical_to_the_c_encoder(no_compiler, interval):
    rgb = np.stack([photo(i) for i in range(3)])
    reference = jpeg_restart.encode(rgb, 88, interval) if c_helpers_built() else None
    no_compiler()
    with pytest.warns(PerformanceWarning, match="Pillow") as rec:
        out, off = jpeg_restart.encode(rgb, 88, interval)
    assert len(messages(rec)) == 1
    assert "install a C compiler" in messages(rec)[0] and "libjpeg-turbo8-dev" in messages(rec)[0]
    assert len(off) == 4
    for i in range(3):
        frame = out[off[i] : off[i + 1]].tobytes()
        assert restart_interval(frame) == interval
        assert np.asarray(Image.open(io.BytesIO(frame))).shape == rgb[i].shape
        assert np.abs(np.asarray(Image.open(io.BytesIO(frame))).astype(int) - rgb[i]).mean() < 8
    if reference is not None:
        np.testing.assert_array_equal(out, reference[0])
        np.testing.assert_array_equal(off, reference[1])


def test_encode_warns_once_per_process(no_compiler):
    no_compiler()
    rgb = photo(0)[None]
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        for _ in range(3):
            jpeg_restart.encode(rgb)
    assert len(messages(rec)) == 1


def test_encode_with_a_pillow_that_ignores_restart_blocks_uses_simplejpeg(no_compiler, monkeypatch):
    pytest.importorskip("simplejpeg")
    no_compiler()
    monkeypatch.setattr(jpeg_restart, "_pillow_restart", lambda *a: None)
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        out, off = jpeg_restart.encode(photo(1)[None], 90)
    frame = out[off[0] : off[1]].tobytes()
    assert restart_interval(frame) == 1
    assert np.asarray(Image.open(io.BytesIO(frame))).shape == (48, 64, 3)
    assert {"native:jpeg_restart:encode", "native:jpeg_restart:recode"} <= set(active_fallbacks())
    assert all("numba" in m or "Pillow" in m or "jpegtran" in m for m in messages(rec))


def test_recode_without_a_compiler_uses_numba_and_stays_lossless(no_compiler):
    pytest.importorskip("numba")
    data = jpeg_bytes(photo(2), quality=85)
    buf, off = np.frombuffer(data, np.uint8), np.array([0, len(data)], np.int64)
    reference = jpeg_restart.to_restart(buf, off) if c_helpers_built() else None
    no_compiler()
    with pytest.warns(PerformanceWarning, match="numba") as rec:
        out, out_off, status = jpeg_restart.to_restart(buf, off)
    assert status.tolist() == [0] and len(messages(rec)) == 1
    frame = out[: out_off[1]].tobytes()
    assert restart_interval(frame) == 1
    np.testing.assert_array_equal(np.asarray(Image.open(io.BytesIO(frame))), np.asarray(Image.open(io.BytesIO(data))))
    if reference is not None:
        np.testing.assert_array_equal(out, reference[0])


def test_recode_with_neither_a_compiler_nor_jpegtran_says_what_to_install(no_compiler, monkeypatch):
    pytest.importorskip("numba")
    progressive = jpeg_bytes(photo(3), quality=80, progressive=True)
    buf, off = np.frombuffer(progressive, np.uint8), np.array([0, len(progressive)], np.int64)
    no_compiler()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", PerformanceWarning)
        with pytest.raises(OSError, match="jpegtran") as err:
            jpeg_restart.to_restart(buf, off)
    assert "apt install libjpeg-turbo-progs" in str(err.value)
    monkeypatch.setattr(jpeg_restart, "numba", None)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", PerformanceWarning)
        with pytest.raises(OSError, match="pip install numba"):
            jpeg_restart.to_restart(buf, off)


def test_image_prep_recodes_baseline_and_decodes_progressive_without_a_compiler(no_compiler):
    pytest.importorskip("numba")
    baseline = jpeg_bytes(photo(4), quality=90)
    progressive = jpeg_bytes(photo(5), quality=90, progressive=True)
    no_compiler()
    reset_image_prep_stats()
    prep = ImagePrep()
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        out_b = prep(baseline)
        out_p = prep(progressive)
        prep(progressive)
    assert restart_interval(out_b) == 1 and restart_interval(out_p) == 1
    np.testing.assert_array_equal(
        np.asarray(Image.open(io.BytesIO(out_b))), np.asarray(Image.open(io.BytesIO(baseline)))
    )
    assert np.asarray(Image.open(io.BytesIO(out_p))).shape == (48, 64, 3)
    keys = set(active_fallbacks())
    assert {"native:jpeg_restart:recode", "native:jpeg_restart:encode"} <= keys
    # the header pass sends a progressive frame straight to the decode path, so no lossless re-code is attempted
    assert "imageprep:lossy-recode" not in keys and not [m for m in messages(rec) if "lossy" in m]
    assert image_prep_stats() == {"passthrough": 0, "recode": 1, "decoded": 2}


def test_image_prep_resizes_and_encodes_without_a_compiler(no_compiler):
    no_compiler()
    prep = ImagePrep(max_side=32, quality=80, restart_interval=2)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", PerformanceWarning)
        out = prep(photo(6, 96, 128))
    img = Image.open(io.BytesIO(out))
    assert img.size == (32, 24) and restart_interval(out) == 2
    img.load()


# ---- GPU / codec accelerator fallbacks ----------------------------------------------------------------------------


def test_unavailable_fast_entry_warns_once_with_the_reason():
    entry = registry.register_fast(
        "decode",
        "test-codec",
        ("sig",),
        "cuda",
        name="test.gpu_decode",
        fn=lambda *a, **k: None,
        available=lambda: False,
    )
    try:
        with pytest.warns(PerformanceWarning, match=r"test\.gpu_decode") as rec:
            sel = registry.select_fast("decode", "test-codec", "sig", "cuda")
        assert not sel.matched and "unavailable" in sel.fallback_reason
        assert len(messages(rec)) == 1
        assert "CUDA" in messages(rec)[0] or "Triton" in messages(rec)[0]
        with warnings.catch_warnings():
            warnings.simplefilter("error", PerformanceWarning)
            registry.select_fast("decode", "test-codec", "sig", "cuda")
        assert "fast:test.gpu_decode" in active_fallbacks()
    finally:
        registry.unregister_fast(entry.stage, entry.codec, entry.signature, entry.device)


@pytest.mark.skipif(torch.cuda.is_available(), reason="needs a host without CUDA")
def test_a_cuda_loader_selection_on_a_cpu_host_warns_for_each_builtin_gpu_path_once():
    cuda = registry.list_fast(device="cuda")
    assert cuda
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        for _ in range(2):
            for e in cuda:
                registry.select_fast(e.stage, e.codec, e.signature, "cuda")
    names = {e.name for e in cuda if e.available is not None}
    assert len(messages(rec)) == len(names)
    assert all("no CUDA device" in m and "GPU node" in m for m in messages(rec))


def test_missing_triton_warns_once_for_cuda_view_tensors(monkeypatch):
    monkeypatch.setattr(runners, "triton", None)
    on_gpu, on_cpu = types.SimpleNamespace(is_cuda=True), types.SimpleNamespace(is_cuda=False)
    with warnings.catch_warnings():
        warnings.simplefilter("error", PerformanceWarning)
        assert runners._triton_on(on_cpu) is False
    with pytest.warns(PerformanceWarning, match="Triton is not installed") as rec:
        assert runners._triton_on(on_gpu) is False
        assert runners._triton_on(on_gpu) is False
    assert len(messages(rec)) == 1 and "pip install triton" in messages(rec)[0]


def test_missing_pyav_warns_once_and_uses_the_reference_decoder(monkeypatch):
    monkeypatch.setattr(video_decode, "_have_av", lambda: False)
    monkeypatch.setattr(video_decode, "_clips", lambda *a: [])
    monkeypatch.setattr(video_decode, "_canvas_shape", lambda *a: (0, 1, 1, 1))
    monkeypatch.setattr(video_decode, "_canvas_of", lambda plan, planner, canvas: canvas)
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        for _ in range(3):
            video_decode.fast_decode_h264_cpu(None, None, None, None)
    assert len(messages(rec)) == 1
    assert "PyAV" in messages(rec)[0] and "pip install av" in messages(rec)[0]


def test_gpu_h264_batch_the_triton_decoder_cannot_take_warns_once_per_reason(monkeypatch):
    from stable_datasets.fast import gpu_h264

    def refuse(clips):
        raise ValueError("videos of several coded sizes")

    monkeypatch.setattr(gpu_h264, "prepare_samples", refuse)
    monkeypatch.setattr(video_decode, "_clips", lambda *a: [])
    monkeypatch.setattr(video_decode, "_canvas_shape", lambda *a: (0, 1, 1, 1))
    monkeypatch.setattr(video_decode, "fast_decode_h264_cpu", lambda *a, **k: "cpu canvas")
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        for _ in range(3):
            assert video_decode.fast_decode_h264_cuda(None, None, None, None) == "cpu canvas"
    assert len(messages(rec)) == 1
    assert "several coded sizes" in messages(rec)[0] and "decoding it on the CPU" in messages(rec)[0]


def test_nvcomp_decompression_falls_back_to_the_cpu_with_one_warning(monkeypatch):
    monkeypatch.setattr(volume_codec, "nvcomp_available", lambda: False)
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        for _ in range(3):
            assert volume_codec._gpu_decompress([b"x"], "zstd") is None
    assert len(messages(rec)) == 1 and "nvidia-nvcomp" in messages(rec)[0]


def test_compile_fallback_is_a_deduplicated_performance_warning():
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        trailing._warn_fallback("compile_custom_ops: torch compile of 'f' failed (boom); running it eagerly")
        trailing._warn_fallback("compile_custom_ops: torch compile of 'f' failed (boom); running it eagerly")
        trailing._warn_fallback("compile_custom_ops: torch compile of 'g' failed (boom); running it eagerly")
    assert [issubclass(w.category, stable_datasets.transforms.CompileFallbackWarning) for w in rec] == [True, True]
    assert len(messages(rec)) == 2


def test_c_helper_fallback_helper_is_deduplicated_and_uses_performance_warning():
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        _native.fallback("what runs slower", OSError("boom"))
        _native.fallback("what runs slower", OSError("boom"))
    assert len(messages(rec)) == 1 and "boom" in messages(rec)[0] and "libjpeg-turbo8-dev" in messages(rec)[0]


# ---- explain() ----------------------------------------------------------------------------------------------------


def make_loader(records):
    from stable_datasets.codecs import RestartJpeg

    chain = Compose(RandomCrop(16), Normalize())
    planner = Planner(RestartJpeg(), records, chain, sampler=EpochSampler(len(records), shuffle=False), gap=16)
    return PlanLoader(planner, LocalSource(records.files), batch_size=len(records), seed=1)


@pytest.fixture
def records(tmp_path):
    pytest.importorskip("numba")
    from stable_datasets.tests.fast.test_fast_equivalence import build_heterogeneous_jpeg_store

    return build_heterogeneous_jpeg_store(tmp_path)[0]


def test_explain_lists_the_fallbacks_active_in_one_place(records, no_compiler):
    loader = make_loader(records)
    assert "fallbacks" not in str(loader.explain()) and loader.explain().fallbacks == ()
    no_compiler()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", PerformanceWarning)
        warn_once(
            "fast:demo.gpu_view",
            "FAST path 'demo.gpu_view' is unavailable (Triton is not installed)",
            fix="pip install triton",
        )
        report = loader.explain(analyze=True)
    assert [k for k, _ in report.fallbacks] == [
        "fast:demo.gpu_view",
        "native:pread_many",
        "native:jpeg_restart:decode",
    ]
    text = str(report)
    assert "fallbacks (3): slower paths active in this process (PerformanceWarning)" in text
    assert "- [fast:demo.gpu_view] FAST path 'demo.gpu_view' is unavailable" in text
    assert "- [native:pread_many] batched reads run on a Python os.pread thread pool" in text
    assert "- [native:jpeg_restart:decode] decoding restart-coded JPEGs on the CPU runs in numpy" in text
    assert "install a C compiler" in text
    assert "stable_datasets: " not in text
    assert report.analyze is not None and report.analyze.pread_calls > 0


def test_loader_batches_are_identical_with_the_pread_fallback(records, no_compiler):
    if not c_helpers_built():
        pytest.skip("needs the C helpers as the reference")
    want = next(iter(make_loader(records)))
    no_compiler()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", PerformanceWarning)
        got = next(iter(make_loader(records)))
    assert "native:pread_many" in active_fallbacks()
    assert set(got) == set(want)
    for k in want:
        if isinstance(want[k], torch.Tensor):
            torch.testing.assert_close(got[k], want[k], rtol=0, atol=0)
