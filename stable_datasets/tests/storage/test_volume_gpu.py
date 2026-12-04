"""The GPU volume path: one Triton chunk-table gather per array (``fused_batch_gpu``) equals the reference chain.

The kernel runs here on CPU tensors through Triton's interpreter (``TRITON_INTERPRET=1``), so the whole suite checks
its index math, flips, cubelet gather and fused ``Normalize`` without a GPU; nvcomp is replaced by a CPU stand-in with
the same call shape. The ``gpu``-marked tests run the same checks on a real device, and assert that a batch is gathered
without a single host synchronisation."""

# ruff: noqa: E402  (the imports follow the importorskip checks)

from __future__ import annotations

import sys
import types

import numpy as np
import pytest


torch = pytest.importorskip("torch")
pytest.importorskip("triton")
zstandard = pytest.importorskip("zstandard")
lz4_frame = pytest.importorskip("lz4.frame")

import stable_datasets.codecs.volume as volume_codec
import stable_datasets.loading.engine as engine
import stable_datasets.transforms as T
from stable_datasets.tests.storage.test_volume_fused import (
    CROP,
    assert_same,
    batches,
    dense_pipeline,
    make,
    sparse_pipeline,
)
from stable_datasets.transforms.kernels import volume as fast_volume
from stable_datasets.transforms.kernels import volume_triton
from stable_datasets.transforms.kernels.volume_triton import triton_usable


needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")

CASES = [
    ("float32", "none", 8),
    ("float32", "zstd", 8),
    ("float32", "zstd", (8, 8, 4)),
    ("float16", "none", (4, 8, 8)),
    ("float16", "zstd", 8),
    ("int16", "none", 8),
    ("uint8", "zstd", 16),
    ("int8", "none", 8),
]


class _FakeArray:
    def __init__(self, t):
        self.t = t


class _FakeBatch:
    """nvcomp 6.x ``BatchArray``."""

    def __init__(self, arrays):
        self.arrays = list(arrays)

    def __len__(self):
        return len(self.arrays)

    def __getitem__(self, i):
        return self.arrays[i]


def fake_nvcomp(version: int, *, alignment: int = 1):
    """``nvidia.nvcomp`` on the CPU with the call shape of nvcomp 5.x (lists of ``Array``) or 6.x (``BatchArray``), and
    their default ``NVCOMP_NATIVE`` bitstream kind that refuses plain zstd frames."""
    mod = types.ModuleType("nvidia.nvcomp")
    mod.BitstreamKind = types.SimpleNamespace(NVCOMP_NATIVE="native", RAW="raw", WITH_UNCOMPRESSED_SIZE="sized")
    mod.calls = calls = []

    def tensor(x):
        return x.t if isinstance(x, _FakeArray) else x

    class Codec:
        def __init__(self, algorithm="", bitstream_kind="native", cuda_stream=None, **_):
            self.algorithm, self.kind = algorithm, bitstream_kind
            calls.append(("codec", algorithm, bitstream_kind, cuda_stream))

        def get_required_decompression_alignment(self):
            return alignment

        def decode(self, srcs, out=None):
            if version >= 6 and not isinstance(srcs, _FakeBatch):
                raise TypeError(
                    "decode(): incompatible function arguments. The following argument types are supported: srcs: BatchArray"
                )
            if version < 6 and not isinstance(srcs, list):
                raise TypeError("decode(): incompatible function arguments")
            if self.kind != "raw":
                raise RuntimeError("The passed data was not compressed with NVCOMP_NATIVE bitstream kind (code 10)")
            assert self.algorithm == "Zstd"
            srcs = [tensor(x) for x in (srcs.arrays if version >= 6 else srcs)]
            for t in srcs:
                assert t.storage_offset() % alignment == 0, "chunks must start on the codec's alignment"
            dec = [
                torch.frombuffer(
                    bytearray(zstandard.ZstdDecompressor().decompress(t.numpy().tobytes())), dtype=torch.uint8
                )
                for t in srcs
            ]
            calls.append(("decode", len(srcs), out is not None))
            if out is None:
                return _FakeBatch(dec) if version >= 6 else dec
            dsts = [tensor(x) for x in (out.arrays if version >= 6 else out)]
            for d, t in zip(dsts, dec):
                assert d.numel() >= t.numel(), "output slot too small"
                d[: t.numel()] = t
            return out

    mod.Codec = Codec
    mod.as_array = lambda t, cuda_stream=0: _FakeArray(t)
    if version >= 6:
        mod.BatchArray = _FakeBatch

        def as_arrays(*args, cuda_stream=0):
            if len(args) == 3:
                buf, offsets, sizes = args
                return _FakeBatch(_FakeArray(buf[o : o + n]) for o, n in zip(offsets, sizes))
            return _FakeBatch(_FakeArray(t) for t in args[0])

    else:

        def as_arrays(sources, cuda_stream=0):
            return [_FakeArray(t) for t in sources]

    mod.as_arrays = as_arrays
    return mod


def install_nvcomp(monkeypatch, module):
    pkg = types.ModuleType("nvidia")
    pkg.nvcomp = module
    monkeypatch.setitem(sys.modules, "nvidia", pkg)
    monkeypatch.setitem(sys.modules, "nvidia.nvcomp", module)
    monkeypatch.setattr(volume_codec, "nvcomp_available", lambda: True)
    volume_codec._codecs.clear()


@pytest.fixture
def interpreted(monkeypatch):
    """Route the loader's fused step to the Triton gather on the (interpreted) CPU, with a CPU nvcomp stand-in."""
    monkeypatch.setenv("TRITON_INTERPRET", "1")
    install_nvcomp(monkeypatch, fake_nvcomp(6))
    calls = []

    def route(plan, planner, buf, piece_start, view_plan, params):
        out = fast_volume.fused_batch_gpu(plan, planner, buf, piece_start, view_plan, params, "cpu")
        calls.append(out is not None)
        return out

    monkeypatch.setattr(engine, "fused_batch", route)
    volume_triton._kernel.cache_clear()
    yield calls
    volume_triton._kernel.cache_clear()


@pytest.mark.parametrize(("dtype", "compression", "chunk"), CASES)
def test_gpu_dense_gather_equals_the_reference(tmp_path_factory, interpreted, dtype, compression, chunk):
    ds = make(tmp_path_factory, dtype=dtype, compression=compression, chunk=chunk)
    tf = dense_pipeline()
    got = batches(ds, tf)
    assert interpreted and all(interpreted)
    atol = 0.0 if dtype == "float16" else 1e-5
    assert_same(got, batches(ds, tf, reference=True), ["image"], atol=atol)


@pytest.mark.parametrize(("dtype", "compression", "chunk"), CASES[:5])
def test_gpu_sparse_gather_equals_the_reference(tmp_path_factory, interpreted, dtype, compression, chunk):
    ds = make(tmp_path_factory, dtype=dtype, compression=compression, chunk=chunk, channels=2)
    tf = sparse_pipeline(keep_ratio=0.25)
    got = batches(ds, tf)
    assert interpreted and all(interpreted)
    atol = 0.0 if dtype == "float16" else 1e-5
    assert_same(got, batches(ds, tf, reference=True), ["image", "idx"], atol=atol)


def test_gpu_gather_without_normalize_is_an_exact_copy(tmp_path_factory, interpreted):
    ds = make(tmp_path_factory, dtype="int16", compression="none", chunk=8, masks=True)
    tf = T.Compose(
        T.Flip(p=0.5, axis=-1, source=["image", "mask"]),
        T.RandomCrop(CROP, source=["image", "mask"]),
        T.Flip(p=0.5, axis=-3, source=["image", "mask"]),
    )
    got = batches(ds, tf)
    assert interpreted and all(interpreted)
    assert_same(got, batches(ds, tf, reference=True), ["image", "mask"], atol=0.0)


@pytest.mark.parametrize("compression", ["zlib", "lz4"])
def test_gpu_gather_declines_what_it_cannot_do(tmp_path_factory, interpreted, compression):
    ds = make(tmp_path_factory, dtype="float32", compression=compression, chunk=8)
    tf = dense_pipeline()
    got = batches(ds, tf)
    assert interpreted and not any(interpreted)
    assert_same(got, batches(ds, tf, reference=True), ["image"], atol=1e-5)


def test_gpu_gather_declines_without_triton_support(monkeypatch, tmp_path_factory):
    monkeypatch.delenv("TRITON_INTERPRET", raising=False)
    assert not triton_usable("cpu")


def _gpu_loader_case(tmp_path_factory, compression, **loader):
    ds = make(tmp_path_factory, dtype="float32", compression=compression, chunk=8, channels=2)
    tf = sparse_pipeline(keep_ratio=0.25)
    ref = batches(ds, tf, reference=True)
    got = list(ds.loader(4, transforms=tf, seed=7, shuffle=True, device="cuda", **loader))
    assert len(got) == len(ref)
    for a, b in zip(got, ref):
        assert a["image"].is_cuda
        torch.testing.assert_close(a["image"].cpu(), b["image"], atol=1e-5, rtol=0)
        assert a["idx"].cpu().tolist() == b["idx"].tolist()


@needs_cuda
@pytest.mark.gpu
@pytest.mark.parametrize("compression", ["none", "zstd"])
def test_cuda_loader_matches_the_cpu_reference(tmp_path_factory, compression):
    _gpu_loader_case(tmp_path_factory, compression, workers=0)


@needs_cuda
@pytest.mark.gpu
def test_cuda_triton_gather_matches_the_cpu_kernel_and_never_syncs(tmp_path_factory, monkeypatch):
    ds = make(tmp_path_factory, dtype="float16", compression="none", chunk=8, channels=2)
    tf = sparse_pipeline(keep_ratio=0.25)
    ref = batches(ds, tf, reference=True)
    seen = []

    def route(plan, planner, buf, piece_start, view_plan, params):
        torch.cuda.synchronize()
        torch.cuda.set_sync_debug_mode("error")
        try:
            out = fast_volume.fused_batch_gpu(plan, planner, buf, piece_start, view_plan, params, "cuda")
        finally:
            torch.cuda.set_sync_debug_mode("default")
        seen.append(out)
        return out

    monkeypatch.setattr(engine, "fused_batch", route)
    got = batches(ds, tf)
    assert seen and all(o is not None and o["image"].is_cuda for o in seen)
    for a, b in zip(got, ref):
        torch.testing.assert_close(a["image"].cpu(), b["image"], atol=2e-3, rtol=0)


@pytest.mark.parametrize("sparse", [False, True])
def test_device_built_crop_indices_equal_the_host_built_ones(tmp_path_factory, monkeypatch, sparse):
    """The CUDA branch of the torch view-stage kernels (indices built from one packed upload, no host index tensors) gives the
    same crops as the host-built indices; run here with CPU tensors through the same code."""
    ds = make(tmp_path_factory, dtype="float32", compression="none", chunk=8, channels=2)
    tf = sparse_pipeline(keep_ratio=0.25) if sparse else dense_pipeline()
    monkeypatch.setattr(engine, "fused_batch", lambda *a, **k: None)
    host = batches(ds, tf)
    monkeypatch.setattr(fast_volume, "_device_index", lambda dev: True)
    dev = batches(ds, tf)
    keys = ["image", "idx"] if sparse else ["image"]
    assert_same(dev, host, keys, atol=0.0)
    assert_same(dev, batches(ds, tf, reference=True), keys, atol=1e-5)


def test_gpu_gather_makes_no_blocking_upload_from_pageable_memory(tmp_path_factory, interpreted, monkeypatch):
    """``torch.as_tensor(arr, device="cuda")`` is a blocking pageable copy (a stream sync). The sparse epilogue's
    ``patch_idx`` and every other host array of the batch must reach the device by another route."""
    ds = make(tmp_path_factory, dtype="float32", compression="none", chunk=8, channels=2)
    tf = sparse_pipeline(keep_ratio=0.25)
    ref = batches(ds, tf, reference=True)
    real, with_device = torch.as_tensor, []

    def spy(*args, **kwargs):
        if kwargs.get("device") is not None:
            with_device.append(kwargs["device"])
        return real(*args, **kwargs)

    monkeypatch.setattr(torch, "as_tensor", spy)
    got = batches(ds, tf)
    monkeypatch.undo()
    assert interpreted and all(interpreted)
    assert not with_device, f"as_tensor(..., device=...) called with {with_device}"
    assert_same(got, ref, ["image", "idx"], atol=1e-5)


def test_cuda_parameter_uploads_are_pinned_and_non_blocking(monkeypatch):
    from stable_datasets.transforms.ops.base import device_param, upload_param

    pinned, copies = [], []
    to = torch.Tensor.to

    def fake_pin(self):
        pinned.append(tuple(self.shape))
        return self

    def fake_to(self, *args, **kwargs):
        if args and torch.device(args[0]).type == "cuda":
            copies.append((str(args[0]), kwargs.get("non_blocking", False)))
            return self
        return to(self, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "pin_memory", fake_pin)
    monkeypatch.setattr(torch.Tensor, "to", fake_to)
    monkeypatch.setattr(torch.Tensor, "is_pinned", lambda self: False)
    arr = np.arange(12, dtype=np.int64).reshape(3, 4)
    assert upload_param(arr, "cuda").tolist() == arr.tolist()
    assert device_param("patch_idx", arr, device="cuda:0", dtype=torch.int32).dtype == torch.int32
    assert pinned == [(3, 4), (3, 4)]
    assert copies == [("cuda", True), ("cuda:0", True)]
    monkeypatch.undo()
    assert upload_param(arr, "cpu").tolist() == arr.tolist()


def test_the_kernel_cache_follows_triton_interpret(monkeypatch):
    """``triton.jit`` picks the interpreter or a real kernel when it decorates, so a kernel built while
    ``TRITON_INTERPRET=1`` must not be handed out once the variable is gone (it would run a CUDA launch in the interpreter)."""
    volume_triton._kernel.cache_clear()
    try:
        monkeypatch.setenv("TRITON_INTERPRET", "1")
        interpreted_kernel = volume_triton._kernel(volume_triton._interpreting())
        monkeypatch.delenv("TRITON_INTERPRET")
        compiled_kernel = volume_triton._kernel(volume_triton._interpreting())
        assert type(interpreted_kernel) is not type(compiled_kernel)
        assert volume_triton._kernel(True) is interpreted_kernel
        assert volume_triton._kernel(False) is compiled_kernel
        monkeypatch.setenv("TRITON_INTERPRET", "1")
        assert volume_triton._kernel(volume_triton._interpreting()) is interpreted_kernel
    finally:
        volume_triton._kernel.cache_clear()


def _zstd_case(tmp_path_factory):
    ds = make(tmp_path_factory, dtype="float32", compression="zstd", chunk=8)
    return ds, dense_pipeline()


@pytest.mark.parametrize("version", [5, 6])
def test_nvcomp_zstd_frames_decode_with_the_raw_bitstream_kind_on_either_api(
    tmp_path_factory, interpreted, monkeypatch, version
):
    """nvcomp 5.x (lists of ``Array``) and 6.x (``BatchArray``) both default to the NVCOMP_NATIVE container and refuse
    plain zstd frames; 6.x also refuses a Python list. Both must decode the chunks in one call into one arena."""
    nv = fake_nvcomp(version)
    install_nvcomp(monkeypatch, nv)
    ds, tf = _zstd_case(tmp_path_factory)
    got = batches(ds, tf)
    assert interpreted and all(interpreted), "the gather fell back to the CPU"
    assert {c[2] for c in nv.calls if c[0] == "codec"} == {"raw"}
    decodes = [c for c in nv.calls if c[0] == "decode"]
    assert decodes and all(out for _, _, out in decodes), "every call decodes into the arena"
    assert_same(got, batches(ds, tf, reference=True), ["image"], atol=1e-5)


def test_nvcomp_chunks_that_miss_the_codec_alignment_are_repacked(tmp_path_factory, interpreted, monkeypatch):
    nv = fake_nvcomp(6, alignment=64)
    install_nvcomp(monkeypatch, nv)
    ds, tf = _zstd_case(tmp_path_factory)
    got = batches(ds, tf)
    assert interpreted and all(interpreted)
    assert_same(got, batches(ds, tf, reference=True), ["image"], atol=1e-5)


def test_a_failing_nvcomp_decode_warns_once_with_the_exception_and_the_cpu_decodes(
    tmp_path_factory, interpreted, monkeypatch
):
    from stable_datasets.core.fallbacks import PerformanceWarning, reset_fallbacks

    nv = fake_nvcomp(6)

    def boom(self, srcs, out=None):
        raise RuntimeError("CUDA error: an illegal memory access")

    monkeypatch.setattr(nv.Codec, "decode", boom)
    install_nvcomp(monkeypatch, nv)
    reset_fallbacks()
    ds, tf = _zstd_case(tmp_path_factory)
    with pytest.warns(PerformanceWarning, match=r"RuntimeError: CUDA error: an illegal memory access") as rec:
        got = batches(ds, tf)
    assert len([w for w in rec if "nvcomp could not decompress" in str(w.message)]) == 1, "one warning per reason"
    assert interpreted and not any(interpreted)
    assert_same(got, batches(ds, tf, reference=True), ["image"], atol=1e-5)
    reset_fallbacks()


def test_the_legacy_per_chunk_nvcomp_decode_uses_the_same_codec_on_either_api(monkeypatch):
    chunks = [b"abc" * 100, b"xyz" * 50]
    frames = [torch.frombuffer(bytearray(zstandard.ZstdCompressor().compress(c)), dtype=torch.uint8) for c in chunks]
    for version in (5, 6):
        nv = fake_nvcomp(version)
        install_nvcomp(monkeypatch, nv)
        out = volume_codec.nvcomp_decode("Zstd", frames)
        assert [bytes(o.numpy()) for o in out] == chunks
        assert nv.calls[0][2] == "raw"


# ---- device="cuda": CPU workers read bytes, the stream decodes ----------------------------------------------------
from stable_datasets.loading._batches import write_control  # noqa: E402
from stable_datasets.loading.stages import unpack_staged  # noqa: E402
from stable_datasets.tests.loading.test_cuda_stages import _stop, fake_cuda  # noqa: E402, F401


@pytest.fixture
def cuda_volumes(monkeypatch, fake_cuda):  # noqa: F811
    """A CPU host that looks like a CUDA one for volumes: the Triton gather runs interpreted on the CPU in place of the
    device, and every call to it is recorded."""
    monkeypatch.setenv("TRITON_INTERPRET", "1")
    install_nvcomp(monkeypatch, fake_nvcomp(6))
    volume_triton._kernel.cache_clear()
    calls = []

    def gpu(plan, planner, buf, piece_start, view_plan, params, device):
        assert str(device).startswith("cuda"), "the stage runs for the CUDA device"
        out = fast_volume.fused_batch_gpu(plan, planner, buf, piece_start, view_plan, params, "cpu")
        calls.append(out is not None)
        return out

    monkeypatch.setattr(engine, "fused_batch_gpu", gpu)
    monkeypatch.setattr(
        engine, "gpu_gather_ok", lambda planner, device, workers=0: fast_volume.gpu_gather_ok(planner, "cpu", workers)
    )
    yield calls
    volume_triton._kernel.cache_clear()


def _cuda_loader(ds, tf, **kw):
    return ds.loader(4, transforms=tf, seed=7, shuffle=True, device="cuda", pin_memory=False, **kw)


def _staged_batches(loader, n=2):
    dl = loader._build_data_loader()
    write_control(loader._ctrl, 0, 0, n)
    staged = [unpack_staged(s) for s in dl]
    _stop(dl)
    return staged


@pytest.mark.parametrize(
    "workers, compression", [(0, "none"), (0, "zstd"), (2, "zstd")], ids=["raw-w0", "zstd-w0", "zstd-w2"]
)
def test_cuda_loader_workers_only_read_chunk_bytes_and_the_stream_gathers(
    tmp_path_factory, cuda_volumes, workers, compression
):
    ds = make(tmp_path_factory, dtype="float32", compression=compression, chunk=8, channels=2, n=8)
    tf = sparse_pipeline(keep_ratio=0.25)
    loader = _cuda_loader(ds, tf, workers=workers)
    assert loader.codec_stage == "bytes" and loader.exec_device == "cuda"

    staged = _staged_batches(loader)
    assert [s.kind for s in staged] == ["codec", "codec"]
    for s in staged:
        assert s.buf.dtype == torch.uint8 and not s.buf.is_cuda and s.canvas is None, "bytes only, nothing decoded"
        assert s.buf.numel() == int(s.plan.reads.size.sum())

    got = list(loader)
    loader.close()
    assert cuda_volumes and all(cuda_volumes)
    assert_same(got, batches(ds, tf, reference=True), ["image", "idx"], atol=1e-5)


@pytest.mark.parametrize("make_tf", [dense_pipeline, sparse_pipeline], ids=["dense", "masked"])
def test_cuda_loader_gathers_raw_volumes_in_the_workers_not_on_the_stream(tmp_path_factory, cuda_volumes, make_tf):
    """Raw chunks shipped whole through worker IPC and H2D lose to the workers' native gather (0.36x masked, 0.74x
    dense on an L40S): with workers, only compressed volumes take the GPU route."""
    ds = make(tmp_path_factory, dtype="float32", compression="none", chunk=8, channels=2, n=8)
    tf = make_tf()
    loader = _cuda_loader(ds, tf, workers=2)
    assert loader.codec_stage != "bytes" and loader.exec_device == "cpu"
    assert not any(s.kind == "codec" for s in _staged_batches(loader)), "the workers decode: no chunk bytes cross"

    got = list(loader)
    loader.close()
    assert cuda_volumes == [], "the stream never ran the GPU gather"
    keys = ["image", "idx"] if make_tf is sparse_pipeline else ["image"]
    assert_same(got, batches(ds, tf, reference=True), keys, atol=1e-5)


def _planner_of(*compressions):
    from types import SimpleNamespace

    specs = [{"dtype": "float32", "compression": c} for c in compressions]
    return SimpleNamespace(
        codec=SimpleNamespace(name="volume-chunks", arrays=specs),
        records=SimpleNamespace(row=lambda i: {"arrays": specs}),
    )


@pytest.mark.parametrize(
    "compressions, workers, want",
    [
        (("none",), 0, True),
        (("zstd",), 0, True),
        (("zstd",), 2, True),
        (("none",), 2, False),
        (("none", "none"), 3, False),
        (("none", "zstd"), 2, True),
        (("none", "zstd"), 0, True),
    ],
)
def test_gpu_gather_routing_by_workers_and_compression(cuda_volumes, compressions, workers, want):
    assert fast_volume.gpu_gather_ok(_planner_of(*compressions), "cpu", workers) is want


def test_cuda_loader_matches_the_cpu_loader_for_a_dense_pipeline(tmp_path_factory, cuda_volumes):
    ds = make(tmp_path_factory, dtype="float16", compression="none", chunk=8, n=8)
    tf = dense_pipeline()
    got = list(_cuda_loader(ds, tf, workers=0))
    assert cuda_volumes and all(cuda_volumes)
    assert_same(got, batches(ds, tf), ["image"], atol=0.0)


def test_cuda_loader_declines_to_the_cpu_workers_for_what_the_stream_cannot_take(tmp_path_factory, cuda_volumes):
    for dtype, compression in [("float64", "none"), ("float32", "lz4"), ("float32", "zlib")]:
        ds = make(tmp_path_factory, dtype=dtype, compression=compression, chunk=8, n=8)
        loader = _cuda_loader(ds, dense_pipeline(), workers=0)
        assert loader.codec_stage == "ready" and loader.exec_device == "cpu", (dtype, compression)
        assert_same(list(loader), batches(ds, dense_pipeline()), ["image"], atol=1e-5)


def test_cuda_loader_keeps_zstd_chunks_on_the_cpu_workers_without_nvcomp(tmp_path_factory, cuda_volumes, monkeypatch):
    monkeypatch.setattr(volume_codec, "nvcomp_available", lambda: False)
    ds = make(tmp_path_factory, dtype="float32", compression="zstd", chunk=8, n=8)
    loader = _cuda_loader(ds, dense_pipeline(), workers=0)
    assert loader.codec_stage == "ready"
    assert_same(list(loader), batches(ds, dense_pipeline()), ["image"], atol=1e-5)


def test_a_batch_the_stream_cannot_gather_is_built_on_the_cpu(tmp_path_factory, cuda_volumes, monkeypatch):
    ds = make(tmp_path_factory, dtype="float32", compression="none", chunk=8, n=8)
    tf = dense_pipeline()
    monkeypatch.setattr(engine, "fused_batch_gpu", lambda *a, **k: None)
    got = list(_cuda_loader(ds, tf, workers=0))
    assert_same(got, batches(ds, tf), ["image"], atol=1e-5)


def test_cuda_loader_explain_names_the_active_stages(tmp_path_factory, cuda_volumes):
    ds = make(tmp_path_factory, dtype="float32", compression="zstd", chunk=8, channels=2, n=8)
    loader = _cuda_loader(ds, sparse_pipeline(keep_ratio=0.25), workers=2)
    report = loader.explain(analyze=True, batches=2)
    workers, stream = report.worker_stages, report.main_stages
    assert any("fetch chunk bytes straight into shared memory" in s for s in workers)
    assert not any(
        "gather" in s.replace("no gather", "") or "decode" in s.replace("no decompression", "") for s in workers
    )
    assert stream[0].startswith("h2d")
    assert any("nvcomp zstd" in s for s in stream)
    assert any("vol3d.sparse_patches.triton" in s for s in stream)
    assert report.analyze is not None and report.analyze.samples == 8
    text = str(report)
    assert "Triton" in text
    assert cuda_volumes and all(cuda_volumes), "analyze ran the stream gather"
    one = _cuda_loader(ds, sparse_pipeline(keep_ratio=0.25), workers=0).explain()
    assert any("pinned memory" in s for s in one.worker_stages)


def test_cuda_loader_uploads_nothing_from_pageable_memory(tmp_path_factory, cuda_volumes, monkeypatch):
    ds = make(tmp_path_factory, dtype="float32", compression="none", chunk=8, channels=2, n=8)
    tf = sparse_pipeline(keep_ratio=0.25)
    real, with_device = torch.as_tensor, []

    def spy(*args, **kwargs):
        if kwargs.get("device") is not None:
            with_device.append(kwargs["device"])
        return real(*args, **kwargs)

    monkeypatch.setattr(torch, "as_tensor", spy)
    got = list(_cuda_loader(ds, tf, workers=0))
    monkeypatch.undo()
    assert got and not with_device
