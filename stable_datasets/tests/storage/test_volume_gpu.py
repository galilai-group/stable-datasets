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
from stable_datasets.fast import volume as fast_volume
from stable_datasets.fast.volume_triton import triton_usable
from stable_datasets.tests.storage.test_volume_fused import (
    CROP,
    assert_same,
    batches,
    dense_pipeline,
    make,
    sparse_pipeline,
)


needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")

CASES = [
    ("float32", "none", 8),
    ("float32", "zstd", 8),
    ("float32", "lz4", (8, 8, 4)),
    ("float16", "none", (4, 8, 8)),
    ("float16", "zstd", 8),
    ("int16", "none", 8),
    ("uint8", "lz4", 16),
    ("int8", "none", 8),
]


class FakeNvcomp(types.ModuleType):
    """``nvidia.nvcomp`` on the CPU: ``Codec(algorithm).decode(arrays)`` over ``as_array`` views, same call shape."""

    class Codec:
        def __init__(self, algorithm):
            self.algorithm = algorithm

        def decode(self, arrays):
            if self.algorithm == "Zstd":
                dec = zstandard.ZstdDecompressor()
                return [
                    torch.frombuffer(bytearray(dec.decompress(a.numpy().tobytes())), dtype=torch.uint8) for a in arrays
                ]
            return [
                torch.frombuffer(bytearray(lz4_frame.decompress(a.numpy().tobytes())), dtype=torch.uint8)
                for a in arrays
            ]

    @staticmethod
    def as_array(t):
        return t


@pytest.fixture
def interpreted(monkeypatch):
    """Route the loader's fused step to the Triton gather on the (interpreted) CPU, with a CPU nvcomp stand-in."""
    monkeypatch.setenv("TRITON_INTERPRET", "1")
    pkg = types.ModuleType("nvidia")
    pkg.nvcomp = FakeNvcomp("nvidia.nvcomp")
    monkeypatch.setitem(sys.modules, "nvidia", pkg)
    monkeypatch.setitem(sys.modules, "nvidia.nvcomp", pkg.nvcomp)
    monkeypatch.setattr(volume_codec, "nvcomp_available", lambda: True)
    calls = []

    def route(plan, planner, buf, piece_start, view_plan, params):
        out = fast_volume.fused_batch_gpu(plan, planner, buf, piece_start, view_plan, params, "cpu")
        calls.append(out is not None)
        return out

    monkeypatch.setattr(engine, "fused_batch", route)
    return calls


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


def test_gpu_gather_declines_what_it_cannot_do(tmp_path_factory, interpreted):
    ds = make(tmp_path_factory, dtype="float32", compression="zlib", chunk=8)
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
    """The CUDA branch of the torch Site-2 kernels (indices built from one packed upload, no host index tensors) gives the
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
