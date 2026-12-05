"""Hybrid codec mode: CPU workers decode and run the CPU prefix; the CUDA stream runs the fused view-stage suffix.

``fake_cuda`` (see ``test_cuda_stages``) runs the CUDA entries on CPU tensors so the staging, packing and finish logic
is checked everywhere; the tests at the bottom need a real GPU.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

import stable_datasets.transforms as T
from stable_datasets.loading import PlanLoader
from stable_datasets.loading._batches import write_control
from stable_datasets.loading.stages import pin_ahead, unpack_staged
from stable_datasets.tests.loading.test_cuda_stages import (  # noqa: F401
    _invert,
    _jpeg_planner_with,
    _stop,
    fake_cuda,
    needs_cuda,
)
from stable_datasets.transforms.kernels import registry


use_fake_cuda = pytest.mark.usefixtures("fake_cuda")

_RRC = {"scale": (0.25, 0.75)}


def _double(x):
    return x * 2.0


def _drop_decoders(monkeypatch, *, devices=("cuda",)):
    for key in [k for k in registry.FAST if k[0] == "decode" and k[3] in devices]:
        monkeypatch.delitem(registry.FAST, key)


def _same_batches(got, ref, atol=1e-4):
    assert len(got) == len(ref) > 1
    for a, b in zip(got, ref):
        assert torch.equal(a["record"], b["record"]) and a["batch"] == b["batch"]
        assert a["image"].shape == b["image"].shape
        assert torch.allclose(a["image"].float(), b["image"].float(), atol=atol)


def _staged(loader, n=2, *, pinned=False):
    """The batches the CUDA stage receives: ``pinned`` runs them through ``pin_ahead`` as the loader does, since a CUDA
    loader's ``DataLoader`` hands them over as the workers made them."""
    dl = loader._build_data_loader()
    write_control(loader._ctrl, 0, 0, n)
    staged = list(pin_ahead(iter(dl), "cuda")) if pinned else [unpack_staged(s) for s in dl]
    _stop(dl)
    return staged


def _cpu_loader(planner, source):
    return PlanLoader(planner, source, batch_size=4, seed=55, workers=0)


@use_fake_cuda
@pytest.mark.parametrize("workers", [0, 2])
def test_no_gpu_decoder_decodes_in_workers_and_views_run_on_the_stream(tmp_path, monkeypatch, workers):
    tf = T.Compose(T.RandomResizedCrop(32, **_RRC), T.Flip(p=0.5), T.Normalize())
    planner, source = _jpeg_planner_with(tmp_path, tf)
    _drop_decoders(monkeypatch)
    loader = PlanLoader(planner, source, batch_size=4, seed=55, device="cuda", workers=workers, pin_memory=False)
    assert loader.codec_stage == "hybrid" and loader.exec_device == "cpu"

    staged = _staged(loader)
    assert [s.kind for s in staged] == ["hybrid", "hybrid"]
    canvas = staged[0].src["canvas"]
    assert isinstance(canvas, torch.Tensor) and not canvas.is_cuda and canvas.dtype == torch.uint8

    got = list(loader)
    loader.close()
    _same_batches(got, list(_cpu_loader(planner, source)))


@use_fake_cuda
def test_reference_decode_without_any_fast_decoder_packs_per_sample_tensors(tmp_path, monkeypatch):
    tf = T.Compose(T.RandomResizedCrop(32, **_RRC), T.Flip(p=0.5), T.Normalize())
    planner, source = _jpeg_planner_with(tmp_path, tf)
    ref = list(_cpu_loader(planner, source))
    _drop_decoders(monkeypatch, devices=("cuda", "cpu"))
    loader = PlanLoader(planner, source, batch_size=4, seed=55, device="cuda", workers=0, pin_memory=False)
    assert loader.codec_stage == "hybrid"
    got = list(loader)
    loader.close()
    _same_batches(got, ref, atol=1.5 / 255)


@use_fake_cuda
def test_cpu_only_prefix_runs_in_workers_and_suffix_on_the_stream(tmp_path):
    tf = T.Compose(_invert, T.RandomResizedCrop(32, **_RRC), T.Flip(p=0.5), T.Normalize())
    planner, source = _jpeg_planner_with(tmp_path, tf)
    loader = PlanLoader(
        planner, source, batch_size=4, seed=55, device="cuda", workers=2, pin_memory=False, warn_fusion_breaks=False
    )
    assert loader.codec_stage == "hybrid" and loader._hybrid.prefix is not None
    assert loader._cuda_decode is not None and loader._cuda_decode.matched

    staged = _staged(loader)
    assert all(s.kind == "hybrid" and not s.src["canvas"].is_cuda for s in staged)

    got = list(loader)
    loader.close()
    _same_batches(got, list(PlanLoader(planner, source, batch_size=4, seed=55, workers=0, warn_fusion_breaks=False)))


@use_fake_cuda
def test_cpu_op_after_the_crop_leaves_no_gpu_suffix_view_so_everything_stays_in_workers(tmp_path):
    tf = T.Compose(T.RandomResizedCrop(32, **_RRC), _invert, T.Flip(p=0.5), T.Normalize())
    planner, source = _jpeg_planner_with(tmp_path, tf)
    loader = PlanLoader(planner, source, batch_size=4, seed=55, device="cuda", warn_fusion_breaks=False)
    assert loader.codec_stage == "ready" and loader._hybrid is None


@use_fake_cuda
def test_explain_reports_the_hybrid_split(tmp_path):
    tf = T.Compose(_invert, T.RandomResizedCrop(32, **_RRC), T.Flip(p=0.5), T.Normalize())
    planner, source = _jpeg_planner_with(tmp_path, tf)
    loader = PlanLoader(
        planner, source, batch_size=4, seed=55, device="cuda", workers=2, pin_memory=False, warn_fusion_breaks=False
    )
    report = loader.explain()
    workers, stream = report.worker_stages, report.main_stages
    assert any("decode stage FAST[" in s and s.endswith("(cpu)") for s in workers)
    assert "cpu-only op <callable _invert>" in workers and "pack decoded canvas (pinned)" in workers
    assert not any("view stage" in s for s in workers)
    assert stream[0].startswith("h2d") and any(s.startswith("view stage FAST[") for s in stream)
    assert not any("decode stage" in s for s in stream)
    assert "CPU-only op precedes GPU-capable ops" in str(report)


@use_fake_cuda
def test_explain_reports_no_gpu_decoder_reason(tmp_path, monkeypatch):
    tf = T.Compose(T.RandomResizedCrop(32, **_RRC), T.Flip(p=0.5), T.Normalize())
    planner, source = _jpeg_planner_with(tmp_path, tf)
    _drop_decoders(monkeypatch)
    report = PlanLoader(planner, source, batch_size=4, seed=55, device="cuda", workers=2).explain()
    assert "pack decoded canvas (pinned)" in report.worker_stages
    assert any(s.startswith("view stage FAST[") for s in report.main_stages)
    assert "no CUDA decode stage matches" in str(report) and "workers decode" in str(report)


@use_fake_cuda
def test_full_gpu_decode_path_is_unchanged_without_cpu_ops(tmp_path):
    tf = T.Compose(T.RandomResizedCrop(32, **_RRC), T.Flip(p=0.5), T.Normalize())
    planner, source = _jpeg_planner_with(tmp_path, tf)
    loader = PlanLoader(planner, source, batch_size=4, seed=55, device="cuda", workers=2, pin_memory=False)
    assert loader.codec_stage == "bytes" and loader._hybrid is None
    assert "pack into contiguous uint8 tensor" in str(loader.explain())


@use_fake_cuda
def test_cpu_op_last_has_no_gpu_suffix_and_stays_in_workers(tmp_path):
    tf = T.Compose(T.RandomResizedCrop(32, **_RRC), T.Normalize(), _invert)
    planner, source = _jpeg_planner_with(tmp_path, tf)
    loader = PlanLoader(planner, source, batch_size=4, seed=55, device="cuda", warn_fusion_breaks=False)
    assert loader.codec_stage == "ready" and loader._hybrid is None


@use_fake_cuda
def test_reference_loader_never_goes_hybrid(tmp_path, monkeypatch):
    tf = T.Compose(T.RandomResizedCrop(32, **_RRC), T.Flip(p=0.5), T.Normalize())
    planner, source = _jpeg_planner_with(tmp_path, tf)
    _drop_decoders(monkeypatch)
    loader = PlanLoader(planner, source, batch_size=4, seed=55, device="cuda", reference=True)
    assert loader.codec_stage == "ready"


@use_fake_cuda
def test_hybrid_multi_epoch_parity_workers_0_vs_2(tmp_path):
    tf = T.Compose(_invert, T.RandomResizedCrop(32, **_RRC), T.Flip(p=0.5), T.Normalize())
    planner, source = _jpeg_planner_with(tmp_path, tf)
    kw = {"batch_size": 4, "seed": 55, "device": "cuda", "pin_memory": False, "warn_fusion_breaks": False}
    w0, w2 = PlanLoader(planner, source, workers=0, **kw), PlanLoader(planner, source, workers=2, **kw)
    try:
        for epoch in (0, 1, 0):
            w0.set_epoch(epoch)
            w2.set_epoch(epoch)
            _same_batches(list(w2), list(w0), atol=0)
    finally:
        w2.close()


@use_fake_cuda
def test_hybrid_trailing_compiled_callable_runs_on_the_stream(tmp_path, monkeypatch):
    from stable_datasets.tests.transforms.test_compile_custom_ops import _FakeCompiler

    fake = _FakeCompiler()
    monkeypatch.setattr(torch, "compile", fake)
    tf = T.Compose(
        T.RandomResizedCrop(32, **_RRC),
        T.Normalize(),
        _double,
        compile_custom_ops=True,
        warn_fusion_breaks=False,
    )
    planner, source = _jpeg_planner_with(tmp_path, tf)
    _drop_decoders(monkeypatch)
    loader = PlanLoader(planner, source, batch_size=4, seed=55, device="cuda", workers=2, pin_memory=False)
    assert loader.codec_stage == "hybrid"
    report = loader.explain()
    assert any("trailing _double" in s for s in report.main_stages)
    assert not any("_double" in s for s in report.worker_stages)
    got = list(loader)
    loader.close()
    ref = list(PlanLoader(planner, source, batch_size=4, seed=55, workers=0, warn_fusion_breaks=False))
    _same_batches(got, ref)


def test_pack_canvas_pads_ragged_samples_and_rejects_mixed_channels():
    from stable_datasets.loading.engine import _pack_canvas

    xs = [torch.full((3, 4, 5), 7, dtype=torch.uint8), torch.full((3, 6, 3), 9, dtype=torch.uint8)]
    z2, b4 = np.zeros((2, 2), dtype=np.int64), np.zeros((2, 4), dtype=np.int64)
    c = _pack_canvas(xs, z2, b4, np.ones(2, dtype=np.int32))
    assert tuple(c.canvas.shape) == (2, 6, 5, 3)
    assert c.boxes.tolist() == [[0, 0, 4, 5], [0, 0, 6, 3]]
    assert int(c.canvas[1, 5, 2, 0]) == 9 and int(c.canvas[1, 5, 4, 0]) == 0
    assert _pack_canvas([xs[0], torch.zeros((1, 4, 5), dtype=torch.uint8)], z2, b4, np.ones(2, dtype=np.int32)) is None
    assert _pack_canvas([xs[0], xs[1].float()], z2, b4, np.ones(2, dtype=np.int32)) is None


@needs_cuda
@pytest.mark.gpu
def test_cuda_hybrid_cpu_prefix_then_gpu_suffix_matches_cpu(tmp_path):
    tf = T.Compose(_invert, T.RandomResizedCrop(32, **_RRC), T.Flip(p=0.5), T.Normalize())
    planner, source = _jpeg_planner_with(tmp_path, tf)
    loader = PlanLoader(planner, source, batch_size=4, seed=55, device="cuda", workers=2, warn_fusion_breaks=False)
    assert loader.codec_stage == "hybrid"
    staged = _staged(loader, pinned=True)
    assert all(s.src["canvas"].is_pinned() and not s.src["canvas"].is_cuda for s in staged)
    ref = list(PlanLoader(planner, source, batch_size=4, seed=55, workers=0, warn_fusion_breaks=False))
    got = list(loader)
    loader.close()
    assert len(got) == len(ref) > 1
    for a, b in zip(got, ref):
        assert a["image"].is_cuda and a["record"].is_cuda
        assert torch.equal(a["record"].cpu(), b["record"])
        assert torch.allclose(a["image"].cpu(), b["image"], atol=0.05)


@needs_cuda
@pytest.mark.gpu
def test_cuda_hybrid_without_gpu_decoder_matches_cpu(tmp_path, monkeypatch):
    tf = T.Compose(T.RandomResizedCrop(32, **_RRC), T.Flip(p=0.5), T.Normalize())
    planner, source = _jpeg_planner_with(tmp_path, tf)
    _drop_decoders(monkeypatch)
    loader = PlanLoader(planner, source, batch_size=4, seed=55, device="cuda", workers=2)
    assert loader.codec_stage == "hybrid"
    ref = list(_cpu_loader(planner, source))
    got = list(loader)
    loader.close()
    assert len(got) == len(ref) > 1
    for a, b in zip(got, ref):
        assert a["image"].is_cuda
        assert torch.allclose(a["image"].cpu(), b["image"], atol=0.05)
