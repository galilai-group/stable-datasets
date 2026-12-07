"""View-stage main-process host work: packed launch parameters (one H2D per batch) and ``batches=N`` past an epoch."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest
import torch

import stable_datasets.transforms as T
from stable_datasets.loading import PlanLoader
from stable_datasets.loading._batches import PlanBatches, make_control
from stable_datasets.loading.engine import (
    _select_site1_decode,
    _select_site2_view,
    fetch_batch_bytes,
    prepare_site2,
)
from stable_datasets.loading.plan import decode_plan_canvas, prepare_decode
from stable_datasets.loading.stages import map_tensors
from stable_datasets.tests.loading.test_cuda_stages import _image_ds, _jpeg_planner_with, fake_cuda  # noqa: F401
from stable_datasets.transforms.kernels.views import PackedViews, execute, kernels, prepare_view_launches, runners
from stable_datasets.transforms.kernels.views.launch import pack_launches


# PackedViews
def test_packed_views_hand_back_every_array_as_a_typed_view_of_one_buffer():
    rng = np.random.default_rng(0)
    arrays = [
        {
            "sample_idx": np.arange(5),
            "ly0": rng.integers(0, 90, 5),
            "boxes": rng.random((5, 4)).astype(np.float32) * 100,
            "flip": rng.random(5) < 0.5,
            "jitter": rng.random((5, 4)).astype(np.float32),
        },
        {"sample_idx": np.arange(3), "patch_idx": rng.integers(0, 49, (3, 7)), "hue": np.zeros(3, np.float32)},
    ]
    metas = [{"B": 5}, {"B": 3}]
    packed = pack_launches(list(zip(metas, arrays)))
    assert isinstance(packed, PackedViews) and packed.buf.dtype == torch.uint8 and packed.buf.ndim == 1
    for i, want in enumerate(arrays):
        launch = packed.launch(i)
        assert launch.meta == metas[i] and launch.fields.keys() == want.keys()
        for name, arr in want.items():
            got = launch.fields[name]
            assert tuple(got.shape) == arr.shape
            assert got.dtype == {"flip": torch.uint8, "boxes": torch.float32, "jitter": torch.float32}.get(
                name, torch.float32 if name == "hue" else torch.int32
            )
            np.testing.assert_array_equal(got.numpy(), np.asarray(arr).astype(got.numpy().dtype))
            assert got.untyped_storage().data_ptr() == packed.buf.untyped_storage().data_ptr()
    assert packed.to("cpu") is packed
    assert map_tensors(packed, lambda t: t.clone()).metas == packed.metas


# The launch path, packed vs inline, on CPU tensors with recording kernels
class _Recorder:
    def __init__(self, calls: list, name: str):
        self.calls, self.name = calls, name

    def __getitem__(self, grid):
        def launch(*args, **kwargs):
            self.calls.append(
                (self.name, tuple(grid), [a.clone() if isinstance(a, torch.Tensor) else a for a in args], kwargs)
            )

        return launch


@pytest.fixture
def fake_triton(monkeypatch):
    calls: list = []
    counts = {"host_tensors": 0}
    for name in ("_canvas_view_kernel", "_canvas_jitter_kernel"):
        monkeypatch.setattr(kernels, name, _Recorder(calls, name), raising=False)
    monkeypatch.setattr(runners, "_can_use_triton_canvas", lambda src, channels_ok: channels_ok)
    monkeypatch.setattr(runners, "run_trailing_ops", lambda ops, params, x, **kw: x)
    monkeypatch.setattr(torch, "empty", torch.zeros)  # kernels are no-ops: keep the output buffers comparable
    for name in ("as_tensor", "tensor", "from_numpy"):
        orig = getattr(torch, name)

        def counted(*a, _orig=orig, **kw):
            counts["host_tensors"] += 1
            return _orig(*a, **kw)

        monkeypatch.setattr(torch, name, counted)
    return calls, counts


def _view(size, scale, *, blur=False, patch=None):
    ops = [
        T.RandomResizedCrop(size, scale=scale),
        T.Flip(p=0.5),
        T.ColorJitter(0.4, 0.4, 0.2, 0.1, p=0.8),
        T.Grayscale(p=0.2),
        T.Solarize(0.5, p=0.2),
    ]
    if blur:
        ops.append(T.GaussianBlur(5, p=0.5))
    ops.append(T.Normalize())
    if patch:
        ops.append(T.PatchMask(patch_size=patch, keep_ratio=0.5))
    return T.Compose(*ops)


CHAINS = {
    "single": lambda: _view(32, (0.25, 0.75)),
    "multiview": lambda: T.MultiView({"g": _view(32, (0.4, 1.0), blur=True), "l": _view(16, (0.1, 0.4))}),
    "sparse": lambda: _view(32, (0.3, 0.9), patch=8),
}


def _canvas_and_params(tmp_path, tf, dct_scale):
    from stable_datasets.codecs import RestartJpeg
    from stable_datasets.loading import Planner

    planner, source = _jpeg_planner_with(tmp_path, tf)
    planner = Planner(RestartJpeg(dct_scale=dct_scale), planner.records, tf, sampler=planner.sampler)
    sel = _select_site1_decode(planner, "cpu", False)
    plan, buf, piece_start = fetch_batch_bytes(planner, source, 4, 55, 0)
    canvas, _, params, _, _ = decode_plan_canvas(plan, planner, buf, piece_start, decode_fast=sel, device="cpu")
    canvas = dataclasses.replace(canvas, canvas=torch.from_numpy(canvas.canvas))
    prepared = prepare_decode(plan, planner, buf, piece_start, sel)
    view_plan = _select_site2_view(tf, "cpu", False, modality="img2d")[2]
    return planner, plan, canvas, params, prepared, view_plan


def _run(canvas, view_plan, params, plan, **kw):
    return execute.execute_view_fast_canvas(canvas, view_plan, params, base_boxes=plan.base, device="cpu", **kw)


def _assert_same_launches(a: list, b: list):
    assert [(n, g) for n, g, _, _ in a] == [(n, g) for n, g, _, _ in b]
    for (_, _, args_a, kw_a), (_, _, args_b, kw_b) in zip(a, b):
        assert kw_a == kw_b and len(args_a) == len(args_b)
        for x, y in zip(args_a, args_b):
            if isinstance(x, torch.Tensor):
                assert x.dtype == y.dtype and x.shape == y.shape
                assert torch.equal(
                    x.view(torch.uint8) if x.dtype != torch.uint8 else x,
                    y.view(torch.uint8) if y.dtype != torch.uint8 else y,
                )
            else:
                assert x == y


@pytest.mark.parametrize("chain, dct_scale", [("single", "1/1"), ("multiview", "auto"), ("sparse", "1/1")])
def test_packed_launches_equal_the_per_branch_inline_launches(tmp_path, fake_triton, monkeypatch, chain, dct_scale):
    calls, _ = fake_triton
    tf = CHAINS[chain]()
    planner, plan, canvas, params, prepared, view_plan = _canvas_and_params(tmp_path, tf, dct_scale)

    _run(canvas, view_plan, params, plan)  # CPU canvas: every branch extracts and copies its own arrays
    per_branch, calls[:] = list(calls), []

    monkeypatch.setattr(execute, "_on_cuda", lambda pixels: True)
    _run(canvas, view_plan, params, plan)  # main-process batch pack: one buffer for all branches
    inline_batch, calls[:] = list(calls), []

    launches = prepare_site2(plan, planner, prepared, view_plan)  # what a worker builds from the prepared canvas
    assert isinstance(launches, PackedViews) and launches.buf.device.type == "cpu"
    _run(canvas, view_plan, params, plan, launches=launches)
    worker_packed = list(calls)

    assert per_branch, "the Triton launch path did not run"
    _assert_same_launches(per_branch, inline_batch)
    _assert_same_launches(per_branch, worker_packed)


def test_worker_packed_launches_make_no_host_tensor_in_the_main_process(tmp_path, fake_triton, monkeypatch):
    calls, counts = fake_triton
    tf = CHAINS["multiview"]()
    planner, plan, canvas, params, prepared, view_plan = _canvas_and_params(tmp_path, tf, "1/1")
    launches = prepare_site2(plan, planner, prepared, view_plan)

    def host_tensors(**kw):
        counts["host_tensors"] = 0
        _run(canvas, view_plan, params, plan, **kw)
        return counts["host_tensors"]

    n_branches = len(view_plan.branches)
    per_branch = host_tensors()  # a CPU canvas packs and copies each branch on its own: one buffer per branch
    monkeypatch.setattr(execute, "_on_cuda", lambda pixels: True)
    batch_inline = host_tensors()  # a CUDA canvas without worker packing: one buffer for the whole batch
    assert (per_branch, batch_inline) == (n_branches, 1)
    assert host_tensors(launches=launches) == 0  # packed by a worker: the main process only copies the buffer


def test_view_launches_are_none_when_a_branch_cannot_be_packed(tmp_path):
    tf = CHAINS["multiview"]()
    planner, plan, canvas, params, prepared, view_plan = _canvas_and_params(tmp_path, tf, "1/1")
    assert prepare_view_launches(canvas, view_plan, params, base_boxes=plan.base) is not None
    gray = dataclasses.replace(canvas, channels=np.array([3, 1, 3, 3]))
    assert prepare_view_launches(gray, view_plan, params, base_boxes=plan.base) is None
    assert prepare_site2(plan, planner, None, view_plan) is None
    assert prepare_site2(plan, planner, prepared, None) is None


def test_bytes_stage_ships_packed_views_and_the_main_stage_accepts_them(tmp_path, fake_cuda):  # noqa: F811
    tf = CHAINS["multiview"]()
    planner, source = _jpeg_planner_with(tmp_path, tf)
    loader = PlanLoader(planner, source, batch_size=4, seed=55, device="cuda", workers=0, pin_memory=False)
    assert loader.codec_stage == "bytes"
    spec = PlanBatches(
        planner, source, 4, 55, make_control(0, 0, 2, shared=False), loader.key, False, False, 0,
        "torch", None, "bytes", None, loader.fused_views,
    )  # fmt: skip
    staged = list(spec)[0]
    assert isinstance(staged.views, PackedViews) and len(staged.views.metas) == 2
    assert staged.views.buf.device.type == "cpu" and staged.views.buf.dtype == torch.uint8
    ref = list(PlanLoader(planner, source, batch_size=4, seed=55))
    got = list(loader)
    loader.close()
    assert len(got) == len(ref)
    for a, b in zip(got, ref):
        assert torch.equal(a["g"]["sample_idx"], b["g"]["sample_idx"])

    reference_spec = PlanBatches(
        planner, source, 4, 55, make_control(0, 0, 1, shared=False), "image", True, False, 0,
        "torch", None, "bytes", None, False,
    )  # fmt: skip
    assert list(reference_spec)[0].views is None


# PlanLoader(batches=N) with N past the epoch stops at the epoch end
@pytest.mark.parametrize("workers", [0, 2])
def test_planner_loader_caps_batches_at_the_epoch_end(tmp_path, workers):
    planner, source = _jpeg_planner_with(tmp_path, CHAINS["single"](), n=18)  # 5 batches of 4 (the last has 2)
    loader = PlanLoader(planner, source, batch_size=4, seed=55, batches=12, workers=workers)
    got = list(loader)
    loader.close()
    assert len(loader) == len(got) == 5
    assert [len(b["sample_idx"]) for b in got] == [4, 4, 4, 4, 2]
    assert sorted(torch.cat([b["sample_idx"] for b in got]).tolist()) == list(range(18))
    if workers:
        return
    assert len(list(PlanLoader(planner, source, batch_size=4, seed=55, start=3, batches=10))) == 2
    assert len(list(PlanLoader(planner, source, batch_size=4, seed=55, batches=3))) == 3
    assert len(list(PlanLoader(planner, source, batch_size=4, seed=55, start=9, batches=3))) == 0
    got = list(PlanLoader(planner, source, batch_size=4, seed=55, batches=12, drop_last=True))
    assert [len(b["sample_idx"]) for b in got] == [4, 4, 4, 4]


def test_dataset_loader_caps_batches_at_the_epoch_end_and_endless_samplers_yield_exactly_the_batches(tmp_path):
    ds = _image_ds(tmp_path, n=16)
    loader = ds.loader(4, batches=9, workers=2)
    got = list(loader)
    loader.close()
    assert len(loader) == len(got) == 4
    assert all(len(b["id"]) == 4 for b in got)
    assert sorted(torch.cat([b["id"] for b in got]).tolist()) == list(range(16))
    loader = ds.loader(4, sampler="uniform", batches=11, seed=1)
    got = list(loader)
    loader.close()
    assert len(got) == 11 and all(len(b["id"]) == 4 for b in got)


def _site2_img2d_cases():
    from stable_datasets.tests.kernels.test_site2_views import SITE2_CASES

    return [c for c in SITE2_CASES if c[1] == "img2d"]


def test_every_img2d_site2_entry_reaches_the_cuda_launch_with_packed_arrays(fake_triton):
    """The GPU-only equivalence test fails with a ``TypeError`` if any entry calls the launch with a stale signature;
    this runs the same entries on CPU tensors with recording kernels so CPU CI catches that."""
    from stable_datasets.transforms import compile_pipeline

    calls, _ = fake_triton
    for _, _, signature, tf in _site2_img2d_cases():
        calls.clear()
        gen = torch.Generator().manual_seed(1)
        batch = {"image": torch.randint(0, 256, (4, 3, 96, 112), dtype=torch.uint8, generator=gen)}
        shapes = {"image": np.tile([96, 112], (4, 1))}
        paired = signature == ("img2d.paired_spatial",)
        if paired:
            batch["mask"] = torch.randint(0, 21, (4, 96, 112), generator=gen, dtype=torch.int64)
            shapes["mask"] = np.tile([96, 112], (4, 1))
        compiled = compile_pipeline(tf, input_keys=list(batch), warn_fusion_breaks=False)
        params = compiled.draw(np.random.default_rng(42), shapes)

        out = compiled.apply_batch(batch, params, reference=False)
        assert len([c for c in calls if c[0] == "_canvas_view_kernel"]) == 1 and out["image"].shape[0] == 4, signature
        if paired:
            assert out["mask"].dtype == batch["mask"].dtype and out["mask"].shape[0] == 4
