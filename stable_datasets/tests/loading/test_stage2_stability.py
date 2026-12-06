"""Stage 2/3 stability: one CUDA stream per loader, clean worker shutdown, and the worker-side decode prepare."""

from __future__ import annotations

import pickle
import subprocess
import sys
import textwrap

import numpy as np
import pytest
import torch

import stable_datasets.transforms as T
from stable_datasets.loading import PlanLoader
from stable_datasets.loading._batches import PlanBatches, make_control
from stable_datasets.loading.engine import _select_site1_decode, fetch_batch_bytes
from stable_datasets.loading.plan import decode_plan_canvas, prepare_decode
from stable_datasets.loading.stages import StagedBatch, prefetch_cuda
from stable_datasets.tests.loading.test_cuda_stages import (
    FakeCuda,
    _fused_tf,
    _image_ds,
    _jpeg_planner_with,
    fake_cuda,  # noqa: F401
)


def test_prefetch_reuses_a_caller_owned_stream_across_iterations():
    rt, streams = FakeCuda(), {}
    for _ in range(3):
        source = iter([StagedBatch("ready", index=i) for i in range(2)])
        assert len(list(prefetch_cuda(source, lambda s: s, "cuda:0", runtime=rt, streams=streams))) == 2
    assert rt.streams_created == 1 and list(streams) == ["cuda:0"]
    list(prefetch_cuda(iter(()), lambda s: s, "cuda:1", runtime=rt, streams=streams))
    assert rt.streams_created == 2 and sorted(streams) == ["cuda:0", "cuda:1"]
    for _ in range(2):
        list(prefetch_cuda(iter(()), lambda s: s, "cuda", runtime=rt))
    assert rt.streams_created == 4


def test_dataset_loader_makes_one_cuda_stream_over_epochs_and_early_breaks(tmp_path, fake_cuda):  # noqa: F811
    ds = _image_ds(tmp_path, n=16)
    loader = ds.loader(4, transforms=_fused_tf(), device="cuda", workers=0, pin_memory=False)
    for _ in range(3):
        assert len(list(loader)) == 4
        for i, _batch in enumerate(loader):
            if i == 1:
                break
    assert fake_cuda.streams_created == 1
    assert len(loader._cuda_streams) == 1
    loader.close()
    assert fake_cuda.log[-1] == "sync loader"


def test_codec_loader_makes_one_cuda_stream_over_epochs(tmp_path, fake_cuda):  # noqa: F811
    tf = T.Compose(T.RandomResizedCrop(32, scale=(0.25, 0.75)), T.Flip(p=0.5), T.Normalize())
    planner, source = _jpeg_planner_with(tmp_path, tf)
    loader = PlanLoader(planner, source, batch_size=4, seed=55, device="cuda", workers=0, pin_memory=False)
    for epoch in range(3):
        loader.set_epoch(epoch)
        assert len(list(loader)) == 5
    assert fake_cuda.streams_created == 1
    loader.close()


def test_worker_init_registers_a_hard_exit_that_skips_native_teardown():
    code = textwrap.dedent(
        """
        import atexit
        from stable_datasets.loading._batches import worker_init
        atexit.register(lambda: print("full interpreter teardown"))
        worker_init(0)
        print("worker done", flush=False)
        """
    )
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == "worker done"


def _close_and_collect_exit_codes(loader):
    iterator = loader._data_loader._iterator
    procs = list(iterator._workers)
    loader.close()
    for p in procs:
        p.join(30)
    return [p.exitcode for p in procs]


def test_early_break_close_cycles_leave_no_aborted_workers(tmp_path):
    ds = _image_ds(tmp_path, n=40)
    tf = T.Compose(T.RandomResizedCrop(32, scale=(0.25, 0.75)), T.Flip(p=0.5), T.Normalize())
    planner, source = _jpeg_planner_with(tmp_path, tf, n=40)
    codes = []
    for cycle in range(3):
        for loader in (
            ds.loader(4, transforms=_fused_tf(), workers=2, shuffle=True, seed=cycle),
            PlanLoader(planner, source, batch_size=4, seed=cycle, workers=2),
        ):
            for i, _batch in enumerate(loader):
                if i == 1:
                    break
            codes += _close_and_collect_exit_codes(loader)
    assert codes == [0] * (2 * 2 * 3)


def _bytes_loader(tmp_path, tf, **kw):
    planner, source = _jpeg_planner_with(tmp_path, tf)
    return (
        planner,
        source,
        PlanLoader(planner, source, batch_size=4, seed=55, device="cuda", workers=0, pin_memory=False, **kw),
    )


def _staged_batches(loader, count):
    spec = PlanBatches(
        loader.planner, loader.source, 4, 55, make_control(0, 0, count, shared=False), loader.key, False, False, 0,
        "torch", None, "bytes", None,
    )  # fmt: skip
    return list(spec)


MV = T.MultiView(
    {
        "global": T.Compose(T.RandomResizedCrop(32, scale=(0.4, 1.0)), T.Flip(p=0.5), T.Normalize()),
        "local": T.Compose(T.RandomResizedCrop(16, scale=(0.1, 0.4)), T.Normalize()),
    }
)


def test_bytes_stage_ships_a_slim_plan_and_a_prepared_canvas(tmp_path, fake_cuda):  # noqa: F811
    planner, source, loader = _bytes_loader(tmp_path, MV)
    assert loader.codec_stage == "bytes"
    full_plan, buf, piece_start = fetch_batch_bytes(planner, source, 4, 55, 0)
    staged = _staged_batches(loader, 2)[0]
    assert staged.kind == "codec" and staged.canvas is not None
    assert len(staged.plan) == 4 and len(staged.plan.units.ids) == 0 and len(staged.plan.piece_unit) == 0
    assert staged.piece_start.numel() == 0
    assert all(
        isinstance(g.buf_off, torch.Tensor) and isinstance(g.out_off, torch.Tensor) for g in staged.canvas.groups
    )
    assert len(pickle.dumps(staged.plan)) < len(pickle.dumps(full_plan))
    np.testing.assert_array_equal(staged.buf.numpy(), buf)
    np.testing.assert_array_equal(staged.plan.base, full_plan.base)
    np.testing.assert_array_equal(staged.plan.record, full_plan.record)


@pytest.mark.parametrize("dct_scale", ["1/1", "auto"])
def test_decode_from_a_prepared_canvas_equals_decode_from_the_plan(tmp_path, dct_scale):
    from stable_datasets.codecs import RestartJpeg
    from stable_datasets.loading import Planner

    tf = T.Compose(T.RandomResizedCrop(32, scale=(0.25, 0.75)), T.Flip(p=0.5), T.Normalize())
    planner, source = _jpeg_planner_with(tmp_path, tf)
    planner = Planner(RestartJpeg(dct_scale=dct_scale), planner.records, tf, sampler=planner.sampler)
    sel = _select_site1_decode(planner, "cpu", False)
    plan, buf, piece_start = fetch_batch_bytes(planner, source, 4, 55, 0)
    prepared = prepare_decode(plan, planner, buf, piece_start, sel)
    assert prepared is not None
    prepared = prepared.to_tensors()
    plain = decode_plan_canvas(plan, planner, buf, piece_start, decode_fast=sel, device="cpu")
    fast = decode_plan_canvas(
        plan.slim(), planner, buf, np.zeros(0, np.int64), decode_fast=sel, device="cpu", prepared=prepared
    )
    for a, b in zip(plain[0].__dict__.values(), fast[0].__dict__.values()):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))


def test_sampling_ratios_equal_the_scalar_rule():
    rng = np.random.default_rng(0)
    shapes = rng.integers(8, 4000, (3000, 2))
    for size, scale, ratio in [
        (224, (0.08, 1.0), (3 / 4, 4 / 3)),
        (96, (0.05, 0.32), (3 / 4, 4 / 3)),
        (32, (0.25, 0.75), (0.5, 2.0)),
    ]:
        op = T.RandomResizedCrop(size, scale=scale, ratio=ratio)
        np.testing.assert_array_equal(op.sampling_ratios(shapes), [op.sampling_ratio(s) for s in shapes])
