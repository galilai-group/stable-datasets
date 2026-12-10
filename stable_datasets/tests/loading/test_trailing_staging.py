"""Trailing ops take their parameters from one staged buffer instead of uploading each array on its own."""

from __future__ import annotations

import numpy as np
import pytest
import torch

import stable_datasets.transforms as T
from stable_datasets.loading.engine import prepare_site2
from stable_datasets.tests.loading.test_site2_host import (  # noqa: F401
    CHAINS,
    _canvas_and_params,
    _run,
    fake_triton,
)
from stable_datasets.transforms.kernels import run_trailing_ops
from stable_datasets.transforms.kernels.trailing import stage_trailing, trailing_arrays
from stable_datasets.transforms.kernels.views import runners
from stable_datasets.transforms.ops._pixel import block_images
from stable_datasets.transforms.ops.base import CPU_BLOCK_BYTES


B = 6


def _ops():
    return [
        T.ColorJitter(0.4, 0.4, 0.4, 0.1, p=0.8, gray_p=0.3),
        T.Grayscale(p=0.5),
        T.Solarize(0.5, p=0.5),
        T.GaussianBlur(5, p=0.5),
        T.Flip(p=0.5),
        T.Normalize(),
    ]


def _params(ops, seed=3):
    rng = np.random.default_rng(seed)
    shapes = np.full((B, 2), 16)
    return [op.draw(rng, shapes) for op in ops]


def _x(dtype):
    g = torch.Generator().manual_seed(0)
    x = torch.rand(B, 3, 16, 16, generator=g)
    return (x * 255).to(torch.uint8) if dtype == torch.uint8 else x


@pytest.mark.parametrize("dtype, seed", [(torch.float32, 3), (torch.uint8, 4)])
def test_staged_trailing_ops_equal_per_op_uploads(dtype, seed):
    ops = _ops()
    params = _params(ops, seed)
    x = _x(dtype)
    plain = run_trailing_ops(ops, params, x, staged={})
    staged = stage_trailing(trailing_arrays(ops, params), "cpu")
    assert staged
    got = run_trailing_ops(ops, params, x, staged=staged)
    assert got.dtype == plain.dtype and torch.equal(got, plain)


@pytest.mark.parametrize("dtype", [torch.float32, torch.uint8])
def test_a_cpu_chain_runs_chunk_by_chunk_into_one_output_and_matches_per_sample(dtype):
    ops = [T.RandAugment(2, 9), T.GaussianNoise(0.1, clip=True, time_axis=None), T.Normalize(), T.RandomErasing(0.5)]
    b, side = 7, 160  # 3 * 160 * 160 float32 pixels is 307 KB: three images to a 1 MiB chunk, so chunks of 3, 3 and 1
    rng = np.random.default_rng(1)
    params = [op.draw(rng, np.full((b, 2), side)) for op in ops]
    x = (torch.rand(b, 3, side, side, generator=torch.Generator().manual_seed(2)) * 255).to(torch.uint8)
    x = x if dtype == torch.uint8 else x.float().div(255)
    assert 1 < block_images(x, CPU_BLOCK_BYTES) < b
    got = run_trailing_ops(ops, params, x, staged={})
    assert got.shape == (b, 3, side, side) and got.dtype == torch.float32 and got.data_ptr() != x.data_ptr()
    for i in range(b):
        want = x[i]
        for op, p in zip(ops, params):
            want = op.apply(want, p, i)
        assert torch.equal(got[i], want), i


def test_blur_stages_its_active_index_only_when_some_but_not_all_samples_blur():
    blur = T.GaussianBlur(5, p=0.5)
    some = {"sigma": np.array([0.0, 1.2, 0.0, 0.8], dtype=np.float32)}
    assert "active_idx" in blur.device_arrays(some)
    np.testing.assert_array_equal(blur.device_arrays(some)["active_idx"], [1, 3])
    assert "active_idx" not in blur.device_arrays({"sigma": np.ones(4, np.float32)})
    assert "active_idx" not in blur.device_arrays({"sigma": np.zeros(4, np.float32)})
    x = _x(torch.float32)[:4]
    got = run_trailing_ops([blur], [some], x, staged=stage_trailing(trailing_arrays([blur], [some]), "cpu"))
    assert torch.equal(got, run_trailing_ops([blur], [some], x, staged={}))
    assert torch.equal(got[0], x[0]) and not torch.equal(got[1], x[1])


@pytest.fixture
def count_host_tensors(monkeypatch):
    counts = {"n": 0}
    for name in ("as_tensor", "tensor"):
        orig = getattr(torch, name)

        def counted(*a, _orig=orig, **kw):
            counts["n"] += 1
            return _orig(*a, **kw)

        monkeypatch.setattr(torch, name, counted)
    return counts


def test_a_staged_trailing_chain_makes_no_host_tensor(count_host_tensors):
    ops = _ops()
    params = _params(ops)
    x = _x(torch.float32)
    staged = stage_trailing(trailing_arrays(ops, params), "cpu")
    run_trailing_ops(ops, params, x, staged=staged)  # warm the cached constants
    count_host_tensors["n"] = 0
    run_trailing_ops(ops, params, x, staged=staged)
    assert count_host_tensors["n"] == 0
    run_trailing_ops(ops, params, x, staged={})
    assert count_host_tensors["n"] >= 6  # the same chain uploaded array by array


def test_worker_packed_launches_carry_every_branch_trailing_arrays(tmp_path, fake_triton, monkeypatch):  # noqa: F811
    _, counts = fake_triton
    tf = CHAINS["multiview"]()
    planner, plan, canvas, params, prepared, view_plan = _canvas_and_params(tmp_path, tf, "1/1")
    launches = prepare_site2(plan, planner, prepared, view_plan)
    seen = []
    monkeypatch.setattr(runners, "run_trailing_ops", lambda ops, params, x, **kw: seen.append((ops, params, kw)) or x)
    counts["host_tensors"] = 0
    _run(canvas, view_plan, params, plan, launches=launches)
    assert counts["host_tensors"] == 0
    with_trailing = [i for i, b in enumerate(view_plan.branches) if b.trailing_indices]
    assert with_trailing and len(seen) == len(with_trailing)
    assert all(kw["staged"] is not None for _, _, kw in seen)
    for i, (ops, p, kw) in zip(with_trailing, seen):
        want = trailing_arrays(ops, p)
        assert kw["staged"].keys() == want.keys() == launches.launch(i).trailing.keys()
        for j, named in want.items():
            assert kw["staged"][j].keys() == named.keys()
            for name, a in named.items():
                np.testing.assert_array_equal(kw["staged"][j][name].numpy(), a)
    assert any("sigma" in named for _, _, kw in seen for named in kw["staged"].values())


@pytest.mark.parametrize(
    "op",
    [
        T.GaussianNoise(std=0.3, p=0.7),
        T.RandomScale(scale=(0.5, 1.5), p=0.7, per_channel=True),
        T.RandomGain(gain_db=(-6.0, 6.0), p=0.7),
    ],
    ids=lambda op: type(op).__name__ + str(getattr(op, "per_channel", "")),
)
def test_whole_batch_ops_read_staged_parameters_and_match_plain_uploads(op, count_host_tensors):
    from stable_datasets.transforms.kernels.trailing import apply_staged
    from stable_datasets.transforms.ops import staged_params

    rng = np.random.default_rng(1)
    params = op.draw(rng, np.full((B, 1), 40))
    xs = torch.randn(B, 40, 3)
    plain = op.apply_batch_tensor(xs, params)
    assert torch.equal(apply_staged(op, xs, params), plain)  # CPU: passthrough
    arrays = op.device_arrays(params)
    assert arrays
    staged = stage_trailing({0: arrays}, "cpu")[0]
    with staged_params(staged):
        count_host_tensors["n"] = 0
        got = op.apply_batch_tensor(xs, params)
    assert count_host_tensors["n"] == 0 and torch.equal(got, plain)
