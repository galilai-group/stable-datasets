"""``PlanLoader`` across modalities (image, audio / 1D series, text tokens), optimization levels and array backends.

Every case is a real Lance (or restart-JPEG) store under ``tmp_path`` read by a real loader. ``workers=0`` and spawned
workers must agree bit for bit; ``reference=True`` (``optimize="off"``) is the oracle for the fused FAST paths; the JAX
backend must match the torch one (skipped where ``jax`` is not installed).
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest
import torch

import stable_datasets.transforms as T
from stable_datasets.tests.scenarios import _support as S


SEED = 3


def _scale_down(x):
    """A plain callable no translator lowers: it breaks fusion (module level, so spawned workers can import it)."""
    return x * 0.5


def _audio_mel_tf():
    return T.Compose(
        T.RandomCrop1D(2048),
        T.LogMelSpectrogram(sample_rate=16000, n_fft=256, hop_length=128, n_mels=16),
        T.TimeMask(8, p=1.0),
        T.FreqMask(4, p=1.0),
        warn_fusion_breaks=False,
    )


def _audio_gain_tf():
    return T.Compose(T.RandomCrop1D(2048), T.RandomGain((-3.0, 3.0)), T.PolarityInvert(0.5), warn_fusion_breaks=False)


def _eeg_tf():
    return T.Compose(
        T.RandomCrop1D(128),
        T.NanFill(strategy="ffill"),
        T.InstanceNorm1D(),
        T.PatchMask1D(16, keep_ratio=0.5, mask_target="keep_idx"),
        warn_fusion_breaks=False,
    )


def _token_tf():
    return T.Compose(
        T.TokenWindow(64),
        T.TokenMask(mask_token_id=99, mask_ratio=0.25, vocab_size=100, mask_target="mask"),
        warn_fusion_breaks=False,
    )


def _tv_tf():
    tv = pytest.importorskip("torchvision.transforms.v2")
    return T.Compose(
        tv.RandomResizedCrop(16, scale=(0.5, 1.0), antialias=True),
        tv.RandomHorizontalFlip(),
        tv.Normalize([0.5] * 3, [0.5] * 3),
    )


def _callable_tf():
    return T.Compose(T.RandomResizedCrop(16, scale=(0.5, 1.0)), T.Normalize(), _scale_down, warn_fusion_breaks=False)


# case name -> (dataset fixture, transform factory, extra loader kwargs)
CASES = {
    "image": ("image_ds", lambda: S.aug_tf(16), {}),
    "dino": ("image_ds", lambda: S.dino_tf(24, 12), {}),
    "jpeg-store": ("jpeg_store_ds", lambda: S.aug_tf(16), {}),
    "audio-mel": ("audio_ds", _audio_mel_tf, {}),
    "audio-gain": ("audio_ds", _audio_gain_tf, {}),
    "waveform": ("wave_ds", _audio_mel_tf, {}),
    "eeg": ("eeg_ds", _eeg_tf, {"columns": ["series", "id"]}),
    "tokens": ("token_ds", _token_tf, {}),
    "callable": ("image_ds", _callable_tf, {}),
    "torchvision": ("image_ds", _tv_tf, {}),
}
# the codec-plan (planner) path names the physical row ``record`` instead of carrying the ``id`` column
ID_KEY = {"jpeg-store": "record"}


def _loader(request, make_loader, case, bs=4, **kw):
    fixture, tf, extra = CASES[case]
    ds = request.getfixturevalue(fixture)
    return make_loader(ds, bs, transforms=tf(), shuffle=True, seed=SEED, **extra, **kw)


def _n_rows(request, case):
    return len(request.getfixturevalue(CASES[case][0]))


# -- spawned workers, every modality at once -------------------------------------------------------------------------------
def test_every_modality_matches_in_process_with_spawned_workers(request, make_loader):
    pytest.importorskip("torchvision")
    names = ["image", "jpeg-store", "audio-mel", "eeg", "tokens", "callable"]
    workers = {name: _loader(request, make_loader, name, workers=1) for name in names}
    iters = {name: iter(loader) for name, loader in workers.items()}
    firsts = S.first_batches(iters.values())  # one batch of each: all the workers spawn together
    for name, first in zip(names, firsts):
        got = [first, *iters[name]]
        want = S.drain(_loader(request, make_loader, name, workers=0))
        S.assert_batches_equal(got, want, f"{name}: workers=1 vs workers=0")
        key = ID_KEY.get(name, "id")
        n = _n_rows(request, name)
        if name in ("image", "jpeg-store", "callable"):
            assert sorted(S.batch_ids(got, key)) == list(range(n)), f"{name}: every sample exactly once"
        assert all(
            torch.isfinite(t).all()
            for b in got
            for _, t in S.leaves(b)
            if isinstance(t, torch.Tensor) and t.dtype.is_floating_point
        )


# -- optimize modes ------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("optimize", ["exact", "approx", "off"])
@pytest.mark.parametrize("case", ["image", "audio-mel", "audio-gain", "waveform", "eeg", "tokens"])
def test_optimize_modes_match_the_reference_off_the_jpeg_path(request, make_loader, case, optimize):
    loader = _loader(request, make_loader, case, workers=0, optimize=optimize)
    assert loader.optimization.mode == optimize
    ref = S.drain(_loader(request, make_loader, case, workers=0, reference=True))
    S.assert_batches_close(S.drain(loader), ref, atol=1e-4, what=f"{case} optimize={optimize}")


def test_optimize_exact_is_lossless_and_approx_is_a_bounded_dct_downscale(jpeg_store_ds, make_loader):
    def run(**kw):
        loader = make_loader(jpeg_store_ds, 4, transforms=S.aug_tf(16), shuffle=True, seed=SEED, **kw)
        return loader, S.drain(loader)

    ref_loader, ref = run(reference=True)
    exact_loader, exact = run(optimize="exact")
    approx_loader, approx = run(optimize="approx")
    assert "dct_scale=1/1" in str(exact_loader.explain()) and "cpu_canvas_dct_auto" in str(approx_loader.explain())
    assert "decode stage reference" in str(ref_loader.explain())

    S.assert_batches_close(exact, ref, atol=1e-4, what="exact vs reference")
    assert S.batch_ids(approx, "record") == S.batch_ids(exact, "record"), "approximation never changes sampling"
    errors = [
        (x - y).abs()
        for a, b in zip(approx, exact)
        for (_, x), (_, y) in zip(S.leaves(a), S.leaves(b))
        if isinstance(x, torch.Tensor) and x.dtype.is_floating_point
    ]
    assert max(e.max().item() for e in errors) < 0.1 and np.mean([e.mean().item() for e in errors]) < 0.01

    _, disabled = run(optimize="approx", disable={"dct_downscale"})
    S.assert_batches_close(disabled, exact, atol=1e-4, what="approx minus dct_downscale is exact")


# -- external callables: auto-translation and fusion breaks --------------------------------------------------------------
def test_torchvision_callables_translate_into_fused_ops_without_warnings(image_ds, make_loader):
    tv = pytest.importorskip("torchvision.transforms.v2")
    ext = T.Compose(
        tv.RandomResizedCrop(16, scale=(0.5, 1.0), antialias=True),
        tv.RandomHorizontalFlip(),
        tv.ColorJitter(0.2, 0.2, 0.2),
        tv.Normalize([0.5] * 3, [0.5] * 3),
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error", T.FusionBreakWarning)
        loader = image_ds.loader(4, transforms=ext, shuffle=True, seed=SEED, workers=0)
        batches = S.drain(loader)
    assert loader.view_fast is not None and loader.view_fast.matched and "dense_ssl" in str(loader.explain())
    assert sorted(S.batch_ids(batches)) == list(range(50))
    assert all(tuple(b["image"].shape[1:]) == (3, 16, 16) for b in batches)
    again = S.drain(image_ds.loader(4, transforms=ext, shuffle=True, seed=SEED, workers=0))
    S.assert_batches_equal(batches, again, "translated torchvision ops are deterministic")


def test_a_plain_callable_warns_once_and_runs_exactly_where_it_is_written(image_ds, make_loader):
    tf = T.Compose(T.RandomResizedCrop(16, scale=(0.5, 1.0)), T.Normalize(), _scale_down)
    with pytest.warns(T.FusionBreakWarning, match="_scale_down") as caught:
        loader = image_ds.loader(4, transforms=tf, shuffle=True, seed=SEED)
    assert len([w for w in caught if issubclass(w.category, T.FusionBreakWarning)]) == 1
    with warnings.catch_warnings():
        warnings.simplefilter("error", T.FusionBreakWarning)
        got = S.drain(loader)  # no per-batch spam

    base = T.Compose(T.RandomResizedCrop(16, scale=(0.5, 1.0)), T.Normalize(), warn_fusion_breaks=False)
    want = S.drain(make_loader(image_ds, 4, transforms=base, shuffle=True, seed=SEED))
    for g, w in zip(got, want):
        assert torch.allclose(g["image"], w["image"] * 0.5, atol=1e-6), "the callable runs after the fused ops"

    with warnings.catch_warnings():
        warnings.simplefilter("error", T.FusionBreakWarning)
        silent = image_ds.loader(4, transforms=tf, warn_fusion_breaks=False, shuffle=True, seed=SEED)
        S.assert_batches_equal(S.drain(silent), got, "warnings never change the output")
        flag = image_ds.loader(4, transforms=_callable_tf(), shuffle=True, seed=SEED)
        S.assert_batches_equal(S.drain(flag), got, "Compose(warn_fusion_breaks=False) is silent too")


@pytest.mark.parametrize("optimize", ["exact", "approx", "off"])
def test_callables_match_reference_for_every_optimize_level(image_ds, make_loader, optimize):
    got = S.drain(make_loader(image_ds, 4, transforms=_callable_tf(), shuffle=True, seed=SEED, optimize=optimize))
    ref = S.drain(make_loader(image_ds, 4, transforms=_callable_tf(), shuffle=True, seed=SEED, reference=True))
    S.assert_batches_close(got, ref, atol=1e-4, what=f"callable pipeline optimize={optimize}")


# -- JAX parity ----------------------------------------------------------------------------------------------------------
def _to_numpy(batch):
    return {k: np.asarray(v) for k, v in batch.items() if not isinstance(v, (list, dict))}


@pytest.mark.parametrize("case", ["image", "audio-mel", "audio-gain", "eeg", "tokens"])
def test_jax_backend_matches_torch(request, make_loader, case):
    jax = pytest.importorskip("jax")
    torch_batches = S.drain(_loader(request, make_loader, case, workers=0))
    jax_batches = S.drain(_loader(request, make_loader, case, workers=0, backend="jax"))
    assert len(jax_batches) == len(torch_batches)
    for tb, jb in zip(torch_batches, jax_batches):
        assert isinstance(jb["id"], jax.Array)
        got = _to_numpy(jb)
        for key, want in tb.items():
            value = got[key]
            if key == "image":  # jax defaults to NHWC
                value = value.transpose(0, 3, 1, 2)
            want = want.numpy()
            assert value.shape == want.shape, key
            if want.dtype.kind == "f":
                np.testing.assert_allclose(value, want, atol=1e-3, rtol=1e-3, err_msg=key)
            else:
                np.testing.assert_array_equal(value, want, err_msg=key)


def test_jax_backend_with_spawned_workers_and_layouts(image_ds, make_loader):
    jax = pytest.importorskip("jax")
    kw = {"shuffle": True, "seed": SEED, "transforms": S.aug_tf(16)}
    nhwc = make_loader(image_ds, 8, workers=1, backend="jax", **kw)
    nchw = make_loader(image_ds, 8, workers=0, backend="jax", layout="NCHW", **kw)
    oracle = make_loader(image_ds, 8, workers=0, **kw)
    a, b, c = S.drain(nhwc), S.drain(nchw), S.drain(oracle)
    assert sorted(i for x in a for i in np.asarray(x["id"]).tolist()) == list(range(50))
    for x, y, z in zip(a, b, c):
        assert isinstance(x["image"], jax.Array) and x["image"].shape[-1] == 3
        np.testing.assert_allclose(np.asarray(x["image"]).transpose(0, 3, 1, 2), z["image"].numpy(), atol=1e-3)
        np.testing.assert_allclose(np.asarray(y["image"]), z["image"].numpy(), atol=1e-3)
