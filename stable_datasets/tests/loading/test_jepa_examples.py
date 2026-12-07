"""The LeJEPA, LeVJEPA and EEG-JEPA end-to-end examples: no repeated ``source=``, no ``rename_column``, fully fused.

Each example is written the way a user would write it for ImageNet-100, SSv2 and SeizuresNeonatal; the datasets here
share their schemas. ``fake_cuda`` (see ``test_cuda_stages``) makes ``explain()`` report the real CUDA-stream plan on
a CPU host; the batches are produced by spawned CPU workers.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest
import torch
import torchvision.transforms.v2 as tv

import stable_datasets.transforms as T
from stable_datasets.core.schema import ClassLabel, Features, Image, Sequence, Value
from stable_datasets.tests.loading.test_cuda_modalities import _video_ds
from stable_datasets.tests.loading.test_cuda_stages import fake_cuda  # noqa: F401
from stable_datasets.tests.loading.test_plan_loader_unified import _make_lance_dataset


use_fake_cuda = pytest.mark.usefixtures("fake_cuda")


@pytest.fixture(autouse=True)
def _no_fusion_breaks():
    with warnings.catch_warnings():
        warnings.simplefilter("error", T.FusionBreakWarning)
        yield


def _imagenet_like(tmp_path, n=12, size=64):
    rng = np.random.default_rng(0)
    features = Features({"image": Image(encode_format="PNG"), "label": ClassLabel(names=["a", "b", "c"])})
    rows = [{"image": rng.integers(0, 256, (size, size, 3), dtype=np.uint8), "label": i % 3} for i in range(n)]
    return _make_lance_dataset(tmp_path, features, rows)


def _seizures_like(tmp_path, n=6, t=600, c=5):
    rng = np.random.default_rng(1)
    features = Features(
        {
            "series": Sequence(Sequence(Value("float32"))),
            "annotations": Sequence(Sequence(Value("int32"))),
            "subject_id": Value("int32"),
        }
    )
    rows = []
    for i in range(n):
        x = rng.standard_normal((t + 32 * i, c)).astype(np.float32) * (1 + i)
        x[40:46, 1] = np.nan
        rows.append(
            {"series": x.tolist(), "annotations": np.zeros((t + 32 * i, 1), np.int32).tolist(), "subject_id": i}
        )
    return _make_lance_dataset(tmp_path, features, rows)


def _first_batch(loader):
    """Drain a finite loader (workers exit on their own) and return its first batch."""
    batches = list(loader)
    loader.close()
    return batches[0]


def _ssl_view(size, scale, *, blur_p, solarize_p):
    return T.Compose(
        T.RandomResizedCrop(size, scale=scale),
        T.Flip(p=0.5),
        T.ColorJitter(0.4, 0.4, 0.2, 0.1, p=0.8),
        T.Grayscale(p=0.2),
        T.GaussianBlur(kernel_size=7, sigma=(0.1, 2.0), p=blur_p),
        T.Solarize(threshold=0.5, p=solarize_p),
        T.Normalize(),
    )


def _lejepa_tf():
    return T.MultiView(
        [
            _ssl_view(32, (0.3, 1.0), blur_p=1.0, solarize_p=0.0),
            _ssl_view(32, (0.3, 1.0), blur_p=0.1, solarize_p=0.2),
            *[_ssl_view(16, (0.05, 0.3), blur_p=0.5, solarize_p=0.0) for _ in range(2)],
        ]
    )


def _tv_lejepa_tf():
    """Plain torchvision ops with ``RandomApply``: lowered and folded into the same fused dense SSL view."""
    return T.Compose(
        tv.RandomResizedCrop(32, scale=(0.3, 1.0), antialias=True),
        tv.RandomHorizontalFlip(0.5),
        tv.RandomApply([tv.ColorJitter(0.4, 0.4, 0.2, 0.1)], p=0.8),
        tv.RandomGrayscale(0.2),
        tv.RandomApply([tv.GaussianBlur(7, sigma=(0.1, 2.0))], p=0.5),
        tv.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    )


@use_fake_cuda
def test_lejepa_multicrop_and_torchvision_random_apply_fuse_on_the_cuda_stream(tmp_path):
    ds = _imagenet_like(tmp_path)
    loader = ds.loader(4, transforms=_lejepa_tf(), shuffle=True, seed=0, drop_last=True, device="cuda", workers=2)
    text = str(loader.explain())
    assert "img2d.dense_ssl" in text and "CUDA stage on a dedicated stream" in text
    loader.close()
    tv_loader = ds.loader(4, transforms=_tv_lejepa_tf(), device="cuda", workers=2, shuffle=True, seed=0)
    tv_text = str(tv_loader.explain())
    assert "img2d.dense_ssl" in tv_text and "cpu-only" not in tv_text
    tv_loader.close()

    batch = _first_batch(
        ds.loader(4, transforms=_lejepa_tf(), shuffle=True, seed=0, drop_last=True, workers=2, batches=1)
    )
    shapes = [tuple(v["image"].shape) for v in batch["views"]]
    assert shapes == [(4, 3, 32, 32)] * 2 + [(4, 3, 16, 16)] * 2
    assert set(batch) == {"views"}
    assert all(torch.isfinite(v["image"]).all() and v["label"].shape == (4,) for v in batch["views"])


def _clip_view(size, scale, *extra):
    return T.Compose(
        T.RandomResizedCrop(size, scale=scale),
        T.Flip(p=0.5),
        T.ColorJitter(0.4, 0.4, 0.2, 0.1, p=0.8),
        T.Grayscale(p=0.2),
        T.Normalize(),
        *extra,
    )


def _levjepa_tf():
    return T.MultiView(
        {
            "context": _clip_view(
                16,
                (0.3, 1.0),
                T.PatchMask(8, keep_ratio=0.25, tubelet_size=2, target="tokens", mask_target="keep_idx"),
            ),
            "target": _clip_view(16, (0.3, 1.0)),
        }
    )


@use_fake_cuda
def test_levjepa_tubelet_context_and_dense_target_fuse_without_source_kwargs(tmp_path):
    ds = _video_ds(tmp_path, n=4, frames=8, size=32)
    kw = {"frames": 4, "stride": 1, "shuffle": True, "seed": 0, "drop_last": True}
    loader = ds.loader(2, transforms=_levjepa_tf(), device="cuda", workers=2, **kw)
    text = str(loader.explain())
    assert "video.sparse_patches" in text and "video.dense_clips" in text
    loader.close()

    batch = _first_batch(ds.loader(2, transforms=_levjepa_tf(), workers=2, **kw, batches=1))
    ctx, tgt = batch["context"], batch["target"]
    assert tuple(ctx["tokens"].shape) == (2, 2, 3 * 2 * 8 * 8) and tuple(ctx["keep_idx"].shape) == (2, 2)
    assert tuple(tgt["video"].shape) == (2, 4, 3, 16, 16)
    assert torch.isfinite(ctx["tokens"]).all()


@pytest.mark.parametrize("cuda", [False, True], ids=["host", "cuda_stream"])
@pytest.mark.parametrize("named", [False, True], ids=["list", "named"])
def test_every_view_of_a_loader_batch_carries_the_label_and_row_index(tmp_path, request, cuda, named):
    if cuda:
        request.getfixturevalue("fake_cuda")
    ds = _imagenet_like(tmp_path)
    ds = ds.add_column("sample_idx", list(range(len(ds))))
    view = lambda: _ssl_view(32, (0.3, 1.0), blur_p=0.0, solarize_p=0.0)  # noqa: E731
    tf = T.MultiView({"student": view(), "teacher": view()}) if named else T.MultiView([view(), view()])
    kw = {"device": "cuda"} if cuda else {}
    batch = _first_batch(ds.loader(4, transforms=tf, shuffle=False, workers=2, drop_last=True, batches=1, **kw))
    assert set(batch) == ({"student", "teacher"} if named else {"views"})
    views = list(batch.values()) if named else batch["views"]
    assert len(views) == 2
    for v in views:
        assert set(v) == {"image", "label", "sample_idx"}
        assert v["sample_idx"].tolist() == [0, 1, 2, 3] and v["label"].tolist() == [0, 1, 2, 0]
        assert tuple(v["image"].shape) == (4, 3, 32, 32)


WIN = 128


def bandstop_50hz(x):
    a = np.asarray(x, dtype=np.float32)
    return torch.from_numpy(a - np.nanmean(a, axis=0, keepdims=True))


def _eeg_tf(scaler):
    def window():
        return [T.RandomCrop1D(WIN), T.NanFill(strategy="ffill"), scaler]

    context = T.Compose(
        *window(),
        T.GaussianNoise(0.05, p=0.5),
        T.RandomScale((0.8, 1.2), p=0.5, per_channel=True, channel_axis=-1),
        T.PatchMask1D(16, keep_ratio=0.5, mask_target="keep_idx"),
    )
    return T.MultiView({"context": context, "target": T.Compose(*window())})


def _eeg_custom_tf():
    return T.Compose(
        T.RandomCrop1D(WIN),
        bandstop_50hz,
        T.NanFill(strategy="ffill"),
        T.InstanceNorm1D(),
        T.GaussianNoise(0.05, p=0.5),
        warn_fusion_breaks=False,
    )


@use_fake_cuda
def test_eegjepa_series_inference_and_sparse_1d_masking_fuse_on_ts1d(tmp_path):
    ds = _seizures_like(tmp_path)
    scaler = T.ZScoreScaler(channel_axis=-1).fit(ds, column="series")
    kw = {"columns": ["series"], "shuffle": True, "seed": 0}
    loader = ds.loader(3, transforms=_eeg_tf(scaler), device="cuda", workers=2, **kw)
    assert "ts1d.window_norm_aug" in str(loader.explain())
    loader.close()

    batch = _first_batch(ds.loader(3, transforms=_eeg_tf(scaler), workers=2, **kw, batches=1))
    ctx, tgt = batch["context"], batch["target"]
    assert tuple(tgt["series"].shape) == (3, WIN, 5)
    assert tuple(ctx["series"].shape) == (3, 4, 5 * 16) and tuple(ctx["keep_idx"].shape) == (3, 4)
    assert torch.isfinite(ctx["series"]).all() and torch.isfinite(tgt["series"]).all()


@use_fake_cuda
def test_eegjepa_bare_callable_binds_to_series_without_rename_column(tmp_path):
    ds = _seizures_like(tmp_path)
    loader = ds.loader(3, transforms=_eeg_custom_tf(), columns=["series"], device="cuda", workers=2)
    text = str(loader.explain())
    assert "cpu-only op <callable bandstop_50hz>" in text and "ts1d.window_norm_aug" in text
    loader.close()

    batch = _first_batch(ds.loader(3, transforms=_eeg_custom_tf(), columns=["series"], workers=2, batches=1))
    assert tuple(batch["series"].shape) == (3, WIN, 5) and torch.isfinite(batch["series"]).all()
