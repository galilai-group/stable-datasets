"""Image columns a fused view reads are decoded to ``uint8``: the views crop and resample the decoded pixels directly."""

from __future__ import annotations

import numpy as np
import pytest
import torch

import stable_datasets.transforms as T
from stable_datasets.core.schema import Features, Image, Value
from stable_datasets.loading import engine
from stable_datasets.tests.loading.test_cuda_stages import _image_ds, _same, fake_cuda  # noqa: F401
from stable_datasets.tests.loading.test_plan_loader_unified import _make_lance_dataset


def _ragged_ds(tmp_path, n=8):
    rng = np.random.default_rng(0)
    features = Features({"image": Image(encode_format="PNG"), "id": Value("int64")})
    rows = [{"image": rng.integers(0, 256, (40 + 4 * (i % 3), 48 + 6 * (i % 2), 3), dtype=np.uint8), "id": i}
            for i in range(n)]  # fmt: skip
    return _make_lance_dataset(tmp_path, features, rows)


def _tf():
    return T.Compose(T.RandomResizedCrop(16), T.Flip(p=0.5), T.Normalize())


def test_image_format_uint8_is_the_chw_pixels_as_decoded():
    from io import BytesIO

    from PIL import Image as PILImage

    pixels = np.random.default_rng(0).integers(0, 256, (5, 7, 3), dtype=np.uint8)
    buf = BytesIO()
    PILImage.fromarray(pixels).save(buf, "PNG")
    feature = Image()
    got = feature.format(buf.getvalue(), format_type="uint8")
    assert got.dtype == torch.uint8 and tuple(got.shape) == (3, 5, 7)
    assert torch.equal(got.permute(1, 2, 0), torch.from_numpy(pixels))
    assert torch.equal(feature.format(buf.getvalue(), format_type="torch"), got.float().div(255))


def test_ragged_images_reach_the_fused_view_as_uint8(tmp_path):
    ds = _ragged_ds(tmp_path)
    loader = ds.loader(4, transforms=_tf(), shuffle=True, seed=5)
    spec = loader._dataset_spec
    assert spec.uint8_columns == ("image",)
    samples, rng = engine._read_dataset_samples(spec, 0)
    assert len({s["image"].shape for s in samples}) > 1 and all(s["image"].dtype == torch.uint8 for s in samples)
    batch, _ = engine._try_dataset_site2_batch(samples, spec, rng)
    assert batch is not None and batch["image"].dtype == torch.float32
    ref = list(ds.loader(4, transforms=_tf(), shuffle=True, seed=5, reference=True))
    for a, b in zip(loader, ref):
        _same(a, b, atol=1e-5)


def test_a_batch_whose_view_does_not_run_gets_the_float_images_of_the_torch_format(tmp_path, monkeypatch):
    ds = _ragged_ds(tmp_path)
    monkeypatch.setattr(engine, "execute_view_fast_dict", lambda *a, **k: None)
    got = list(ds.loader(4, transforms=_tf(), shuffle=True, seed=5))
    ref = list(ds.loader(4, transforms=_tf(), shuffle=True, seed=5, reference=True))
    for a, b in zip(got, ref):
        _same(a, b, atol=0)


def test_images_stay_float32_without_a_fused_view_to_read_them(tmp_path):
    ds = _ragged_ds(tmp_path)
    assert ds.loader(4, transforms=_tf(), reference=True)._dataset_spec.uint8_columns == ()
    assert ds.loader(4)._dataset_spec.uint8_columns == ()
    custom = T.Compose(lambda x: x * 0.5, T.RandomResizedCrop(16), T.Normalize())
    loader = ds.loader(4, transforms=custom, warn_fusion_breaks=False)
    assert loader._dataset_spec.uint8_columns == ()
    assert next(iter(loader))["image"].dtype == torch.float32


def test_cuda_stage_ships_uint8_canvases(tmp_path, fake_cuda):  # noqa: F811
    ds = _ragged_ds(tmp_path)
    loader = ds.loader(4, transforms=_tf(), device="cuda", pin_memory=False, seed=5)
    spec = loader._dataset_spec
    assert spec.cuda is not None and spec.uint8_columns == ("image",)
    samples, rng = engine._read_dataset_samples(spec, 0)
    staged = engine._stage_dataset_samples(samples, spec, rng)
    assert staged.kind == "view" and staged.src["image"].canvas.dtype == torch.uint8


def test_a_prefix_keeps_float_images_for_its_per_sample_ops(tmp_path, fake_cuda):  # noqa: F811
    ds = _image_ds(tmp_path, n=8)
    prefixed = T.Compose(lambda x: x * 0.5, T.RandomResizedCrop(16), T.Flip(p=0.5), T.Normalize())
    loader = ds.loader(4, transforms=prefixed, device="cuda", pin_memory=False, warn_fusion_breaks=False)
    assert loader._dataset_spec.cuda.prefix is not None and loader._dataset_spec.uint8_columns == ()


@pytest.mark.parametrize("workers", [0, 2])
def test_uint8_decode_gives_the_same_batches_for_any_worker_count(tmp_path, workers):
    ds = _ragged_ds(tmp_path, n=16)
    kw = {"transforms": _tf(), "shuffle": True, "seed": 3}
    want = list(ds.loader(4, workers=0, **kw))
    loader = ds.loader(4, workers=workers, **kw)
    try:
        for a, b in zip(list(loader), want):
            _same(a, b, atol=0)
    finally:
        loader.close()
