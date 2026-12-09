"""``warn_fusion_breaks`` on ``PlanLoader`` / ``PlanLoader.from_dataset`` / ``ds.loader`` and custom-callable loading."""

from __future__ import annotations

import sys
import warnings

import numpy as np
import pytest
import torch

import stable_datasets.transforms as T
from stable_datasets.core.schema import ClassLabel, Features, Image
from stable_datasets.loading import PlanLoader
from stable_datasets.tests.loading.test_plan_loader_unified import _make_lance_dataset


@pytest.fixture
def ds(tmp_path):
    rng = np.random.default_rng(0)
    features = Features({"image": Image(encode_format="PNG"), "label": ClassLabel(names=["cat", "dog"])})
    rows = [{"image": rng.integers(0, 256, (32, 32, 3), dtype=np.uint8), "label": i % 2} for i in range(8)]
    return _make_lance_dataset(tmp_path, features, rows)


def _tf(**kw):
    return T.Compose(T.RandomCrop(16), lambda x: x * 0.5, **kw)


def test_loader_warns_once_for_fusion_breaks_by_default(ds):
    for reference in (False, True):
        with pytest.warns(T.FusionBreakWarning, match="<lambda>") as rec:
            loader = ds.loader(4, transforms=_tf(), shuffle=False, reference=reference)
        assert len([w for w in rec if issubclass(w.category, T.FusionBreakWarning)]) == 1
        with warnings.catch_warnings():
            warnings.simplefilter("error", T.FusionBreakWarning)
            batches = list(loader)  # no per-batch spam
        assert len(batches) == 2 and batches[0]["image"].shape == (4, 3, 16, 16)


def test_warn_fusion_breaks_false_is_silent_everywhere(ds):
    with warnings.catch_warnings():
        warnings.simplefilter("error", T.FusionBreakWarning)
        loaders = [
            ds.loader(4, transforms=_tf(), warn_fusion_breaks=False),
            PlanLoader.from_dataset(ds, 4, transforms=_tf(), warn_fusion_breaks=False),
            ds.loader(4, transforms=_tf(warn_fusion_breaks=False)),
        ]
        for loader in loaders:
            assert len(list(loader)) == 2
    assert [loader.warn_fusion_breaks for loader in loaders] == [False, False, True]


def test_loader_lowers_external_callables_with_zero_warnings(ds):
    tv = pytest.importorskip("torchvision.transforms.v2")
    ext = tv.Compose(
        [tv.RandomResizedCrop(16, scale=(0.5, 1.0)), tv.RandomHorizontalFlip(), tv.Normalize([0.5] * 3, [0.5] * 3)]
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error", T.FusionBreakWarning)
        loader = ds.loader(4, transforms=T.Compose(ext), shuffle=False)
        batch = next(iter(loader))
    assert batch["image"].shape == (4, 3, 16, 16)
    assert loader.view_fast is not None and loader.view_fast.matched


def test_loader_reference_mode_never_compiles_custom_ops(ds, monkeypatch):
    compiled = []
    monkeypatch.setattr(torch, "compile", lambda fn, **kw: compiled.append(fn) or fn)
    tf = T.Compose(T.RandomCrop(16), lambda x: x * 0.5, compile_custom_ops=True, warn_fusion_breaks=False)
    ref = next(iter(ds.loader(4, transforms=tf, shuffle=False, seed=3, reference=True)))
    assert compiled == []
    fast = next(iter(ds.loader(4, transforms=tf, shuffle=False, seed=3, reference=False)))
    assert len(compiled) == 1
    torch.testing.assert_close(fast["image"], ref["image"])


def test_loader_translates_a_torchvision_compose_and_a_bare_op(ds):
    tv = pytest.importorskip("torchvision.transforms.v2")
    for tf in (
        tv.Compose(
            [tv.RandomResizedCrop(16, scale=(0.5, 1.0)), tv.RandomHorizontalFlip(), tv.Normalize([0.5] * 3, [0.5] * 3)]
        ),
        tv.RandomResizedCrop(16, scale=(0.5, 1.0)),
    ):
        with warnings.catch_warnings():
            warnings.simplefilter("error", T.FusionBreakWarning)
            loader = ds.loader(4, transforms=tf, shuffle=False)
            batch = next(iter(loader))
        assert batch["image"].shape == (4, 3, 16, 16)
        assert loader.view_fast is not None and loader.view_fast.matched
        report = str(loader.explain())
        assert "translated to native fused op" in report and "note:" not in report


def test_loader_wraps_a_lambda_and_hands_it_the_column_value(ds):
    seen = []

    def fn(x):
        seen.append(type(x))
        return x

    with pytest.warns(T.FusionBreakWarning, match="fn") as rec:
        loader = ds.loader(4, transforms=fn, shuffle=False)
    assert len([w for w in rec if issubclass(w.category, T.FusionBreakWarning)]) == 1
    batch = next(iter(loader))
    assert batch["image"].shape == (4, 3, 32, 32)
    assert seen and all(issubclass(t, torch.Tensor) for t in seen)
    lines = str(loader.explain()).splitlines()
    assert any("transform (per sample)" in line for line in lines)
    assert any(
        line.strip().startswith("note: runs per sample because 'fn' is not a stable_datasets op") for line in lines
    )


def test_loader_wraps_an_nn_module(ds):
    with pytest.warns(T.FusionBreakWarning, match="Identity"):
        loader = ds.loader(4, transforms=torch.nn.Identity(), shuffle=False)
    assert next(iter(loader))["image"].shape == (4, 3, 32, 32)
    assert "because 'Identity' is not a stable_datasets op" in str(loader.explain())


def test_with_transform_stays_a_whole_sample_hook_on_the_loader(ds):
    seen = []

    def hook(sample):
        seen.append(type(sample))
        return sample

    with warnings.catch_warnings():
        warnings.simplefilter("error", T.FusionBreakWarning)
        loader = ds.with_transform(hook).loader(4, shuffle=False)
        next(iter(loader))
    assert seen and all(t is dict for t in seen)


def test_missing_torchvision_names_the_extra_that_installs_it(ds, monkeypatch):
    monkeypatch.setitem(sys.modules, "torchvision", None)
    monkeypatch.setitem(sys.modules, "torchvision.ops", None)
    tf = T.Compose(T.RandomResizedCrop(16), T.Flip())
    for reference in (False, True):
        with pytest.raises(ImportError, match=r"needs torchvision: pip install 'stable-datasets\[fast\]'"):
            next(iter(ds.loader(4, transforms=tf, shuffle=False, reference=reference)))
