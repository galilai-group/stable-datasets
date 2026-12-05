"""``warn_fusion_breaks`` on ``PlanLoader`` / ``PlanLoader.from_dataset`` / ``ds.loader`` and custom-callable loading."""

from __future__ import annotations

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


@pytest.mark.parametrize("reference", [False, True])
def test_loader_warns_once_for_fusion_breaks_by_default(ds, reference):
    with pytest.warns(T.FusionBreakWarning, match="<lambda>") as rec:
        loader = ds.loader(4, transforms=_tf(), shuffle=False, reference=reference)
    assert len([w for w in rec if issubclass(w.category, T.FusionBreakWarning)]) == 1
    with warnings.catch_warnings():
        warnings.simplefilter("error", T.FusionBreakWarning)
        batches = list(loader)  # no per-batch spam
    assert len(batches) == 2 and batches[0]["image"].shape == (4, 3, 16, 16)


@pytest.mark.parametrize("entry", ["loader", "from_dataset", "compose_flag"])
def test_warn_fusion_breaks_false_is_silent_everywhere(ds, entry):
    with warnings.catch_warnings():
        warnings.simplefilter("error", T.FusionBreakWarning)
        if entry == "loader":
            loader = ds.loader(4, transforms=_tf(), warn_fusion_breaks=False)
        elif entry == "from_dataset":
            loader = PlanLoader.from_dataset(ds, 4, transforms=_tf(), warn_fusion_breaks=False)
        else:
            loader = ds.loader(4, transforms=_tf(warn_fusion_breaks=False))
        assert loader.warn_fusion_breaks is (entry == "compose_flag")
        assert len(list(loader)) == 2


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
