"""``MultiView`` views are complete samples: each carries the inputs no branch consumes and the top level holds only views."""

import numpy as np
import pytest


torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")

import stable_datasets.transforms as T  # noqa: E402
from stable_datasets.transforms._paths import get_path  # noqa: E402
from stable_datasets.transforms.compiler import compile_pipeline  # noqa: E402
from stable_datasets.transforms.multiview import carry_unused, direct_multiview  # noqa: E402


def _branch(size):
    return T.Compose(T.RandomResizedCrop(size, scale=(0.3, 1.0)), T.Flip(p=0.5), T.Normalize())


def _list_view(**kw):
    return T.MultiView([_branch(32), _branch(16)], **kw)


def _named_view(**kw):
    return T.MultiView({"student": _branch(32), "teacher": _branch(16)}, **kw)


def _sample():
    g = torch.Generator().manual_seed(0)
    return {
        "image": torch.randint(0, 256, (3, 48, 48), generator=g, dtype=torch.uint8),
        "label": 7,
        "sample_idx": 11,
        "meta": {"name": "a"},
    }


def _batch(n=4):
    g = torch.Generator().manual_seed(1)
    return {
        "image": torch.randint(0, 256, (n, 3, 48, 48), generator=g, dtype=torch.uint8),
        "label": torch.arange(n),
        "sample_idx": torch.arange(n) + 100,
    }


def _views(out, mv):
    return [out[n] for n in mv.names] if mv.is_named else out[mv.target]


@pytest.mark.parametrize("make", [_list_view, _named_view], ids=["list", "named"])
def test_each_view_carries_the_unused_keys_and_the_top_level_holds_only_views(make):
    mv, sample = make(), _sample()
    out = mv(sample, rng=np.random.default_rng(0))
    assert set(out) == (set(mv.names) if mv.is_named else {"views"})
    views = _views(out, mv)
    assert [v["image"].shape[-1] for v in views] == [32, 16]
    for v in views:
        assert (v["label"], v["sample_idx"], v["meta"]) == (7, 11, {"name": "a"})
        assert v["image"].dtype == torch.float32
    views[0]["label"] = -1
    assert views[1]["label"] == 7 and sample["label"] == 7


@pytest.mark.parametrize("make", [_list_view, _named_view], ids=["list", "named"])
def test_keep_unused_false_leaves_only_what_the_branches_produce(make):
    mv = make(keep_unused=False)
    out = mv(_sample(), rng=np.random.default_rng(0))
    assert all(set(v) == {"image"} for v in _views(out, mv))


def test_views_are_addressable_by_dotted_path():
    out = _list_view()(_sample(), rng=np.random.default_rng(0))
    assert get_path(out, "views.1.label") == 7 and get_path(out, "views.0.image").shape[-1] == 32
    named = _named_view()(_sample(), rng=np.random.default_rng(0))
    assert get_path(named, "teacher.sample_idx") == 11


@pytest.mark.parametrize("make", [_list_view, _named_view], ids=["list", "named"])
@pytest.mark.parametrize("wrap", [False, True], ids=["root", "in_compose"])
def test_compiled_batch_matches_the_reference_structure(make, wrap):
    mv = make()
    tf = T.Compose(mv) if wrap else mv
    batch = _batch()
    compiled = compile_pipeline(tf, input_keys=list(batch), warn_fusion_breaks=False)
    params = compiled.draw(np.random.default_rng(3), {"image": np.full((4, 2), 48, np.int64)})
    out = compiled.apply_batch(batch, params)
    ref = compiled.apply_batch(batch, params, reference=True)
    inner = direct_multiview(compiled.transform)
    for got in (out, ref):
        assert set(got) == (set(inner.names) if inner.is_named else {"views"})
        for v in _views(got, inner):
            assert torch.equal(v["label"], batch["label"]) and torch.equal(v["sample_idx"], batch["sample_idx"])
    for a, b in zip(_views(out, inner), _views(ref, inner)):
        torch.testing.assert_close(a["image"], b["image"], atol=1e-4, rtol=0)


def test_compiled_single_sample_call_nests_the_unused_keys():
    tf = _list_view()
    compiled = compile_pipeline(tf, input_keys=["image", "label", "sample_idx"], warn_fusion_breaks=False)
    out = compiled(_sample(), rng=np.random.default_rng(0))
    assert set(out) == {"views"} and all(v["label"] == 7 and v["sample_idx"] == 11 for v in out["views"])


def test_record_params_stays_a_top_level_key_next_to_the_views():
    mv = _named_view(record_params=True)
    out = mv(_sample(), rng=np.random.default_rng(0))
    assert set(out) == {"student", "teacher", "_params"}
    assert out["student"]["label"] == 7


def test_carry_unused_nests_into_views_and_never_overwrites_a_view_key():
    mv = _list_view()
    out = {"views": [{"image": 1, "label": "own"}, {"image": 2}]}
    carry_unused(out, {"label": "extra", "idx": 5}, mv)
    assert out == {"views": [{"image": 1, "label": "own", "idx": 5}, {"image": 2, "label": "extra", "idx": 5}]}
    flat = carry_unused({"image": 1}, {"label": 3}, None)
    assert flat == {"image": 1, "label": 3}
    assert carry_unused({"views": [{}, {}]}, {"label": 3}, _list_view(keep_unused=False)) == {"views": [{}, {}]}
