"""Column inference: ops are written without ``source=`` and bound to dataset columns when attached to a dataset.

Precedence: explicit op source, enclosing ``Compose(source=)`` / ``{col: ...}``, a single sibling column, then the
dataset schema (default column, modality match, the one data column for a bare callable). Ambiguity raises.
"""

import numpy as np
import pytest


torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")

import stable_datasets.transforms as T  # noqa: E402
from stable_datasets.core.schema import Audio, ClassLabel, Features, Image, Sequence, Value, Video  # noqa: E402
from stable_datasets.transforms.node import walk  # noqa: E402


def _leaf_sources(node):
    return [(type(n).__name__, n.sources) for n in walk(node) if not n.children()]


def _only(node):
    sources = {s for _, s in _leaf_sources(node)}
    assert len(sources) == 1, sources
    return next(iter(sources))


def _noop(x):
    return x


IMG = Features({"image": Image(), "label": ClassLabel(names=["a", "b"])})
SERIES = Features({"series": Sequence(Sequence(Value("float32"))), "subject_id": Value("int32")})
VIDEO = Features({"video": Video(), "label": Value("int64")})
VIDEO_AUDIO = Features({"video": Video(), "audio": Audio(), "label": Value("int64")})
TWO_IMAGES = Features({"left": Image(), "right": Image(), "label": ClassLabel(names=["a"])})


def test_compose_source_propagates_through_nested_combinators():
    tf = T.Compose(
        T.Compose(T.RandomResizedCrop(8), T.RandomApply(T.Flip(p=1.0), p=0.5)),
        T.MultiView([T.Compose(T.Normalize()), T.Compose(T.Flip(p=0.5))]),
        T.RandomChoice([T.Grayscale(p=1.0), T.Flip(p=1.0)]),
        source="clip",
    )
    assert _only(tf) == ("clip",)


def test_explicit_op_source_beats_enclosing_compose_source():
    tf = T.Compose(T.Flip(p=1.0, source="a"), T.Normalize(), source="b")
    assert dict(_leaf_sources(tf)) == {"Flip": ("a",), "Normalize": ("b",)}


def test_column_dict_entries_inside_compose_and_at_top_level():
    inside = T.Compose({"left": T.Flip(p=1.0), "right": [T.Grayscale(p=1.0), T.Normalize()]})
    top = T.Compose({"left": T.Flip(p=1.0), "right": T.Normalize()})
    assert [s for _, s in _leaf_sources(inside)] == [("left",), ("right",), ("right",)]
    assert [s for _, s in _leaf_sources(top)] == [("left",), ("right",)]
    x = torch.randint(0, 256, (3, 8, 8), dtype=torch.uint8)
    out = inside({"left": x, "right": x, "label": 1}, rng=np.random.default_rng(0))
    assert torch.equal(out["left"], x.flip(-1)) and out["right"].dtype == torch.float32 and out["label"] == 1


@pytest.mark.parametrize(
    "feats, tf, expected",
    [
        (IMG, T.Compose(T.RandomResizedCrop(8), T.Flip(p=0.5), T.Normalize()), ("image",)),
        (SERIES, T.Compose(T.RandomCrop1D(16), T.InstanceNorm1D(), _noop), ("series",)),
        (VIDEO, T.Compose(T.Flip(p=0.5), _noop), ("video",)),
    ],
)
def test_schema_binds_unset_ops_to_the_dataset_column(feats, tf, expected):
    assert _only(T.resolve_sources(tf, features=feats)) == expected


def test_bare_callable_follows_its_explicit_sibling_column():
    tf = T.Compose(T.RandomCrop1D(16, source="series"), _noop)
    assert _only(T.resolve_sources(tf, features=SERIES)) == ("series",)
    two = Features({"a": Sequence(Sequence(Value("float32"))), "b": Sequence(Sequence(Value("float32")))})
    tf = T.Compose(T.RandomCrop1D(16, source="b"), _noop, T.InstanceNorm1D())
    assert _only(T.resolve_sources(tf, features=two)) == ("b",)


def test_ambiguous_columns_raise_with_candidates_and_remedies():
    with pytest.raises(ValueError, match=r"left.*right|\['left', 'right'\]") as err:
        T.resolve_sources(T.Compose(T.Flip(p=0.5)), features=TWO_IMAGES)
    assert 'source="..."' in str(err.value) and "{col: ...}" in str(err.value)
    with pytest.raises(ValueError, match="Cannot infer"):
        T.resolve_sources(T.Compose(_noop), features=TWO_IMAGES)
    ok = T.resolve_sources(T.Compose(T.Flip(p=0.5), source="right"), features=TWO_IMAGES)
    assert _only(ok) == ("right",)
    ok = T.resolve_sources(T.Compose({"left": T.Flip(p=0.5), "right": _noop}), features=TWO_IMAGES)
    assert [s for _, s in _leaf_sources(ok)] == [("left",), ("right",)]


def test_multi_column_dict_binds_each_modality():
    tf = T.Compose({"video": [T.RandomResizedCrop(8), T.Normalize()], "audio": T.RandomGain((-3, 3))})
    out = T.resolve_sources(tf, features=VIDEO_AUDIO)
    assert [s for _, s in _leaf_sources(out)] == [("video",), ("video",), ("audio",)]
    implicit = T.resolve_sources(T.Compose(T.RandomResizedCrop(8), T.RandomGain((-3, 3))), features=VIDEO_AUDIO)
    assert dict(_leaf_sources(implicit)) == {"RandomResizedCrop": ("video",), "RandomGain": ("audio",)}


def test_resolve_does_not_mutate_the_pipeline_and_is_idempotent():
    tf = T.Compose(T.RandomCrop1D(16), _noop)
    out = T.resolve_sources(tf, features=SERIES)
    assert [s for _, s in _leaf_sources(tf)] == [("series",), ("series",)] or not tf.ops[1].has_source
    assert not tf.ops[1].has_source and out.ops[1].has_source
    assert _only(T.resolve_sources(out, features=SERIES)) == ("series",)


def test_compile_pipeline_resolves_with_features():
    from stable_datasets.transforms import compile_pipeline

    tf = T.Compose(T.RandomCrop1D(16), _noop, warn_fusion_breaks=False)
    compiled = compile_pipeline(tf, features=SERIES, warn_fusion_breaks=False)
    assert _only(compiled.transform) == ("series",)
