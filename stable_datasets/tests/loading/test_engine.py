import numpy as np
import pytest


torch = pytest.importorskip("torch")
pytest.importorskip("numba")

from stable_datasets.codecs import RestartJpeg  # noqa: E402
from stable_datasets.loading import PlanLoader, Planner, SamplingIndex, build_batch  # noqa: E402
from stable_datasets.loading._rng import SampleRngs  # noqa: E402
from stable_datasets.storage.sources import LocalSource  # noqa: E402
from stable_datasets.tests.loading.test_plan import jpeg_store  # noqa: E402, F401
from stable_datasets.transforms import Compose, Flip, MultiView, Normalize, RandomResizedCrop  # noqa: E402


def _planner(records):
    index = SamplingIndex(np.arange(len(records)), label=np.arange(len(records)) * 10)
    return Planner(RestartJpeg(), records, Compose(RandomResizedCrop(32, scale=(0.1, 0.5)), Flip(), Normalize()),
                   index=index, gap=64)  # fmt: skip


def test_batches_carry_labels_and_follow_their_plan(jpeg_store):  # noqa: F811
    records, full = jpeg_store
    planner = _planner(records)
    batches = list(PlanLoader(planner, LocalSource(records.files), 8, seed=3, batches=3))
    assert [b["batch"] for b in batches] == [0, 1, 2]
    for b in batches:
        assert b["image"].shape == (8, 3, 32, 32) and b["image"].dtype == torch.float32
        assert torch.equal(b["label"], b["sample_idx"] * 10)
    rngs = SampleRngs(3, 0, 8 + np.arange(8))  # a sampler that draws per batch keys sample i of batch b on b * 8 + i
    plan = planner.plan(np.random.default_rng([3, 1]), 8, draw_rngs=rngs)
    want = torch.stack([planner.chain.apply(full[r], plan.params, i) for i, r in enumerate(plan.record)])
    assert torch.allclose(batches[1]["image"], want, rtol=0, atol=5e-4)  # roi_align from a region: float rounding


def _view_chain(named, **kw):
    branch = lambda size: Compose(RandomResizedCrop(size, scale=(0.1, 0.5)), Flip(), Normalize())  # noqa: E731
    return MultiView({"a": branch(32), "b": branch(16)} if named else [branch(32), branch(16)], **kw)


@pytest.mark.parametrize("reference", [False, True], ids=["fast", "reference"])
@pytest.mark.parametrize("named", [False, True], ids=["list", "named"])
def test_multiview_batches_hold_view_dicts_that_carry_the_row_columns(jpeg_store, named, reference):  # noqa: F811
    records, _ = jpeg_store
    index = SamplingIndex(np.arange(len(records)), label=np.arange(len(records)) * 10)
    planner = Planner(RestartJpeg(), records, _view_chain(named), index=index, gap=64)
    batch = next(iter(PlanLoader(planner, LocalSource(records.files), 4, seed=2, batches=1, reference=reference)))
    assert set(batch) == ({"a", "b", "batch"} if named else {"views", "batch"})
    views = [batch["a"], batch["b"]] if named else batch["views"]
    for v, size in zip(views, (32, 16)):
        assert set(v) == {"image", "sample_idx", "label"} and v["image"].shape == (4, 3, size, size)
        assert torch.equal(v["sample_idx"], views[0]["sample_idx"]) and torch.equal(v["label"], v["sample_idx"] * 10)


def test_multiview_without_unused_keys_keeps_the_row_columns_at_the_top_level(jpeg_store):  # noqa: F811
    records, _ = jpeg_store
    planner = Planner(RestartJpeg(), records, _view_chain(False, keep_unused=False), gap=64)
    batch = next(iter(PlanLoader(planner, LocalSource(records.files), 4, seed=2, batches=1)))
    assert set(batch) == {"views", "sample_idx", "batch"} and all(set(v) == {"image"} for v in batch["views"])


def test_batches_do_not_depend_on_workers(jpeg_store):  # noqa: F811
    records, _ = jpeg_store
    planner = _planner(records)
    source = LocalSource(records.files)
    inline = list(PlanLoader(planner, source, 4, seed=1, batches=5))
    spawned = list(PlanLoader(planner, source, 4, seed=1, batches=5, workers=2))
    assert [b["batch"] for b in spawned] == list(range(5))
    for a, b in zip(inline, spawned):
        assert torch.equal(a["image"], b["image"]) and torch.equal(a["sample_idx"], b["sample_idx"])


def test_resume_from_a_batch(jpeg_store):  # noqa: F811
    records, _ = jpeg_store
    planner = _planner(records)
    source = LocalSource(records.files)
    later = next(iter(PlanLoader(planner, source, 4, seed=1, start=3, batches=1)))
    assert later["batch"] == 3
    assert torch.equal(later["image"], build_batch(planner, source, 4, 1, 3)["image"])
    with pytest.raises(TypeError):
        len(PlanLoader(planner, source, 4))
