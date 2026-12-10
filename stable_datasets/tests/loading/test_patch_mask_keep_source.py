"""``PatchMask`` has two fast paths. With ``target == source`` it overwrites the source with the kept tokens and decodes
only those patches from disk (and says so once per loader). With a separate ``target`` the source survives whole: the
item is decoded in full, once, through the usual fast decode and fused views, and the kept patches are gathered from the
result in memory. Everything runs offline on synthetic data on the CPU (CUDA through ``fake_cuda``)."""

# ruff: noqa: E402  (the imports follow the importorskip checks)

from __future__ import annotations

import numpy as np
import pytest


pytest.importorskip("numba")
torch = pytest.importorskip("torch")

import stable_datasets.transforms as T
from stable_datasets.core.schema import Features, Series, Value
from stable_datasets.loading import engine
from stable_datasets.storage import ResizedImageStorage
from stable_datasets.tests.loading.test_cuda_stages import fake_cuda  # noqa: F401  (a pytest fixture)
from stable_datasets.tests.loading.test_plan_loader_unified import _make_lance_dataset
from stable_datasets.tests.storage.test_resized_storage import FEATURES, build, png
from stable_datasets.transforms import Regions, compile_pipeline, explain
from stable_datasets.transforms.kernels import select_view_fast
from stable_datasets.transforms.kernels.views import execute_view_fast_dict, match_view_plan


SIZE, PATCH = 32, 8
GRID = (SIZE // PATCH) ** 2


@pytest.fixture
def info_log():
    """The ``PatchMask`` selective-decode INFO messages loguru has emitted so far."""
    from loguru import logger

    messages: list[str] = []
    sink = logger.add(lambda m: messages.append(m.record["message"]), level="INFO")
    yield lambda: [m for m in messages if "selective decoding is active" in m]
    logger.remove(sink)


@pytest.fixture(scope="module")
def images(tmp_path_factory):
    return build(tmp_path_factory.mktemp("images"), ResizedImageStorage(), n=12, size=(SIZE, SIZE))


def crop_tf(**mask):
    return T.Compose(T.CenterCrop(SIZE), T.Normalize(), T.PatchMask(PATCH, keep_ratio=0.25, **mask))


def view_tf(**mask):
    return T.Compose(
        T.RandomResizedCrop(SIZE, scale=(0.3, 1.0)),
        T.Flip(p=0.5),
        T.Normalize(),
        T.PatchMask(PATCH, keep_ratio=0.25, **mask),
    )


def batches(ds, tf, **kw):
    return list(ds.loader(4, transforms=tf, seed=3, shuffle=True, **kw))


def units(ds, tf):
    return ds.loader(4, transforms=tf, seed=3, shuffle=True).explain(analyze=True, batches=2).analyze.decoded_units


def patchify(image: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    """``(B, C, H, W)`` images' kept ``idx`` ``(B, S)`` patches as ``(B, S, C * PATCH * PATCH)`` tokens."""
    b, c, h, w = image.shape
    grid = image.reshape(b, c, h // PATCH, PATCH, w // PATCH, PATCH).permute(0, 2, 4, 1, 3, 5)
    tokens = grid.reshape(b, -1, c * PATCH * PATCH)
    return torch.gather(tokens, 1, idx[:, :, None].expand(-1, -1, tokens.shape[-1]))


# -- the op and its plan ------------------------------------------------------------------------------------------------


def test_a_mask_overwrites_only_when_its_target_is_its_source():
    assert T.PatchMask(8).overwrites and T.PatchMask(8, source="a", target="a").overwrites
    assert not T.PatchMask(8, target="patches").overwrites
    assert not T.PatchMask3D(8, source="a", target="b").overwrites and not T.PatchMask1D(8, target="t").overwrites


def test_only_an_overwriting_mask_narrows_the_decode():
    shapes = np.full((3, 2), SIZE, np.int64)
    for mask, kind in (({}, "sparse_patches"), ({"target": "patches"}, "box")):
        tf = T.Compose(T.CenterCrop(SIZE), T.PatchMask(PATCH, keep_ratio=0.25, **mask))
        params = tf.draw(np.random.default_rng(0), shapes)
        regions = tf.regions(params, shapes=shapes)
        assert regions.kind == kind
        assert regions.num_boxes == (3 * 4 if mask == {} else 3)
    full = tf.regions(params, shapes=shapes)
    assert isinstance(full, Regions) and np.array_equal(
        full.bounding_boxes(shapes), np.tile([0, 0, SIZE, SIZE], (3, 1))
    )


def test_the_view_plan_fuses_the_ops_before_a_mask_that_keeps_its_source():
    sparse = match_view_plan(view_tf()).branches[0]
    assert sparse.signature == ("img2d.sparse_patches", "image") and sparse.gather is None
    dense = match_view_plan(view_tf(target="patches")).branches[0]
    assert dense.signature == ("img2d.dense_ssl",) and dense.targets == ("image",)
    assert isinstance(dense.gather, T.PatchMask) and dense.gather_idx == 3 and len(dense.ops) == 3
    assert dense.patch_mask_idx is None

    for tf, why in (
        (T.Compose(T.PatchMask(PATCH, target="patches")), "no fused view stage of its own"),
        (
            T.Compose(
                T.RandomResizedCrop(SIZE),
                T.ColorJitter(contrast=0.4, contrast_pivot="view"),
                T.PatchMask(PATCH, target="patches"),
            ),
            "contrast_pivot='view'",
        ),
    ):
        branch = match_view_plan(tf)
        assert branch.branches == (None,) and why in branch.fallback_reasons[0]


def test_a_keep_source_mask_fuses_only_as_the_last_op_and_explain_says_so():
    tf = T.Compose(
        T.RandomResizedCrop(SIZE), T.Normalize(), T.PatchMask(PATCH, target="patches"), T.GaussianBlur(3, p=1.0)
    )
    plan = match_view_plan(tf)
    assert plan.branches == (None,) and "only as the last op" in plan.fallback_reasons[0]

    report = explain(view_tf(target="patches"))
    (branch,) = report.branches
    assert branch.sparse_patches is False and branch.view_site.endswith("+ gather")
    assert [op.role for op in branch.ops][-1] == "keep_source_mask"
    assert [op.role for op in explain(view_tf()).branches[0].ops][-1] == "sparse_mask"


def test_a_keep_source_mask_runs_on_torch_so_jax_takes_the_reference_view():
    tf = view_tf(target="patches")
    assert select_view_fast(tf, "cpu")[0].matched
    jax = select_view_fast(tf, "jax")[0]
    assert not jax.matched and "keeps its source" in jax.fallback_reason


def test_fused_dict_views_keep_the_dense_source_and_gather_into_the_target():
    rng = np.random.default_rng(1)
    batch = {"image": torch.from_numpy(rng.random((4, 3, 40, 40), dtype=np.float32)), "label": torch.arange(4)}
    keep = compile_pipeline(view_tf(target="patches"))
    over = compile_pipeline(view_tf())
    params = keep.draw(np.random.default_rng(5), {"image": np.full((4, 2), 40, np.int64)})
    fast = execute_view_fast_dict(batch, match_view_plan(keep.transform), params)
    ref = keep.transform.apply_batch(batch, params)
    assert fast.keys() == ref.keys() == {"image", "label", "patches", "mask_visible"}
    for k in ref:
        torch.testing.assert_close(fast[k], ref[k], atol=1e-5, rtol=1e-5)
    assert fast["image"].shape == (4, 3, SIZE, SIZE) and fast["patches"].shape[1] == GRID // 4

    sparse_params = over.draw(np.random.default_rng(5), {"image": np.full((4, 2), 40, np.int64)})
    tokens = execute_view_fast_dict(batch, match_view_plan(over.transform), sparse_params)
    assert tokens["image"].shape == fast["patches"].shape
    assert torch.equal(tokens["mask_visible"], fast["mask_visible"])
    torch.testing.assert_close(tokens["image"], fast["patches"], atol=1e-5, rtol=1e-5)


def test_fused_dict_video_views_keep_the_clip_and_gather_its_tubelets():
    rng = np.random.default_rng(2)
    batch = {"video": torch.from_numpy(rng.random((3, 4, 3, 24, 24), dtype=np.float32))}
    tf = T.Compose(
        T.RandomResizedCrop(16, source="video"),
        T.Normalize(source="video"),
        T.PatchMask(8, tubelet_size=2, num_keep=3, source="video", target="tokens"),
    )
    compiled = compile_pipeline(tf)
    plan = match_view_plan(compiled.transform, modality="video")
    assert plan.branches[0].signature == ("video.dense_clips",) and plan.branches[0].gather is not None
    params = compiled.draw(np.random.default_rng(3), {"video": np.full((3, 2), 24, np.int64)})
    fast = execute_view_fast_dict(batch, plan, params)
    ref = compiled.transform.apply_batch(batch, params)
    assert fast.keys() == ref.keys() == {"video", "tokens", "mask_visible"}
    assert fast["video"].shape == (3, 4, 3, 16, 16) and fast["tokens"].shape == (3, 3, 3 * 2 * 8 * 8)
    for k in ref:
        torch.testing.assert_close(fast[k], ref[k], atol=1e-5, rtol=1e-5)


# -- images through the codec planner --------------------------------------------------------------------------------------


@pytest.mark.parametrize("make_tf", [crop_tf, view_tf], ids=["crop", "view"])
def test_overwriting_reads_only_the_kept_patches_and_writes_the_indices(images, make_tf):
    tf = make_tf()
    got = batches(images, tf)
    ref = batches(images, tf, reference=True)
    assert len(got) == len(ref) == 3
    for a, b in zip(got, ref):
        assert a.keys() == b.keys() == {"image", "mask_visible", "sample_idx", "label", "batch"}
        assert tuple(a["image"].shape) == (4, GRID // 4, 3 * PATCH * PATCH)
        assert tuple(a["mask_visible"].shape) == (4, GRID // 4) and a["mask_visible"].dtype == torch.int64
        assert torch.equal(a["mask_visible"], b["mask_visible"])
        torch.testing.assert_close(a["image"], b["image"], atol=1e-5, rtol=1e-5)
    assert units(images, tf) < units(images, T.Compose(*tf.ops[:-1]))


@pytest.mark.parametrize("make_tf", [crop_tf, view_tf], ids=["crop", "view"])
def test_keeping_the_source_returns_the_dense_item_next_to_the_same_tokens(images, make_tf):
    keep = batches(images, make_tf(target="patches"))
    over = batches(images, make_tf())
    ref = batches(images, make_tf(target="patches"), reference=True)
    assert len(keep) == len(over) == len(ref) == 3
    for a, o, r in zip(keep, over, ref):
        assert a.keys() == r.keys() == {"image", "patches", "mask_visible", "sample_idx", "label", "batch"}
        assert tuple(a["image"].shape) == (4, 3, SIZE, SIZE)
        assert tuple(a["patches"].shape) == (4, GRID // 4, 3 * PATCH * PATCH)
        assert torch.equal(a["mask_visible"], o["mask_visible"]) and torch.equal(a["mask_visible"], r["mask_visible"])
        torch.testing.assert_close(a["patches"], o["image"], atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(a["patches"], patchify(a["image"], a["mask_visible"]), atol=1e-5, rtol=1e-5)
        for k in ("image", "patches"):
            torch.testing.assert_close(a[k], r[k], atol=1e-5, rtol=1e-5)


def test_keeping_the_source_decodes_the_whole_crop_once_through_the_fast_path(images, monkeypatch):
    decodes = []
    real = engine.decode_plan_canvas

    def spy(plan, *args, **kwargs):
        decodes.append(len(plan))
        return real(plan, *args, **kwargs)

    monkeypatch.setattr(engine, "decode_plan_canvas", spy)
    tf = view_tf(target="patches")
    ld = images.loader(4, transforms=tf, seed=3, shuffle=True)
    report = ld.explain()
    assert (
        report.decode_fast.matched and report.view_fast.matched and report.view_fast.signature == ("img2d.dense_ssl",)
    )
    assert len(list(ld)) == 3
    assert decodes == [4, 4, 4], "one decode of each batch's rows, nothing decoded twice"

    dense = T.Compose(*tf.ops[:-1])
    keep, over = units(images, tf), units(images, view_tf())
    assert keep == units(images, dense) > over, "the whole view is decoded, exactly what the dense pipeline reads"


def test_the_overwrite_info_is_logged_once_per_loader_and_never_for_a_separate_target(images, info_log):
    ld = images.loader(4, transforms=crop_tf(), seed=3)
    assert len(info_log()) == 1
    message = info_log()[0]
    assert "selective decoding is active" in message and "replaced 'image' with the kept patch tokens" in message
    assert "not decoded from disk" in message and 'target="patches"' in message and "full 'image'" in message
    assert len(list(ld)) == 3 and len(list(ld)) == 3 and len(info_log()) == 1, "iterating never logs again"
    images.loader(4, transforms=crop_tf(), seed=3)
    assert len(info_log()) == 2, "a second loader says it again"

    images.loader(4, transforms=crop_tf(target="patches"), seed=3)
    images.loader(4, transforms=T.Compose(T.CenterCrop(SIZE), T.Normalize()), seed=3)
    images.loader(4, transforms=crop_tf(), seed=3, reference=True)
    images.loader(4, transforms=crop_tf(), seed=3, disable=["sparse_decode"])
    assert len(info_log()) == 2, "no log for a kept source, no mask, a reference loader or a disabled selective decode"


def test_keeping_the_source_matches_the_cpu_under_fake_cuda(images, fake_cuda):  # noqa: F811
    tf = view_tf(target="patches")
    cpu = batches(images, tf)
    loader = images.loader(4, transforms=tf, seed=3, shuffle=True, device="cuda", pin_memory=False)
    got = list(loader)
    loader.close()
    assert len(got) == len(cpu) == 3
    for a, b in zip(got, cpu):
        assert a.keys() == b.keys()
        for k in ("image", "patches"):
            torch.testing.assert_close(a[k], b[k], atol=1e-4, rtol=1e-4)
        assert torch.equal(a["mask_visible"], b["mask_visible"])


def test_overwriting_writes_the_indices_under_fake_cuda_too(images, fake_cuda):  # noqa: F811
    tf = view_tf()
    cpu = batches(images, tf)
    loader = images.loader(4, transforms=tf, seed=3, shuffle=True, device="cuda", pin_memory=False)
    got = list(loader)
    loader.close()
    for a, b in zip(got, cpu):
        assert a.keys() == b.keys() and "mask_visible" in a
        assert torch.equal(a["mask_visible"], b["mask_visible"])
        torch.testing.assert_close(a["image"], b["image"], atol=1e-4, rtol=1e-4)


def test_jax_runs_the_keep_source_mask_as_the_reference_and_still_writes_both_outputs(images):
    pytest.importorskip("jax")
    tf = view_tf(target="patches")
    cpu = batches(images, tf)
    got = list(images.loader(4, transforms=tf, seed=3, shuffle=True, backend="jax"))
    assert len(got) == len(cpu) == 3
    for a, b in zip(got, cpu):
        assert a.keys() == b.keys()
        np.testing.assert_allclose(np.asarray(a["image"]).transpose(0, 3, 1, 2), b["image"].numpy(), atol=1e-4)
        np.testing.assert_allclose(np.asarray(a["patches"]), b["patches"].numpy(), atol=1e-4)
        assert np.array_equal(np.asarray(a["mask_visible"]), b["mask_visible"].numpy())


def test_jax_overwrite_still_writes_the_indices(images):
    pytest.importorskip("jax")
    tf = view_tf()
    cpu = batches(images, tf)
    got = list(images.loader(4, transforms=tf, seed=3, shuffle=True, backend="jax"))
    for a, b in zip(got, cpu):
        assert a.keys() == b.keys() and "mask_visible" in a
        assert np.array_equal(np.asarray(a["mask_visible"]), b["mask_visible"].numpy())


def test_a_dataset_loader_keeps_the_dense_view_next_to_the_patches(tmp_path):
    from stable_datasets.core.cache import open_cache
    from stable_datasets.core.dataset import StableDataset
    from stable_datasets.core.schema import DatasetInfo
    from stable_datasets.storage import RowStorage

    rows = [{"image": png(i, (SIZE + 8, SIZE + 8)), "label": i % 3, "id": i} for i in range(8)]
    meta = RowStorage().write(enumerate(rows), FEATURES, str(tmp_path / "store"))
    opened = open_cache(meta.cache_dir, FEATURES)
    ds = StableDataset(
        features=FEATURES,
        info=DatasetInfo(features=FEATURES),
        backend=opened.backend,
        num_rows=opened.num_rows,
        storage=opened.storage,
    )
    tf = view_tf(target="patches")
    fast = batches(ds, tf)
    ref = batches(ds, tf, reference=True)
    assert len(fast) == len(ref) == 2
    for a, b in zip(fast, ref):
        assert a.keys() == b.keys() == {"image", "patches", "mask_visible", "label", "id"}
        assert tuple(a["image"].shape) == (4, 3, SIZE, SIZE), "the source is the view, not the raw decoded image"
        for k in ("image", "patches"):
            torch.testing.assert_close(a[k], b[k], atol=1e-5, rtol=1e-5)
        assert torch.equal(a["mask_visible"], b["mask_visible"])


# -- volumes -----------------------------------------------------------------------------------------------------------------

volume = pytest.importorskip("stable_datasets.tests.storage.test_volume_patch_mask")
from stable_datasets.tests.storage.test_volume_patch_mask import aligned  # noqa: F401  (a pytest fixture)
from stable_datasets.tests.storage.test_volume_storage import decoder, spy_chunk_decodes  # noqa: F401


def centre(**mask):
    return T.Compose(T.CenterCrop((32, 32, 32), source="image"), T.PatchMask3D(8, keep_ratio=0.25, **mask))


def test_a_volume_keeps_the_dense_crop_next_to_its_cubelets(aligned, monkeypatch, decoder):  # noqa: F811
    keep = batches(aligned, centre(target="cubelets"))
    over = batches(aligned, centre())
    ref = batches(aligned, centre(target="cubelets"), reference=True)
    assert len(keep) == len(over) == len(ref) == 1
    a, o, r = keep[0], over[0], ref[0]
    assert a.keys() == r.keys() == {"image", "cubelets", "mask_visible", "sample_idx", "batch"}
    assert tuple(a["image"].shape) == (4, 1, 32, 32, 32) and tuple(a["cubelets"].shape) == (4, 16, 512)
    assert torch.equal(a["mask_visible"], o["mask_visible"]) and torch.equal(a["mask_visible"], r["mask_visible"])
    torch.testing.assert_close(a["cubelets"], o["image"])
    for crop, cubelets, idx in zip(a["image"], a["cubelets"], a["mask_visible"]):
        np.testing.assert_array_equal(cubelets.numpy(), volume.patchify(crop.numpy(), (8, 8, 8), idx.tolist()))
    for k in ("image", "cubelets"):
        torch.testing.assert_close(a[k], r[k])

    decompressed = spy_chunk_decodes(monkeypatch, decoder)
    ld = aligned.loader(4, transforms=centre(target="cubelets"), seed=3)
    assert ld.explain().view_fast.signature == ("vol3d.chunk_crop_norm",)
    list(ld)
    assert len(decompressed) == 4 * 64, "every chunk of the crop, once"
    assert volume.analyze(aligned, centre(), seed=3).decoded_units == 4 * 16


def test_the_volume_info_is_logged_for_an_overwrite_only(aligned, info_log):  # noqa: F811
    aligned.loader(4, transforms=centre(target="cubelets"), seed=3)
    assert info_log() == []
    aligned.loader(4, transforms=centre(), seed=3)
    assert len(info_log()) == 1 and "'image'" in info_log()[0]


# -- series -----------------------------------------------------------------------------------------------------------------


@pytest.fixture
def series(tmp_path, monkeypatch):
    monkeypatch.setenv("SDS_INDEX_DIR", str(tmp_path / "index"))
    rng = np.random.default_rng(7)
    features = Features({"series": Series(dtype="float32"), "label": Value("int64")})
    rows = [{"series": rng.standard_normal((256, 4)).astype(np.float32), "label": i % 3} for i in range(24)]
    return _make_lance_dataset(tmp_path, features, rows)


def eeg(**mask):
    return T.Compose(
        T.RandomCrop1D(64), T.InstanceNorm1D(), T.PatchMask1D(16, keep_ratio=0.25, **mask), warn_fusion_breaks=False
    )


def test_a_series_keeps_the_dense_window_next_to_its_patches(series, info_log):
    kw = {"seed": 3, "shuffle": True, "columns": ["series", "label"]}
    keep = list(series.loader(4, transforms=eeg(target="patches"), **kw))
    ref = list(series.loader(4, transforms=eeg(target="patches"), reference=True, **kw))
    over = list(series.loader(4, transforms=eeg(), **kw))
    assert len(info_log()) == 1 and "'series'" in info_log()[0], "only the overwriting loader says anything"
    assert len(keep) == len(ref) == len(over) == 6
    for a, r, o in zip(keep, ref, over):
        assert a.keys() == r.keys()
        assert tuple(a["series"].shape) == (4, 64, 4) and tuple(a["patches"].shape) == (4, 1, 64)
        assert torch.equal(a["mask_visible"], o["mask_visible"])
        torch.testing.assert_close(a["patches"], o["series"], atol=1e-5, rtol=1e-5)
        for k in ("series", "patches"):
            torch.testing.assert_close(a[k], r[k], atol=1e-5, rtol=1e-5)


def test_a_series_keeps_the_dense_window_under_fake_cuda(tmp_path, fake_cuda):  # noqa: F811
    from stable_datasets.tests.loading.test_cuda_modalities import _eeg_ds

    ds = _eeg_ds(tmp_path)
    tf = T.Compose(
        T.RandomCrop1D(128),
        T.NanFill(strategy="ffill"),
        T.InstanceNorm1D(),
        T.PatchMask1D(16, keep_ratio=0.5, target="patches"),
        warn_fusion_breaks=False,
    )
    kw = {"columns": ["series", "label"], "seed": 3, "shuffle": True}
    ref = list(ds.loader(4, transforms=tf, reference=True, **kw))
    loader = ds.loader(4, transforms=tf, device="cuda", workers=0, pin_memory=False, **kw)
    got = list(loader)
    loader.close()
    assert len(got) == len(ref) == 3
    for a, b in zip(got, ref):
        assert a.keys() == b.keys() >= {"series", "patches", "mask_visible"}
        assert tuple(a["series"].shape) == (4, 128, 4) and tuple(a["patches"].shape) == (4, 4, 64)
        for k in ("series", "patches"):
            torch.testing.assert_close(a[k], b[k], atol=1e-5, rtol=1e-5)
        assert torch.equal(a["mask_visible"], b["mask_visible"])


@pytest.mark.parametrize("cuda", [False, True], ids=["cpu", "fake_cuda"])
def test_a_video_keeps_the_dense_clip_next_to_its_tubelets(tmp_path, request, cuda):
    from stable_datasets.tests.loading.test_cuda_modalities import _video_ds

    if cuda:
        request.getfixturevalue("fake_cuda")
    ds = _video_ds(tmp_path)
    tf = T.Compose(
        T.RandomResizedCrop(16, scale=(0.5, 1.0)),
        T.Flip(p=0.5),
        T.Normalize(),
        T.PatchMask(8, keep_ratio=0.5, tubelet_size=2, target="tokens"),
    )
    kw = {"frames": 4, "stride": 1, "shuffle": True, "seed": 2}
    ref = list(ds.loader(3, transforms=tf, reference=True, **kw))
    loader = ds.loader(
        3, transforms=tf, **kw, **({"device": "cuda", "workers": 0, "pin_memory": False} if cuda else {})
    )
    got = list(loader)
    loader.close()
    assert len(got) == len(ref) > 1
    for a, b in zip(got, ref):
        assert a.keys() == b.keys() >= {"video", "tokens", "mask_visible"}
        assert tuple(a["video"].shape) == (3, 4, 3, 16, 16) and tuple(a["tokens"].shape) == (3, 4, 2 * 3 * 8 * 8)
        for k in ("video", "tokens"):
            torch.testing.assert_close(a[k], b[k], atol=1e-4, rtol=1e-4)
        assert torch.equal(a["mask_visible"], b["mask_visible"])


def uts_tf(source=None, **mask):
    src = {} if source is None else {"source": source}
    return T.Compose(
        T.UniformTemporalSubsample(4, **src),
        T.RandomResizedCrop(16, scale=(0.5, 1.0), **src),
        T.Flip(p=0.5, **src),
        T.Normalize(**src),
        T.PatchMask(8, keep_ratio=0.5, tubelet_size=2, **src, **mask),
    )


def test_a_leading_temporal_subsample_fuses_with_both_mask_paths():
    for mask, gather in (({}, False), ({"target": "tokens"}, True)):
        sel, _, plan = select_view_fast(uts_tf("video", **mask), device="cpu", modality="video", reference=False)
        bp = plan.branches[0]
        assert sel is not None and sel.matched and bp.temporal_idx == 0
        assert (bp.gather is not None) is gather
        assert not gather or bp.signature == ("video.dense_clips",)

    tf = uts_tf("video", target="tokens")
    batch = {"video": torch.randint(0, 256, (3, 8, 3, 24, 24), dtype=torch.uint8)}
    compiled = compile_pipeline(tf, input_keys=["video"], warn_fusion_breaks=False)
    params = compiled.draw(np.random.default_rng(1), {"video": np.tile([24, 24], (3, 1))})
    ref = compiled.apply_batch(batch, params, reference=True)
    got = compiled.apply_batch(batch, params)
    assert tuple(got["video"].shape) == (3, 4, 3, 16, 16) and tuple(got["tokens"].shape) == (3, 4, 2 * 3 * 8 * 8)
    for key in ("video", "tokens"):
        torch.testing.assert_close(got[key], ref[key], atol=1e-4, rtol=1e-4)
    assert torch.equal(got["mask_visible"], ref["mask_visible"])


def test_a_pushed_down_temporal_subsample_keeps_both_mask_paths_exact(tmp_path, info_log):
    from stable_datasets.tests.loading.test_cuda_modalities import _video_ds

    ds = _video_ds(tmp_path, n=6, frames=16, size=32)
    kw = {"frames": 8, "stride": 1, "shuffle": True, "seed": 2, "workers": 0}
    out = {}
    for name, mask in (("overwrite", {}), ("keep", {"target": "tokens"})):
        loader = ds.loader(3, transforms=uts_tf(**mask), **kw)
        assert explain(uts_tf(**mask)).temporal_pushdown
        assert "pushed into video decode" in str(loader.explain())
        out[name] = list(loader)
        loader.close()
        ref = list(ds.loader(3, transforms=uts_tf(**mask), reference=True, **kw))
        assert len(out[name]) == len(ref) > 1
        for a, b in zip(out[name], ref):
            assert a.keys() == b.keys()
            for k in a:
                if not isinstance(a[k], torch.Tensor):
                    assert a[k] == b[k]
                elif torch.is_floating_point(a[k]):
                    torch.testing.assert_close(a[k], b[k], atol=1e-4, rtol=1e-4)
                else:
                    assert torch.equal(a[k], b[k])
        assert not info_log()  # this storage cannot decode patch-wise, so no selective decode is active

    for ow, keep in zip(out["overwrite"], out["keep"]):
        assert tuple(keep["video"].shape) == (3, 4, 3, 16, 16) and tuple(ow["video"].shape) == (3, 4, 2 * 3 * 8 * 8)
        assert "tokens" not in ow
        assert torch.equal(ow["mask_visible"], keep["mask_visible"])
        torch.testing.assert_close(ow["video"], keep["tokens"], atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("modality", ["img2d", "video"])
@pytest.mark.parametrize("mask", [{}, {"target": "patches"}], ids=["overwrite", "keep"])
def test_a_to_image_after_the_crop_keeps_both_mask_paths_fused(modality, mask):
    video = modality == "video"
    lead = [T.UniformTemporalSubsample(4, source="video")] if video else []
    src = {"source": "video"} if video else {}
    tf = T.Compose(
        *lead,
        T.RandomResizedCrop(16, scale=(0.5, 1.0), **src),
        T.ToImage(**src),
        T.Normalize(**src),
        T.PatchMask(8, keep_ratio=0.5, **({"tubelet_size": 2} if video else {}), **src, **mask),
    )
    sel, _, plan = select_view_fast(tf, device="cpu", modality=modality, reference=False)
    bp = plan.branches[0]
    assert sel is not None and sel.matched and (bp.gather is not None) is bool(mask)
    wanted = ".dense_clips" if mask and video else ".dense_ssl" if mask else ".sparse_patches"
    assert bp.signature[0] == modality + wanted

    key = "video" if video else "image"
    shape = (3, 8, 3, 24, 24) if video else (3, 3, 24, 24)
    batch = {key: torch.randint(0, 256, shape, dtype=torch.uint8)}
    compiled = compile_pipeline(tf, input_keys=[key], warn_fusion_breaks=False)
    params = compiled.draw(np.random.default_rng(1), {key: np.tile([24, 24], (3, 1))})
    ref = compiled.apply_batch(batch, params, reference=True)
    got = compiled.apply_batch(batch, params)
    assert got.keys() == ref.keys() >= {key, "mask_visible"} | set(mask.values())
    for k in got:
        torch.testing.assert_close(got[k], ref[k], atol=1e-4, rtol=1e-4)
