"""Lazy datasets and loader-driven materialization: ``loader.materialize(mode)``, ``ds.loader(materialize=mode)``,
``infer_storage`` and the one-line ``explain()`` tip. Everything runs offline on synthetic datasets."""

# ruff: noqa: E402  (the imports follow the importorskip checks)

from __future__ import annotations

import io
import json
import shutil
import subprocess
import threading
import warnings
from pathlib import Path

import numpy as np
import pytest


torch = pytest.importorskip("torch")
pytest.importorskip("numba")
from PIL import Image as PILImage

import stable_datasets.core.auto as auto
import stable_datasets.transforms as T
from stable_datasets import (
    BaseDatasetBuilder,
    ClassLabel,
    DatasetInfo,
    DatasetSource,
    Features,
    Image,
    MaterializeWarning,
    ResizedImageStorage,
    Series,
    Version,
)
from stable_datasets.codecs import ImagePrep
from stable_datasets.codecs.jpeg_header import jpeg_header
from stable_datasets.core.auto import DeferredLoader, LoaderPlan, infer_storage
from stable_datasets.core.lazy import LazyStableDataset
from stable_datasets.core.materialize import read_provenance
from stable_datasets.core.splits import SplitGenerator
from stable_datasets.loading import ClipWindows, PlanLoader
from stable_datasets.storage import RowStorage, VideoStorage, VolumeStorage


def jpeg(i: int, size=(64, 48), quality=95) -> bytes:
    arr = (np.random.RandomState(i).rand(size[1], size[0], 3) * 255).astype(np.uint8)
    out = io.BytesIO()
    PILImage.fromarray(arr).save(out, "JPEG", quality=quality)
    return out.getvalue()


def pixels(data: bytes) -> np.ndarray:
    return np.asarray(PILImage.open(io.BytesIO(data)).convert("RGB"))


class _Builder(BaseDatasetBuilder):
    VERSION = Version("0.0.0")
    SOURCE = DatasetSource(homepage="https://example.com", assets={}, citation="TBD")
    calls: list = []

    def _split_generators(self):
        type(self).calls.append("generators")
        return [SplitGenerator("train", {"n": 10})]

    def _iter_examples(self, n):
        raise NotImplementedError


class _ImageBuilder(_Builder):
    def _info(self):
        return DatasetInfo(features=Features({"image": Image(), "label": ClassLabel(names=["a", "b"])}))


class Pictures(_ImageBuilder):
    def _iter_examples(self, n):
        type(self).calls.append("iterate")
        for i in range(n):
            yield i, {"image": jpeg(i), "label": i % 2}


class PngPictures(_ImageBuilder):
    def _iter_examples(self, n):
        type(self).calls.append("iterate")
        for i in range(n):
            arr = (np.random.RandomState(i).rand(24, 32, 3) * 255).astype(np.uint8)
            yield i, {"image": arr, "label": i % 2}


def progressive(i: int) -> bytes:
    arr = (np.random.RandomState(i).rand(48, 64, 3) * 255).astype(np.uint8)
    out = io.BytesIO()
    PILImage.fromarray(arr).save(out, "JPEG", progressive=True)
    return out.getvalue()


class MixedPictures(_ImageBuilder):
    def _iter_examples(self, n):
        type(self).calls.append("iterate")
        for i in range(n):
            yield i, {"image": progressive(i) if i == 7 else jpeg(i), "label": i % 2}


class LateMixedPictures(_ImageBuilder):
    """The first thousand rows are all restart-codable, so Lance has already started writing when the odd one shows up."""

    def _split_generators(self):
        type(self).calls.append("generators")
        return [SplitGenerator("train", {"n": 1100})]

    def _iter_examples(self, n):
        type(self).calls.append("iterate")
        for i in range(n):
            yield i, {"image": progressive(i) if i == 1050 else jpeg(i, size=(16, 12)), "label": i % 2}


class Signals(_Builder):
    def _info(self):
        return DatasetInfo(features=Features({"x": Series("float32"), "label": ClassLabel(names=["a", "b"])}))

    def _iter_examples(self, n):
        for i in range(n):
            yield i, {"x": np.zeros((8, 2), np.float32), "label": i % 2}


@pytest.fixture
def kw(tmp_path):
    for builder in (Pictures, PngPictures):
        builder.calls.clear()
    return {"processed_cache_dir": str(tmp_path / "processed"), "download_dir": str(tmp_path / "downloads")}


@pytest.fixture
def prep_calls(monkeypatch):
    calls = []
    original = ImagePrep.__call__
    monkeypatch.setattr(ImagePrep, "__call__", lambda self, raw: calls.append(1) or original(self, raw))
    return calls


def stores(kw) -> list[str]:
    root = Path(kw["processed_cache_dir"])
    return sorted(p.name for p in root.iterdir() if p.is_dir()) if root.exists() else []


def chain():
    return T.Compose(T.RandomResizedCrop(16), T.Flip())


def canonical(kw) -> object:
    """A built dataset in the plain row layout with the builder's JPEGs untouched (what older caches hold)."""
    return Pictures(split="train", storage=RowStorage(), **kw).download()


def stored_images(ds) -> list[bytes]:
    return list(ds.column("image"))


def test_a_lazy_dataset_builds_on_first_access_once_and_a_later_load_binds_the_store(kw):
    ds = Pictures(split="train", **kw)
    assert isinstance(ds, LazyStableDataset) and not ds.is_built
    assert Pictures.calls == [] and stores(kw) == []
    assert list(ds.features) == ["image", "label"] and ds.info.features is ds.features
    view = ds.with_format("torch")
    assert view.is_built is False and Pictures.calls == []
    assert view[0]["image"].shape == (3, 48, 64), "a view builds the dataset with its own settings"
    assert len(ds) == 10 and ds.is_built and ds[0]["label"] == 0
    assert Pictures.calls == ["generators", "iterate"] and len(stores(kw)) == 1
    assert ds.download() is ds
    again = Pictures(split="train", **kw)
    assert not isinstance(again, LazyStableDataset) and again.is_built
    assert Pictures.calls == ["generators", "iterate"], "a store on disk binds without building anything"


def test_a_bad_split_errors_and_pickling_gives_a_plain_dataset(kw):
    import pickle

    with pytest.raises(ValueError, match="Split 'nope' not found"):
        len(Pictures(split="nope", **kw))
    clone = pickle.loads(pickle.dumps(Pictures(split="train", **kw)))
    assert not isinstance(clone, LazyStableDataset) and len(clone) == 10


def test_the_default_build_of_jpeg_images_is_lossless_restart_coded(kw):
    ds = Pictures(split="train", **kw)
    assert type(ds.storage) is ResizedImageStorage
    assert not (Path(ds._cache_dir) / "materialize.json").exists(), "the canonical store is not a materialized copy"
    for i, data in enumerate(stored_images(ds)):
        assert jpeg_header(data).restart_interval == 1
        np.testing.assert_array_equal(pixels(data), pixels(jpeg(i)))
    assert [ds[i]["label"] for i in range(10)] == [i % 2 for i in range(10)]


def test_datasets_that_cannot_be_recoded_losslessly_keep_their_layout_and_bytes(kw):
    png = PngPictures(split="train", **kw)
    assert type(png.storage) is RowStorage
    np.testing.assert_array_equal(
        np.asarray(png[3]["image"]), (np.random.RandomState(3).rand(24, 32, 3) * 255).astype(np.uint8)
    )
    MixedPictures.calls.clear()
    ds = MixedPictures(split="train", **kw)
    assert type(ds.storage) is RowStorage and len(ds) == 10
    assert stored_images(ds)[7] == progressive(7) and stored_images(ds)[0] == jpeg(0)
    assert MixedPictures.calls == ["generators", "iterate", "iterate"], "built again as it was, nothing half written"
    assert len(stores(kw)) == 2


def test_an_image_that_cannot_be_recoded_after_the_first_batch_still_falls_back_to_the_row_layout(kw):
    """Lance reads the examples through the Arrow C Data interface and reports a Python exception raised there as its
    own ``OSError``, so a refusal after the first record batch must not escape the build."""
    LateMixedPictures.calls.clear()
    ds = LateMixedPictures(split="train", **kw)
    assert type(ds.storage) is RowStorage and len(ds) == 1100
    images = stored_images(ds)
    assert images[1050] == progressive(1050) and images[0] == jpeg(0, size=(16, 12))
    assert LateMixedPictures.calls == ["generators", "iterate", "iterate"]
    assert len(stores(kw)) == 1


def test_materialize_of_an_unbuilt_dataset_is_one_pass_too(kw, tmp_path, prep_calls):
    ds = Pictures(split="train", **kw)
    made = ds.materialize(tmp_path / "small", max_side=16)
    assert Pictures.calls == ["generators", "iterate"] and not ds.is_built and len(prep_calls) == 10
    assert made[0]["image"].size == (16, 12) and stores(kw) == []
    assert ds.materialize(tmp_path / "small", max_side=16)._cache_dir == made._cache_dir
    assert Pictures.calls == ["generators", "iterate"], "a matching store is opened without touching the builder"


def test_materialize_arguments_are_checked_and_nothing_is_written_by_default(kw, tmp_path):
    ds = canonical(kw)
    before = stores(kw)
    loader = ds.loader(4, transforms=chain())
    with pytest.raises(TypeError, match="mode"):
        loader.materialize()
    for bad in (True, "auto", "inplace", None, "Separate"):
        with pytest.raises(ValueError, match="'separate'.*'in_place'"):
            loader.materialize(bad)
    for bad in (True, "auto", "/some/where"):
        with pytest.raises(ValueError, match="materialize='separate'.*materialize='in_place'"):
            ds.loader(4, transforms=chain(), materialize=bad)
    with pytest.raises(ValueError, match="into=.*in_place"):
        loader.materialize("in_place", into=tmp_path / "x")
    with pytest.raises(TypeError, match="storage= .*or overrides"):
        loader.materialize("separate", storage=ResizedImageStorage(), max_side=8)
    with pytest.raises(ValueError, match="unknown override.*bogus"):
        loader.materialize("separate", bogus=1)
    with pytest.raises(TypeError, match="ds.loader"):
        infer_storage(object())
    next(iter(loader))
    assert isinstance(loader, PlanLoader) and stores(kw) == before and type(ds.storage) is RowStorage
    assert not (tmp_path / "x").exists()


def test_images_infer_lossless_restart_coding_and_never_downscale(kw):
    ds = canonical(kw)
    for transforms in (chain(), T.Compose(T.Resize(8), T.CenterCrop(8)), None):
        storage = infer_storage(ds.loader(4, transforms=transforms))
        assert storage == ResizedImageStorage() and storage.max_side is None and storage.quality is None
    loader = ds.loader(4, transforms=chain())
    assert infer_storage(loader, max_side=12) == ResizedImageStorage(max_side=12)
    assert infer_storage(loader, quality=80, restart_interval=2) == ResizedImageStorage(quality=80, restart_interval=2)


def test_non_jpeg_images_are_flagged_lossy(kw):
    ds = PngPictures(split="train", **kw).download()
    found = auto.recommend(LoaderPlan(ds, 4, {"transforms": chain()}))
    assert found.storage == ResizedImageStorage() and found.lossy and "not baseline JPEG" in found.reason
    with pytest.warns(MaterializeWarning, match="lossy"):
        ds.loader(4, transforms=chain()).materialize("separate")


def test_columns_without_a_layout_infer_nothing(kw):
    plan = LoaderPlan(Signals(split="train", **kw), 2, {})
    assert infer_storage(plan) is None
    with pytest.raises(ValueError, match="no column.*to override"):
        infer_storage(plan, chunk=8)


class Videos(_Builder):
    def _info(self):
        from stable_datasets.core.schema import Video

        return DatasetInfo(features=Features({"video": Video(), "label": ClassLabel(names=["a", "b"])}))

    def _iter_examples(self, n):
        raise NotImplementedError("never built: the inference reads the declared features")


class Volumes(_Builder):
    chunk = 16

    def _info(self):
        from stable_datasets.core.schema import Volume

        return DatasetInfo(
            features=Features(
                {"image": Volume("float32", chunk=self.chunk), "mask": Volume("uint8", kind="label", chunk=self.chunk)}
            )
        )

    def _iter_examples(self, n):
        type(self).calls.append("iterate")
        for i in range(n):
            shape = (28 + i, 26, 20)
            vol = np.arange(int(np.prod(shape)), dtype=np.float32).reshape(shape)
            mask = np.zeros(shape, np.uint8)
            mask[3:7, 4:8, 5:9] = 1 + i % 2
            yield i, {"image": vol, "mask": mask}


def video_plan(kw, transforms=None, **loader_kwargs):
    return LoaderPlan(Videos(split="train", **kw), 4, {"transforms": transforms, **loader_kwargs})


@pytest.mark.parametrize(
    ("transforms", "kwargs", "codec", "short_edge"),
    [
        (T.Compose(T.RandomResizedCrop(224), T.Flip()), {}, "h264", None),
        (T.Compose(T.Resize(128), T.RandomCrop(112)), {}, "h264", 128),
        (T.Compose(T.RandomResizedCrop(224)), {"stride": 2}, "jpeg", None),
        (T.Compose(T.RandomResizedCrop(224)), {"windows": ClipWindows(8, 4)}, "jpeg", None),
        (T.Compose(T.Resize(112), T.PatchMask(16, tubelet_size=2, keep_ratio=0.5)), {"frames": 8}, "jpeg", 112),
    ],
)
def test_video_inference_follows_the_pipeline(kw, transforms, kwargs, codec, short_edge):
    storage = infer_storage(video_plan(kw, transforms, **kwargs))
    assert storage == VideoStorage(codec=codec, short_edge=short_edge)


def test_video_overrides_and_replacement(kw):
    plan = video_plan(kw, T.Compose(T.Resize(128)))
    assert infer_storage(plan, fps=7.5, short_edge=256, crf=23) == VideoStorage(
        codec="h264", fps=7.5, short_edge=256, crf=23
    )
    assert infer_storage(plan, codec="jpeg") == VideoStorage(codec="jpeg", short_edge=128)
    assert auto.recommend(plan, storage=VideoStorage(codec="jpeg", fps=5)).storage == VideoStorage(codec="jpeg", fps=5)


@pytest.mark.parametrize(
    ("transforms", "kwargs", "expected"),
    [
        (T.Compose(T.RandomCrop((96, 96, 96), source=["image", "mask"])), {}, (32, 32, 32)),
        (T.Compose(T.RandomCrop((16, 16, 16), source=["image", "mask"])), {}, (8, 8, 8)),
        (None, {"sampler": "foreground"}, (16, 16, 16)),
    ],
)
def test_volume_inference_aligns_chunks_to_the_crop(kw, transforms, kwargs, expected):
    from stable_datasets.loading import Foreground

    if kwargs.get("sampler") == "foreground":
        kwargs = {"sampler": Foreground([1], size=(40, 40, 40))}
    Volumes.chunk = 8 if expected == (16, 16, 16) else 16
    try:
        ds = Volumes(split="train", **kw)
        assert infer_storage(LoaderPlan(ds, 2, {"transforms": transforms, **kwargs})) == VolumeStorage(chunk=expected)
    finally:
        Volumes.chunk = 16


@pytest.mark.parametrize(
    ("make", "expected"),
    [
        (lambda: T.Compose(T.PatchMask(patch_size=(12, 12, 12), keep_ratio=0.5)), (12, 12, 12)),
        (lambda: T.Compose(T.PatchMask(patch_size=4, dims=3, keep_ratio=0.5)), (8, 8, 8)),
        (
            lambda: T.Compose(T.RandomCrop((96, 96, 96), source=["image", "mask"]), T.PatchMask3D((16, 24, 8))),
            (32, 24, 32),
        ),
    ],
    ids=["mask-only", "tiny-patch-lifted", "crop-then-mask"],
)
def test_volume_chunks_align_to_the_patch_mask_cubelets(kw, make, expected):
    ds = Volumes(split="train", **kw)
    storage = infer_storage(LoaderPlan(ds, 2, {"transforms": make()}))
    assert storage == VolumeStorage(chunk=expected)
    assert Volumes.calls == [], "inference reads the declared features: nothing was built"


def test_volumes_that_already_have_the_chunk_or_are_read_whole_need_nothing(kw):
    ds = Volumes(split="train", **kw)
    big = T.Compose(T.RandomCrop((32, 32, 32), source=["image", "mask"]))  # a 16-voxel chunk is what 32 asks for
    assert infer_storage(LoaderPlan(ds, 2, {"transforms": big})) is None
    assert infer_storage(LoaderPlan(ds, 2, {"transforms": None})) is None
    assert Volumes.calls == [], "inference reads the declared features: nothing was built"


def test_separate_writes_another_dataset_and_leaves_this_one_alone(kw, prep_calls):
    ds = canonical(kw)
    old = (ds._cache_dir, ds.storage, ds.features["image"].encode_format, stored_images(ds))
    loader = ds.loader(4, transforms=chain())
    new = loader.materialize("separate")
    assert new is not loader and isinstance(new, PlanLoader)
    made = new._plan.dataset
    assert made._cache_dir != ds._cache_dir and type(made.storage) is ResizedImageStorage
    assert (ds._cache_dir, ds.storage, ds.features["image"].encode_format, stored_images(ds)) == old
    assert not (Path(ds._cache_dir) / "materialize.json").exists()
    doc = read_provenance(made._cache_dir)
    json.loads((Path(made._cache_dir) / "materialize.json").read_text())
    assert (
        doc["layout"] == "resized-images" and "in_place" not in doc and doc["source"]["id"] == Path(ds._cache_dir).name
    )
    assert [jpeg_header(b).restart_interval for b in stored_images(made)] == [1] * 10
    for i, data in enumerate(stored_images(made)):
        np.testing.assert_array_equal(pixels(data), pixels(jpeg(i)))
    batch = next(iter(new))
    assert batch["image"].shape == (4, 3, 16, 16)
    assert len(prep_calls) == 10

    prep_calls.clear()
    before = {p: p.stat().st_mtime_ns for p in Path(made._cache_dir).rglob("*") if p.is_file()}
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        again = ds.loader(4, transforms=chain()).materialize("separate")._plan.dataset
    assert again._cache_dir == made._cache_dir and prep_calls == []
    assert {p: p.stat().st_mtime_ns for p in Path(again._cache_dir).rglob("*") if p.is_file()} == before
    assert len(stores(kw)) == 2


def test_separate_into_a_destination_and_over_a_selection(kw, tmp_path):
    ds = canonical(kw)
    target = tmp_path / "fast"
    made = ds.loader(4, transforms=chain()).materialize("separate", into=target)._plan.dataset
    assert Path(made._cache_dir) == target and (target / "materialize.json").exists()
    assert len(stores(kw)) == 1
    picked = ds.select(range(0, 10, 2)).loader(2, transforms=chain()).materialize("separate")._plan.dataset
    assert len(picked) == 5 and [picked[i]["label"] for i in range(5)] == [0] * 5


def test_overrides_and_a_full_storage_replace_the_inferred_layout(kw):
    ds = canonical(kw)
    small = ds.loader(4, transforms=chain()).materialize("separate", max_side=16)._plan.dataset
    assert small.storage.max_side == 16 and small[0]["image"].size == (16, 12)
    assert read_provenance(small._cache_dir)["spec"]["image"]["max_side"] == 16
    assert small.storage.restart_interval == 1, "the fields that were not named keep the inferred value"
    whole = ds.loader(4, transforms=chain()).materialize(
        "separate", storage=ResizedImageStorage(max_side=20, quality=70)
    )
    spec = read_provenance(whole._plan.dataset._cache_dir)["spec"]["image"]
    assert (spec["max_side"], spec["quality"]) == (20, 70)
    assert read_provenance(small._cache_dir)["id"] != read_provenance(whole._plan.dataset._cache_dir)["id"]


def test_already_optimal_is_an_instant_no_op_that_returns_the_loader(kw, prep_calls):
    ds = Pictures(split="train", **kw).download()
    loader = ds.loader(4, transforms=chain())
    before = stores(kw)
    prep_calls.clear()
    for mode in ("separate", "in_place"):
        assert loader.materialize(mode) is loader
    assert stores(kw) == before and prep_calls == []
    assert ds.loader(4, transforms=chain(), materialize="in_place")._plan.dataset is ds
    assert infer_storage(loader) is None and "tip:" not in str(loader.explain())


def _settings(ds):
    return ds._transform, ds._format_type, ds._decode_images, ds._video_decode_config


@pytest.mark.parametrize("built", [True, False], ids=["built", "unbuilt"])
def test_separate_keeps_the_view_settings_of_the_dataset_it_was_made_from(kw, built):
    tf = chain()
    marker = object()  # a video decode config would need a video column: only the attribute is carried
    ds = canonical(kw) if built else Pictures(split="train", **kw)
    view = ds.with_transform(tf).with_format("numpy").set_decode(False)._derive(_video_decode_config=marker)
    assert _settings(view) == (tf, "numpy", False, marker)
    for made in (
        view.loader(4, materialize="separate")._plan.dataset,
        view.loader(4).materialize("separate")._plan.dataset,
    ):
        assert made._cache_dir != view._cache_dir and type(made.storage) is ResizedImageStorage
        assert _settings(made) == (tf, "numpy", False, marker)
    assert _settings(view) == (tf, "numpy", False, marker)
    batch = next(iter(ds.with_transform(tf).loader(4, materialize="separate", shuffle=False)))
    assert batch["image"].shape == (4, 3, 16, 16), "the loader over the new store applies the dataset's transform"


def test_in_place_recodes_jpegs_losslessly_and_the_dataset_reads_the_new_store(kw):
    ds = canonical(kw)
    cache = Path(ds._cache_dir)
    with pytest.raises(ValueError, match="whole store.*separate"):
        ds.select([0, 1, 2]).loader(2, transforms=chain()).materialize("in_place")
    loader = ds.loader(4, transforms=chain())
    new = loader.materialize("in_place")
    assert new is not loader and new._plan.dataset is ds
    assert Path(ds._cache_dir) == cache and type(ds.storage) is ResizedImageStorage
    doc = read_provenance(cache)
    assert doc["in_place"] is True and doc["layout"] == "resized-images"
    for i, data in enumerate(stored_images(ds)):
        assert jpeg_header(data).restart_interval == 1
        np.testing.assert_array_equal(pixels(data), pixels(jpeg(i)))
    assert len(stores(kw)) == 1 and not any(p.name.endswith((".inplace", ".old")) for p in cache.parent.iterdir())
    assert next(iter(new))["image"].shape == (4, 3, 16, 16)
    again = Pictures(split="train", storage=RowStorage(), **kw)
    assert again.is_built and type(again.storage) is ResizedImageStorage, "a later load opens the replaced store"
    assert new.materialize("in_place") is new, "and a second call finds it optimal"


def test_in_place_with_a_resize_converts_into_a_staged_store_and_swaps_it_in(kw):
    ds = canonical(kw)
    cache = Path(ds._cache_dir)
    messages = []
    from loguru import logger

    sink = logger.add(messages.append, level="INFO")
    try:
        new = ds.loader(4, transforms=chain()).materialize("in_place", max_side=16)
    finally:
        logger.remove(sink)
    assert any("then swapping it in" in str(m) for m in messages)
    assert Path(ds._cache_dir) == cache and ds[0]["image"].size == (16, 12) and len(ds) == 10
    doc = read_provenance(cache)
    assert doc["in_place"] is True and doc["spec"]["image"]["max_side"] == 16
    assert sorted(p.name for p in cache.parent.iterdir() if p.is_dir()) == [cache.name]
    assert not any(p.suffix in {".inplace", ".old", ".tmp"} for p in cache.parent.iterdir())
    assert next(iter(new))["image"].shape == (4, 3, 16, 16)
    again = Pictures(split="train", storage=RowStorage(), **kw)
    assert again[0]["image"].size == (16, 12) and again.features["image"].encode_format == "JPEG"


def test_in_place_on_a_dataset_that_is_not_built_builds_the_new_layout_directly(kw, prep_calls):
    ds = Pictures(split="train", storage=RowStorage(), **kw)
    loader = ds.loader(4, transforms=chain())
    assert isinstance(loader, DeferredLoader) and Pictures.calls == []
    new = loader.materialize("in_place")
    assert Pictures.calls == ["generators", "iterate"], "downloaded and written once"
    assert len(prep_calls) == 10 and ds.is_built and type(ds.storage) is ResizedImageStorage
    assert len(stores(kw)) == 1, "no raw copy and no sibling: the canonical store is the converted one"
    assert read_provenance(ds._cache_dir)["in_place"] is True
    assert next(iter(new))["image"].shape == (4, 3, 16, 16)
    Pictures.calls.clear()
    again = Pictures(split="train", storage=RowStorage(), **kw)
    assert len(again) == 10 and Pictures.calls == []


def test_separate_on_a_dataset_that_is_not_built_never_writes_a_raw_copy(kw, prep_calls):
    ds = Pictures(split="train", **kw)
    loader = ds.loader(4, transforms=chain())
    assert isinstance(loader, DeferredLoader) and Pictures.calls == [] and stores(kw) == []
    new = loader.materialize("separate")
    assert Pictures.calls == ["generators", "iterate"], "one download, one pass"
    names = stores(kw)
    assert len(names) == 1 and ".m-" in names[0], f"only the materialized store exists: {names}"
    assert len(prep_calls) == 10
    assert not ds.is_built, "the original dataset is still unbuilt"
    assert next(iter(new))["image"].shape == (4, 3, 16, 16)
    Pictures.calls.clear()
    again = ds.loader(4, transforms=chain()).materialize("separate")
    assert Pictures.calls == [] and again._plan.dataset._cache_dir == new._plan.dataset._cache_dir


def test_a_dataset_built_meanwhile_is_converted_from_its_store(kw, prep_calls):
    ds = Pictures(split="train", **kw)
    loader = ds.loader(4, transforms=chain())
    Pictures(split="train", **kw).download()  # another process builds it
    Pictures.calls.clear()
    loader.materialize("in_place")
    assert Pictures.calls == [] and ds.is_built


def test_explain_tells_when_materializing_would_help(kw):
    ds = canonical(kw)
    loader = ds.loader(4, transforms=chain())
    report = loader.explain()
    assert report.tip is not None and report.tip.startswith("tip: call loader.materialize(")
    assert 'loader.materialize("separate")' in str(report) and 'loader.materialize("in_place")' in str(report)
    assert "restart-coded JPEG" in report.tip
    assert loader.materialize("separate").explain().tip is None


@pytest.mark.parametrize("process_group", [True, False], ids=["barrier", "store-lock"])
def test_ranks_write_a_shared_store_once_and_every_rank_opens_it(kw, tmp_path, monkeypatch, prep_calls, process_group):
    target = tmp_path / "shared"
    barrier = threading.Barrier(4)
    local = threading.local()
    waited = []

    def rank_world(kwargs=None):
        def wait():
            waited.append(local.rank)
            barrier.wait(timeout=30)

        return local.rank, 4, wait if process_group else None

    monkeypatch.setattr(auto, "rank_world", rank_world)
    canonical(kw)
    prep_calls.clear()
    made = {}

    def run(rank):
        local.rank = rank
        ds = Pictures(split="train", storage=RowStorage(), **kw)
        made[rank] = ds.loader(4, transforms=chain()).materialize("separate", into=target)._plan.dataset

    threads = [threading.Thread(target=run, args=(r,)) for r in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(60)
    assert len(made) == 4 and sorted(waited) == ([0, 1, 2, 3] if process_group else [])
    assert {Path(d._cache_dir) for d in made.values()} == {target} and {len(d) for d in made.values()} == {10}
    assert len(prep_calls) == 10, "ten images converted in total, by one rank"
    assert not (tmp_path / "shared.tmp").exists()


def test_in_place_across_ranks_converts_once_and_every_rank_reads_the_new_store(kw, monkeypatch, prep_calls):
    canonical(kw)
    prep_calls.clear()
    monkeypatch.setattr(auto, "rank_world", lambda kwargs=None: (1, 2, None))
    rank0 = Pictures(split="train", storage=RowStorage(), **kw)
    rank1 = Pictures(split="train", storage=RowStorage(), **kw)  # opened the old store before rank 0 replaced it
    rank0.loader(4, transforms=chain()).materialize("in_place")
    assert len(prep_calls) == 10
    new = rank1.loader(4, transforms=chain()).materialize("in_place")
    assert len(prep_calls) == 10, "the second rank only opened what the first wrote"
    assert type(rank0.storage) is ResizedImageStorage and type(rank1.storage) is ResizedImageStorage
    assert next(iter(new))["image"].shape == (4, 3, 16, 16)


pytest.importorskip("zstandard")
pytest.importorskip("lz4")
CROP = T.Compose(T.RandomCrop((24, 24, 16), source=["image", "mask"]))


def test_volumes_are_rechunked_to_the_crop_in_a_separate_store(kw):
    ds = Volumes(split="train", **kw).download()
    old = {n: f.chunk for n, f in ds.features.items()}
    assert set(old.values()) == {(16, 16, 16)}
    loader = ds.loader(2, transforms=CROP)
    new = loader.materialize("separate")
    made = new._plan.dataset
    assert {f.chunk for f in made.features.values()} == {(8, 8, 8)} and type(made.storage) is VolumeStorage
    assert {n: f.chunk for n, f in ds.features.items()} == old, "the source is untouched"
    for i in range(10):
        a, b = ds[i], made[i]
        np.testing.assert_array_equal(a["image"], b["image"])
        np.testing.assert_array_equal(a["mask"], b["mask"])
    batch = next(iter(new))
    assert batch["image"].shape == (2, 1, 24, 24, 16) and batch["mask"].shape == (2, 1, 24, 24, 16)
    assert read_provenance(made._cache_dir)["layout"] == "volume-chunks"
    assert new.materialize("separate") is not None and len(stores(kw)) == 2


def test_volumes_convert_in_one_pass_from_the_download_and_in_place(kw):
    fresh = Volumes(split="train", **kw)
    one_pass = fresh.loader(2, transforms=CROP).materialize("separate")
    assert Volumes.calls == ["generators", "iterate"] and not fresh.is_built
    assert {f.chunk for f in one_pass._plan.dataset.features.values()} == {(8, 8, 8)}
    ds = Volumes(split="train", **kw).download()
    new = ds.loader(2, transforms=CROP).materialize("in_place")
    assert new._plan.dataset is ds and {f.chunk for f in ds.features.values()} == {(8, 8, 8)}
    assert next(iter(new))["image"].shape == (2, 1, 24, 24, 16)
    assert len(stores(kw)) == 2
    again = Volumes(split="train", **kw)
    assert again.is_built and {f.chunk for f in again.features.values()} == {(8, 8, 8)}
    np.testing.assert_array_equal(again[2]["image"], ds[2]["image"])


@pytest.fixture(scope="module")
def video_files(tmp_path_factory):
    pytest.importorskip("torchcodec")
    if shutil.which("ffmpeg") is None:
        pytest.skip("needs ffmpeg")
    root = tmp_path_factory.mktemp("videos")
    files = []
    for i, size in enumerate(["160x120", "128x96"]):
        path = root / f"v{i}.mp4"
        subprocess.run(
            ["ffmpeg", "-loglevel", "error", "-y", "-f", "lavfi", "-i", f"testsrc2=size={size}:rate=30", "-t", "2",
             "-pix_fmt", "yuv420p", str(path)],
            check=True,
        )  # fmt: skip
        files.append(path)
    return files


@pytest.fixture
def real_videos(video_files):
    class RealVideos(Videos):
        def _split_generators(self):
            return [SplitGenerator("train", {})]

        def _iter_examples(self):
            for i, path in enumerate(video_files):
                yield str(i), {"video": str(path), "label": i}

    return RealVideos


def test_video_is_written_in_the_codec_the_pipeline_needs(kw, real_videos):
    ds = real_videos(split="train", **kw)
    loader = ds.loader(2, frames=4, transforms=T.Compose(T.Resize(48), T.Flip()))
    new = loader.materialize("separate", fps=10)
    store = VideoStorage.from_features(new._plan.dataset.features)
    assert store.codec == "h264" and store.short_edge == 48 and store.fps == 10
    assert not ds.is_built and len(stores(kw)) == 1
    clip = next(iter(new))["video"]
    assert clip.shape[:3] == (2, 4, 3)

    sparse = real_videos(split="train", **kw).loader(
        2, frames=4, transforms=T.Compose(T.Resize(48), T.PatchMask(16, tubelet_size=2, keep_ratio=0.5))
    )
    assert infer_storage(sparse) == VideoStorage(codec="jpeg", short_edge=48)
    free = real_videos(split="train", **kw).loader(2, frames=4, stride=2, transforms=T.Compose(T.Resize(48)))
    assert free.materialize("separate", fps=10)._plan.dataset.features["video"].storage == "jpeg"


def test_a_video_store_that_cannot_serve_the_pipeline_says_how_to_rebuild_it(kw, real_videos):
    ds = real_videos(split="train", storage=VideoStorage(fps=10, short_edge=48), **kw)
    dense = ds.loader(2, frames=4, transforms=T.Compose(T.Resize(48)))
    assert dense.materialize("separate") is dense, "a dense H.264 store already serves a dense pipeline"
    with pytest.raises(ValueError, match="stored as h264.*storage=VideoStorage\\(codec='jpeg'\\)"):
        ds.loader(2, frames=4, stride=2, transforms=T.Compose(T.Resize(48))).materialize("separate")
