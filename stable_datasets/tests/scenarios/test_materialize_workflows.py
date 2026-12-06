"""``materialize(...)`` with ``ResizedImageStorage`` end to end: build, reuse, provenance, atomic writes, and training.

The "dataset" is a tiny in-test builder that yields JPEGs from memory (nothing is downloaded); every store is a real
Lance + restart-JPEG store under ``tmp_path`` that a real ``PlanLoader`` (codec-plan mode, spawned workers) reads back.
"""

# ruff: noqa: E402  (the imports follow the importorskip checks)

from __future__ import annotations

import io
import json
import warnings
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
import torch


pytest.importorskip("numba")
from PIL import Image as PILImage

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
    Value,
    Version,
    load_dataset,
)
from stable_datasets.codecs import ImagePrep
from stable_datasets.codecs import jpeg_restart as _jpeg_restart
from stable_datasets.core.splits import SplitGenerator
from stable_datasets.tests.scenarios import _support as S


N = 24


def _c_recoder_available() -> bool:
    try:
        _jpeg_restart._restart()
    except OSError:
        return False
    return True


needs_c_recoder = pytest.mark.skipif(
    not _c_recoder_available(),
    reason="re-encoding a JPEG store needs the C re-coder (a C compiler and libjpeg headers); the fallback is far slower",
)


def _jpeg(i: int, size=(64, 48)) -> bytes:
    """A smooth picture, so JPEG chroma differences between decoders stay tiny."""
    yy, xx = np.mgrid[: size[1], : size[0]]
    arr = np.stack([xx * 3 + i * 8, yy * 4 + i * 6, (xx + yy) * 2 + i * 9], -1).clip(0, 255).astype(np.uint8)
    out = io.BytesIO()
    PILImage.fromarray(arr).save(out, "JPEG", quality=95)
    return out.getvalue()


class Pictures(BaseDatasetBuilder):
    VERSION = Version("0.0.0")
    SOURCE = DatasetSource(homepage="https://example.com", assets={}, citation="TBD")
    calls: list = []

    def _info(self):
        features = Features({"image": Image(), "label": ClassLabel(names=["a", "b", "c"]), "id": Value("int64")})
        return DatasetInfo(features=features)

    def _split_generators(self):
        type(self).calls.append("generators")
        return [SplitGenerator("train", {"n": N}), SplitGenerator("test", {"n": 6})]

    def _iter_examples(self, n):
        type(self).calls.append("iterate")
        for i in range(n):
            yield i, {"image": _jpeg(i), "label": i % 3, "id": i}


@pytest.fixture
def kw(tmp_path):
    Pictures.calls.clear()
    return {"processed_cache_dir": str(tmp_path / "processed"), "download_dir": str(tmp_path / "downloads")}


def _size(value):
    return value.size if hasattr(value, "size") else (value.shape[1], value.shape[0])


def _tf():
    return T.Compose(T.RandomResizedCrop(16, scale=(0.3, 0.9)), T.Flip(p=0.5), T.Normalize())


def _full_images(ds, make_loader):
    """The stored pictures as the loader decodes them (no crop): ``(N, 3, H, W)``."""
    loader = make_loader(ds, 6, transforms=T.Compose(T.Normalize()), shuffle=False, workers=0)
    return torch.cat([b["image"] for b in loader])


def _warnings(fn):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = fn()
    return result, [str(w.message) for w in caught if issubclass(w.category, MaterializeWarning)]


# -- build, then train from the materialized store ---------------------------------------------------------------------
def test_materialize_resized_store_trains_and_resumes_through_plan_loader_with_workers(kw, make_loader):
    ds = load_dataset(Pictures, split="train", materialize={"max_side": 32}, **kw)
    assert ds.features["image"].encode_format == "JPEG" and len(ds) == N and _size(ds[0]["image"]) == (32, 24)

    loader = make_loader(ds, 4, transforms=_tf(), shuffle=True, seed=S.SEED, workers=2)
    text = str(loader.explain())
    assert "mode='codec-plan'" in text and "backend='jpeg-restart'" in text and "dense_ssl" in text
    oracle = make_loader(ds, 4, transforms=_tf(), shuffle=True, seed=S.SEED, workers=0)
    reference = make_loader(ds, 4, transforms=_tf(), shuffle=True, seed=S.SEED, workers=0, reference=True)

    seen = []
    for epoch in range(2):
        for loader_ in (loader, oracle, reference):
            loader_.set_epoch(epoch)
        batches = S.drain(loader)
        assert [tuple(b["image"].shape) for b in batches] == [(4, 3, 16, 16)] * 6
        assert sorted(S.batch_ids(batches, "record")) == list(range(N)), "every stored row exactly once"
        for b in batches:
            assert b["label"].tolist() == [r % 3 for r in b["record"].tolist()], "labels follow their rows"
            assert torch.isfinite(b["image"]).all()
        S.assert_batches_equal(batches, S.drain(oracle), f"epoch {epoch} vs workers=0")
        S.assert_batches_close(batches, S.drain(reference), atol=0.05, what=f"epoch {epoch} FAST vs reference")
        seen.append(S.batch_ids(batches, "record"))
    assert seen[0] != seen[1], "the epochs shuffle differently"

    # the job is preempted two batches into epoch 2 and restarts on 2 ranks with another batch size and worker count
    loader.set_epoch(2)
    oracle.set_epoch(2)
    want = S.samples(S.drain(oracle), "record")
    it = iter(loader)
    before = [next(it) for _ in range(2)]
    state = S.json_roundtrip(loader.state_dict())
    it.close()
    loader.close()
    assert state["epoch"] == 2 and state["samples_consumed"] == 8

    resumed = S.Job(make_loader, ds, world_size=2, batch_size=3, workers=1, tf=_tf, state=state)
    after, final = resumed.run()
    S.assert_partition([before, S.flat(after)], N, "record")
    S.assert_samples_equal(S.samples(before + S.flat(after), "record"), want, "resumed 1 -> 2 ranks")
    assert all(s["samples_consumed"] == N and s["epoch"] == 2 for s in final)


def test_resized_storage_and_materialize_make_the_same_store(kw, tmp_path):
    via_storage = Pictures(split="train", storage=ResizedImageStorage(max_side=32), **kw)
    via_materialize = Pictures(split="train", materialize={"image": {"max_side": 32}}, **kw)
    assert via_storage._cache_dir == via_materialize._cache_dir
    assert via_storage.column("image") == via_materialize.column("image")
    with pytest.raises(TypeError, match="pass one or the other"):
        Pictures(split="train", storage=ResizedImageStorage(max_side=20), materialize={"max_side": 8}, **kw)


def test_all_splits_materialize_into_one_store_each_and_load_into_loaders(kw, tmp_path, make_loader):
    both = load_dataset(Pictures, materialize={"max_side": 24}, path=tmp_path / "both", **kw)
    assert set(both) == {"train", "test"}
    for name, rows in (("train", N), ("test", 6)):
        loader = make_loader(both[name], 4, transforms=T.Compose(T.Normalize()), workers=0)
        assert sorted(S.batch_ids(S.drain(loader), "record")) == list(range(rows))


# -- cache hit / reuse -------------------------------------------------------------------------------------------------------
def test_second_materialize_is_a_cache_hit_and_leaves_the_store_untouched(kw, tmp_path, make_loader):
    target = tmp_path / "store"
    first = load_dataset(Pictures, split="train", materialize={"max_side": 32}, path=target, **kw)
    assert Pictures.calls.count("iterate") == 1
    doc = target / "materialize.json"
    stamp = doc.stat().st_mtime_ns

    first_images = _full_images(first, make_loader)  # the first loader writes the planner pack next to the store
    pack = sorted(target.glob("_pack.image.*.bin"))
    assert len(pack) == 1, "the pack is one blob keyed on the store version; its RecordIndex is kept node-wide"
    pack_stamp = [p.stat().st_mtime_ns for p in pack]

    Pictures.calls.clear()
    again = load_dataset(Pictures, split="train", materialize={"max_side": 32}, path=target, **kw)
    assert Pictures.calls == [], "a matching store is reused without touching the builder"
    assert again._cache_dir == first._cache_dir and doc.stat().st_mtime_ns == stamp

    canonical = load_dataset(Pictures, split="train", **kw)
    Pictures.calls.clear()
    via_method = canonical.materialize(target, max_side=32)
    assert Pictures.calls == [] and via_method._cache_dir == target and doc.stat().st_mtime_ns == stamp

    assert torch.equal(_full_images(again, make_loader), first_images)
    assert [p.stat().st_mtime_ns for p in pack] == pack_stamp, "the pack is written once and reused"


def test_materialize_from_the_canonical_cache_never_redownloads(kw, tmp_path):
    canonical = load_dataset(Pictures, split="train", **kw).download()
    Pictures.calls.clear()
    ds = canonical.materialize(tmp_path / "small", max_side=16)
    assert Pictures.calls == [] and _size(ds[0]["image"]) == (16, 12)
    assert [ds[i]["label"] for i in range(N)] == [canonical[i]["label"] for i in range(N)]


# -- provenance and mismatch ----------------------------------------------------------------------------------------------
@needs_c_recoder
def test_chained_materialize_warns_never_upscales_and_records_provenance(kw, make_loader):
    first = load_dataset(Pictures, split="train", materialize={"max_side": 32}, **kw)
    bigger, messages = _warnings(lambda: first.materialize(None, max_side=64))
    assert len(messages) == 1 and "longest side of 64px" in messages[0] and "never upscaled" in messages[0]
    assert _size(bigger[0]["image"]) == (32, 24), "a store is never enlarged"
    assert torch.equal(_full_images(bigger, make_loader), _full_images(first, make_loader))

    second, messages = _warnings(lambda: first.materialize(None, max_side=16, quality=70))
    assert any("JPEG" in m and "already" in m for m in messages), messages
    third, _ = _warnings(lambda: second.materialize(None, max_side=8))
    doc = json.loads((third._cache_dir / "materialize.json").read_text())
    assert [c["image"]["max_side"] for c in doc["chain"]] == [32, 16] and doc["spec"]["image"]["max_side"] == 8
    assert tuple(_full_images(third, make_loader).shape[1:]) == (3, 6, 8), (
        "the loader reads the last link of the chain"
    )


@needs_c_recoder
def test_a_clean_materialize_and_a_lossless_rewrap_stay_silent(kw):
    canonical = load_dataset(Pictures, split="train", **kw)
    first, messages = _warnings(lambda: canonical.materialize(None, max_side=32))
    assert messages == []
    _, messages = _warnings(lambda: first.materialize(None, restart_interval=2))
    assert not any("already" in m for m in messages), messages


def test_mismatch_raises_and_overwrite_replaces_what_the_loader_reads(kw, tmp_path, make_loader):
    target = tmp_path / "store"
    old = load_dataset(Pictures, split="train", materialize={"max_side": 32}, path=target, **kw)
    assert tuple(_full_images(old, make_loader).shape[1:]) == (3, 24, 32)

    with pytest.raises(ValueError, match="different materialized store.*overwrite=True"):
        load_dataset(Pictures, split="train", materialize={"max_side": 16}, path=target, **kw)
    with pytest.raises(ValueError, match="different materialized store"):
        load_dataset(Pictures, split="test", materialize={"max_side": 32}, path=target, **kw)
    assert tuple(_full_images(old, make_loader).shape[1:]) == (3, 24, 32), "a refused overwrite changes nothing"

    new = load_dataset(Pictures, split="train", materialize={"max_side": 16}, path=target, overwrite=True, **kw)
    assert tuple(_full_images(new, make_loader).shape[1:]) == (3, 12, 16)
    assert not (tmp_path / "store.old").exists() and not (tmp_path / "store.tmp").exists()


def test_a_directory_that_is_not_a_store_is_never_clobbered(kw, tmp_path):
    target = tmp_path / "precious"
    target.mkdir()
    (target / "notes.txt").write_text("keep")
    with pytest.raises(ValueError, match="not a materialized store"):
        load_dataset(Pictures, split="train", materialize={"max_side": 16}, path=target, **kw)
    assert (target / "notes.txt").read_text() == "keep"


# -- atomic writes ---------------------------------------------------------------------------------------------------------
def test_an_interrupted_write_leaves_nothing_behind_and_the_retry_trains(kw, tmp_path, monkeypatch, make_loader):
    target = tmp_path / "store"

    def broken(self, n):
        for i in range(n):
            if i == 9:
                raise KeyboardInterrupt
            yield i, {"image": _jpeg(i), "label": 0, "id": i}

    monkeypatch.setattr(Pictures, "_iter_examples", broken)
    with pytest.raises(KeyboardInterrupt):
        load_dataset(Pictures, split="train", materialize={"max_side": 16}, path=target, **kw)
    assert not target.exists() and not (tmp_path / "store.tmp").exists()
    assert not (tmp_path / "store.tmp.lock").exists()
    monkeypatch.undo()

    ds = load_dataset(Pictures, split="train", materialize={"max_side": 16}, path=target, **kw)
    assert len(ds) == N
    loader = make_loader(ds, 4, transforms=_tf(), shuffle=True, seed=2, workers=0)
    assert sorted(S.batch_ids(S.drain(loader), "record")) == list(range(N))


def test_a_failed_overwrite_keeps_the_old_store_readable(kw, tmp_path, monkeypatch, make_loader):
    target = tmp_path / "store"
    old = load_dataset(Pictures, split="train", materialize={"max_side": 32}, path=target, **kw)
    before = _full_images(old, make_loader)
    canonical = load_dataset(Pictures, split="train", **kw)

    def explode(*a, **k):
        raise RuntimeError("encoder died")

    monkeypatch.setattr(ImagePrep, "__call__", explode)
    with pytest.raises(RuntimeError, match="encoder died"):
        canonical.materialize(target, max_side=16, overwrite=True)
    monkeypatch.undo()

    survivor = load_dataset(Pictures, split="train", materialize={"max_side": 32}, path=target, **kw)
    assert torch.equal(_full_images(survivor, make_loader), before)
    assert not (tmp_path / "store.tmp").exists()


def test_a_stale_tmp_from_a_crashed_run_is_replaced(kw, tmp_path):
    target = tmp_path / "store"
    (tmp_path / "store.tmp").mkdir()
    (tmp_path / "store.tmp" / "garbage").write_text("half written")
    ds = load_dataset(Pictures, split="train", materialize={"max_side": 16}, path=target, **kw)
    assert len(ds) == N and not (tmp_path / "store.tmp").exists()


def test_concurrent_materializers_convert_once_and_share_one_store(kw, tmp_path, monkeypatch, make_loader):
    canonical = load_dataset(Pictures, split="train", **kw).download()
    calls = []
    original = ImagePrep.__call__
    monkeypatch.setattr(ImagePrep, "__call__", lambda self, raw: calls.append(1) or original(self, raw))
    target = tmp_path / "shared"
    with ThreadPoolExecutor(4) as pool:
        stores = list(pool.map(lambda _: canonical.materialize(target, max_side=16, workers=1), range(4)))
    assert len(calls) == N, "the store was converted once, not once per racer"
    assert not (tmp_path / "shared.tmp").exists()
    first = _full_images(stores[0], make_loader)
    assert all(torch.equal(_full_images(s, make_loader), first) for s in stores[1:])
