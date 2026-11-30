"""``ResizedImageStorage``: restart-coded reduced JPEG rows, read back through ``PlanLoader`` with the FAST decode and
view paths (CPU here; the CUDA entries run on CPU tensors through ``fake_cuda``)."""

# ruff: noqa: E402  (the imports follow the importorskip checks)

from __future__ import annotations

import io
import json

import numpy as np
import pytest


pytest.importorskip("numba")
torch = pytest.importorskip("torch")
from PIL import Image as PILImage

import stable_datasets.transforms as T
from stable_datasets.cache import open_cache
from stable_datasets.codecs import jpeg_restart
from stable_datasets.dataset import StableDataset
from stable_datasets.loading import PlanLoader
from stable_datasets.schema import ClassLabel, DatasetInfo, Features, Image, Value
from stable_datasets.storage import ResizedImageStorage, RowStorage, layout_class
from stable_datasets.tests.loading.test_cuda_stages import fake_cuda  # noqa: F401  (a pytest fixture)


NAMES = ["a", "b", "c"]
FEATURES = Features({"image": Image(), "label": ClassLabel(names=NAMES), "id": Value("int64")})


def png(i: int, size: tuple[int, int]) -> bytes:
    """A smooth picture (so JPEG chroma upsampling differences stay small)."""
    yy, xx = np.mgrid[: size[1], : size[0]]
    arr = np.stack([xx * 3 + i * 8, yy * 4 + i * 6, (xx + yy) * 2 + i * 9], -1).clip(0, 255).astype(np.uint8)
    out = io.BytesIO()
    PILImage.fromarray(arr).save(out, "PNG")
    return out.getvalue()


def build(tmp_path, storage: ResizedImageStorage, *, n=12, size=(48, 36), features=FEATURES) -> StableDataset:
    rows = [{"image": png(i, size), "label": i % 3, "id": i} for i in range(n)]
    meta = storage.write(enumerate(rows), features, str(tmp_path / "store"))
    opened = open_cache(meta.cache_dir, features)
    return StableDataset(
        features=features,
        info=DatasetInfo(features=features),
        backend=opened.backend,
        num_rows=opened.num_rows,
        storage=opened.storage,
    )


def decode(data: bytes) -> np.ndarray:
    return np.asarray(PILImage.open(io.BytesIO(data)).convert("RGB"))


def restart_coded(data: bytes) -> bool:
    buf = np.frombuffer(data, np.uint8)
    off = np.array([0, len(buf)], np.int64)
    _, _, ok = jpeg_restart.segment_lengths(buf, off, jpeg_restart.probe(buf, off))
    return bool(ok.all())


# -- the layout -------------------------------------------------------------------------------------------------------


def test_layout_is_registered_lazily_by_name():
    assert layout_class("resized-images") is ResizedImageStorage
    assert issubclass(ResizedImageStorage, RowStorage)


def test_write_and_open_round_trip(tmp_path):
    ds = build(tmp_path, ResizedImageStorage(max_side=24, quality=80))
    assert len(ds) == 12 and ds.storage == ResizedImageStorage(max_side=24, quality=80, columns=("image",))
    meta = json.loads((tmp_path / "store" / "_metadata.json").read_text())
    assert meta["layout"] == "resized-images"
    assert meta["resized-images"] == {"max_side": 24, "quality": 80, "restart_interval": 1, "columns": ["image"]}
    stored = ds.column("image")
    for i, data in enumerate(stored):
        assert restart_coded(data) and decode(data).shape == (18, 24, 3)
        assert ds[i]["label"] == i % 3 and ds[i]["id"] == i


def test_rows_are_read_like_any_other_dataset(tmp_path):
    ds = build(tmp_path, ResizedImageStorage(max_side=24))
    subset = ds.select([5, 1, 9])
    assert [r["id"] for r in (subset[i] for i in range(3))] == [5, 1, 9]
    assert len(list(ds.loader(5, transforms=T.Compose(T.RandomResizedCrop(8))))) == 3


def test_images_are_only_ever_made_smaller(tmp_path):
    ds = build(tmp_path, ResizedImageStorage(max_side=200), size=(48, 36))
    assert decode(ds.column("image")[0]).shape == (36, 48, 3)


def test_columns_option_converts_only_those(tmp_path):
    features = Features({"left": Image(), "right": Image(), "id": Value("int64")})
    rows = [{"left": png(i, (40, 40)), "right": png(i + 7, (40, 40)), "id": i} for i in range(4)]
    storage = ResizedImageStorage(max_side=10, columns=("left",))
    meta = storage.write(enumerate(rows), features, str(tmp_path / "two"))
    backend = open_cache(meta.cache_dir, features).backend
    row = backend.take(np.array([0])).rows()[0]
    assert decode(row["left"]).shape == (10, 10, 3) and restart_coded(row["left"])
    assert row["right"][:8] == b"\x89PNG\r\n\x1a\n" and decode(row["right"]).shape == (40, 40, 3), "untouched"


def test_spec_is_the_materialize_options(tmp_path):
    storage = ResizedImageStorage(max_side=24, quality=70)
    assert storage.spec(FEATURES) == {"image": {"max_side": 24, "quality": 70, "restart_interval": 1}}


def test_invalid_settings_and_columns(tmp_path):
    with pytest.raises(ValueError, match="max_side must be a positive int"):
        ResizedImageStorage(max_side=0)
    with pytest.raises(ValueError, match="quality"):
        ResizedImageStorage(quality=500)
    with pytest.raises(ValueError, match=r"needs Image columns; \['id'\]"):
        ResizedImageStorage(columns=("id",)).write(iter(()), FEATURES, str(tmp_path / "x"))
    with pytest.raises(ValueError, match="the dataset has none"):
        ResizedImageStorage().write(iter(()), Features({"id": Value("int64")}), str(tmp_path / "y"))


# -- the planner: FAST decode and views --------------------------------------------------------------------------------


def _loader(ds, **kwargs):
    tf = kwargs.pop("transforms", T.Compose(T.Normalize(mean=0.0, std=1.0)))
    return ds.loader(4, transforms=tf, **kwargs)


def test_loader_is_a_plan_loader_in_codec_plan_mode_with_fast_paths(tmp_path):
    ds = build(tmp_path, ResizedImageStorage(), size=(32, 32))
    tf = T.Compose(T.RandomResizedCrop(16), T.Flip(), T.Normalize())
    loader = ds.loader(4, transforms=tf)
    assert isinstance(loader, PlanLoader)
    text = str(loader.explain())
    assert "mode='codec-plan'" in text and "backend='jpeg-restart'" in text
    assert "site-1 decode FAST[jpeg_restart.cpu_canvas]" in text and "partial_decode=True" in text
    assert "site-2 view FAST[img2d.dense_ssl.cpu]" in text


def test_loader_decodes_the_stored_pixels(tmp_path):
    ds = build(tmp_path, ResizedImageStorage(), size=(32, 32))
    batches = list(_loader(ds))
    assert [b["image"].shape for b in batches] == [(4, 3, 32, 32)] * 3
    stored = ds.column("image")
    for batch in batches:
        for row, record in enumerate(batch["record"].tolist()):
            expected = decode(stored[record]).astype(np.float32).transpose(2, 0, 1)
            error = np.abs(batch["image"][row].numpy() - expected)
            assert error.mean() < 2 and error.max() <= 12, "the FAST decode differs from Pillow's by rounding only"
            assert batch["label"][row].item() == record % 3


def test_loader_applies_a_fused_view_chain_and_is_seed_deterministic(tmp_path):
    ds = build(tmp_path, ResizedImageStorage(max_side=32), size=(48, 36))
    tf = T.Compose(T.RandomResizedCrop(16, scale=(0.3, 0.9)), T.Flip(p=0.5), T.Normalize())
    first = list(ds.loader(4, transforms=tf, shuffle=True, seed=7))
    again = list(ds.loader(4, transforms=tf, shuffle=True, seed=7))
    other = list(ds.loader(4, transforms=tf, shuffle=True, seed=8))
    assert all(b["image"].shape == (4, 3, 16, 16) for b in first)
    for a, b in zip(first, again):
        assert torch.equal(a["image"], b["image"]) and torch.equal(a["record"], b["record"])
    assert any(not torch.equal(a["record"], b["record"]) for a, b in zip(first, other))
    assert sorted(torch.cat([b["record"] for b in first]).tolist()) == list(range(12))


def test_loader_over_selected_rows_addresses_the_physical_records(tmp_path):
    ds = build(tmp_path, ResizedImageStorage(), size=(32, 32))
    view = ds.select([10, 3, 7, 0])
    (batch,) = list(_loader(view))
    assert batch["record"].tolist() == [10, 3, 7, 0]
    assert batch["label"].tolist() == [10 % 3, 3 % 3, 7 % 3, 0]


def test_the_planner_pack_is_written_once_and_reused(tmp_path):
    ds = build(tmp_path, ResizedImageStorage(), size=(32, 32))
    store = tmp_path / "store"
    assert not list(store.glob("_pack.*"))
    list(_loader(ds))
    blob, index = store / "_pack.image.bin", store / "_pack.image.npz"
    assert blob.exists() and index.exists() and not list(store.glob("*.tmp*"))
    assert blob.stat().st_size == sum(len(b) for b in ds.column("image"))
    stamp = (blob.stat().st_mtime_ns, index.stat().st_mtime_ns)
    list(_loader(ds))
    assert (blob.stat().st_mtime_ns, index.stat().st_mtime_ns) == stamp


def test_cuda_decode_and_views_match_cpu_under_fake_cuda(tmp_path, fake_cuda):  # noqa: F811
    ds = build(tmp_path, ResizedImageStorage(), size=(32, 32))
    tf = T.Compose(T.RandomResizedCrop(16, scale=(0.3, 0.9)), T.Flip(p=0.5), T.Normalize())
    cpu = list(ds.loader(4, transforms=tf, seed=3, shuffle=True))
    loader = ds.loader(4, transforms=tf, seed=3, shuffle=True, device="cuda", pin_memory=False)
    got = list(loader)
    loader.close()
    assert len(got) == len(cpu) == 3
    for a, b in zip(got, cpu):
        assert torch.equal(a["record"], b["record"])
        assert torch.allclose(a["image"], b["image"], atol=1e-4)


def test_loader_needs_restart_coded_images(tmp_path):
    from stable_datasets.storage.rows import write_lance_cache

    rows = []
    for i in range(6):
        out = io.BytesIO()
        PILImage.fromarray(decode(png(i, (32, 32)))).save(out, "JPEG")
        rows.append({"image": out.getvalue(), "label": 0, "id": i})
    write_lance_cache(enumerate(rows), FEATURES, tmp_path / "plain")
    opened = open_cache(tmp_path / "plain", FEATURES)
    plain = StableDataset(
        features=FEATURES,
        info=DatasetInfo(features=FEATURES),
        backend=opened.backend,
        num_rows=opened.num_rows,
        storage=ResizedImageStorage(),
    )
    with pytest.raises(ValueError, match="not restart-coded"):
        list(_loader(plain))


# -- one primitive: the storage and materialize write the same bytes -----------------------------------------------------------


def test_storage_and_materialize_share_the_same_transcode(tmp_path):
    from stable_datasets.codecs import ImagePrep

    ds = build(tmp_path, ResizedImageStorage(max_side=20, quality=75), size=(48, 36))
    for i, data in enumerate(ds.column("image")):
        assert data == ImagePrep.prepare(png(i, (48, 36)), max_side=20, quality=75)


def test_materialized_dataset_end_to_end_through_the_fast_loader(tmp_path):
    from stable_datasets import load_dataset
    from stable_datasets.tests.test_materialize import Pictures

    kw = {"processed_cache_dir": str(tmp_path / "processed"), "download_dir": str(tmp_path / "downloads")}
    ds = load_dataset(Pictures, split="train", materialize={"max_side": 32}, **kw)
    assert isinstance(ds.storage, ResizedImageStorage)
    tf = T.Compose(T.RandomResizedCrop(16, scale=(0.3, 0.9)), T.Flip(p=0.5), T.Normalize())
    loader = ds.loader(5, transforms=tf, shuffle=True, seed=1, drop_last=True)
    assert "site-1 decode FAST[jpeg_restart.cpu_canvas]" in str(loader.explain())
    batches = list(loader)
    assert len(batches) == 2 and all(b["image"].shape == (5, 3, 16, 16) for b in batches)
    assert all(b["label"].tolist() == [r % 2 for r in b["record"].tolist()] for b in batches)
