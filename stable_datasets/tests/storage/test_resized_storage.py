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
from stable_datasets.codecs import jpeg_restart
from stable_datasets.core.cache import open_cache
from stable_datasets.core.dataset import StableDataset
from stable_datasets.core.schema import ClassLabel, DatasetInfo, Features, Image, Value
from stable_datasets.storage import ResizedImageStorage
from stable_datasets.storage.packed import pack_loader, packed_records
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


# -- the planner: FAST decode and views --------------------------------------------------------------------------------


def _loader(ds, **kwargs):
    tf = kwargs.pop("transforms", T.Compose(T.Normalize(mean=0.0, std=1 / 255)))
    return ds.loader(4, transforms=tf, **kwargs)


def test_loader_decodes_the_stored_pixels(tmp_path):
    ds = build(tmp_path, ResizedImageStorage(), size=(32, 32))
    batches = list(_loader(ds))
    assert [b["image"].shape for b in batches] == [(4, 3, 32, 32)] * 3
    stored = ds.column("image")
    for batch in batches:
        for row, record in enumerate(batch["sample_idx"].tolist()):
            expected = decode(stored[record]).astype(np.float32).transpose(2, 0, 1)
            error = np.abs(batch["image"][row].numpy() - expected)
            assert error.mean() < 2 and error.max() <= 12, "the FAST decode differs from Pillow's by rounding only"
            assert batch["label"][row].item() == record % 3


def test_loader_resizes_the_shorter_edge_and_returns_each_aspect_ratio_as_it_is(tmp_path):
    sizes = [(48, 36), (36, 48), (40, 40), (60, 30)] * 3
    rows = [{"image": png(i, sizes[i]), "label": i % 3, "id": i} for i in range(12)]
    meta = ResizedImageStorage().write(enumerate(rows), FEATURES, str(tmp_path / "mixed"))
    opened = open_cache(meta.cache_dir, FEATURES)
    ds = StableDataset(
        features=FEATURES,
        info=DatasetInfo(features=FEATURES),
        backend=opened.backend,
        num_rows=opened.num_rows,
        storage=opened.storage,
    )
    batches = list(_loader(ds, transforms=T.Compose(T.Resize(16), T.Normalize())))
    assert [[tuple(t.shape) for t in b["image"]] for b in batches] == [
        [(3, 16, 21), (3, 21, 16), (3, 16, 16), (3, 16, 32)]
    ] * 3
    square = list(_loader(ds, transforms=T.Compose(T.Resize((16, 16)))))
    assert all(tuple(b["image"].shape) == (4, 3, 16, 16) for b in square)


def test_loader_applies_a_fused_view_chain_and_is_seed_deterministic(tmp_path):
    ds = build(tmp_path, ResizedImageStorage(max_side=32), size=(48, 36))
    tf = T.Compose(T.RandomResizedCrop(16, scale=(0.3, 0.9)), T.Flip(p=0.5), T.Normalize())
    first = list(ds.loader(4, transforms=tf, shuffle=True, seed=7))
    again = list(ds.loader(4, transforms=tf, shuffle=True, seed=7))
    other = list(ds.loader(4, transforms=tf, shuffle=True, seed=8))
    assert all(b["image"].shape == (4, 3, 16, 16) for b in first)
    for a, b in zip(first, again):
        assert torch.equal(a["image"], b["image"]) and torch.equal(a["sample_idx"], b["sample_idx"])
    assert any(not torch.equal(a["sample_idx"], b["sample_idx"]) for a, b in zip(first, other))
    assert sorted(torch.cat([b["sample_idx"] for b in first]).tolist()) == list(range(12))


def test_loader_over_selected_rows_addresses_the_physical_records(tmp_path):
    ds = build(tmp_path, ResizedImageStorage(), size=(32, 32))
    view = ds.select([10, 3, 7, 0])
    (batch,) = list(_loader(view))
    assert batch["sample_idx"].tolist() == [10, 3, 7, 0]
    assert batch["label"].tolist() == [10 % 3, 3 % 3, 7 % 3, 0]


def test_the_planner_reads_the_lance_files_and_copies_nothing(tmp_path):
    ds = build(tmp_path, ResizedImageStorage(), size=(32, 32))
    store = tmp_path / "store"
    before = sorted(p.name for p in store.rglob("*"))
    list(_loader(ds))
    assert not list(store.glob("_pack.*")) and sorted(p.name for p in store.rglob("*")) == before
    records = packed_records(ds, "image")
    assert all(str(store) in f for f in records.files)
    sizes = [len(b) for b in ds.column("image")]
    assert int(records.ragged_off[-1]) > 0 and len(records) == len(sizes)


def test_the_image_column_is_a_blob_column_and_reads_back_as_bytes(tmp_path):
    ds = build(tmp_path, ResizedImageStorage(), size=(32, 32))
    assert ds._backend.blob_columns == ["image"]
    images = ds.column("image")
    assert len(images) == 12 and all(bytes(b)[:2] == b"\xff\xd8" for b in images)
    assert ds[5]["image"].size == (32, 32)
    assert [bytes(b) for b in ds.select([4, 1]).column("image")] == [bytes(images[4]), bytes(images[1])]


def test_a_plain_binary_column_is_packed_and_loads_the_same_pixels(tmp_path):
    from stable_datasets.storage.rows import write_lance_cache

    rows = [{"image": png(i, (32, 32)), "label": i % 3, "id": i} for i in range(12)]
    blob = build(tmp_path, ResizedImageStorage(), size=(32, 32))
    jpegs = [bytes(b) for b in blob.column("image")]
    write_lance_cache(enumerate({**r, "image": j} for r, j in zip(rows, jpegs)), FEATURES, tmp_path / "plain")
    plain = open_cache(tmp_path / "plain", FEATURES)
    ds = StableDataset(
        features=FEATURES,
        info=DatasetInfo(features=FEATURES),
        backend=plain.backend,
        num_rows=plain.num_rows,
        storage=plain.storage,
    )
    assert ds._backend.blob_columns == []
    a = list(_loader(blob))
    b = list(pack_loader(ds, "image", 4, transforms=T.Compose(T.Normalize(mean=0.0, std=1 / 255))))
    assert list((tmp_path / "plain").glob("_pack.image.*.bin")) and not list((tmp_path / "store").glob("_pack.*"))
    for x, y in zip(a, b):
        assert torch.equal(x["image"], y["image"])


def test_reencode_of_a_blob_store_keeps_it_blob_and_copy_free(tmp_path):
    ds = build(tmp_path, ResizedImageStorage(), size=(32, 32))
    before = list(_loader(ds))
    new = ds.reencode(restart_interval=1, quality=90)
    assert new._backend.blob_columns == ["image"] and len(new) == 12
    after = list(_loader(new))
    assert [b["sample_idx"].tolist() for b in after] == [b["sample_idx"].tolist() for b in before]
    assert not list((tmp_path / "store").glob("_pack.*"))
    into = new.reencode(into=tmp_path / "small", max_side=16)
    assert into._backend.blob_columns == ["image"] and not list((tmp_path / "small").glob("_pack.*"))
    assert list(_loader(into))[0]["image"].shape[-2:] == (16, 16)


def test_cuda_decode_and_views_match_cpu_under_fake_cuda(tmp_path, fake_cuda):  # noqa: F811
    ds = build(tmp_path, ResizedImageStorage(), size=(32, 32))
    tf = T.Compose(T.RandomResizedCrop(16, scale=(0.3, 0.9)), T.Flip(p=0.5), T.Normalize())
    cpu = list(ds.loader(4, transforms=tf, seed=3, shuffle=True))
    loader = ds.loader(4, transforms=tf, seed=3, shuffle=True, device="cuda", pin_memory=False)
    got = list(loader)
    loader.close()
    assert len(got) == len(cpu) == 3
    for a, b in zip(got, cpu):
        assert torch.equal(a["sample_idx"], b["sample_idx"])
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
    assert "decode stage FAST[jpeg_restart.cpu_canvas]" in str(loader.explain())
    batches = list(loader)
    assert len(batches) == 2 and all(b["image"].shape == (5, 3, 16, 16) for b in batches)
    assert all(b["label"].tolist() == [r % 2 for r in b["sample_idx"].tolist()] for b in batches)
