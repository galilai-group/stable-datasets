"""Tests for unified Storage.loader() / StableDataset.loader() -> PlanLoader across all modalities."""

from __future__ import annotations

import gc
import tracemalloc

import numpy as np
import pytest
import torch

from stable_datasets.cache import open_cache
from stable_datasets.codecs import RestartJpeg
from stable_datasets.dataset import StableDataset
from stable_datasets.loading import EpochSampler, PlanLoader, Planner, Records, Uniform
from stable_datasets.schema import (
    Array3D,
    Audio,
    ClassLabel,
    DatasetInfo,
    Features,
    Image,
    Mask,
    Series,
    Value,
    Video,
    VideoStorage,
)
from stable_datasets.sources import LocalSource
from stable_datasets.storage import RowStorage, VideoFramesStorage
from stable_datasets.storage.rows import write_lance_cache
from stable_datasets.transforms import (
    ColorJitter,
    Compose,
    Flip,
    MultiView,
    Normalize,
    RandomCrop,
    RandomResizedCrop,
    Resize,
    ZScoreScaler,
)


def _make_lance_dataset(tmp_path, features: Features, rows: list[dict], *, storage=None) -> StableDataset:
    cache_dir = tmp_path / "cache"
    if storage is None:
        meta = write_lance_cache(enumerate(rows), features, cache_dir, num_encode_workers=0)
    else:
        meta = storage.write(enumerate(rows), features, str(cache_dir))
    opened = open_cache(meta.cache_dir, features)
    return StableDataset(
        features=features,
        info=DatasetInfo(features=features),
        backend=opened.backend,
        num_rows=opened.num_rows,
        storage=storage or RowStorage(),
    )


def test_no_optimize_or_disable_kwargs_on_loader():
    features = Features({"x": Value("int64")})
    ds = StableDataset.from_dict({"x": [0, 1, 2, 3]}, features)
    with pytest.raises(TypeError):
        ds.loader(2, optimize=False)
    with pytest.raises(TypeError):
        ds.loader(2, disable=["partial_decode"])
    with pytest.raises(TypeError):
        PlanLoader(None, None, 2, optimize=True)
    with pytest.raises(TypeError):
        PlanLoader(None, None, 2, disable=["fusion"])


def test_images_and_labels_multiview_through_lance_loader(tmp_path):
    rng = np.random.default_rng(0)
    features = Features({"image": Image(encode_format="PNG"), "label": ClassLabel(names=["cat", "dog"])})
    rows = [{"image": rng.integers(0, 256, (64, 64, 3), dtype=np.uint8), "label": i % 2} for i in range(12)]
    ds = _make_lance_dataset(tmp_path, features, rows)

    tf = MultiView(
        {
            "global": Compose(RandomResizedCrop(32, scale=(0.4, 1.0)), Flip(), Normalize()),
            "local": Compose(RandomResizedCrop(16, scale=(0.1, 0.4)), ColorJitter(), Normalize()),
        }
    )
    loader = ds.loader(4, transforms=tf, shuffle=True, seed=7)
    assert isinstance(loader, PlanLoader)
    assert len(loader) == 3
    assert loader.compiled_pipeline is not None

    batches = list(loader)
    assert len(batches) == 3
    for b in batches:
        assert b["global"]["image"].shape == (4, 3, 32, 32)
        assert b["local"]["image"].shape == (4, 3, 16, 16)
        assert b["label"].shape == (4,)


def test_paired_image_mask_metadata_and_reference_equivalence(tmp_path):
    rng = np.random.default_rng(1)
    features = Features(
        {
            "image": Image(encode_format="PNG"),
            "mask": Mask(dtype="uint8"),
            "label": Value("int64"),
            "tag": Value("string"),
        }
    )
    rows = [
        {
            "image": rng.integers(0, 256, (48, 48, 3), dtype=np.uint8),
            "mask": rng.integers(0, 5, (48, 48), dtype=np.uint8),
            "label": i,
            "tag": f"sample_{i}",
        }
        for i in range(10)
    ]
    ds = _make_lance_dataset(tmp_path, features, rows)

    tf = Compose(
        RandomResizedCrop(
            24,
            scale=(0.4, 1.0),
            source=["image", "mask"],
            interpolation={"image": "bilinear", "mask": "nearest"},
        ),
        Flip(p=0.5, source=["image", "mask"]),
        Normalize(source="image"),
    )
    fast_loader = ds.loader(4, transforms=tf, shuffle=True, seed=13, reference=False)
    ref_loader = ds.loader(4, transforms=tf, shuffle=True, seed=13, reference=True)
    assert fast_loader.compiled_pipeline is not None
    assert ref_loader.compiled_pipeline is None

    fast_batches = list(fast_loader)
    ref_batches = list(ref_loader)
    assert len(fast_batches) == len(ref_batches) == 3
    for fb, rb in zip(fast_batches, ref_batches):
        assert fb["mask"].dtype == torch.uint8
        assert set(fb["mask"].unique().tolist()).issubset({0, 1, 2, 3, 4})
        assert torch.allclose(fb["image"], rb["image"], atol=1e-6)
        assert torch.equal(fb["mask"], rb["mask"])
        assert torch.equal(fb["label"], rb["label"])
        assert fb["tag"] == rb["tag"]


def test_audio_and_timeseries_ragged_1d_padding_and_lengths(tmp_path):
    rng = np.random.default_rng(2)
    features = Features(
        {
            "audio": Audio(sample_rate=16000),
            "series": Series(dtype="float32"),
            "meta": Value("string"),
            "label": Value("int64"),
        }
    )
    audio_lens = [100, 250, 175, 80, 300]
    series_lens = [10, 22, 15, 7, 19]
    rows = [
        {
            "audio": {"array": rng.standard_normal(al).astype(np.float32), "sample_rate": 16000},
            "series": rng.standard_normal((sl, 4)).astype(np.float32),
            "meta": f"clip_{i}",
            "label": i,
        }
        for i, (al, sl) in enumerate(zip(audio_lens, series_lens))
    ]
    ds = _make_lance_dataset(tmp_path, features, rows)

    loader = ds.loader(3, shuffle=False, pad_value=-1.0)
    batches = list(loader)
    assert len(batches) == 2

    b0 = batches[0]
    assert b0["audio"].shape == (3, 250)
    assert b0["audio_lengths"].tolist() == [100, 250, 175]
    assert b0["audio_sample_rate"].tolist() == [16000, 16000, 16000]
    # Verify exact right-padding values
    assert torch.all(b0["audio"][0, 100:] == -1.0)
    assert torch.all(b0["audio"][2, 175:] == -1.0)

    assert b0["series"].shape == (3, 22, 4)
    assert b0["series_lengths"].tolist() == [10, 22, 15]
    assert torch.all(b0["series"][0, 10:] == -1.0)
    assert b0["meta"] == ["clip_0", "clip_1", "clip_2"]
    assert b0["label"].tolist() == [0, 1, 2]

    # Also verify FittedOp (ZScoreScaler) on ragged Series works cleanly via compiled slots.
    scaler = ZScoreScaler(source="series").fit(np.concatenate([r["series"] for r in rows], axis=0))
    scaled_b0 = next(iter(ds.loader(3, transforms=scaler, shuffle=False)))
    assert scaled_b0["series"].shape == (3, 22, 4)
    assert scaled_b0["series_lengths"].tolist() == [10, 22, 15]


def test_3d_volume_modality_through_plan_loader(tmp_path):
    rng = np.random.default_rng(3)
    features = Features({"volume": Array3D(shape=(12, 12, 12), dtype="float32"), "label": Value("int64")})
    rows = [{"volume": rng.standard_normal((12, 12, 12)).astype(np.float32), "label": i} for i in range(6)]
    ds = _make_lance_dataset(tmp_path, features, rows)

    tf = RandomCrop((8, 8, 8), source="volume")
    loader = ds.loader(3, transforms=tf, shuffle=False, seed=4)
    batch = next(iter(loader))
    assert batch["volume"].shape == (3, 8, 8, 8)
    assert batch["label"].tolist() == [0, 1, 2]


def test_video_frames_storage_loader_yields_clip_tensors(tmp_path):
    cv2 = pytest.importorskip("cv2")
    vid_dir = tmp_path / "videos"
    vid_dir.mkdir()
    video_paths = []
    for v_idx in range(2):
        p = vid_dir / f"v{v_idx}.avi"
        writer = cv2.VideoWriter(str(p), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (32, 32))
        assert writer.isOpened()
        for f in range(8):
            frame = np.full((32, 32, 3), fill_value=(v_idx * 100 + f * 10) % 256, dtype=np.uint8)
            writer.write(frame)
        writer.release()
        video_paths.append(str(p))

    features = Features(
        {"video": Video(storage="frames", allowed_extensions=(".avi", ".mp4")), "label": Value("int64")}
    )
    rows = [{"video": p, "label": i} for i, p in enumerate(video_paths)]
    ds = _make_lance_dataset(tmp_path, features, rows, storage=VideoFramesStorage())

    tf = Compose(Resize(16, source="video"), Flip(p=0.5, source="video"))
    loader = ds.loader(4, frames=4, stride=1, transforms=tf, shuffle=False, seed=0)
    assert isinstance(loader, PlanLoader)
    batch = next(iter(loader))
    assert batch["video"].shape == (4, 4, 3, 16, 16)
    assert batch["video"].dtype == torch.float32
    assert batch["label"].shape == (4,)


def test_video_store_storage_loader_yields_clip_tensors(tmp_path):
    cv2 = pytest.importorskip("cv2")
    import shutil

    if shutil.which("ffmpeg") is None:
        pytest.skip("ffmpeg required to build VideoStorage cache")
    try:
        from stable_datasets.storage._video_build import video_decoder

        video_decoder("auto")
    except ImportError:
        pytest.skip("torchcodec or decord required to build VideoStorage cache")

    vid_dir = tmp_path / "videos_mp4"
    vid_dir.mkdir()
    video_paths = []
    for v_idx in range(2):
        p = vid_dir / f"v{v_idx}.avi"
        writer = cv2.VideoWriter(str(p), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (64, 64))
        assert writer.isOpened()
        for f in range(10):
            frame = np.full((64, 64, 3), fill_value=(v_idx * 80 + f * 15) % 256, dtype=np.uint8)
            writer.write(frame)
        writer.release()
        video_paths.append(str(p))

    vs = VideoStorage(format="jpeg", quality=85)
    features = Features(
        {"video": Video(storage="jpeg", allowed_extensions=(".avi", ".mp4"), settings=vs), "label": Value("int64")}
    )
    rows = [{"video": p, "label": i} for i, p in enumerate(video_paths)]
    ds = _make_lance_dataset(tmp_path, features, rows, storage=vs)

    loader = ds.loader(3, frames=4, stride=1, transforms=Resize(32, source="video"), shuffle=False, seed=0)
    assert isinstance(loader, PlanLoader)
    batch = next(iter(loader))
    assert batch["video"].shape == (3, 4, 3, 32, 32)
    assert batch["label"].shape == (3,)


@pytest.mark.parametrize("world_size", [1, 2, 4])
def test_ddp_exact_once_per_epoch_through_dataset_loader(tmp_path, world_size):
    features = Features({"id": Value("int64"), "x": Value("float32")})
    n = 37
    rows = [{"id": i, "x": float(i)} for i in range(n)]
    ds = _make_lance_dataset(tmp_path, features, rows)

    ep0_order = []
    for epoch in (0, 1):
        seen = []
        for rank in range(world_size):
            loader = ds.loader(5, shuffle=True, seed=21, rank=rank, world_size=world_size)
            loader.set_epoch(epoch)
            rank_ids = []
            for batch in loader:
                rank_ids.extend(batch["id"].tolist())
            assert len(rank_ids) == loader.sampler.shard_size(n)
            seen.extend(rank_ids)
        assert len(seen) == n
        assert set(seen) == set(range(n))
        if epoch == 0:
            ep0_order = seen
        else:
            assert seen != ep0_order


def test_worker_count_invariance_dataset_loader_workers_0_vs_4(tmp_path):
    rng = np.random.default_rng(10)
    features = Features(
        {
            "image": Image(encode_format="PNG"),
            "label": Value("int64"),
            "id": Value("int64"),
        }
    )
    rows = [{"image": rng.integers(0, 256, (48, 48, 3), dtype=np.uint8), "label": i % 3, "id": i} for i in range(25)]
    ds = _make_lance_dataset(tmp_path, features, rows)

    tf = Compose(
        RandomResizedCrop(24, scale=(0.3, 1.0)),
        Flip(p=0.5),
        ColorJitter(0.2, 0.2, 0.2, p=0.8),
        Normalize(),
    )
    b0 = list(ds.loader(4, transforms=tf, shuffle=True, seed=99, workers=0))
    b4 = list(ds.loader(4, transforms=tf, shuffle=True, seed=99, workers=4))
    assert len(b0) == len(b4) == 7
    for x0, x4 in zip(b0, b4):
        assert torch.equal(x0["id"], x4["id"])
        assert torch.equal(x0["label"], x4["label"])
        assert torch.equal(x0["image"], x4["image"])


def test_worker_count_invariance_codec_loader_workers_0_vs_4(tmp_path):
    pytest.importorskip("numba")
    from stable_datasets.codecs import jpeg_restart as fcodec
    from stable_datasets.tests.fast.test_gpu_jpeg import frames, restart_coded

    n = 18
    imgs = frames(n=n, h=64, w=64, seed=11)
    coded = restart_coded(imgs, quality=90, subsampling=2)
    path = tmp_path / "jpegs.bin"
    blobs = [j.tobytes() for j, _ in coded]
    pos = np.cumsum([0] + [len(b) for b in blobs[:-1]], dtype=np.int64)
    path.write_bytes(b"".join(blobs))
    buf = np.concatenate([j for j, _ in coded])
    off = np.concatenate(([0], np.cumsum([len(b) for b in blobs], dtype=np.int64)))
    info = fcodec.probe(buf, off)
    seg, seg_off, ok = fcodec.segment_lengths(buf, off, info)
    assert ok.all()
    meta = {k: info[k] for k in ("h", "w", "mcu_h", "mcu_w")}
    meta["sos_end"] = info["sos_end"] - off[:-1]
    records = Records([str(path)], np.zeros(n, np.int64), pos, meta, seg, seg_off, {})

    tf = Compose(RandomResizedCrop(32, scale=(0.25, 0.75)), Flip(p=0.5), Normalize())
    sampler = EpochSampler(n, shuffle=True, seed=55)
    planner = Planner(RestartJpeg(), records, tf, sampler=sampler)
    source = LocalSource(records.files)

    w0 = list(PlanLoader(planner, source, batch_size=4, seed=55, workers=0))
    w4 = list(PlanLoader(planner, source, batch_size=4, seed=55, workers=4))
    assert len(w0) == len(w4) == 5
    for a, b in zip(w0, w4):
        assert a["batch"] == b["batch"]
        assert torch.equal(a["record"], b["record"])
        assert torch.equal(a["image"], b["image"])


def test_explain_analyze_reports_live_bytes_reads_units_and_timings(tmp_path):
    # Storage-backed PlanLoader
    rng = np.random.default_rng(12)
    features = Features({"image": Image(encode_format="PNG"), "label": Value("int64")})
    rows = [{"image": rng.integers(0, 256, (64, 64, 3), dtype=np.uint8), "label": i} for i in range(8)]
    ds = _make_lance_dataset(tmp_path, features, rows)

    tf = Compose(RandomResizedCrop(32), Flip(), Normalize())
    loader = ds.loader(4, transforms=tf, shuffle=True, seed=0)

    static_rep = loader.explain(analyze=False)
    assert static_rep.analyze is None
    assert static_rep.transform_report is not None

    live_rep = loader.explain(analyze=True, batches=2)
    assert live_rep.analyze is not None
    a = live_rep.analyze
    assert a.batches == 2
    assert a.samples == 8
    assert a.bytes_read > 0
    assert a.read_calls == 2
    assert a.decoded_units == 8
    assert a.plan_ms >= 0.0 and a.io_ms >= 0.0 and a.decode_ms >= 0.0
    assert a.transform_ms >= 0.0 and a.collate_ms >= 0.0 and a.total_ms > 0.0
    text = str(live_rep)
    assert "bytes_read=" in text and "timings (ms):" in text


def test_indexed_view_column_projection_and_with_transform():
    features = Features({"a": Value("int64"), "b": Value("float32"), "c": Value("string")})
    ds = StableDataset.from_dict(
        {"a": list(range(10)), "b": [float(i) for i in range(10)], "c": [f"s{i}" for i in range(10)]}, features
    )

    sub = ds.select([2, 5, 7, 9])
    batch = next(iter(sub.loader(4, columns=["a", "c"], shuffle=False)))
    assert set(batch.keys()) == {"a", "c"}
    assert batch["a"].tolist() == [2, 5, 7, 9]
    assert batch["c"] == ["s2", "s5", "s7", "s9"]

    # Endless Uniform sampler raises TypeError on len(), works with explicit batches=
    endless = sub.loader(2, sampler=Uniform())
    with pytest.raises(TypeError):
        len(endless)
    finite_uniform = sub.loader(2, sampler="uniform", batches=3, seed=1)
    assert len(finite_uniform) == 3
    assert len(list(finite_uniform)) == 3

    # with_transform is picked up automatically by ds.loader() when transforms is omitted
    ds_tf = sub.with_transform(lambda row: {**row, "a": row["a"] * 10})
    b_tf = next(iter(ds_tf.loader(4, shuffle=False)))
    assert b_tf["a"].tolist() == [20, 50, 70, 90]


def test_flat_memory_across_epochs_in_plan_loader(tmp_path):
    features = Features({"id": Value("int64"), "val": Value("float32")})
    rows = [{"id": i, "val": float(i)} for i in range(200)]
    ds = _make_lance_dataset(tmp_path, features, rows)
    loader = ds.loader(32, shuffle=True, seed=0)

    # Warmup epoch
    for _ in loader:
        pass
    gc.collect()
    tracemalloc.start()
    try:
        base_cur, _ = tracemalloc.get_traced_memory()
        for ep in range(1, 15):
            loader.set_epoch(ep)
            seen = 0
            for batch in loader:
                seen += len(batch["id"])
            assert seen == 200
        gc.collect()
        end_cur, _ = tracemalloc.get_traced_memory()
        # No linear growth across 14 epochs (must stay under 1 MB delta).
        assert (end_cur - base_cur) < 1_000_000
    finally:
        tracemalloc.stop()
