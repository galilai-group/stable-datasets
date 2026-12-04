"""Auto-tune example: derive a storage layout from a pipeline and a kind of storage, price it, then check the
prediction against a real store. Runs offline on synthetic volumes."""

import tempfile
from pathlib import Path

import numpy as np

import stable_datasets.transforms as T
from stable_datasets.core.cache import open_cache
from stable_datasets.core.dataset import StableDataset
from stable_datasets.core.schema import DatasetInfo, Features, Volume
from stable_datasets.loading.tuning import SizeModel, StorageProfile, auto_tune, brief, derive, detect_storage
from stable_datasets.storage import VolumeStorage


SHAPE = (64, 96, 96)


def build(root: Path, chunk: int, volumes) -> tuple[StableDataset, int]:
    storage = VolumeStorage(chunk=chunk)
    features = storage.apply(Features({"image": Volume("int16")}))
    meta = storage.write(enumerate({"image": v} for v in volumes), features, str(root / f"chunk{chunk}"))
    opened = open_cache(meta.cache_dir, features)
    ds = StableDataset(
        features=features,
        info=DatasetInfo(features=features),
        backend=opened.backend,
        num_rows=opened.num_rows,
        storage=opened.storage,
        _cache_dir=Path(meta.cache_dir),
    )
    return ds, sum(f.stat().st_size for f in Path(meta.cache_dir).rglob("*") if f.is_file())


def main() -> None:
    crop = T.Compose(T.RandomCrop((128, 128, 128)), T.Normalize(mean=0.0, std=400.0))

    # 1) the layout a pipeline wants is a pure function of the pipeline and the storage: no data is read
    print("where is this?", detect_storage("s3://bucket/kits"), detect_storage("/tmp"))
    for where in ("nvme", "nfs", "s3"):
        print(f"{where:>5}: {brief(derive(crop, storage=where, shapes=(256, 256, 256)).storage)}")

    # 2) auto_tune also prices the layout and its neighbours with the real planner, over synthetic metadata
    report = auto_tune(crop, storage="s3", shapes=(256, 256, 256), num_samples=500, batch_size=8)
    print()
    print(report)
    print(f"\nstore it as storage={brief(report.storage)}  (cache key {report.cache_key})")

    # 3) check the ranking on real stores: build the candidates and time the loader on each
    rng = np.random.default_rng(0)
    z, y, x = np.mgrid[tuple(slice(0, s) for s in SHAPE)]
    volumes = [
        (np.sin(x / 9 + i) * np.cos(y / 7) * 300 + z * 2 + rng.normal(size=SHAPE) * 20).astype(np.int16)
        for i in range(24)
    ]
    local = StorageProfile("local", bandwidth=3e9, latency=5e-6)
    small = T.Compose(T.RandomCrop((40, 40, 40)))
    with tempfile.TemporaryDirectory() as tmp:
        stores = {c: build(Path(tmp), c, volumes) for c in (16, 32, 64, 128)}
        ratio = stores[32][1] / (len(volumes) * np.prod(SHAPE) * 2)
        local_report = auto_tune(
            small, local, shapes=SHAPE, num_samples=24, batch_size=8, sizes=SizeModel(itemsize=2, volume_ratio=ratio)
        )
        predicted = {s.storage.chunk: s.seconds_per_batch * 1e3 for s in local_report.scores}
        print("\nchunk  predicted ms/batch  measured ms/batch")
        for chunk, (ds, _) in stores.items():
            loader = ds.loader(8, transforms=small, shuffle=True, seed=0)
            loader.explain(analyze=True, batches=3)
            run = min((loader.explain(analyze=True, batches=3).analyze for _ in range(3)), key=lambda r: r.total_ms)
            print(f"{chunk:>5}  {predicted[chunk]:18.1f}  {run.total_ms / run.batches:17.1f}")


if __name__ == "__main__":
    main()
