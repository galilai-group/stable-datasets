"""Remote example: stage a packed image dataset on an object store and train from it with range reads.

Runs offline: an obstore ``LocalStore`` in a temp directory stands in for the bucket. Needs ``pip install
'stable-datasets[remote]'`` (obstore). With cloud credentials in the environment, the same calls take URLs:

    stage_pack(ds, "image", "s3://my-bucket/demo/train")
    pack_loader(ds, "image", 16, remote="s3://my-bucket/demo/train", ...)      # also gs://..., az://..., https://...
"""

import io
import tempfile
from pathlib import Path

import numpy as np
from obstore.store import LocalStore
from PIL import Image as PILImage

import stable_datasets.transforms as T
from stable_datasets.core.cache import open_cache
from stable_datasets.core.dataset import StableDataset
from stable_datasets.core.schema import ClassLabel, DatasetInfo, Features, Image, Value
from stable_datasets.storage import ResizedImageStorage
from stable_datasets.storage.packed import pack_loader, stage_pack
from stable_datasets.storage.sources import LocalSource, ObjectSource


FEATURES = Features({"image": Image(), "label": ClassLabel(names=["a", "b", "c"]), "id": Value("int64")})


def png(i: int, size=(96, 72)) -> bytes:
    yy, xx = np.mgrid[: size[1], : size[0]]
    arr = np.stack([xx * 2 + i * 8, yy * 3 + i * 6, (xx + yy) + i * 9], -1).clip(0, 255).astype(np.uint8)
    out = io.BytesIO()
    PILImage.fromarray(arr).save(out, "PNG")
    return out.getvalue()


def make_dataset(root: Path, n: int = 48) -> StableDataset:
    """A small dataset stored as restart-coded reduced JPEGs (the layout that supports partial reads)."""
    rows = [{"image": png(i), "label": i % 3, "id": i} for i in range(n)]
    meta = ResizedImageStorage(max_side=64).write(enumerate(rows), FEATURES, str(root / "store"))
    opened = open_cache(meta.cache_dir, FEATURES)
    return StableDataset(
        features=FEATURES,
        info=DatasetInfo(features=FEATURES),
        backend=opened.backend,
        num_rows=opened.num_rows,
        storage=opened.storage,
    )


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        ds = make_dataset(root)
        bucket = root / "bucket"
        bucket.mkdir()
        store = LocalStore(str(bucket))

        # 1) stage the pack and its index; the index's meta.json goes last, so a reader never sees half a dataset
        staged = stage_pack(ds, "image", "demo/train", store=store)
        print("staged:", staged)

        # 2) a loader whose bytes come from range GETs; every other argument is the local loader's
        tf = T.Compose(T.RandomResizedCrop(32, scale=(0.3, 0.9)), T.Flip(p=0.5), T.Normalize())
        remote = pack_loader(
            ds, "image", 16, transforms=tf, shuffle=True, seed=0, remote="demo/train", store=store,
            source_options={"coalesce_gap": 64 << 10, "prefetch_batches": 2},
        )  # fmt: skip
        assert isinstance(remote.source, ObjectSource)
        local = ds.loader(16, transforms=tf, shuffle=True, seed=0)
        assert isinstance(local.source, LocalSource)

        # 3) the same seed gives the same pixels from the bucket as from local disk
        for a, b in zip(local, remote):
            assert np.array_equal(np.asarray(a["image"]), np.asarray(b["image"]))
        print("remote batches are bitwise identical to local ones")

        # 4) what the reads cost
        print(remote.explain(analyze=True))
        print("source stats:", remote.source.stats())


if __name__ == "__main__":
    main()
