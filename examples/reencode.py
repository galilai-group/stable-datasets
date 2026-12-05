"""Re-encode example: change how a store's media are encoded without ever holding a second copy of it.

Runs offline on synthetic data. Three situations:

1. a store of ordinary JPEGs becomes restart-coded, reduced JPEGs *in place* (the planner loader needs those), the disk
   never holding more than the store plus one fragment;
2. a run that is interrupted (a crash, a pre-empted job) leaves the store readable, and running it again finishes it;
3. a change of schema (documents -> token ids) goes into a sibling store, resumable, optionally freeing the source
   fragment by fragment on a disk too small for both.
"""

import io
import tempfile
import warnings
from pathlib import Path

import numpy as np
from PIL import Image as PILImage

from stable_datasets import MaterializeWarning
from stable_datasets.core.cache import open_cache
from stable_datasets.core.dataset import StableDataset
from stable_datasets.core.schema import ClassLabel, DatasetInfo, Features, Image, Text, Value
from stable_datasets.storage.rows import write_lance_cache
from stable_datasets.transforms import Compose, Flip, Normalize, RandomResizedCrop


ROWS, PER_FRAGMENT = 64, 8


def jpeg(i: int, size=(96, 72)) -> bytes:
    """A noisy baseline JPEG, as a photo collection has."""
    pixels = (np.random.RandomState(i).rand(size[1], size[0], 3) * 255).astype(np.uint8)
    out = io.BytesIO()
    PILImage.fromarray(pixels).save(out, "JPEG", quality=95)
    return out.getvalue()


def open_store(path: Path, features: Features) -> StableDataset:
    opened = open_cache(path, features)
    return StableDataset(
        features=features,
        info=DatasetInfo(features=features),
        backend=opened.backend,
        num_rows=opened.num_rows,
        storage=opened.storage,
    )


def size_mb(path: Path) -> float:
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file()) / 1e6


def main() -> None:
    root = Path(tempfile.mkdtemp())
    warnings.simplefilter("ignore", MaterializeWarning)  # a canonical cache is re-encoded on purpose here

    # 1) a canonical store of JPEGs, in several Lance fragments (a real one has a few hundred MB each)
    features = Features({"image": Image(), "label": ClassLabel(names=["a", "b", "c"])})
    rows = [{"image": jpeg(i), "label": i % 3} for i in range(ROWS)]
    write_lance_cache(enumerate(rows), features, root / "photos", max_rows_per_file=PER_FRAGMENT)
    ds = open_store(root / "photos", features)
    print(f"before: {len(ds)} rows, {size_mb(root / 'photos'):.2f} MB, layout {ds.storage.layout}")

    # 2) re-encode in place: every fragment is replaced by a restart-coded, reduced one (Lance `Rewrite` + cleanup), so
    #    disk use falls as it goes instead of doubling; `ds.materialize(...)` would have written a whole second copy
    fast = ds.reencode(max_side=48, quality=85)
    print(f"after:  {len(fast)} rows, {size_mb(root / 'photos'):.2f} MB, layout {fast.storage.layout}")
    print("provenance:", (root / "photos" / "materialize.json").read_text().replace("\n", " ")[:110], "...")

    # 3) the planner reads the new bytes with the fused partial-MCU decode and fused views
    loader = fast.loader(16, transforms=Compose(RandomResizedCrop(32), Flip(), Normalize()), shuffle=True)
    batch = next(iter(loader))
    print("batch:", tuple(batch["image"].shape), batch["label"][:8].tolist())

    # 4) calling it again with the same options does nothing; after an interruption it finishes the remaining fragments
    assert fast.reencode(max_side=48, quality=85)._cache_dir == fast._cache_dir

    # 5) a change of schema cannot be a Lance rewrite: convert into a sibling store, one source fragment per commit
    docs = Features({"text": Text(), "id": Value("int64")})
    texts = [{"text": f"document {i} " * (4 + i % 5), "id": i} for i in range(ROWS)]
    write_lance_cache(enumerate(texts), docs, root / "docs", max_rows_per_file=PER_FRAGMENT)
    tokens = open_store(root / "docs", docs).reencode(
        into=root / "tokens",
        free_source=True,  # delete each source fragment once its rows are in the sibling (tight disk)
        tokenizer=lambda s: [ord(c) for c in s],
    )
    print(
        "tokens:",
        len(tokens),
        "rows;",
        tokens[3]["text"][:12],
        "...; source rows left:",
        len(open_store(root / "docs", docs)),
    )


if __name__ == "__main__":
    main()
