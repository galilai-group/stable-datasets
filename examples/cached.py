"""Cache example: a node-local block cache in front of an object store, and a locality-aware shuffle.

Runs offline: an obstore ``LocalStore`` in a temp directory stands in for the bucket. Needs ``pip install
'stable-datasets[remote]'`` (obstore). With cloud credentials in the environment the same calls take URLs:

    pack_loader(ds, "image", 256, remote="s3://my-bucket/demo/train", cache_dir="/local-nvme/sds-cache",
                cache_options={"cache_limit": "500GB"}, shuffle="auto", ...)

What it shows: the first epoch fetches each block from the "bucket" once, the second reads nothing from it; a cache
smaller than the dataset stays inside its budget; ``shuffle="windowed"`` keeps one node of four to about a quarter of the
dataset, so its small cache is still warm in epoch 2 where a uniform order thrashes it; and a windowed run resumes
exactly on a different number of ranks.
"""

import io
import tempfile
import warnings
from pathlib import Path

import numpy as np
from obstore.store import LocalStore
from PIL import Image as PILImage

import stable_datasets.transforms as T
from stable_datasets import PerformanceWarning
from stable_datasets.core.cache import open_cache
from stable_datasets.core.dataset import StableDataset
from stable_datasets.core.schema import ClassLabel, DatasetInfo, Features, Image, Value
from stable_datasets.storage import ResizedImageStorage
from stable_datasets.storage.packed import pack_loader, stage_pack
from stable_datasets.storage.sources import CachedSource


FEATURES = Features({"image": Image(), "label": ClassLabel(names=["a", "b", "c"]), "id": Value("int64")})
BLOCK = 16 << 10


def png(i: int, size=(96, 72)) -> bytes:
    rng = np.random.default_rng(i)
    arr = rng.integers(0, 256, (size[1], size[0], 3), dtype=np.uint8)
    out = io.BytesIO()
    PILImage.fromarray(arr).save(out, "PNG")
    return out.getvalue()


def make_dataset(root: Path, n: int = 128) -> StableDataset:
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


def node_loader(ds, store, cache_dir, *, node, nodes, shuffle, limit, bs=8, **kw):
    """The loader of rank ``node`` of ``nodes`` single-GPU nodes, each with its own cache directory."""
    return pack_loader(
        ds, "image", bs, transforms=T.Compose(T.CenterCrop(48), T.Normalize()), shuffle=shuffle, seed=0,
        remote="demo/train", store=store, rank=node, world_size=nodes,
        cache_dir=str(cache_dir / f"node{node}"),
        cache_options={"cache_limit": limit, "block_size": BLOCK, "touch_interval": 0},
        shuffle_options={"shard_bytes": 2 * BLOCK, "ranks_per_node": 1, **kw},
        source_options={"coalesce_gap": 0},
    )  # fmt: skip


def run_epochs(ds, store, root, shuffle, limit, nodes=4, epochs=2):
    loaders = [
        node_loader(ds, store, root / shuffle, node=i, nodes=nodes, shuffle=shuffle, limit=limit) for i in range(nodes)
    ]
    rows = []
    for epoch in range(epochs):
        before = [ld.source.stats() for ld in loaders]
        for ld in loaders:
            ld.set_epoch(epoch)
            for _ in ld:
                pass
            ld.source.wait_prefetch(60)
        rows.append([ld.source.stats() - b for ld, b in zip(loaders, before)])
    return loaders, rows


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        ds = make_dataset(root)
        bucket = root / "bucket"
        bucket.mkdir()
        store = LocalStore(str(bucket))
        staged = stage_pack(ds, "image", "demo/train", store=store)
        print("staged:", staged)

        # 1) one node, a cache that holds everything: epoch 1 fetches blocks, epoch 2 reads nothing from the bucket
        solo, (first, second) = run_epochs(ds, store, root, "uniform", limit="1GiB", nodes=1)
        print(f"\nepoch 1: {first[0]}\nepoch 2: {second[0]}")
        assert second[0].upstream_bytes == 0 and second[0].hit_ratio == 1.0
        dataset_bytes = solo[0].source.file_size(0)
        print(f"dataset {dataset_bytes / 1e3:.0f} kB; the cache holds {solo[0].source.scan()[1] / 1e3:.0f} kB")

        # 2) four nodes, each with a cache of half the dataset (a node's quarter plus slack for this toy's coarse shards):
        #    windowed keeps each node to its quarter, uniform makes every node touch it all and thrash
        limit = dataset_bytes // 2
        for shuffle in ("windowed", "uniform"):
            _, (_, again) = run_epochs(ds, store, root, shuffle, limit)
            fetched = sum(s.upstream_bytes for s in again)
            ratio = np.mean([s.hit_ratio for s in again])
            print(
                f"{shuffle:9s} epoch 2 on 4 nodes: hit ratio {ratio:.0%}, fetched {fetched / 1e3:.0f} kB from the bucket"
            )

        # 3) shuffle=True is the uniform order and says so when it would thrash; "auto" picks for you
        with warnings.catch_warnings(record=True) as rec:
            warnings.simplefilter("always")
            loader = node_loader(ds, store, root / "auto", node=0, nodes=4, shuffle=True, limit=limit)
        print(
            "\nshuffle=True ->",
            [str(w.message)[:110] + "..." for w in rec if issubclass(w.category, PerformanceWarning)],
        )
        auto = node_loader(ds, store, root / "auto2", node=0, nodes=4, shuffle="auto", limit=limit)
        print("shuffle='auto' ->", auto._epoch_sampler.order, "(the data does not fit the cache)")
        assert loader._epoch_sampler.order == "uniform" and auto._epoch_sampler.order == "windowed"

        # 4) elastic resume: stop a 2-rank windowed run mid-epoch, continue it on 4 ranks, see every sample exactly once
        seen, state = [], None
        for rank in range(2):
            ld = node_loader(ds, store, root / "elastic", node=rank, nodes=2, shuffle="windowed", limit="1GiB", bs=4)
            it = iter(ld)
            for _ in range(3):
                seen += next(it)["record"].tolist()
            it.close()
            state = ld.state_dict()
        for rank in range(4):
            ld = node_loader(ds, store, root / "elastic", node=rank, nodes=4, shuffle="windowed", limit="1GiB", bs=4)
            ld.load_state_dict(state)
            for batch in ld:
                seen += batch["record"].tolist()
        assert sorted(seen) == list(range(len(ds))), "every sample exactly once"
        print(
            f"\nresumed 2 -> 4 ranks at sample {state['samples_consumed']}: {len(seen)} samples, none repeated or lost"
        )
        print(ld.explain(analyze=True))
        assert isinstance(ld.source, CachedSource)


if __name__ == "__main__":
    main()
