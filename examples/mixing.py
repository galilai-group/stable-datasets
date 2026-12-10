"""Mixing example: weighted multi-dataset training from one loader, with one resume contract.

Runs offline. Three sources of different kinds stand in for a real training mix:

* ``local``: a Lance dataset on local disk (``ds.loader(...)`` builds its loader),
* ``remote``: a packed-JPEG store behind an obstore ``LocalStore`` standing in for a bucket, read through a node-local
  ``CachedSource`` (a factory, ``functools.partial(pack_loader, ...)``, builds its loader; swap the store for an
  ``s3://`` URL and nothing else changes),
* ``stream``: any iterable of batches with optional ``state_dict`` / ``load_state_dict`` (the shape of a raw ``.tar`` /
  Parquet shard stream).

What it shows: the Hydra-style plain-dict config and command-line overrides, the three batching modes
(``"random"``, ``"stratified"``, ``"per_source"``), per-source transforms, ``explain()`` with named sources, a
mid-epoch ``state_dict`` resume that continues bit for bit, and an elastic resume of a 2-rank run on 4 ranks that still
reads every row once. Needs ``pip install 'stable-datasets[remote]'`` (obstore); Hydra is optional.
"""

import functools
import io
import json
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from obstore.store import LocalStore
from PIL import Image as PILImage

import stable_datasets.transforms as T
from stable_datasets import DatasetMixer
from stable_datasets.core.cache import open_cache
from stable_datasets.core.dataset import StableDataset
from stable_datasets.core.schema import ClassLabel, DatasetInfo, Features, Image
from stable_datasets.storage import ResizedImageStorage
from stable_datasets.storage.packed import pack_loader, stage_pack


FEATURES = Features({"image": Image(), "label": ClassLabel(names=["a", "b", "c"])})
SIZE = 32

# What a Hydra config holds: plain mappings. With Hydra the same thing is YAML, and a command-line override such as
# ``+mixer.weights.remote=0.5`` edits one entry:
#
#   mixer:
#     _target_: stable_datasets.DatasetMixer
#     weights: {local: 0.5, remote: 0.3, stream: 0.2}
#     # datasets: {local: ${local_dataset}, remote: ${remote_factory}, stream: ${stream}}
CONFIG = {"weights": {"local": 0.5, "remote": 0.3, "stream": 0.2}}


def png(i: int) -> bytes:
    rng = np.random.default_rng(i)
    out = io.BytesIO()
    PILImage.fromarray(rng.integers(0, 256, (48, 64, 3), dtype=np.uint8)).save(out, "PNG")
    return out.getvalue()


def make_dataset(root: Path, n: int, offset: int) -> StableDataset:
    rows = [{"image": png(offset + i), "label": i % 3} for i in range(n)]
    meta = ResizedImageStorage(max_side=SIZE).write(enumerate(rows), FEATURES, str(root / f"store{offset}"))
    opened = open_cache(meta.cache_dir, FEATURES)
    return StableDataset(
        features=FEATURES,
        info=DatasetInfo(features=FEATURES),
        backend=opened.backend,
        num_rows=opened.num_rows,
        storage=opened.storage,
    )


class Stream:
    """A duck-typed shard stream: batches of ``image`` and ``label``, resumable through ``state_dict``.

    ``iter()`` starts a pass; after ``load_state_dict`` it continues the saved pass."""

    def __init__(self, n: int, batch: int):
        self.n, self.batch, self.epoch, self.cursor, self._resume = n, batch, 0, 0, False

    def set_epoch(self, epoch: int) -> None:
        if epoch != self.epoch:
            self.epoch, self.cursor, self._resume = epoch, 0, False

    def state_dict(self) -> dict:
        return {"epoch": self.epoch, "cursor": self.cursor}

    def load_state_dict(self, state: dict) -> None:
        self.epoch, self.cursor, self._resume = state["epoch"], state["cursor"], True

    def describe(self) -> str:
        return f"Stream(n={self.n}, batch={self.batch}) -- stands in for a .tar / Parquet shard stream"

    def __iter__(self):
        if not self._resume:
            self.cursor = 0
        self._resume = False
        rng = np.random.default_rng(self.epoch)
        order = rng.permutation(self.n)
        while self.cursor + self.batch <= self.n:
            ids = order[self.cursor : self.cursor + self.batch]
            self.cursor += self.batch
            yield {
                "image": torch.from_numpy(ids.astype(np.float32)).view(-1, 1, 1, 1).expand(-1, 3, 24, 24).contiguous(),
                "label": torch.from_numpy(ids % 3).long(),
            }


def sources(root: Path, bucket_store, cache_dir: Path) -> dict:
    local = make_dataset(root, 96, offset=0)
    remote = make_dataset(root, 64, offset=1000)
    stage_pack(remote, "image", "demo/train", store=bucket_store)
    return {
        "local": local,
        "remote": functools.partial(
            pack_loader,
            remote,
            "image",
            remote="demo/train",
            store=bucket_store,
            cache_dir=str(cache_dir),
            cache_options={"cache_limit": "1GiB", "block_size": 16 << 10},
        ),
        "stream": Stream(48, 4),
    }


def describe_batches(loader) -> str:
    """Rows per source over an epoch, from the batches themselves (the stream's images hold 0..47 in every pixel)."""
    tally = Counter()
    for batch in loader:
        if "source" in batch and isinstance(batch["source"], str):
            tally[batch["source"]] += len(batch["image"])
        else:
            tally.update(loader.names[i] for i in batch["source"].tolist())
    return ", ".join(f"{name} {tally[name]}" for name in loader.names)


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "bucket").mkdir()
        bucket = LocalStore(str(root / "bucket"))
        srcs = sources(root, bucket, root / "cache")
        tf = T.Compose(T.CenterCrop(24), T.Normalize())

        # 1) a plain-dict config, a CLI-style override of one weight, and validation of both
        weights = {**CONFIG["weights"], "remote": 0.4, "stream": 0.1}  # what `+mixer.weights.remote=0.4 ...` produces
        try:
            DatasetMixer(srcs, weights={**weights, "typo": 0.1})
        except ValueError as exc:
            print("bad override:", exc)
        try:
            from hydra.utils import instantiate
            from omegaconf import OmegaConf

            mixer = instantiate(
                OmegaConf.create({"_target_": "stable_datasets.DatasetMixer", "weights": weights}), datasets=srcs
            )
            print("built by Hydra instantiate:", mixer)
        except ImportError:
            mixer = DatasetMixer(srcs, weights=weights)
            print("built from the dict:", mixer)

        # 2) the three batching modes, one epoch of 256 rows each
        common = {"epoch_size": 256, "transforms": tf, "keys": ["image", "label"], "include_source": True}
        for batching in ("random", "stratified", "per_source"):
            loader = mixer.loader(16, batching=batching, seed=0, **common)
            print(f"\n{batching:10s}: {len(loader)} steps -> {describe_batches(loader)}")

        # 3) per-source transforms (sources that differ in shape need batching="per_source")
        sized = {
            "local": T.Compose(T.CenterCrop(24), T.Normalize()),
            "remote": T.Compose(T.CenterCrop(16), T.Normalize()),
        }
        loader = mixer.loader(16, batching="per_source", epoch_size=128, transforms=sized, include_source=True)
        shapes = {b["source"]: tuple(b["image"].shape[1:]) for b in loader if b["source"] != "stream"}
        print("\nper-source transforms:", shapes)

        # 4) explain(): the plan, each source's share, and each source's own explain(analyze=True)
        loader = mixer.loader(16, batching="stratified", seed=0, **common)
        print()
        print(loader.explain(analyze=True))

        # 5) mid-epoch resume: stop after 5 steps, save, restart in a new process, continue bit for bit
        def build():
            return mixer.loader(16, batching="stratified", seed=0, **common)

        uninterrupted = list(build())
        first, it = build(), None
        it = iter(first)
        head = [next(it) for _ in range(5)]
        it.close()
        saved = json.loads(json.dumps(first.state_dict()))  # plain data: JSON / pickle / Lightning-safe
        print(
            f"\nsaved after 5 steps: {saved['samples_consumed']} rows consumed, per source",
            {n: s["consumed"] for n, s in saved["sources"].items()},
        )
        second = build()
        second.load_state_dict(saved)
        tail = list(second)
        for got, want in zip(head + tail, uninterrupted, strict=True):
            assert torch.equal(got["image"], want["image"]) and torch.equal(got["label"], want["label"])
        print(f"resumed: {len(head)} + {len(tail)} steps equal the uninterrupted {len(uninterrupted)}")

        # 6) elastic resume: a 2-rank run stops mid-epoch and continues on 4 ranks; no row is read twice
        local_only = DatasetMixer({"local": srcs["local"], "stream": Stream(48, 4)}, weights={"local": 2, "stream": 1})
        kw = {"epoch_size": 96, "transforms": tf, "keys": ["image", "label"], "batching": "stratified"}
        seen_before, seen_after = 0, 0
        ranks = [local_only.loader(4, rank=r, world_size=2, **kw) for r in range(2)]
        for ld in ranks:
            it = iter(ld)
            seen_before += sum(len(next(it)["image"]) for _ in range(6))
            it.close()
        state = ranks[0].state_dict()
        for r in range(4):
            ld = local_only.loader(4, rank=r, world_size=4, **kw)
            ld.load_state_dict(state)
            seen_after += sum(len(b["image"]) for b in ld)
        print(f"\nelastic 2 -> 4 ranks: {seen_before} rows before, {seen_after} after, epoch of {state['epoch_size']}")
        assert seen_before + seen_after == 96

        epoch = mixer.loader(16, batching="stratified", seed=0, **common)
        for _ in epoch:
            pass
        print("\nremote source cache after one epoch:", epoch.children[1].obj.source.stats())


if __name__ == "__main__":
    main()
