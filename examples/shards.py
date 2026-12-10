"""Raw shard streaming example: WebDataset ``.tar`` and Parquet shards streamed with no download and no Lance index.

Runs offline: local files and an obstore ``LocalStore`` stand in for a bucket. Needs ``pip install
'stable-datasets[remote]'`` (obstore). With cloud credentials in the environment the same calls take URLs:

    stream_shards("s3://my-bucket/imagenet/train-{000000..001281}.tar", 256, fields={"image": "jpg", "label": "cls"},
                  transforms=..., shuffle="windowed", seed=0)
    stream_shards("gs://my-bucket/hf-dataset/data/", 256, format="parquet", transforms=..., shuffle="windowed")
"""

import io
import json
import tarfile
import tempfile
from pathlib import Path

import numpy as np
import pyarrow as pa  # noqa: TID251
import pyarrow.parquet as pq  # noqa: TID251
from obstore.store import LocalStore
from PIL import Image as PILImage

import stable_datasets.transforms as T
from stable_datasets import StableDataset, stream_shards, write_lance


N_SHARDS, PER_SHARD = 4, 25


def png(i: int, size: int = 48) -> bytes:
    yy, xx = np.mgrid[:size, :size]
    arr = np.stack([xx * 4 + i, yy * 4 + 2 * i, (xx + yy) * 2 + 3 * i], -1).clip(0, 255).astype(np.uint8)
    out = io.BytesIO()
    PILImage.fromarray(arr).save(out, "PNG")
    return out.getvalue()


def write_tar_shards(root: Path) -> None:
    root.mkdir(parents=True)
    for s in range(N_SHARDS):
        with tarfile.open(root / f"train-{s:05d}.tar", "w") as tf:
            for i in range(s * PER_SHARD, (s + 1) * PER_SHARD):
                for ext, data in (("png", png(i)), ("cls", str(i % 10).encode()), ("txt", f"sample {i}".encode())):
                    info = tarfile.TarInfo(f"{i:07d}.{ext}")
                    info.size = len(data)
                    tf.addfile(info, io.BytesIO(data))


def write_parquet_shards(root: Path) -> None:
    root.mkdir(parents=True)
    for s in range(N_SHARDS):
        ids = list(range(s * PER_SHARD, (s + 1) * PER_SHARD))
        image = pa.struct([("bytes", pa.binary()), ("path", pa.string())])  # HuggingFace's image column layout
        table = pa.table(
            {
                "image": pa.array([{"bytes": png(i), "path": None} for i in ids], type=image),
                "label": pa.array([i % 10 for i in ids]),
                "id": pa.array(ids),
            }
        )
        pq.write_table(table, root / f"train-{s:05d}.parquet", row_group_size=10)


def ids_of(batches) -> list[int]:
    return [int(x) for batch in batches for x in batch["id"]]


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        write_tar_shards(tmp / "tars")
        write_parquet_shards(tmp / "parquet")
        tar_fields = {"image": "png", "label": "cls"}  # column -> member extension ("a;b": the first one a sample has)
        augment = T.Compose(T.RandomResizedCrop(32, scale=(0.5, 1.0)), T.Flip(p=0.5), T.Normalize())

        stream = stream_shards(
            str(tmp / "tars" / "train-*.tar"),
            16,
            fields={"image": "png", "label": "cls", "text": "txt"},
            transforms=augment,
            shuffle="windowed",
            seed=0,
        )
        batch = next(iter(stream))
        print(
            "tar batch:", {k: tuple(v.shape) for k, v in batch.items() if hasattr(v, "shape")}, "|", batch["text"][:2]
        )
        assert batch["image"].shape == (16, 3, 32, 32)
        print(stream.explain())

        # 2. the same shards through an obstore store (a LocalStore here, an S3Store / GCSStore / ... in real life)
        store = LocalStore(prefix=str(tmp / "tars"))
        obs = stream_shards(
            "train-{00000..00003}.tar",
            16,
            store=store,
            fields=tar_fields,
            shuffle="windowed",
            seed=0,
        )
        assert sum(len(b["label"]) for b in obs) == N_SHARDS * PER_SHARD
        print("obstore tar stream:", obs.stats())

        # 3. Parquet (HuggingFace) shards: sizes come from the footers, so the order is a windowed order over row groups
        pstream = stream_shards(
            str(tmp / "parquet"), 16, transforms=augment, shuffle="windowed", seed=0, num_streams=2
        )
        assert pstream.num_samples == N_SHARDS * PER_SHARD
        full = ids_of(pstream)
        assert sorted(full) == list(range(N_SHARDS * PER_SHARD))
        pstore = stream_shards("", 16, store=LocalStore(prefix=str(tmp / "parquet")), format="parquet")
        assert ids_of(pstore) == list(range(N_SHARDS * PER_SHARD))

        # 4. exact mid-shard resume: stop after three batches, save state_dict() as JSON, continue in a new process
        kw = {"transforms": augment, "shuffle": "windowed", "seed": 0, "num_streams": 2}
        head = stream_shards(str(tmp / "parquet"), 16, **kw)
        it = iter(head)
        seen_batches = [next(it) for _ in range(3)]
        saved = json.dumps(head.state_dict())
        it.close()
        tail = stream_shards(str(tmp / "parquet"), 16, **kw)
        tail.load_state_dict(json.loads(saved))
        resumed = ids_of(seen_batches) + ids_of(tail)
        assert resumed == full, "resume reproduces the uninterrupted epoch exactly"
        print("parquet resume: 3 batches served, then", len(full) - 48, "more samples after load_state_dict")

        tar_kw = {"fields": tar_fields, "shuffle": "windowed", "seed": 0}
        tar_full = [int(x) for b in stream_shards(str(tmp / "tars"), 8, **tar_kw) for x in b["label"]]
        head = stream_shards(str(tmp / "tars"), 8, **tar_kw)
        it = iter(head)
        first = [next(it) for _ in range(5)]
        state = head.state_dict()
        it.close()
        print("tar state:", state["position"])  # shard, samples done in it, byte offset of the next member
        tail = stream_shards(str(tmp / "tars"), 8, **tar_kw)
        tail.load_state_dict(state)
        assert [int(x) for b in first for x in b["label"]] + [int(x) for b in tail for x in b["label"]] == tar_full

        # 5. data-parallel: ranks read disjoint shards (tar) or interleaved row groups (Parquet)
        per_rank = [
            ids_of(stream_shards(str(tmp / "parquet"), 8, rank=r, world_size=2, shuffle="windowed", seed=0))
            for r in range(2)
        ]
        assert sorted(per_rank[0] + per_rank[1]) == list(range(N_SHARDS * PER_SHARD))

        # 6. a bounded piece of a stream as a map-style Lance store: streams stay iterable, write_lance does the converting
        piece = stream_shards(
            str(tmp / "tars"), 8, fields={"image": "png", "label": "cls"}, shuffle="windowed", seed=1
        )
        ds = write_lance(piece.take(30), tmp / "subset")
        assert isinstance(ds, StableDataset) and len(ds) == 30
        print("write_lance:", ds, "| row 0 label:", ds[0]["label"], "| image size:", ds[0]["image"].size)
        assert not hasattr(piece, "materialize") and not hasattr(piece, "to_map_style")

        # 7. bad shards: skip (or quarantine) what does not decode, stop when too many do
        bad = tmp / "bad"
        bad.mkdir()
        raw = (tmp / "tars" / "train-00000.tar").read_bytes()
        (bad / "train-00000.tar").write_bytes(raw[: len(raw) // 2])
        (bad / "train-00001.tar").write_bytes((tmp / "tars" / "train-00001.tar").read_bytes())
        survivors = stream_shards(
            str(bad), 8, fields={"image": "png", "label": "cls"}, on_error="quarantine", quarantine_dir=tmp / "q"
        )
        kept = sum(len(b["label"]) for b in survivors)
        print("survivors:", kept, "|", survivors.quarantine_report())
        assert PER_SHARD <= kept < 2 * PER_SHARD

    print("ok")


if __name__ == "__main__":
    main()
