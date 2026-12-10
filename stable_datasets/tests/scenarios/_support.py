"""Synthetic datasets (real Lance caches, an ``id`` column per row), transforms and batch comparisons for the scenarios."""

from __future__ import annotations

import io
import json
import multiprocessing
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from PIL import Image as PILImage

import stable_datasets.transforms as T
from stable_datasets.core.cache import open_cache
from stable_datasets.core.dataset import StableDataset
from stable_datasets.core.schema import (
    Audio,
    ClassLabel,
    DatasetInfo,
    Features,
    Image,
    Sequence,
    Series,
    Tokens,
    Value,
)
from stable_datasets.storage import RowStorage
from stable_datasets.storage.rows import write_lance_cache


SEED = 11


def make_dataset(root, features: Features, rows: list[dict]) -> StableDataset:
    meta = write_lance_cache(enumerate(rows), features, root / "cache", num_encode_workers=0)
    opened = open_cache(meta.cache_dir, features)
    return StableDataset(
        features=features,
        info=DatasetInfo(features=features),
        backend=opened.backend,
        num_rows=opened.num_rows,
        storage=RowStorage(),
    )


def image_dataset(root, n: int = 50, size: int = 32, seed: int = 0) -> StableDataset:
    rng = np.random.default_rng(seed)
    features = Features(
        {"image": Image(encode_format="PNG"), "label": ClassLabel(names=["a", "b", "c"]), "id": Value("int64")}
    )
    rows = [
        {"image": rng.integers(0, 256, (size, size, 3), dtype=np.uint8), "label": i % 3, "id": i} for i in range(n)
    ]
    return make_dataset(root, features, rows)


def audio_dataset(root, n: int = 12) -> StableDataset:
    rng = np.random.default_rng(4)
    features = Features({"audio": Audio(sample_rate=16000), "id": Value("int64")})
    rows = [
        {"audio": {"array": rng.standard_normal(3000 + 50 * i).astype(np.float32), "sample_rate": 16000}, "id": i}
        for i in range(n)
    ]
    return make_dataset(root, features, rows)


def wave_dataset(root, n: int = 12) -> StableDataset:
    rng = np.random.default_rng(5)
    features = Features({"wave": Series(dtype="float32"), "id": Value("int64")})
    rows = [{"wave": rng.standard_normal(3000 + 50 * i).astype(np.float32), "id": i} for i in range(n)]
    return make_dataset(root, features, rows)


def eeg_dataset(root, n: int = 12, channels: int = 4) -> StableDataset:
    rng = np.random.default_rng(3)
    features = Features({"series": Sequence(Sequence(Value("float32"))), "id": Value("int64")})
    rows = []
    for i in range(n):
        x = rng.standard_normal((200 + 16 * i, channels)).astype(np.float32)
        x[5:9, 1] = np.nan
        rows.append({"series": x.tolist(), "id": i})
    return make_dataset(root, features, rows)


def token_dataset(root, n: int = 12, vocab: int = 100) -> StableDataset:
    rng = np.random.default_rng(6)
    features = Features({"tokens": Tokens(dtype="uint16", vocab_size=vocab, pad_token_id=0), "id": Value("int64")})
    rows = [{"tokens": rng.integers(1, vocab, 200 + 8 * i).astype(np.uint16), "id": i} for i in range(n)]
    return make_dataset(root, features, rows)


def smooth_png(i: int, size: tuple[int, int]) -> bytes:
    yy, xx = np.mgrid[: size[1], : size[0]]
    arr = np.stack([xx * 3 + i * 8, yy * 4 + i * 6, (xx + yy) * 2 + i * 9], -1).clip(0, 255).astype(np.uint8)
    out = io.BytesIO()
    PILImage.fromarray(arr).save(out, "PNG")
    return out.getvalue()


def resized_jpeg_dataset(root, n: int = 24, size: tuple[int, int] = (96, 96)) -> StableDataset:
    from stable_datasets.storage import ResizedImageStorage

    features = Features({"image": Image(), "label": ClassLabel(names=["a", "b", "c"]), "id": Value("int64")})
    rows = [{"image": smooth_png(i, size), "label": i % 3, "id": i} for i in range(n)]
    meta = ResizedImageStorage().write(enumerate(rows), features, str(root / "store"))
    opened = open_cache(meta.cache_dir, features)
    return StableDataset(
        features=features,
        info=DatasetInfo(features=features),
        backend=opened.backend,
        num_rows=opened.num_rows,
        storage=opened.storage,
    )


def aug_tf(size: int = 16) -> T.Compose:
    return T.Compose(
        T.RandomResizedCrop(size, scale=(0.3, 1.0)),
        T.Flip(p=0.5),
        T.ColorJitter(0.3, 0.3, 0.3, p=0.8),
        T.Normalize(),
    )


def ssl_view(size: int, scale: tuple[float, float]) -> T.Compose:
    return T.Compose(
        T.RandomResizedCrop(size, scale=scale),
        T.Flip(p=0.5),
        T.ColorJitter(0.4, 0.4, 0.2, 0.1, p=0.8),
        T.Grayscale(p=0.2),
        T.Normalize(),
    )


def dino_tf(global_size: int = 24, local_size: int = 12) -> T.MultiView:
    return T.MultiView(
        [ssl_view(global_size, (0.4, 1.0)) for _ in range(2)] + [ssl_view(local_size, (0.05, 0.4)) for _ in range(6)]
    )


def jepa_tf(size: int = 32, patch: int = 8, keep_ratio: float = 0.25) -> T.Compose:
    return T.Compose(
        T.RandomResizedCrop(size, scale=(0.3, 1.0)),
        T.Flip(p=0.5),
        T.Normalize(),
        T.PatchMask(patch, keep_ratio=keep_ratio, mask_target="keep_idx"),
    )


def ijepa_tf(size: int = 32, patch: int = 8) -> T.MultiView:
    return T.MultiView(
        {
            "context": jepa_tf(size, patch),
            "target": T.Compose(T.RandomResizedCrop(size, scale=(0.5, 1.0)), T.Normalize()),
        }
    )


def leaves(obj, path=()) -> Iterator[tuple[tuple, torch.Tensor]]:
    if isinstance(obj, dict):
        for k in sorted(obj):
            yield from leaves(obj[k], (*path, k))
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            yield from leaves(v, (*path, i))
    else:
        yield path, obj


def tensors_equal(a, b) -> bool:
    if isinstance(a, torch.Tensor):
        return a.dtype == b.dtype and a.shape == b.shape and torch.equal(a, b)
    return a == b


def batches_equal(a, b) -> bool:
    la, lb = list(leaves(a)), list(leaves(b))
    return [p for p, _ in la] == [p for p, _ in lb] and all(tensors_equal(x, y) for (_, x), (_, y) in zip(la, lb))


def assert_batches_equal(got, want, what="batch"):
    assert len(got) == len(want), f"{what}: {len(got)} batches, expected {len(want)}"
    for i, (g, w) in enumerate(zip(got, want)):
        assert batches_equal(g, w), f"{what} {i} differs"


def assert_batches_close(got, want, atol=1e-5, what="batch"):
    assert len(got) == len(want), f"{what}: {len(got)} batches, expected {len(want)}"
    for i, (g, w) in enumerate(zip(got, want)):
        lg, lw = list(leaves(g)), list(leaves(w))
        assert [p for p, _ in lg] == [p for p, _ in lw], f"{what} {i}: keys differ"
        for (path, x), (_, y) in zip(lg, lw):
            if not isinstance(x, torch.Tensor):
                assert x == y, f"{what} {i} {path}"
                continue
            assert x.dtype == y.dtype and x.shape == y.shape, f"{what} {i} {path}"
            if x.dtype.is_floating_point:
                assert torch.allclose(x, y, atol=atol, equal_nan=True), f"{what} {i} {path}"
            else:
                assert torch.equal(x, y), f"{what} {i} {path}"


def to_cpu(obj):
    if isinstance(obj, dict):
        return {k: to_cpu(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(to_cpu(v) for v in obj)
    return obj.cpu() if isinstance(obj, torch.Tensor) else obj


def ids_of(batch, key="id"):
    """The ``key`` column of a batch; a multi-view batch holds it in every view."""
    if key in batch:
        return batch[key]
    views = batch["views"] if "views" in batch else list(batch.values())
    return views[0][key]


def batch_ids(batches, key="id") -> list[int]:
    return [i for b in batches for i in ids_of(b, key).tolist()]


def samples(batches, id_key="id") -> dict[int, dict]:
    out: dict[int, dict] = {}
    for b in batches:
        cols = [(p, t) for p, t in leaves(b) if p != (id_key,) and isinstance(t, torch.Tensor)]
        for i, sample_id in enumerate(ids_of(b, id_key).tolist()):
            assert sample_id not in out, f"sample {sample_id} was yielded twice"
            out[sample_id] = {p: t[i] for p, t in cols}
    return out


def assert_samples_close(got: dict, want: dict, atol=1e-4, what="samples"):
    """Per-sample comparison; ``atol=0`` is bit-exact (``assert_samples_equal``)."""
    assert got.keys() <= want.keys(), f"{what}: unknown ids {sorted(got.keys() - want.keys())}"
    for sample_id, row in got.items():
        assert row.keys() == want[sample_id].keys()
        for path, value in row.items():
            ref = want[sample_id][path]
            assert value.dtype == ref.dtype and value.shape == ref.shape, f"{what}: sample {sample_id} {path}"
            if atol and value.dtype.is_floating_point:
                assert torch.allclose(value, ref, atol=atol), f"{what}: sample {sample_id} {path}"
            else:
                assert torch.equal(value, ref), f"{what}: sample {sample_id} {path}"


def assert_samples_equal(got: dict, want: dict, what="samples"):
    assert_samples_close(got, want, atol=0, what=what)


def drain(loader) -> list:
    return list(loader)


def first_batches(iterators) -> list:
    """The first batch of every iterator, fetched concurrently so the loaders' spawned workers start together.

    ``PlanLoader.__iter__`` is lazy: its workers spawn on the first ``next``. Spawning re-imports torch in every
    worker, so ranks that start one after the other would multiply that cost.
    """
    iterators = list(iterators)
    with ThreadPoolExecutor(max(1, len(iterators))) as pool:
        return list(pool.map(next, iterators))


def json_roundtrip(state: dict) -> dict:
    return json.loads(json.dumps(state))


class Job:
    """A set of per-rank loaders (one training process group) over one dataset."""

    def __init__(self, make_loader, ds, *, world_size, batch_size, workers, tf, state=None, spawn_ranks=None, **kw):
        """``workers`` DataLoader workers on the first ``spawn_ranks`` ranks (all by default), in-process on the rest.

        Spawning is CPU-bound (every worker re-imports torch), so big rank counts keep most ranks in-process.
        """
        self.loaders = []
        for rank in range(world_size):
            rank_workers = workers if spawn_ranks is None or rank < spawn_ranks else 0
            loader = make_loader(
                ds,
                batch_size,
                transforms=tf(),
                shuffle=True,
                seed=SEED,
                rank=rank,
                world_size=world_size,
                workers=rank_workers,
                **kw,
            )
            if state is not None:
                loader.load_state_dict(state)
            self.loaders.append(loader)

    def run(self, steps=None):
        """Advance every rank in lockstep by ``steps`` batches (``None``: to the end of the epoch).

        Returns the batches per rank and the ``state_dict`` each rank would checkpoint, taken while its iterator is
        still suspended mid-epoch.
        """
        return run_jobs([self], steps)[0]

    def kill(self):
        """The scheduler pulls the plug: loaders and workers vanish without any goodbye."""
        for loader in self.loaders:
            loader.close()


def run_jobs(jobs, steps=None):
    """``Job.run`` for several jobs at once: every rank of every job starts its spawned workers together.

    Returns ``[(batches per rank, state per rank), ...]``, one entry per job.
    """
    iters = [[iter(loader) for loader in job.loaders] for job in jobs]
    out = [[[] for _ in group] for group in iters]
    states = []
    try:
        if steps != 0:
            firsts = iter(first_batches([it for group in iters for it in group]))
            for batches in out:
                for rank_batches in batches:
                    rank_batches.append(next(firsts))
        for batches, group in zip(out, iters):
            if steps is None:
                for rank_batches, it in zip(batches, group):
                    rank_batches.extend(it)
            else:
                for _ in range(steps - 1):
                    for rank_batches, it in zip(batches, group):
                        rank_batches.append(next(it))
        states = [[json_roundtrip(loader.state_dict()) for loader in job.loaders] for job in jobs]
    finally:
        for group in iters:
            for it in group:
                it.close()
    return list(zip(out, states))


def oracle(make_loader, ds, *, world_size, batch_size, tf, epoch=0, **kw):
    """Per-rank batches of the uninterrupted epoch (``workers=0``)."""
    out = []
    for rank in range(world_size):
        loader = make_loader(
            ds,
            batch_size,
            transforms=tf(),
            shuffle=True,
            seed=SEED,
            rank=rank,
            world_size=world_size,
            workers=0,
            **kw,
        )
        loader.set_epoch(epoch)
        out.append(drain(loader))
    return out


def flat(per_rank):
    return [b for batches in per_rank for b in batches]


def assert_partition(parts, n, key="id"):
    ids = [i for batches in parts for i in batch_ids(batches, key)]
    assert len(ids) == len(set(ids)), "a sample was yielded twice"
    assert sorted(ids) == list(range(n)), "a sample was dropped"


def live_children() -> list:
    return [p for p in multiprocessing.active_children() if p.is_alive()]


def assert_no_children():
    assert live_children() == [], "worker processes were left running"
