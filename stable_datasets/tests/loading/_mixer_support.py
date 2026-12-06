"""Sources for the ``DatasetMixer`` tests: Lance datasets, a cached packed-JPEG store and duck-typed streams.

Importable by dotted path (``stable_datasets.tests.loading._mixer_support.dataset``), so Hydra ``_target_`` configs can
build them.
"""

from __future__ import annotations

import numpy as np
import torch

import stable_datasets.transforms as T
from stable_datasets.codecs import RestartJpeg
from stable_datasets.core.schema import Features, Image, Value
from stable_datasets.loading import EpochSampler, PlanLoader, Planner
from stable_datasets.storage.sources import CachedSource, LocalSource
from stable_datasets.tests.loading.test_plan_loader_unified import _make_lance_dataset


SIZE = 24
OUT = 16
_REGISTRY: dict[str, object] = {}


def lance_dataset(tmp_path, n: int, id0: int = 0, seed: int = 0):
    """A local Lance dataset of ``n`` PNG rows with ``id = id0 + row``."""
    rng = np.random.default_rng(seed)
    features = Features({"image": Image(encode_format="PNG"), "label": Value("int64"), "id": Value("int64")})
    rows = [
        {"image": rng.integers(0, 256, (SIZE, SIZE, 3), dtype=np.uint8), "label": i % 3, "id": id0 + i}
        for i in range(n)
    ]
    return _make_lance_dataset(tmp_path, features, rows)


def register(key: str, value: object) -> None:
    _REGISTRY[key] = value


def dataset(key: str):
    """What Hydra's ``_target_`` calls: a registered source by name."""
    return _REGISTRY[key]


def equal(a, b) -> bool:
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(equal(a[k], b[k]) for k in a)
    if isinstance(a, torch.Tensor):
        return a.dtype == b.dtype and torch.equal(a, b)
    return a == b


def assert_same(got, want):
    assert len(got) == len(want)
    for i, (x, y) in enumerate(zip(got, want)):
        assert equal(x, y), f"batch {i} differs"


def take(loader, k):
    out, it = [], iter(loader)
    for _ in range(k):
        out.append(next(it))
    it.close()
    return out


def view_tf():
    return T.Compose(T.RandomResizedCrop(OUT, scale=(0.3, 1.0)), T.Flip(p=0.5), T.Normalize())


class Stream:
    """A duck-typed batch stream (the shape of a ``stream_shards`` stream): ``iter()`` starts a pass, ``set_epoch`` reorders it.

    ``image[:, 0, 0, 0]`` holds each row's id; with ``stateful=True`` it also has ``state_dict`` / ``load_state_dict``
    (after a load, the next ``iter()`` continues the saved pass).
    """

    def __init__(self, n: int, batch: int, id0: int = 0, *, stateful: bool = True):
        self.n, self.batch, self.id0 = int(n), int(batch), int(id0)
        self.epoch = 0
        self.cursor = 0
        self._resume = False
        if not stateful:
            self.state_dict = None  # type: ignore[assignment]
            self.load_state_dict = None  # type: ignore[assignment]

    def set_epoch(self, epoch: int) -> None:
        if int(epoch) != self.epoch:
            self.epoch, self.cursor, self._resume = int(epoch), 0, False

    def state_dict(self):
        return {"epoch": self.epoch, "cursor": self.cursor}

    def load_state_dict(self, state) -> None:
        self.epoch, self.cursor, self._resume = int(state["epoch"]), int(state["cursor"]), True

    def describe(self) -> str:
        return f"Stream(n={self.n}, batch={self.batch})"

    def __iter__(self):
        if not self._resume:
            self.cursor = 0
        self._resume = False
        order = (np.arange(self.n) + 7 * self.epoch) % self.n
        while self.cursor + self.batch <= self.n:
            ids = order[self.cursor : self.cursor + self.batch] + self.id0
            self.cursor += self.batch
            image = torch.zeros(len(ids), 3, OUT, OUT)
            image[:, 0, 0, 0] = torch.as_tensor(ids, dtype=torch.float32)
            yield {"image": image, "id": torch.as_tensor(ids, dtype=torch.int64)}


def jpeg_factory(records, source, n: int):
    """A loader factory over a packed-JPEG store read through ``source`` (e.g. a ``CachedSource``)."""

    def make(batch_size, *, rank, world_size, seed, shuffle, drop_last, device, transforms=None, **_):
        sampler = EpochSampler(n, shuffle=shuffle, seed=seed, rank=rank, world_size=world_size, drop_last=drop_last)
        planner = Planner(RestartJpeg(), records, transforms if transforms is not None else view_tf(), sampler=sampler)
        return PlanLoader(
            planner, source, batch_size, seed=seed, drop_last=drop_last, device=device, warn_fusion_breaks=False
        )

    return make


def cached_source(records, cache_dir):
    return CachedSource(
        LocalSource(records.files), str(cache_dir), cache_limit="1GiB", block_size=4096, touch_interval=0
    )
