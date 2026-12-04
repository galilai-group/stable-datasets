"""A dataset that is not on disk yet: it holds its recipe and builds on first access.

    ds = CIFAR10(split="train")        # instant; nothing is downloaded or built
    len(ds), ds[0], ds.loader(...)     # the first access builds the canonical store (once), then it is an ordinary dataset
    ds = ds.download()                 # the same, spelled out

``BaseDatasetBuilder`` returns a :class:`LazyStableDataset` when the split it was asked for has no store yet, and an
ordinary :class:`~stable_datasets.core.dataset.StableDataset` bound to the store when it has. The shell knows what a
dataset knows without data (``features``, ``info``, the format and transform of its views); the first read of anything
else (rows, length, storage, backend) resolves its :class:`Binding` and the shell becomes the dataset. Until then
``loader.materialize(...)`` can write the store a loader wants directly from the download, so no raw copy is made.
"""

from __future__ import annotations

import threading

from .dataset import StableDataset
from .formatting import get_formatter


class Binding:
    """How an unbuilt split becomes a store: ``recipe.build(split)`` writes the canonical store, ``recipe.open(split)``
    opens it. :meth:`resolve` does both once (and reopens a store another process built meanwhile)."""

    def __init__(self, recipe, split: str):
        self.recipe = recipe
        self.split = split
        self._dataset: StableDataset | None = None
        self._lock = threading.Lock()

    def resolve(self) -> StableDataset:
        with self._lock:
            if self._dataset is None:
                self.recipe.build(self.split)
                self._dataset = self.recipe.open(self.split)
            return self._dataset

    @property
    def built(self) -> bool:
        return self._dataset is not None or self.recipe.is_built(self.split)


_STORE_ATTRS = ("_backend", "_num_rows", "_storage", "_cache_dir", "_formatter")


class LazyStableDataset(StableDataset):
    """A :class:`StableDataset` whose store is built on first access (see the module docstring)."""

    def __init__(
        self,
        features,
        info,
        binding: Binding,
        *,
        _format_type=None,
        _decode_images: bool = True,
        _video_decode_config=None,
        _transform=None,
    ):
        self._features = features
        self._info = info
        self._binding = binding
        self._indices = None
        self._format_type = _format_type
        self._decode_images = _decode_images
        self._video_decode_config = _video_decode_config
        self._transform = _transform

    @property
    def is_built(self) -> bool:
        """Whether a read would find the store (and not have to build it)."""
        return "_backend" in self.__dict__ or self._binding.built

    def __getattr__(self, name: str):
        if name in _STORE_ATTRS and "_binding" in self.__dict__:
            self._bind()
            return self.__dict__[name]
        raise AttributeError(f"{type(self).__name__!r} object has no attribute {name!r}")

    def _bind(self) -> None:
        base = self._binding.resolve()
        self.__dict__.update(
            _backend=base._backend,
            _num_rows=base._num_rows,
            _storage=base._storage,
            _cache_dir=base._cache_dir,
        )
        self._formatter = get_formatter(
            self._format_type, self._features, decode_images=self._decode_images, cache_dir=self._cache_dir
        )

    def download(self) -> StableDataset:
        """Build the canonical store now (when it is not on disk), instead of on first access."""
        if "_backend" not in self.__dict__:
            self._bind()
        return self

    def _materialize(self, path, spec, *, overwrite, workers, on_error, max_corrupt_ratio) -> StableDataset:
        """A dataset that is not built is converted straight from the download (a store at ``path`` that matches is
        opened without touching the builder); the canonical store is not written."""
        plain = (
            self._indices is None
            and self._format_type is None
            and self._transform is None
            and on_error == "raise"
            and max_corrupt_ratio is None
            and not self.is_built
        )
        if not plain:
            return super()._materialize(
                path,
                spec,
                overwrite=overwrite,
                workers=workers,
                on_error=on_error,
                max_corrupt_ratio=max_corrupt_ratio,
            )
        binding = self._binding
        return binding.recipe.materialize(binding.split, spec, path=path, overwrite=overwrite, workers=workers)

    def _shallow_copy(self, **overrides) -> StableDataset:
        if "_backend" in self.__dict__ or set(overrides) - {
            "_format_type",
            "_decode_images",
            "_transform",
            "_video_decode_config",
        }:
            return super()._shallow_copy(**overrides)
        kw = {
            "_format_type": self._format_type,
            "_decode_images": self._decode_images,
            "_video_decode_config": self._video_decode_config,
            "_transform": self._transform,
            **overrides,
        }
        return LazyStableDataset(self._features, self._info, self._binding, **kw)

    def __reduce__(self):
        self.download()
        return (_plain, (self.__getstate__(),))


def _plain(state) -> StableDataset:
    ds = StableDataset.__new__(StableDataset)
    ds.__setstate__(state)
    return ds
