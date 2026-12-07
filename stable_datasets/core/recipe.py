"""A builder's recipe for its splits: where each one's store lives, how to build and open it, and how to write a
different layout of it straight from the download.

``BaseDatasetBuilder.__new__`` makes one :class:`BuilderRecipe` per call and hands each split's dataset to the user:
an ordinary dataset when the canonical store is on disk, a :class:`~stable_datasets.core.lazy.LazyStableDataset` that builds
it on first access when it is not. The same recipe is what ``loader.materialize(...)`` uses to write a layout in a
single pass from the download (``materialize_builder``), so a dataset that was never built is never written twice.
"""

from __future__ import annotations

import contextlib
import itertools
import shutil
from dataclasses import replace
from typing import TYPE_CHECKING, Any

from filelock import FileLock
from loguru import logger as logging

from ..storage.base import Storage
from . import _uri
from .cache import cache_fingerprint, open_cache, write_split_manifest
from .dataset import StableDataset
from .lazy import Binding, LazyStableDataset
from .materialize import materialize_builder, read_provenance, store_features
from .quarantine import ErrorPolicy, screen
from .splits import SplitGenerator


if TYPE_CHECKING:
    from .utils import BaseDatasetBuilder


class _NotLossless(Exception):
    """An image the default restart-coded layout would have to change."""


class BuilderRecipe:
    """What one ``Builder(...)`` call knows about its splits (see the module docstring)."""

    def __init__(
        self,
        instance: BaseDatasetBuilder,
        features,
        layout: Storage,
        *,
        explicit_layout: bool,
        manifest_path: str,
        backend_kwargs: dict,
        storage_options: dict | None,
        on_error: str,
        max_corrupt_ratio: float | None,
    ):
        self.instance = instance
        self.features = features
        self.layout = layout
        self.explicit_layout = explicit_layout
        self.manifest_path = manifest_path
        self.backend_kwargs = backend_kwargs
        self.storage_options = storage_options
        self.on_error = on_error
        self.max_corrupt_ratio = max_corrupt_ratio
        self._generated: list[SplitGenerator] | None = None

    # -- where the stores are ------------------------------------------------------------------------------------

    def shard_dir(self, split: str) -> str:
        cls = type(self.instance)
        name = cache_fingerprint(
            cls.__name__, str(cls.VERSION), self.instance.config.name, split, features=self.features
        )
        return _uri.join(self.instance._processed_cache_dir, name)

    def local_dir(self, split: str):
        return _uri.local_path(self.shard_dir(split))

    def is_built(self, split: str) -> bool:
        return _uri.exists(_uri.join(self.shard_dir(split), "_metadata.json"), self.storage_options)

    def open(self, split: str) -> StableDataset:
        """The dataset of a built split. A canonical cache that an in-place ``materialize`` replaced opens with the
        features of what it now holds."""
        directory = self.shard_dir(split)
        local = _uri.local_path(directory)
        doc = None if local is None else read_provenance(local)
        features = store_features(self.features, doc) if doc is not None and doc.get("in_place") else self.features
        opened = open_cache(
            directory, features, backend_kwargs=self.backend_kwargs, storage_options=self.storage_options
        )
        info = self.instance._dataset_info
        return StableDataset(
            features=features,
            info=info if features is self.features else replace(info, features=features),
            backend=opened.backend,
            num_rows=opened.num_rows,
            storage=opened.storage,
        )

    def dataset(self, split: str) -> StableDataset:
        """The split's dataset: bound to its store when that is on disk, else a lazy one that builds it on first access."""
        if self.is_built(split):
            return self.open(split)
        return LazyStableDataset(self.features, self.instance._dataset_info, Binding(self, split))

    # -- building ------------------------------------------------------------------------------------------------

    def generators(self) -> list[SplitGenerator]:
        """The builder's split generators (this downloads the assets), once."""
        if self._generated is None:
            generated = self.instance._split_generators()
            write_split_manifest(self.manifest_path, [sg.name for sg in generated], self.storage_options)
            self._generated = generated
        return self._generated

    def build(self, split: str) -> None:
        """Write the canonical store of ``split`` (nothing when it is on disk). One writer at a time per store; the
        others wait on the lock and find it built."""
        if self.is_built(split):
            return
        generated = self.generators()
        names = [sg.name for sg in generated]
        generator = next((sg for sg in generated if sg.name == split), None)
        if generator is None:
            raise ValueError(f"Split '{split}' not found. Available: {names}")
        shard_dir = self.shard_dir(split)
        local_dir = _uri.local_path(shard_dir)
        if local_dir is None:
            build_lock: Any = contextlib.nullcontext()
        else:
            local_dir.parent.mkdir(parents=True, exist_ok=True)
            build_lock = FileLock(str(local_dir.parent / (local_dir.name + ".build.lock")))
        with build_lock:
            if self.is_built(split):
                return
            try:
                self._write(split, generator, shard_dir, lossless=not self.explicit_layout and local_dir is not None)
            except _NotLossless:
                logging.info(
                    f"{type(self.instance).__name__}: some images are not baseline JPEG, keeping the row layout"
                )
                shutil.rmtree(local_dir, ignore_errors=True)
                self._write(split, generator, shard_dir, lossless=False)

    def _write(self, split: str, generator: SplitGenerator, shard_dir: str, *, lossless: bool) -> None:
        policy = ErrorPolicy(self.on_error, self.max_corrupt_ratio)
        layout = self.layout
        examples = screen(
            self.instance._iter_examples(**generator.gen_kwargs),
            self.features,
            policy,
            images=layout.screens_images,
        )
        refused: list[_NotLossless] = []
        if lossless:
            layout, examples = self._lossless_layout(layout, examples, refused)
        try:
            layout.write(examples, self.features, shard_dir, storage_options=self.storage_options)
        except BaseException as error:
            if policy.tripped is not None and error is not policy.tripped:
                raise policy.tripped from error
            if refused and error is not refused[0]:
                # Lance pulls the examples through the Arrow C Data interface and reports a Python exception raised
                # there as an ``OSError`` of its own, so the original is what ``build`` has to see.
                raise refused[0] from error
            raise
        finally:
            if policy.active:
                policy.flush(shard_dir, self.storage_options)

    def _lossless_layout(self, layout: Storage, examples, refused: list[_NotLossless]):
        """The canonical layout of a dataset of JPEGs: restart-coded, bit for bit the same pixels (about 1% more bytes),
        so a loader at any resolution reads it with the fast decode and nothing needs re-encoding later. A dataset
        whose first example is not a baseline JPEG (PNG, arrays) keeps the layout it had; one whose later example is
        not (progressive, rotated by EXIF, truncated, corrupt) raises ``_NotLossless`` and is built again as it was,
        because re-coding such an image would change its pixels. ``refused`` receives that exception as it is raised."""
        from ..codecs.jpeg_header import jpeg_header
        from ..storage.resized import ResizedImageStorage
        from ..storage.rows import RowStorage
        from .features.image import Image

        columns = [name for name, f in self.features.items() if isinstance(f, Image)]
        if type(layout) is not RowStorage or not columns:
            return layout, examples
        first = next(examples, None)
        if first is None:
            return layout, iter(())
        examples = itertools.chain([first], examples)
        for name in columns:
            data = first[1].get(name)
            header = jpeg_header(data) if isinstance(data, bytes | bytearray | memoryview) else None
            if header is None or not header.plain_rgb:
                return layout, examples
        logging.info(f"{type(self.instance).__name__}: writing JPEG images as restart-coded JPEG (lossless)")

        def checked():
            for key, example in examples:
                for name in columns:
                    data = example.get(name)
                    if data is None:
                        continue
                    header = jpeg_header(data) if isinstance(data, bytes | bytearray | memoryview) else None
                    if header is None or not header.plain_rgb:
                        refused.append(_NotLossless(name))
                        raise refused[0]
                yield key, example

        return ResizedImageStorage(), checked()

    # -- one pass from the download into another layout ------------------------------------------------------------

    def materialize(
        self,
        split: str,
        opts,
        *,
        path=None,
        overwrite: bool = False,
        workers: int | None = None,
        in_place: bool = False,
    ) -> StableDataset:
        """``split`` written in the layout ``opts`` describe (``materialize``'s options), converting from the canonical
        store when it is on disk and otherwise straight from the download: no raw copy is written. ``in_place``: the
        result takes the place of the canonical store (``path`` is then its directory)."""
        return materialize_builder(
            instance=self.instance,
            features=self.features,
            split=split,
            split_names=None,
            opts=opts,
            path=path,
            overwrite=overwrite,
            workers=workers,
            shard_dir=self.shard_dir,
            is_built=self.is_built,
            open_split=self.open,
            generators=self.generators,
            on_error=self.on_error,
            max_corrupt_ratio=self.max_corrupt_ratio,
            in_place=in_place,
        )[split]
