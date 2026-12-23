"""The resized-image layout (``resized-images``): image columns stored as restart-coded JPEG at a reduced size.

    ds = CIFAR10(split="train").materialize(max_side=128, path="/scratch/c10-128")
    ds = CIFAR10(split="train").materialize(storage=ResizedImageStorage(max_side=128))
    loader = ds.decode_loader(256, shuffle=True)

It is the row layout (one Lance row per example, so ``ds[i]`` and every other reader work) with each image column run
through :class:`~stable_datasets.codecs.ImagePrep`, the one transcode ``materialize`` uses: images are only made
smaller, and with a restart marker after every MCU each MCU decodes alone. ``decode_loader`` reads that store through
``RestartJpeg``, so partial-MCU decoding applies. Images are addressed by byte offset, so the image columns are
written blob-encoded: Lance keeps each image's bytes whole at a position of its data files, and the first decode
indexes them (header facts and MCU segment lengths, see :mod:`stable_datasets.storage.packed`) and reads them in
place, with no second copy of the images on disk.
"""

from __future__ import annotations

from dataclasses import dataclass

from .base import register_layout
from .rows import RowStorage, write_lance_cache


@register_layout
@dataclass(frozen=True)
class ResizedImageStorage(RowStorage):
    """max_side / max_size: the longest side or (height, width) box images are reduced to (never enlarged); with
    neither, JPEGs are re-coded losslessly. quality: re-encode at this JPEG quality (default: keep a JPEG's bits when
    no resize is needed, else 90). restart_interval: MCUs per restart marker (1: every MCU is a unit).
    columns: the image columns to convert (default: all of them)."""

    layout = "resized-images"
    aliases = {}
    priority = 0

    max_side: int | None = None
    max_size: int | tuple[int, int] | None = None
    quality: int | None = None
    restart_interval: int = 1
    columns: tuple[str, ...] | None = None

    def __post_init__(self):
        if self.columns is not None:
            object.__setattr__(self, "columns", tuple(self.columns))
        if isinstance(self.max_size, list):
            object.__setattr__(self, "max_size", tuple(self.max_size))
        _ = self.prep  # builds the ImagePrep, which validates the options

    @property
    def prep(self):
        from ..codecs.image import ImagePrep

        return ImagePrep(
            max_side=self.max_side,
            max_size=self.max_size,
            quality=self.quality,
            restart_interval=self.restart_interval,
        )

    @classmethod
    def from_features(cls, features):
        return None

    def spec(self, features) -> dict:
        """The ``materialize`` options that mean this layout: ``{image column: ImagePrep options}``."""
        options = {k: v for k, v in self.prep.describe().items() if k != "kind" and v is not None}
        return {name: dict(options) for name in self._columns(features)}

    def _columns(self, features) -> tuple[str, ...]:
        from ..core.features.image import Image

        images = tuple(name for name, f in features.items() if isinstance(f, Image))
        columns = images if self.columns is None else self.columns
        bad = [c for c in columns if c not in images]
        if bad or not columns:
            raise ValueError(f"ResizedImageStorage needs Image columns; {bad or 'the dataset has none'} are not")
        return columns

    def layout_meta(self, features) -> dict:
        """The settings ``_metadata.json`` keeps for this layout."""
        settings = {k: v for k, v in self.__dict__.items() if v is not None}
        return {**settings, "columns": list(self._columns(features))}

    def blob_columns(self, features) -> tuple[str, ...]:
        return self._columns(features)

    def write(self, generator, features, cache_dir, *, lineage=None, storage_options=None, errors=None, append=False):
        """``errors``: an :class:`~stable_datasets.core.quarantine.ErrorPolicy` for the images that cannot be converted.
        ``append``: add the rows to the store at ``cache_dir`` instead of replacing it."""
        from ..core.materialize import convert

        prep = self.prep
        columns = self._columns(features)
        converted = convert(generator, features, dict.fromkeys(columns, prep), policy=errors)
        return write_lance_cache(
            converted,
            features,
            cache_dir,
            num_encode_workers=4,
            lineage=lineage,
            storage_options=storage_options,
            layout=self.layout,
            layout_meta=self.layout_meta(features),
            append=append,
            blob_columns=self.blob_columns(features),
        )

    @classmethod
    def open(cls, cache_dir, features, metadata, *, backend_kwargs, storage_options=None):
        opened = super().open(
            cache_dir, features, metadata, backend_kwargs=backend_kwargs, storage_options=storage_options
        )
        opened.storage = cls(**metadata[cls.layout])
        return opened

    def decode_session(self, dataset, *, column: str | None = None, **kwargs):
        """A decode session over one packed image column (default: the first image column)."""
        from .packed import image_session

        column = column or self._columns(dataset.features)[0]
        return image_session(dataset, column, **kwargs)
