"""The tiled-slide layout (``tiles``): whole-slide images (WSI) and other huge multi-level images as a grid of tiles.

::

    from stable_datasets.loading import Tissue
    from stable_datasets.storage import TileStorage

    storage = TileStorage(tile=512, levels=(1, 2), min_tissue=0.05)
    ds = CAMELYON16(split="train", storage=storage)                   # or any builder that yields slides
    loader = ds.loader(64, transforms=Compose(RandomCrop(224), Flip(), Normalize()), mpp=0.5,
                       sampler=Tissue(min_fraction=0.5), workers=4)    # tiles of 0.5 microns per pixel

A slide is an example whose ``image`` (and optionally ``mask``) is a path read by tifffile or OpenSlide, a list of
numpy arrays (the pyramid levels, finest first) or one array / PIL image. It becomes one Lance row per tile and
level: ``slide``, ``level``, ``mpp`` (microns per pixel), ``row``, ``col``, ``y``, ``x`` (pixel origin at the level),
``height``, ``width``, ``tissue`` (the fraction of the tile that is tissue), the ``image`` as a restart-coded JPEG
(one restart marker per MCU, so any part of a tile decodes alone), the ``mask`` tile as a lossless PNG on the same
grid, and the slide's other columns (its label). Where the source stores exactly the tile as a YCbCr JPEG it is
re-coded bit for bit; elsewhere the pixels are encoded once at ``quality``.

``loader`` reads the tiles through the planner (``Planner`` + ``RestartJpeg``, indexed by a per-node
:class:`~stable_datasets.storage.record_index.RecordIndex`): a crop reads and decodes only the MCUs it covers, and
the fused decode and view fast paths apply. A pipeline with ``source=["image", "mask"]`` takes the paired path
instead: whole tiles of both columns through ``PlanLoader.from_dataset`` and the fused ``img2d.paired_spatial`` view
(bilinear image, nearest mask).
"""

from __future__ import annotations

from dataclasses import dataclass, fields

import numpy as np

from ..core.features.base import Value
from ..core.features.image import Image
from ..core.features.mask import Mask
from ..core.schema import Features
from ._slides import open_slide, tissue_fraction, tissue_threshold
from .base import register_layout
from .rows import RowStorage, write_lance_cache


RESERVED = ("slide", "level", "mpp", "row", "col", "y", "x", "height", "width", "tissue")
_MCU = 16  # the largest MCU (4:2:0): tiles are whole MCUs, so only a slide's edge tiles have partial ones


class _TileImage(Image):
    """The tile ``image`` column: a JPEG column whose fingerprint carries the layout's settings."""

    def __init__(self, storage: TileStorage):
        super().__init__(encode_format="JPEG")
        self.storage = storage

    def fingerprint_data(self) -> str:
        return f"Image(tiles, {self.storage!r})"


@register_layout
@dataclass(frozen=True)
class TileStorage(RowStorage):
    """tile: tile size in pixels (a multiple of 16). levels: the source pyramid levels to keep (default: all).
    quality: JPEG quality of tiles that are encoded rather than re-coded. min_tissue: tiles with less tissue than
    this fraction are not stored (default: all are). saturation: the colour saturation (0-255) above which a pixel
    is tissue (default: Otsu's threshold over each slide's coarsest level). reader: "auto", "openslide", "tifffile"
    or "pil". A slide without a ``mask`` gets an all-zero one when the dataset has a ``mask`` column."""

    layout = "tiles"
    aliases = {}
    priority = 0
    screens_images = False  # ``image`` and ``mask`` are slides: a path stays a path for the tile writer

    tile: int = 512
    levels: tuple[int, ...] | None = None
    quality: int = 90
    min_tissue: float = 0.0
    saturation: int | None = None
    reader: str = "auto"

    def __post_init__(self):
        if self.levels is not None:
            object.__setattr__(self, "levels", tuple(sorted({int(v) for v in self.levels})))
            if not self.levels or self.levels[0] < 0:
                raise ValueError(f"levels must be non-negative pyramid levels, got {self.levels}")
        if not isinstance(self.tile, int) or self.tile < _MCU or self.tile % _MCU:
            raise ValueError(f"tile must be a multiple of {_MCU}, got {self.tile!r}")
        if not 0 <= self.min_tissue <= 1:
            raise ValueError(f"min_tissue must be in [0, 1], got {self.min_tissue}")
        if self.saturation is not None and not 0 <= self.saturation <= 255:
            raise ValueError(f"saturation must be in [0, 255], got {self.saturation}")
        if self.reader not in ("auto", "openslide", "tifffile", "pil"):
            raise ValueError(f"reader must be 'auto', 'openslide', 'tifffile' or 'pil', got {self.reader!r}")
        _ = self.lossy  # validates quality

    @property
    def lossy(self):
        from ..codecs.image import ImagePrep

        return ImagePrep(quality=self.quality)

    @classmethod
    def from_features(cls, features):
        return None

    def apply(self, features):
        if isinstance(features.get("image"), _TileImage):
            return features
        if not isinstance(features.get("image"), Image):
            raise ValueError("TileStorage needs an Image column named 'image': the slide")
        if "mask" in features and not isinstance(features["mask"], Mask):
            raise ValueError("TileStorage reads the 'mask' column as a Mask")
        clash = [name for name in RESERVED if name in features]
        if clash:
            raise ValueError(f"TileStorage writes the columns {list(RESERVED)}; the dataset already has {clash}")
        tile = {
            "slide": Value("string"),
            "level": Value("int32"),
            "mpp": Value("float32"),
            **dict.fromkeys(("row", "col", "y", "x", "height", "width"), Value("int32")),
            "tissue": Value("float32"),
            "image": _TileImage(self),
        }
        return Features({**tile, **{name: f for name, f in features.items() if name not in tile}})

    def blob_columns(self, features):
        return ("image",)

    def write(self, generator, features, cache_dir, *, lineage=None, storage_options=None):
        features = self.apply(features)
        return write_lance_cache(
            self._tile_examples(generator, features),
            features,
            cache_dir,
            num_encode_workers=4,
            lineage=lineage,
            storage_options=storage_options,
            layout=self.layout,
            layout_meta={f.name: getattr(self, f.name) for f in fields(self)} | {"levels": self.levels},
            blob_columns=self.blob_columns(features),
        )

    @classmethod
    def open(cls, cache_dir, features, metadata, *, backend_kwargs, storage_options=None):
        opened = super().open(
            cache_dir, features, metadata, backend_kwargs=backend_kwargs, storage_options=storage_options
        )
        opened.storage = cls(**metadata[cls.layout])
        return opened

    # -- writing -----------------------------------------------------------------------------------------------

    def _tile_examples(self, generator, features):
        keep = [name for name in features if name not in (*RESERVED, "image", "mask")]
        for key, example in generator:
            slide = open_slide(example["image"], self.reader)
            mask = None if example.get("mask") is None else open_slide(example["mask"], self.reader, mask=True)
            try:
                yield from self._slide_tiles(str(key), slide, mask, example, "mask" in features, keep)
            finally:
                slide.close()
                if mask is not None:
                    mask.close()

    def _slide_tiles(self, key, slide, mask, example, with_mask, keep):
        from ..codecs.image import ImagePrep
        from ..core.materialize import ordered_map

        levels = range(len(slide.levels)) if self.levels is None else self.levels
        missing = [lv for lv in levels if lv >= len(slide.levels)]
        if missing:
            raise ValueError(f"slide {key!r} has {len(slide.levels)} levels; TileStorage keeps levels {missing}")
        threshold = self.saturation if self.saturation is not None else tissue_threshold(slide)
        base = example.get("mpp") or slide.mpp
        lossless = ImagePrep()
        extra = {name: example.get(name) for name in keep}
        T = self.tile
        for level in levels:
            height, width = slide.levels[level]
            mask_level = None if mask is None else _level_of(mask, (height, width), key)
            mpp = float("nan") if base is None else float(base) * slide.downsample(level)

            def one(cell, level=level, height=height, width=width, mask_level=mask_level, mpp=mpp):
                row, col = cell
                y, x = row * T, col * T
                h, w = min(T, height - y), min(T, width - x)
                rgb = _rgb(slide.read(level, y, x, h, w), key)
                tissue = tissue_fraction(rgb, threshold)
                if tissue < self.min_tissue:
                    return None
                raw = slide.jpeg_tile(level, y, x, T) if (h, w) == (T, T) else None
                data = None if raw is None else lossless.recode(raw)
                out = {
                    "slide": key,
                    "level": level,
                    "mpp": mpp,
                    "row": row,
                    "col": col,
                    "y": y,
                    "x": x,
                    "height": h,
                    "width": w,
                    "tissue": tissue,
                    "image": self.lossy(rgb) if data is None else data,
                    **extra,
                }
                if with_mask:
                    m = np.zeros((h, w), np.uint8) if mask is None else mask.read(mask_level, y, x, h, w)
                    out["mask"] = np.ascontiguousarray(m.astype(np.uint8) if m.dtype == bool else m)
                return f"{key}/{level}/{row}/{col}", out

            cells = ((r, c) for r in range(-(-height // T)) for c in range(-(-width // T)))
            yield from (tile for tile in ordered_map(one, cells) if tile is not None)

    # -- reading -----------------------------------------------------------------------------------------------

    def loader(
        self,
        dataset,
        batch_size: int,
        *,
        transforms=None,
        level: int | None = None,
        mpp: float | None = None,
        mpp_tol: float = 0.1,
        full_tiles: bool = True,
        label: str | None = "label",
        sampler=None,
        shuffle: bool | str = False,
        seed: int = 0,
        epoch: int = 0,
        rank: int | None = None,
        world_size: int | None = None,
        drop_last: bool = False,
        dct_scale: str | None = None,
        **kwargs,
    ):
        """A :class:`~stable_datasets.loading.PlanLoader` over the tiles of one pyramid level: ``level`` (as in the
        source) or ``mpp`` (tiles within ``mpp_tol`` of it; default: the finest level stored). ``full_tiles`` leaves
        out the partial tiles at the right and bottom edge of a slide. Pass a sampler such as
        :class:`~stable_datasets.loading.Tissue` to draw tiles by their tissue; the default visits every tile once per
        epoch. Batches hold ``image`` (and ``mask`` when ``transforms`` read it), ``label`` and, from the planner
        path, the tile row ``sample_idx``."""
        from ..loading import PlanLoader, SamplingIndex
        from .packed import pack_loader

        positions, tissue = self._select(dataset, level, mpp, mpp_tol, full_tiles)
        chain = dataset._transform if transforms is None else transforms
        common = {
            "sampler": sampler,
            "shuffle": shuffle,
            "seed": seed,
            "epoch": epoch,
            "rank": rank,
            "world_size": world_size,
            "drop_last": drop_last,
        }
        if not _reads_mask(chain):
            return pack_loader(
                dataset,
                "image",
                batch_size,
                transforms=chain,
                rows=positions,
                tissue=tissue,
                label=label,
                dct_scale=dct_scale,
                **common,
                **kwargs,
            )
        if "mask" not in dataset.features:
            raise ValueError("the transforms read 'mask' but the dataset has no mask column")
        if dct_scale is not None:
            raise ValueError("dct_scale applies to the planner path: transforms that read 'mask' take whole tiles")
        columns = ["image", "mask"]
        labels = None
        if label is not None and label in dataset.features:
            labels = np.asarray(dataset.column(label))
            if labels.dtype.kind in "iuf":
                columns.append(label)
            else:
                labels = None
        index = SamplingIndex(positions, label=None if labels is None else labels[positions], tissue=tissue[positions])
        return PlanLoader.from_dataset(
            dataset, batch_size, transforms=chain, columns=columns, index=index, **common, **kwargs
        )

    def _select(self, dataset, level, mpp, mpp_tol, full_tiles):
        """The view positions of the tiles to sample, and every position's tissue fraction."""
        if level is not None and mpp is not None:
            raise TypeError("pass level or mpp, not both")
        levels, mpps = np.asarray(dataset.column("level")), np.asarray(dataset.column("mpp"))
        if mpp is not None:
            picked = np.abs(mpps / mpp - 1) <= mpp_tol
            what = f"mpp {mpp} (within {mpp_tol:.0%})"
        else:
            level = int(levels.min()) if level is None and len(levels) else level
            picked = levels == level
            what = f"level {level}"
        if full_tiles:
            picked &= (np.asarray(dataset.column("height")) == self.tile) & (
                np.asarray(dataset.column("width")) == self.tile
            )
        positions = np.flatnonzero(picked)
        if len(positions) == 0:
            have = sorted({(int(lv), round(float(m), 4)) for lv, m in zip(levels, mpps)})
            raise ValueError(f"no {'full ' if full_tiles else ''}tiles at {what}; stored (level, mpp): {have}")
        return positions, np.asarray(dataset.column("tissue"), np.float32)


def _reads_mask(chain) -> bool:
    sources = getattr(getattr(chain, "transform", chain), "sources", ())
    return any(s.split(".", 1)[0] == "mask" for s in sources)


def _level_of(mask, shape, key) -> int:
    for level, found in enumerate(mask.levels):
        if tuple(found) == tuple(shape):
            return level
    raise ValueError(f"the mask of slide {key!r} has no level of size {tuple(shape)}; its levels: {mask.levels}")


def _rgb(a: np.ndarray, key) -> np.ndarray:
    if a.dtype != np.uint8:
        raise ValueError(f"slide {key!r} is {a.dtype}: TileStorage reads 8-bit slides")
    if a.ndim == 2:
        a = np.repeat(a[:, :, None], 3, axis=2)
    return np.ascontiguousarray(a)
