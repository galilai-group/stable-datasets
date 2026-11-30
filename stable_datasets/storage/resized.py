"""The resized-image layout (``resized-images``): image columns stored as restart-coded JPEG at a reduced size.

    ds = CIFAR10(split="train", materialize={"max_side": 128})          # what materialize writes for images
    ds = CIFAR10(split="train", storage=ResizedImageStorage(max_side=128))   # the same, spelled as a layout
    loader = ds.loader(256, transforms=Compose(RandomResizedCrop(112), Flip()), shuffle=True, workers=4)

It is the row layout (one Lance row per example, so ``ds[i]`` and every other reader work) with each image column run
through :class:`~stable_datasets.codecs.ImagePrep`, the one transcode ``materialize`` uses: images are only made
smaller, and with a restart marker after every MCU each MCU decodes alone. ``loader`` reads that store through the
planner (``Planner`` + ``RestartJpeg``), so the ``FAST`` decode and view paths apply, partial-MCU decoding included.
The planner addresses images by byte offset, so the first ``loader`` call packs each image column once into
``_pack.<column>.bin`` next to the Lance dataset (the same bytes, in one file).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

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
        from ..features.image import Image

        images = tuple(name for name, f in features.items() if isinstance(f, Image))
        columns = images if self.columns is None else self.columns
        bad = [c for c in columns if c not in images]
        if bad or not columns:
            raise ValueError(f"ResizedImageStorage needs Image columns; {bad or 'the dataset has none'} are not")
        return columns

    def write(self, generator, features, cache_dir, *, lineage=None, storage_options=None):
        from ..materialize import convert

        prep = self.prep
        settings = {k: v for k, v in self.__dict__.items() if v is not None}
        columns = self._columns(features)
        converted = convert(generator, features, dict.fromkeys(columns, prep))
        return write_lance_cache(
            converted,
            features,
            cache_dir,
            num_encode_workers=4,
            lineage=lineage,
            storage_options=storage_options,
            layout=self.layout,
            layout_meta={**settings, "columns": list(columns)},
        )

    @classmethod
    def open(cls, cache_dir, features, metadata, *, backend_kwargs, storage_options=None):
        opened = super().open(
            cache_dir, features, metadata, backend_kwargs=backend_kwargs, storage_options=storage_options
        )
        opened.storage = cls(**metadata[cls.layout])
        return opened

    def loader(
        self,
        dataset,
        batch_size: int,
        *,
        transforms=None,
        shuffle: bool = False,
        seed: int = 0,
        epoch: int = 0,
        sampler=None,
        rank: int | None = None,
        world_size: int | None = None,
        drop_last: bool = False,
        column: str | None = None,
        label: str | None = "label",
        dct_scale: str | None = None,
        **kwargs,
    ):
        """A :class:`~stable_datasets.loading.PlanLoader` over one image column through the planner, so ``FAST`` decode
        and view paths (and partial-MCU decoding) apply. Batches hold the image (key ``column``), ``label`` (the
        ``label`` column of the dataset, if it has one) and the row ``record``. ``transforms`` is a pipeline of
        :mod:`stable_datasets.transforms`; the rest are :class:`PlanLoader` arguments."""
        from ..codecs import RestartJpeg
        from ..loading import PlanLoader, Planner, SamplingIndex, coerce_sampler
        from ..sources import LocalSource

        column = column or self._columns(dataset.features)[0]
        records = _packed_records(dataset, column)
        record = np.arange(len(records)) if dataset._indices is None else dataset._indices
        labels = None
        if label is not None and label in dataset.features:
            labels = np.asarray(dataset.column(label))
            if labels.dtype.kind not in "iuf":
                labels = None
        resolved = coerce_sampler(
            sampler,
            num_samples=len(record),
            shuffle=shuffle,
            seed=seed,
            epoch=epoch,
            rank=rank,
            world_size=world_size,
            drop_last=drop_last,
        )
        chain = dataset._transform if transforms is None else transforms
        planner = Planner(
            RestartJpeg(dct_scale=dct_scale or "1/1"),
            records,
            chain,
            index=SamplingIndex(np.asarray(record, np.int64), label=labels),
            sampler=resolved,
        )
        return PlanLoader(
            planner,
            LocalSource(records.files),
            batch_size,
            seed=seed,
            epoch=epoch,
            key=column,
            drop_last=drop_last,
            **kwargs,
        )


def _packed_records(dataset, column: str):
    """The planner's :class:`Records` of an image column: its images back to back in ``_pack.<column>.bin`` (written
    once, atomically, from the store) with their header facts and MCU segment lengths in ``_pack.<column>.npz``."""
    from filelock import FileLock

    from ..codecs import jpeg_restart as jr
    from ..loading import Records

    cache = dataset._cache_dir
    if cache is None:
        raise ValueError("ResizedImageStorage.loader needs a dataset read from a store on local disk")
    blob, index = cache / f"_pack.{column}.bin", cache / f"_pack.{column}.npz"
    if not index.exists():
        with FileLock(f"{blob}.lock"):
            if not index.exists():
                _pack(dataset, column, blob, index, jr)
    a = np.load(index)
    meta = {k: a[k] for k in ("h", "w", "mcu_h", "mcu_w", "sos_end")}
    return Records([str(blob)], np.zeros(len(a["pos"]), np.int64), a["pos"], meta, a["seg"], a["seg_off"], {})


def _pack(dataset, column: str, blob, index, jr) -> None:
    parts: dict[str, list] = {k: [] for k in ("h", "w", "mcu_h", "mcu_w", "sos_end", "size", "seg", "nseg")}
    tmp_blob, tmp_index = blob.with_name(blob.name + ".tmp"), index.with_name(index.stem + ".tmp.npz")
    try:
        with open(tmp_blob, "wb") as out:
            for batch in dataset._backend.iter_batches():
                images = batch[column]
                sizes = np.array([len(b) for b in images], np.int64)
                off = np.concatenate(([0], np.cumsum(sizes)))
                buf = np.frombuffer(b"".join(images), np.uint8)
                info = jr.probe(buf, off)
                seg, seg_off, ok = jr.segment_lengths(buf, off, info)
                if not ok.all():
                    raise ValueError(f"column {column!r} holds images that are not restart-coded (one marker per MCU)")
                out.write(buf)
                for k in ("h", "w", "mcu_h", "mcu_w"):
                    parts[k].append(info[k])
                parts["sos_end"].append(info["sos_end"] - off[:-1])
                parts["size"].append(sizes)
                parts["seg"].append(seg)
                parts["nseg"].append(np.diff(seg_off))
        size = np.concatenate(parts["size"]) if parts["size"] else np.zeros(0, np.int64)
        nseg = np.concatenate(parts["nseg"]) if parts["nseg"] else np.zeros(0, np.int64)
        arrays = {k: np.concatenate(parts[k]) for k in ("h", "w", "mcu_h", "mcu_w", "sos_end")} if parts["h"] else {}
        np.savez(
            tmp_index,
            pos=np.concatenate(([0], np.cumsum(size)[:-1])).astype(np.int64),
            seg=np.concatenate(parts["seg"]) if parts["seg"] else np.zeros(0, np.uint16),
            seg_off=np.concatenate(([0], np.cumsum(nseg))).astype(np.int64),
            **arrays,
        )
        tmp_blob.replace(blob)
        tmp_index.replace(index)
    finally:
        tmp_blob.unlink(missing_ok=True)
        tmp_index.unlink(missing_ok=True)
