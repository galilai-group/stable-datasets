"""Loader-driven materialization: the layout a loader's pipeline wants, written once, on request.

    loader = ds.loader(256, transforms=Compose(RandomResizedCrop(224), Flip()), workers=8)
    loader = loader.materialize("separate")        # a new store next to ds; ds is untouched; repeat calls are instant
    loader = loader.materialize("in_place")        # ds's own store is replaced (and ds now reads the new one)
    loader = ds.loader(256, transforms=..., materialize="separate")      # the same, in one call

``mode`` is never defaulted: ``"separate"`` writes another store (``ds.materialize``: provenance and cache lookup, so a
second call is a no-op) and ``"in_place"`` replaces the store ``ds`` reads. Nothing is written unless one of them is
asked for. The layout comes from :func:`infer_storage`, which reads the loader's pipeline and the dataset:

- image: ``ResizedImageStorage()``, restart-coded JPEG that never downscales; a no-op when the images already are.
- video: ``VideoStorage(codec, short_edge)``, ``"jpeg"`` when a ``PatchMask`` or a clip ``stride > 1`` needs frames
  decoded alone, else ``"h264"``, ``short_edge`` from a leading ``Resize``; a no-op when the store's codec can serve the
  pipeline and its short edge is not below the one needed.
- volume: ``VolumeStorage(chunk)``, a chunk about half of a 3D crop and, under a 3D ``PatchMask``, aligned to its
  cubelets; a no-op when every volume already has it.
- anything else (audio, series, text): none, no layout makes them faster.

``overrides`` change only the fields they name on the inferred layout; ``storage=`` replaces it. A dataset that was never
built is written in one pass from the download (no raw copy); under several ranks rank 0 writes and the others wait
(``torch.distributed.barrier()`` when a process group exists, else the store's file lock) and then open the result.
"""

from __future__ import annotations

import dataclasses
import os
import warnings
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from loguru import logger as logging

from ..storage.base import Storage


MODES = ("separate", "in_place")


@dataclass(frozen=True)
class LoaderPlan:
    """What ``ds.loader(batch_size, **kwargs)`` will build: enough to infer a layout from, and to build the loader again
    over another dataset."""

    dataset: Any
    batch_size: int
    kwargs: dict = field(default_factory=dict)

    @property
    def transforms(self):
        return self.kwargs.get("transforms", self.dataset._transform)

    def build(self):
        """The loader over :attr:`dataset`."""
        return self.dataset.loader(self.batch_size, **self.kwargs)

    def materialize(self, mode: str, *, into=None, storage: Storage | None = None, **overrides) -> LoaderPlan:
        """This plan over the dataset materialized in ``mode`` (see the module docstring); ``self`` when nothing needs to
        be written."""
        check_mode(mode)
        if into is not None and mode != "separate":
            raise ValueError(
                'into= is where a separate dataset is written: it cannot be combined with mode="in_place" '
                "(which replaces the store of the dataset itself)"
            )
        if storage is not None and overrides:
            raise TypeError("pass storage= (a whole layout) or overrides (fields of the inferred one), not both")

        def work() -> LoaderPlan:
            moved = mode == "in_place" and _refresh(self.dataset)
            found = recommend(self, storage=storage, overrides=overrides)
            if found.storage is None:
                logging.info(f"materialize({mode!r}): nothing to do ({found.reason})")
                return dataclasses.replace(self) if moved else self
            if found.lossy:
                warnings.warn(found.reason, _warning(), stacklevel=4)
            return dataclasses.replace(self, dataset=_write(self.dataset, found.storage, mode, into))

        return _coordinated(self, work)


class DeferredLoader:
    """The loader of a dataset whose store is not on disk yet. Building the real loader would build the store, so this
    waits: ``materialize(...)`` writes the layout straight from the download, and anything else (iterating, ``explain()``,
    ``len``, ...) builds the canonical store and the real loader and hands over to it."""

    def __init__(self, plan: LoaderPlan):
        self._plan = plan
        self._loader = None

    def _real(self):
        if self._loader is None:
            self._plan.dataset.download()
            self._loader = self._plan.build()
        return self._loader

    def materialize(self, mode, *, into=None, storage=None, **overrides):
        """See :meth:`PlanLoader.materialize`; here the dataset is written in one pass from the download."""
        if self._loader is not None:
            return self._loader.materialize(mode, into=into, storage=storage, **overrides)
        made = self._plan.materialize(mode, into=into, storage=storage, **overrides)
        return self if made is self._plan else made.build()

    def __getattr__(self, name: str):
        if name in ("_plan", "_loader"):
            raise AttributeError(name)
        return getattr(self._real(), name)

    def __iter__(self):
        return iter(self._real())

    def __len__(self) -> int:
        return len(self._real())

    def __enter__(self):
        return self._real().__enter__()

    def __exit__(self, *exc) -> None:
        self._real().__exit__(*exc)


@dataclass(frozen=True)
class Recommendation:
    """What :func:`infer_storage` found: ``storage`` is None when nothing needs writing (``reason`` says why);
    ``lossy`` marks a layout that re-encodes pixels (``reason`` then says what is lost)."""

    storage: Storage | None
    reason: str
    lossy: bool = False


def check_mode(mode) -> None:
    if mode not in MODES:
        raise ValueError(
            f"materialize needs a mode, 'separate' (write another dataset) or 'in_place' (replace this dataset's "
            f"store), got {mode!r}"
        )


def check_flag(materialize) -> None:
    """``ds.loader(materialize=...)``: False (the default), ``"separate"`` or ``"in_place"``; a bool or ``"auto"`` hides
    which of the two would happen, so it is refused."""
    if materialize is False or materialize in MODES:
        return
    raise ValueError(
        f"materialize={materialize!r} does not say whether the dataset is replaced or a new one is written: pass "
        "materialize='separate' (a separate dataset; ds is untouched) or materialize='in_place' (ds's own store is "
        "replaced), or leave it False. For a destination, a layout or overrides use "
        "ds.loader(...).materialize(mode, into=..., storage=..., **overrides)"
    )


def _warning():
    from .materialize import MaterializeWarning

    return MaterializeWarning


# -- inference ------------------------------------------------------------------------------------------------------


def plan_of(source) -> LoaderPlan:
    """The :class:`LoaderPlan` of a loader built by ``ds.loader(...)``, or a plan itself."""
    if isinstance(source, LoaderPlan):
        return source
    plan = getattr(source, "_plan", None)
    if plan is None:
        raise TypeError(
            "materialize and infer_storage need a loader built by ds.loader(...) (or a LoaderPlan); "
            f"got {type(source).__name__}"
        )
    return plan


def infer_storage(source, **overrides) -> Storage | None:
    """The layout that serves ``source``'s pipeline best (a loader from ``ds.loader(...)``, or its
    :class:`LoaderPlan`), with ``overrides`` replacing the fields they name; None when the dataset already has it or
    no layout would help. Nothing is read beyond a few rows, nothing is written."""
    return recommend(plan_of(source), overrides=overrides).storage


def hint(source) -> str | None:
    """The one-line tip ``explain()`` prints when materializing would speed the loader up, else None."""
    try:
        found = recommend(plan_of(source))
    except Exception:
        return None
    if found.storage is None:
        return None
    return (
        'tip: call loader.materialize("separate") or loader.materialize("in_place") to store '
        f"{found.reason} ({found.storage!r})"
    )


def recommend(plan: LoaderPlan, *, storage: Storage | None = None, overrides: dict | None = None) -> Recommendation:
    ds = plan.dataset
    features = ds.features
    modality = _modality(features)
    if modality is None:
        if storage is not None:
            return Recommendation(storage, "the layout asked for")
        if overrides:
            raise ValueError(
                f"no column of this dataset has a layout to override ({overrides}); columns: {list(features)}"
            )
        return Recommendation(None, "no image, video or volume column: no layout makes this dataset faster")
    wanted = {"image": _image, "video": _video, "volume": _volume}[modality](plan)
    if storage is None:
        base = wanted.storage
        if overrides:
            base = base or _default(modality, ds)
            try:
                base = dataclasses.replace(base, **overrides)
            except TypeError as error:
                fields = [f.name for f in dataclasses.fields(base)]
                raise ValueError(
                    f"unknown override {sorted(overrides)} for {type(base).__name__}: {fields}"
                ) from error
        storage = base
    if storage is None:
        return wanted
    if _holds(ds, storage):
        return Recommendation(None, "the store already has this layout")
    return Recommendation(storage, wanted.reason, wanted.lossy if wanted.storage == storage else False)


def _modality(features) -> str | None:
    from .features.image import Image
    from .features.video import Video
    from .features.volume import Volume

    for kind, name in ((Video, "video"), (Volume, "volume"), (Image, "image")):
        if any(isinstance(f, kind) for f in features.values()):
            return name
    return None


def _default(modality: str, ds) -> Storage:
    from ..storage.resized import ResizedImageStorage
    from ..storage.video import VideoStorage
    from ..storage.volume import VolumeStorage

    return {"image": ResizedImageStorage, "video": VideoStorage, "volume": VolumeStorage}[modality]()


def _nodes(chain) -> list:
    from ..transforms.node import Node, node_of, walk

    root = node_of(chain)
    return list(walk(root)) if isinstance(root, Node) else []


def _image(plan: LoaderPlan) -> Recommendation:
    from ..storage.resized import ResizedImageStorage

    ds = plan.dataset
    columns = plan.kwargs.get("columns")
    images = _columns(ds.features, "Image")
    if columns is not None and not set(columns) & set(images):
        return Recommendation(None, "the loader reads no image column")
    layout = ResizedImageStorage()
    why = "images as restart-coded JPEG (decoded by the fast path, partial decodes of crops; no pixel is changed)"
    if _is_lazy_unbuilt(ds):
        return Recommendation(layout, why)
    if type(ds.storage) is ResizedImageStorage and ds.storage.restart_interval == 1:
        return Recommendation(None, "the images are already restart-coded JPEG")
    if type(ds.storage).__name__ not in ("RowStorage", "ResizedImageStorage"):
        return Recommendation(None, f"{type(ds.storage).__name__} has its own image reader")
    other = _non_jpeg(ds, images)
    if other:
        return Recommendation(
            layout,
            f"{other} of the sampled images are not baseline JPEG, so they are re-encoded as JPEG (quality 90: lossy)",
            lossy=True,
        )
    return Recommendation(layout, why)


def _video(plan: LoaderPlan) -> Recommendation:
    from ..storage.video import VideoStorage
    from ..transforms import PatchMask, RandomCrop, RandomResizedCrop, Resize
    from ..transforms.ops.spatial import CenterCrop

    ds = plan.dataset
    windows = plan.kwargs.get("windows")
    stride = windows.stride if windows is not None else plan.kwargs.get("stride", 1)
    nodes = _nodes(plan.transforms)
    sparse = any(isinstance(n, PatchMask) and n.overwrites for n in nodes)
    codec = "jpeg" if sparse or stride > 1 else "h264"
    short_edge = None
    first = next((n for n in nodes if isinstance(n, Resize | RandomResizedCrop | RandomCrop | CenterCrop)), None)
    if isinstance(first, Resize):
        size = (first.size,) if isinstance(first.size, int) else first.size
        short_edge = int(min(size))
    layout = VideoStorage(codec=codec, short_edge=short_edge)
    needs = "a PatchMask decodes only the blocks it keeps" if sparse else f"clips at stride {stride} need any frame"
    why = (
        f"videos as {codec}" + ("" if short_edge is None else f" at a {short_edge}px short edge")
        + (f" ({needs})" if codec == "jpeg" else " (dense fixed-stride clips)")
    )  # fmt: skip
    current = VideoStorage.from_features(ds.features)
    if current is not None:
        if codec == "jpeg" and current.codec != "jpeg":
            raise ValueError(
                f"the dataset is stored as {current.codec} video, which cannot serve this pipeline ({needs}); a video "
                "store cannot be re-written: load the dataset again with storage=VideoStorage(codec='jpeg')"
            )
        if short_edge is None or current.short_edge is None or current.short_edge >= short_edge:
            return Recommendation(None, "the video store already serves this pipeline")
    return Recommendation(layout, why, lossy=False)


def _volume(plan: LoaderPlan) -> Recommendation:
    from ..loading import Foreground
    from ..storage.volume import VolumeStorage, _crop_size
    from ..transforms import PatchMask

    sampler = plan.kwargs.get("sampler")
    crop = _crop_size(plan.transforms)
    if crop is None and isinstance(sampler, Foreground) and sampler.size is not None:
        crop = tuple(int(s) for s in sampler.size)
    mask = next(
        (n for n in _nodes(plan.transforms) if isinstance(n, PatchMask) and n.ndim == 3 and n.overwrites), None
    )
    patch = None if mask is None else tuple(int(p) for p in mask._patch_shape())
    if crop is None and patch is None:
        return Recommendation(None, "no 3D crop: whole volumes are read, whatever their chunks")
    if crop is not None:
        chunk = tuple(max(8, 1 << (max(int(c) // 2, 1).bit_length() - 1)) for c in crop)
        why = f"volumes in {chunk} chunks (a {tuple(crop)} crop then reads at most a few of them)"
    else:
        chunk = tuple(min(max(p, -(-8 // p) * p), 64) for p in patch)
        why = f"volumes in {{chunk}} chunks (a PatchMask of {patch} cubelets then reads only the chunks it keeps)"
    if patch is not None:
        chunk = tuple(_align_chunk(c, p) for c, p in zip(chunk, patch))
        if crop is not None:
            why += f", aligned to the {patch} cubelets of the PatchMask"
    return Recommendation(VolumeStorage(chunk=chunk), why.replace("{chunk}", str(chunk)))


def _align_chunk(chunk: int, patch: int) -> int:
    """``chunk`` moved to a size whose chunk grid and the patch grid share every boundary (one divides the other), so a
    kept patch touches whole chunks only; a patch with no divisor of at least 8 is given a chunk of its own size."""
    if chunk % patch == 0 or patch % chunk == 0:
        return chunk
    if chunk > patch:
        return chunk // patch * patch
    fit = next((d for d in range(chunk, 0, -1) if patch % d == 0), 1)
    return fit if fit >= 8 else patch


def _columns(features, kind: str) -> list[str]:
    return [name for name, f in features.items() if type(f).__name__ == kind]


def _is_lazy_unbuilt(ds) -> bool:
    return getattr(ds, "_binding", None) is not None and not ds.is_built


def _non_jpeg(ds, columns, sample: int = 8) -> int:
    """How many of the first rows' images in ``columns`` are not baseline JPEG."""
    import numpy as np

    from ..codecs.jpeg_header import jpeg_header

    n = min(sample, len(ds))
    if n == 0:
        return 0
    rows = ds._backend.take(np.arange(n) if ds._indices is None else ds._indices[:n])
    count = 0
    for name in columns:
        for value in rows[name]:
            header = jpeg_header(value) if isinstance(value, bytes | bytearray | memoryview) else None
            count += header is None or not header.plain_rgb
    return count


def _holds(ds, storage: Storage) -> bool:
    """Whether ``ds``'s store already has what ``storage`` asks for (compared on the options ``storage`` sets)."""
    if _is_lazy_unbuilt(ds):
        return _declared(ds, storage)
    try:
        wanted = storage.spec(ds.features)
    except (AttributeError, NotImplementedError):
        return False
    have = _current_spec(ds, storage)
    return have is not None and all(
        _norm(have.get(name, {}).get(k)) == _norm(v) for name, opts in wanted.items() for k, v in opts.items()
    )


def _declared(ds, storage: Storage) -> bool:
    """A dataset that is not built yet holds what its declared features say (volumes: their chunk and compression)."""
    from ..storage.volume import VolumeStorage

    if not isinstance(storage, VolumeStorage):
        return False
    have = {name: _feature_options(ds.features[name]) for name in storage.spec(ds.features)}
    return all(
        _norm(have[name].get(k)) == _norm(v)
        for name, opts in storage.spec(ds.features).items()
        for k, v in opts.items()
    )


def _feature_options(f) -> dict:
    return {k: getattr(f, k, None) for k in ("chunk", "compression", "level", "spacing", "dtype")}


def _current_spec(ds, storage: Storage) -> dict | None:
    from ..storage.resized import ResizedImageStorage
    from ..storage.video import VideoStorage
    from ..storage.volume import VolumeStorage

    if isinstance(storage, ResizedImageStorage):
        return ds.storage.spec(ds.features) if type(ds.storage) is ResizedImageStorage else None
    if isinstance(storage, VideoStorage):
        current = VideoStorage.from_features(ds.features)
        return None if current is None else current.spec(ds.features)
    if isinstance(storage, VolumeStorage):
        return {name: _feature_options(ds.features[name]) for name in storage.spec(ds.features)}
    return None


def _norm(value):
    if isinstance(value, list | tuple):
        return tuple(_norm(v) for v in value)
    return value


# -- writing --------------------------------------------------------------------------------------------------------


def _write(ds, storage: Storage, mode: str, into) -> Any:
    """``ds`` (``mode="in_place"``, now reading the new store) or a new dataset (``"separate"``) holding ``storage``."""
    if mode == "separate":
        return _separate(ds, storage, into)
    return _in_place(ds, storage)


def _separate(ds, storage: Storage, into):
    recipe, split = _recipe_of(ds)
    if recipe is not None:
        logging.info("materialize('separate'): converting straight from the download, no raw copy is written")
        made = recipe.materialize(split, storage.spec(ds.features), path=None if into is None else Path(into))
    else:
        made = ds.materialize(into, storage=storage)
    return made._derive(
        _transform=ds._transform,
        _format_type=ds._format_type,
        _decode_images=ds._decode_images,
        _video_decode_config=ds._video_decode_config,
    )


def _recipe_of(ds):
    """``(recipe, split)`` of a dataset whose canonical store is not on disk, else ``(None, None)``."""
    binding = getattr(ds, "_binding", None)
    if binding is None or "_backend" in ds.__dict__ or binding.built:
        return None, None
    return binding.recipe, binding.split


def _refresh(ds) -> bool:
    """Reopen a store another rank replaced in place since this dataset opened it; whether it was reopened."""
    from .materialize import open_store, read_provenance, store_features

    if getattr(ds, "_binding", None) is not None and "_backend" not in ds.__dict__:
        return False
    cache = None if ds._cache_dir is None else Path(ds._cache_dir)
    doc = None if cache is None or not (cache / "_metadata.json").exists() else read_provenance(cache)
    if doc is None or not doc.get("in_place") or ds._indices is not None:
        return False
    import lance

    pinned = getattr(ds._backend, "_version", None)
    if pinned is None or lance.dataset(str(cache)).version == pinned:
        return False
    ds._adopt(open_store(cache, store_features(ds.features, doc), ds.info))
    return True


def _in_place(ds, storage: Storage):
    from .cache import _writer_lock
    from .materialize import (
        MATERIALIZE_FILE,
        _publish,
        _spec_json,
        materialize_dataset,
        open_store,
        read_provenance,
        resolve_spec,
        store_features,
    )

    recipe, split = _recipe_of(ds)
    spec = storage.spec(ds.features)
    if recipe is not None:
        local = recipe.local_dir(split)
        if local is None:
            raise ValueError('mode="in_place" needs a store on local disk: this one is remote; use mode="separate"')
        logging.info(f"materialize('in_place'): building {local} directly in the new layout (no raw copy)")
        ds._adopt(recipe.materialize(split, spec, path=local, in_place=True))
        return ds
    if ds._indices is not None:
        raise ValueError('mode="in_place" replaces the whole store, not a selection of its rows: use mode="separate"')
    cache = None if ds._cache_dir is None else Path(ds._cache_dir)
    if cache is None or not (cache / "_metadata.json").exists():
        raise ValueError('mode="in_place" needs a dataset read from a store on local disk: use mode="separate"')

    def finished() -> bool:
        doc = read_provenance(cache)
        if doc is None or doc["spec"] != _spec_json(resolve_spec(ds.features, spec)):
            return False
        ds._adopt(open_store(cache, store_features(ds.features, doc), ds.info))
        return True

    with _writer_lock(cache):
        if finished():
            return ds
    if _lossless_restart(ds, storage):
        logging.info(f"materialize('in_place'): re-coding the JPEGs of {cache} fragment by fragment (lossless)")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", _warning())
            ds._adopt(ds.reencode(spec))
        return ds
    with _writer_lock(cache):
        if finished():
            return ds
        staged = cache.with_name(cache.name + ".inplace")
        logging.info(
            f"materialize('in_place'): converting {cache} into {staged}, then swapping it in "
            f"(the old store is deleted once the new one is complete)"
        )
        new = materialize_dataset(ds, staged, spec, overwrite=True, in_place=True)
        _publish(staged, cache)
        Path(f"{staged}.lock").unlink(missing_ok=True)
        assert (cache / MATERIALIZE_FILE).exists()
        ds._adopt(open_store(cache, new.features, ds.info))
    return ds


def _lossless_restart(ds, storage: Storage) -> bool:
    """Whether ``ds.reencode`` can do it: JPEGs re-coded with restart markers, no resize and no quality change, in a
    row store whose schema stays."""
    from ..storage.resized import ResizedImageStorage
    from ..storage.rows import RowStorage

    return (
        isinstance(storage, ResizedImageStorage)
        and storage.max_side is None
        and storage.max_size is None
        and storage.quality is None
        and type(ds.storage) in (RowStorage, ResizedImageStorage)
        and _non_jpeg(ds, _columns(ds.features, "Image")) == 0
    )


# -- ranks ----------------------------------------------------------------------------------------------------------


def rank_world(kwargs: dict | None = None) -> tuple[int, int, Callable[[], None] | None]:
    """``(rank, world_size, barrier)`` of this process: the loader's ``rank`` / ``world_size`` when given, else the
    initialized ``torch.distributed`` group, else the ``RANK`` / ``WORLD_SIZE`` of the launcher; ``barrier`` is None when
    no process group exists (the store's file lock then serializes the ranks)."""
    kwargs = kwargs or {}
    barrier = None
    rank, world = None, None
    try:
        import torch.distributed as dist

        if dist.is_available() and dist.is_initialized():
            rank, world, barrier = dist.get_rank(), dist.get_world_size(), dist.barrier
    except ImportError:
        pass
    if rank is None:
        rank, world = int(os.environ.get("RANK", 0)), int(os.environ.get("WORLD_SIZE", 1))
    rank = kwargs.get("rank") if kwargs.get("rank") is not None else rank
    world = kwargs.get("world_size") if kwargs.get("world_size") is not None else world
    return int(rank), int(world), barrier


def _coordinated(plan: LoaderPlan, work: Callable[[], Any]):
    """``work()`` once per job: with several ranks, rank 0 runs it and the others wait for it (a barrier, or the file lock
    ``work`` takes) and then run it again, which finds the finished store and only opens it."""
    rank, world, barrier = rank_world(plan.kwargs)
    if world <= 1 or barrier is None:
        return work()
    if rank == 0:
        try:
            return work()
        finally:
            barrier()
    barrier()
    return work()
