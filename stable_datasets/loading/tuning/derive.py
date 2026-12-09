"""``derive``: the storage settings a transform pipeline and a kind of storage call for, as a pure function.

    derive(Compose(RandomCrop((128, 128, 128)), Normalize()), "nvme").storage      # VolumeStorage(chunk=64)
    derive(Compose(RandomCrop((128, 128, 128)), Normalize()), "s3").storage        # VolumeStorage(chunk=128)
    derive(Compose(RandomResizedCrop(224), Flip()), "nvme").storage                # ResizedImageStorage(max_side=320)

The pipeline says what a sample reads: the backward ``Regions`` of its ops (the largest box a draw can name), a crop's
size, a resize target, a ``PatchMask``. The storage says how much a read costs (:class:`StorageProfile`): the rarer
and slower the reads, the larger the unit (chunk, tile, GOP) should be. No data is read and nothing is written.
Rules, per layout, with the number each setting comes from in ``Derived.reasons``:

* ``VolumeStorage.chunk``: half the typical crop edge on NVMe (a crop touches about 3 chunks per axis, not more),
  times the profile's ``unit_scale`` (x2 on NFS, x4 on S3) but never more than the crop edge, in multiples of 16
  between 16 and 256.
* ``TileStorage.tile``: the smallest power of two that holds the crop times ``unit_scale`` (256 for a 224 crop on
  NVMe, 1024 on S3); ``levels``: the pyramid level whose ``mpp`` is closest to the requested one.
* ``VideoStorage.keyint``: the clip stride (at least a quarter of the clip's frames) as a power of two, times
  ``unit_scale``, up to 64; ``codec="jpeg"`` when a ``PatchMask`` decodes sparse blocks.
* ``ResizedImageStorage.max_side``: the largest resize target (a ``RandomResizedCrop`` gets headroom for its
  zoom: ``1 / sqrt(mean scale)``; a shorter-edge ``Resize(int)`` the longer edge it gives the typical shapes) in
  multiples of 16; None when the first spatial op is a crop at native size.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import MISSING, dataclass, field, fields
from typing import Any

import numpy as np

from ...storage.base import Storage
from .profiles import StorageProfile, resolve_profile


MODALITIES = ("image", "tiles", "volume", "video")
DEFAULT_SHAPES = {"image": (375, 500), "tiles": (2048, 2048), "volume": (256, 256, 256), "video": (256, 342)}
_PROBE_SAMPLES = 256
_REGION_PERCENTILE = 90.0


def _round_to(x: float, base: int, lo: int, hi: int) -> int:
    return int(min(max(base * round(x / base), lo), hi))


def _pow2_ceil(x: float) -> int:
    return 1 << max(0, math.ceil(math.log2(max(x, 1))))


@dataclass(frozen=True)
class PipelineFacts:
    """What :func:`derive` read off a pipeline.

    region: the typical region (90th percentile of the backward ``Regions`` extent per spatial axis) a draw reads
    from a record of ``shapes``. crops: sizes of its ``RandomCrop``/``CenterCrop`` ops.
    arrays: how many aligned arrays one crop cuts (an image volume and its mask: 2). sparse: a ``PatchMask`` narrows
    the reads to patches.
    """

    modality: str
    ndim: int
    region: tuple[int, ...]
    crops: tuple[tuple[int, ...], ...] = ()
    resize_side: int | None = None
    zoom_headroom: float = 1.0
    resize_aspect: float = 1.0
    arrays: int = 1
    sparse: bool = False
    shapes: tuple[tuple[int, ...], ...] = field(default=(), repr=False)

    @property
    def edge(self) -> int:
        """The largest edge of the typical region."""
        return int(max(self.region)) if self.region else 0


def _first_spatial_side(node: Any, shapes: np.ndarray) -> tuple[int | None, float, float]:
    """``(side, headroom, aspect)`` the stored image must keep for the first spatial op of ``node``: a resize or random
    resized crop names ``side``; a crop (or nothing spatial) means native resolution, ``(None, 1.0, 1.0)``.

    ``aspect`` is the longer-to-shorter edge ratio of a shorter-edge ``Resize(int)`` over ``shapes`` (1 otherwise): a
    video's ``short_edge`` is ``side``, an image's longest edge is ``side * aspect``."""
    from ...transforms import Compose, MultiView, RandomApply, RandomChoice, RandomResizedCrop, Resize
    from ...transforms.node import Node

    if isinstance(node, RandomResizedCrop):
        side = max(node._out_hw())
        lo, hi = node.scale
        return side, float(min(max(1.0 / math.sqrt(max((lo + hi) / 2, 1e-6)), 1.0), 2.0)), 1.0
    if isinstance(node, Resize):
        if isinstance(node.size, int):
            out = node.out_shape({}, shapes[:, -2:])
            return node.size, 1.0, float(out.max(axis=1).max()) / node.size
        return int(max(node.size)), 1.0, 1.0
    if isinstance(node, Compose):
        for op in node.ops:
            if isinstance(op, Node) and not (getattr(op, "pointwise", False) or type(op).__name__ == "Flip"):
                return _first_spatial_side(op, shapes)
        return None, 1.0, 1.0
    if isinstance(node, (MultiView, RandomApply, RandomChoice)):
        found = [_first_spatial_side(child, shapes) for child in node.children()]
        if not found or any(side is None for side, _, _ in found):
            return None, 1.0, 1.0
        side, headroom, _ = max(found, key=lambda sh: sh[0] * sh[1])
        return side, headroom, max(aspect for _, _, aspect in found)
    return None, 1.0, 1.0


def inspect_pipeline(
    pipeline: Any, modality: str | None = None, *, shapes: Any = None, seed: int = 0
) -> PipelineFacts:
    """The :class:`PipelineFacts` of ``pipeline`` for records of ``shapes`` (default: a typical shape of the modality).

    The region comes from the real backward ``Regions`` of the pipeline: its parameters are drawn for a few hundred
    samples of ``shapes`` and the enclosing box of each draw is measured, the way the planner measures it.
    """
    from ...transforms import CenterCrop, PatchMask, RandomCrop
    from ...transforms.node import coerce_op, walk
    from ..plan import _chain_draw, _chain_regions

    node = coerce_op(pipeline.transform if hasattr(pipeline, "transform") else pipeline)
    nodes = list(walk(node))
    crops = tuple(tuple(int(s) for s in n._size(n.ndim)) for n in nodes if isinstance(n, (RandomCrop, CenterCrop)))
    sparse = any(isinstance(n, PatchMask) and n.overwrites for n in nodes)
    modality = modality or ("volume" if any(len(c) == 3 for c in crops) else "image")
    if modality not in MODALITIES:
        raise ValueError(f"modality must be one of {MODALITIES}, got {modality!r}")
    ndim = max((len(c) for c in crops), default=3 if modality == "volume" else 2)
    base = np.asarray(DEFAULT_SHAPES[modality] if shapes is None else shapes, np.int64)
    base = base.reshape(1, -1) if base.ndim == 1 else base
    if base.shape[1] != ndim:
        raise ValueError(
            f"{modality} records have {ndim} spatial axes, shapes {tuple(base.shape)} have {base.shape[1]}"
        )
    rng = np.random.default_rng(seed)
    drawn = base[rng.integers(0, len(base), _PROBE_SAMPLES)]
    params = _chain_draw(node, rng, drawn)
    boxes = _chain_regions(node, params, drawn).bounding_boxes(drawn)
    extent = boxes[:, ndim:] - boxes[:, :ndim]
    side, headroom, aspect = _first_spatial_side(node, base)
    sources = {s for n in nodes if isinstance(n, (RandomCrop, CenterCrop)) for s in getattr(n, "sources", ())}
    return PipelineFacts(
        modality=modality,
        ndim=ndim,
        region=tuple(int(math.ceil(v)) for v in np.percentile(extent, _REGION_PERCENTILE, axis=0)),
        crops=crops,
        resize_side=side,
        zoom_headroom=headroom,
        resize_aspect=aspect,
        arrays=max(len(sources), 1),
        sparse=sparse,
        shapes=tuple(tuple(int(v) for v in row) for row in base),
    )


@dataclass(frozen=True)
class Derived:
    """The layout :func:`derive` chose: a ``Storage`` to pass as ``load_dataset(..., storage=derived.storage)`` (for
    images, a lossy ``ResizedImageStorage``: ``ds.materialize(storage=derived.storage)``), the ``reasons`` for each setting, and the :class:`PipelineFacts` and :class:`StorageProfile` it came from."""

    storage: Storage
    profile: StorageProfile
    facts: PipelineFacts
    reasons: dict[str, str] = field(default_factory=dict)

    @property
    def layout(self) -> str:
        return self.storage.layout

    @property
    def settings(self) -> dict[str, Any]:
        """The layout's settings that are not None, as plain JSON values."""
        return {
            f.name: _plain(getattr(self.storage, f.name))
            for f in fields(self.storage)
            if getattr(self.storage, f.name) is not None
        }

    @property
    def cache_key(self) -> str:
        """A stable 12-hex digest of the layout and its settings. The settings also enter the cache directory name
        through the features' fingerprint (``VolumeStorage``, ``TileStorage``, ``VideoStorage``) or the ``materialize``
        spec's digest (``ResizedImageStorage``), so variants with different settings never share a store."""
        return layout_key(self.storage)

    def __str__(self) -> str:
        lines = [f"{brief(self.storage)}  [{self.profile.name}, key {self.cache_key}]"]
        lines += [f"  {name}: {why}" for name, why in self.reasons.items()]
        return "\n".join(lines)


def brief(storage: Storage) -> str:
    """``VolumeStorage(chunk=64)``: the class and the settings that differ from its defaults."""
    from .simulator import KNOBS

    shown = [
        f"{f.name}={getattr(storage, f.name)!r}"
        for f in fields(storage)
        if f.name == KNOBS.get(storage.layout) or (f.default is not MISSING and getattr(storage, f.name) != f.default)
    ]
    return f"{type(storage).__name__}({', '.join(shown)})"


def _plain(value: Any) -> Any:
    return list(value) if isinstance(value, tuple) else value


def layout_key(storage: Storage) -> str:
    """A stable 12-hex digest of ``storage``'s layout name and settings."""
    settings = {f.name: _plain(getattr(storage, f.name)) for f in fields(storage)}
    blob = json.dumps({"layout": storage.layout, **settings}, sort_keys=True, default=str)
    return hashlib.sha1(blob.encode()).hexdigest()[:12]


def _volume(facts: PipelineFacts, profile: StorageProfile, **_) -> tuple[Storage, dict]:
    from ...storage import VolumeStorage

    if facts.crops or any(r < s for r, s in zip(facts.region, facts.shapes[0])):
        axes = [
            min(_round_to(r / 2 * profile.unit_scale, 16, 16, 256), _round_to(r, 16, 16, 256)) for r in facts.region
        ]
        chunk = axes[0] if len(set(axes)) == 1 else tuple(axes)
        why = (
            f"half the typical region {facts.region} x unit scale {profile.unit_scale:g}, "
            "multiples of 16, at most the region itself"
        )
    else:
        chunk = _round_to(128 * profile.unit_scale, 16, 16, 256)
        why = f"no crop: whole volumes are read, so 128 x unit scale {profile.unit_scale:g}"
    return VolumeStorage(chunk=chunk), {"chunk": why}


def _tiles(
    facts: PipelineFacts, profile: StorageProfile, *, mpp=None, slide_mpp=0.25, downsamples=(1, 2, 4, 8, 16, 32), **_
) -> tuple[Storage, dict]:
    from ...storage import TileStorage

    tile = min(_pow2_ceil(max(facts.edge, 128) * profile.unit_scale), 2048)
    reasons = {
        "tile": f"smallest power of two holding the typical region {facts.region} x unit scale {profile.unit_scale:g}"
    }
    levels = None
    if mpp is not None:
        mpps = [slide_mpp * d for d in downsamples]
        level = int(np.argmin([abs(math.log(m / mpp)) for m in mpps]))
        levels = (level,)
        reasons["levels"] = f"mpp {mpp:g} -> level {level} (mpp {mpps[level]:g}, slide base {slide_mpp:g})"
    return TileStorage(tile=int(tile), levels=levels), reasons


def _video(facts: PipelineFacts, profile: StorageProfile, *, frames=16, stride=1, **_) -> tuple[Storage, dict]:
    from ...storage import VideoStorage

    keyint = min(_pow2_ceil(max(stride, math.ceil(frames / 4)) * profile.unit_scale), 64)
    reasons = {
        "keyint": f"clip of {frames} frames, stride {stride}: max(stride, frames / 4) x unit scale {profile.unit_scale:g}"
    }
    if facts.sparse:
        reasons["codec"] = "a PatchMask reads sparse blocks: restart-JPEG frames decode only those"
        return VideoStorage(codec="jpeg", short_edge=_short_edge(facts)), reasons
    short = _short_edge(facts)
    if short is not None:
        reasons["short_edge"] = f"resize target {facts.resize_side} x zoom headroom {facts.zoom_headroom:.2f}"
    return VideoStorage(codec="h264", keyint=int(keyint), short_edge=short), reasons


def _short_edge(facts: PipelineFacts, *, longest: bool = False) -> int | None:
    if facts.resize_side is None:
        return None
    side = facts.resize_side * facts.zoom_headroom * (facts.resize_aspect if longest else 1.0)
    return int(math.ceil(side / 16 - 1e-9) * 16)


def _image(facts: PipelineFacts, profile: StorageProfile, **_) -> tuple[Storage, dict]:
    from ...storage import ResizedImageStorage

    side = _short_edge(facts, longest=True)
    why = (
        "the first spatial op is a crop at native size: images keep their pixels"
        if side is None
        else f"resize target {facts.resize_side} x zoom headroom {facts.zoom_headroom:.2f}"
        + (f" x aspect {facts.resize_aspect:.2f}" if facts.resize_aspect != 1.0 else "")
        + ", multiples of 16"
    )
    return ResizedImageStorage(max_side=side, restart_interval=1), {
        "max_side": why,
        "restart_interval": "1: the planner decodes any MCU on its own only when every MCU has a restart marker",
    }


_RULES = {"volume": _volume, "tiles": _tiles, "video": _video, "image": _image}


def infer_modality(pipeline: Any, *, frames=None, mpp=None) -> str:
    """``"video"`` for clips (``frames``), ``"tiles"`` for a slide ``mpp``, ``"volume"`` for a 3D crop, else ``"image"``."""
    if frames is not None:
        return "video"
    if mpp is not None:
        return "tiles"
    return inspect_pipeline(pipeline).modality


def derive(
    pipeline: Any,
    storage: str | StorageProfile = "auto",
    *,
    path=None,
    modality: str | None = None,
    shapes: Any = None,
    frames: int | None = None,
    stride: int = 1,
    mpp: float | None = None,
    slide_mpp: float = 0.25,
    downsamples: tuple[int, ...] = (1, 2, 4, 8, 16, 32),
    seed: int = 0,
) -> Derived:
    """The storage layout ``pipeline`` wants on ``storage`` (``"auto"``, ``"nvme"``, ``"nfs"``, ``"s3"`` or a
    :class:`StorageProfile`; ``"auto"`` looks at ``path``), without reading any data.

    ``modality`` (``"image"``, ``"tiles"``, ``"volume"``, ``"video"``) is inferred from ``frames`` (clips of that many
    frames ``stride`` apart), ``mpp`` (tiles of that microns per pixel, from slides whose finest level is
    ``slide_mpp`` and whose levels are ``downsamples`` coarser) or a 3D crop. ``shapes``: the shape of a typical
    record, or an ``(n, ndim)`` array of them (default: a typical one per modality).
    """
    profile = resolve_profile(storage, path)
    modality = modality or infer_modality(pipeline, frames=frames, mpp=mpp)
    facts = inspect_pipeline(pipeline, modality, shapes=shapes, seed=seed)
    chosen, reasons = _RULES[modality](
        facts, profile, mpp=mpp, slide_mpp=slide_mpp, downsamples=downsamples, frames=frames or 16, stride=stride
    )
    return Derived(storage=chosen, profile=profile, facts=facts, reasons=reasons)
