"""The planner cost-model simulator: what a pipeline costs on a layout and a kind of storage, without reading a byte.

    wl = Workload("volume", chain, shapes=[(256, 256, 256)] * 32, num_records=500, batch_size=8)
    scores = simulate(wl, candidates(derived.storage, derived.facts.edge), profile)      # best layout first

For each candidate layout it writes the *metadata* of a store (each record's unit sizes: MCU segments, chunks, frames,
from a :class:`SizeModel`) and runs the real :class:`~stable_datasets.loading.Planner` over it: the same sampler,
parameter draws, backward ``Regions``, codec ``cover`` and range coalescing the loader runs. No payload byte exists.
A batch's plan then costs ``bytes / bandwidth + reads * latency + work * decode_cost`` (:class:`StorageProfile`), and
the plans of one epoch give the figures a deployment is sized by: ``min_cache_bytes`` (every unit the pipeline can
read, what a local cache must hold for later epochs to read nothing remote), ``ttfb_s`` (time to the first batch) and
``network_bytes_per_epoch``. Every read pays ``latency`` one after another: a loader keeping many reads in flight
hides some of it, which ``profile.replace(latency=latency / in_flight)`` models.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np

from ..codecs.chunks import chunk_boxes
from ..loading import ClipWindows, Planner
from ..storage.base import Storage
from .profiles import StorageProfile


# Decode work in "MCU equivalents": the work of decoding one 16 x 16 JPEG MCU, what StorageProfile.decode_cost prices.
SAMPLE_WORK = 40.0  # per sample: header parse, python dispatch, assembling the output
CHUNK_WORK = 8.0  # per volume chunk: a decompress call and a copy into the crop
VOXEL_WORK = 0.0013  # per decompressed voxel (zstd and the copy into the crop: ~2 ns, against ~1.5 us of a JPEG MCU)
PIXEL_WORK = 0.7 / 256  # per pixel of a decoded H.264 frame, in MCUs (a 256-pixel MCU is 1)
DEFAULT_COHORT = 64  # records whose metadata is synthesized: the planner runs over these, results scale to the dataset


@dataclass(frozen=True)
class SizeModel:
    """How large a layout's units are when no store exists to measure: bytes per pixel of restart JPEG (``jpeg_bpp``,
    ``tile_bpp``), compressed over raw bytes of volume chunks (``volume_ratio``; ``mask_ratio`` for aligned label
    volumes), ``itemsize`` bytes of a voxel, and bytes per pixel of H.264 P and I frames. Measured on a few real
    records, they make the byte figures exact; the defaults are typical."""

    jpeg_bpp: float = 0.5
    tile_bpp: float = 0.9
    volume_ratio: float = 0.5
    mask_ratio: float = 0.05
    itemsize: int = 2
    h264_p_bpp: float = 0.04
    h264_i_bpp: float = 0.3
    header_bytes: int = 620
    mp4_header_bytes: int = 4096


@dataclass(frozen=True)
class Workload:
    """What to simulate: ``chain`` (a pipeline whose ``source`` names are resolved) reading ``shapes`` (one row per
    cohort record: ``(H, W)`` of images, ``(H, W)`` of tiles, ``(D, H, W)`` of volumes, ``(T, H, W)`` of videos)
    standing for a dataset of ``num_records``, ``batch_size`` samples per batch, ``epoch_samples`` per epoch."""

    modality: str
    chain: Any
    shapes: np.ndarray
    num_records: int
    batch_size: int = 32
    epoch_samples: int | None = None
    arrays: int = 1
    frames: int = 16
    stride: int = 1
    sizes: SizeModel = field(default_factory=SizeModel)
    batches: int = 4
    seed: int = 0
    slides: np.ndarray | None = None

    def records_of(self, storage: Storage) -> float:
        """The records of the dataset in ``storage``: ``num_records``, or for tiles the tiles of ``slides`` (the
        slides' ``(H, W)`` at the stored level), which a smaller tile makes more of."""
        if self.modality == "tiles" and self.slides is not None:
            tile = storage.tile
            return float(np.sum(-(-self.slides[:, 0] // tile) * -(-self.slides[:, 1] // tile)))
        return float(self.num_records)

    def epoch_of(self, storage: Storage) -> int:
        return int(self.epoch_samples or self.records_of(storage))


@dataclass(frozen=True)
class Score:
    """One candidate layout's predicted cost. ``seconds_per_batch`` = ``io_s + latency_s + decode_s``; the rest are
    per epoch (``epoch_s``), to the first batch (``ttfb_s``) and of the whole store."""

    storage: Storage
    label: str
    seconds_per_batch: float
    io_s: float
    latency_s: float
    decode_s: float
    bytes_per_batch: float
    reads_per_batch: float
    work_per_batch: float
    epoch_s: float
    ttfb_s: float
    network_bytes_per_epoch: float
    min_cache_bytes: float
    stored_bytes: float

    batch_size: int = 1

    @property
    def samples_per_second(self) -> float:
        return 0.0 if self.seconds_per_batch == 0 else self.batch_size / self.seconds_per_batch


# -- synthetic metadata -----------------------------------------------------------------------------------------------


def _records(files, meta, sizes, header, pad=0, spread=1.0):
    """:class:`Records` of a store with ``sizes`` (a list of per-record unit-size arrays) and per-record ``header`` bytes.
    ``spread``: how many records of the dataset each cohort record stands for, so the cohort's records lie that many
    records apart in the file (reads of two records coalesce only when they are really that close)."""
    from ..loading import Records

    n = len(sizes)
    lengths = np.array([len(s) for s in sizes], np.int64)
    body = np.array([int(s.sum()) + pad * len(s) for s in sizes], np.int64)
    total = header + body
    pos = (np.concatenate(([0], np.cumsum(total)[:-1])) * spread).astype(np.int64)
    ragged = np.concatenate(sizes).astype(np.int64) if n else np.zeros(0, np.int64)
    return Records(
        files, np.zeros(n, np.int64), pos, meta, ragged, np.concatenate(([0], np.cumsum(lengths))), {}
    ), total


def _jpeg(shapes: np.ndarray, bpp: float, size: SizeModel, rng, spread=1.0):
    from ..codecs import RestartJpeg

    h, w = shapes[:, 0], shapes[:, 1]
    mcus = -(-h // 16) * -(-w // 16)
    segs = [np.maximum(8, rng.lognormal(np.log(bpp * 256), 0.5, int(m))).astype(np.int64) for m in mcus]
    meta = {"h": h, "w": w, "mcu_h": np.full(len(h), 16), "mcu_w": np.full(len(h), 16),
            "sos_end": np.full(len(h), size.header_bytes)}  # fmt: skip
    return (RestartJpeg(),) + _records(["jpeg"], meta, segs, size.header_bytes, pad=2, spread=spread)


def _volume(shapes: np.ndarray, chunk, wl: Workload, rng, spread=1.0):
    from ..codecs import VolumeChunks

    chunk = np.broadcast_to(np.asarray(chunk, np.int64), (3,))
    sizes = []
    for shape in shapes:
        box = chunk_boxes(shape, chunk)
        voxels = np.prod(box[:, 3:] - box[:, :3], axis=1)
        ratios = [wl.sizes.volume_ratio] + [wl.sizes.mask_ratio] * (wl.arrays - 1)
        sizes.append(np.concatenate([np.maximum(16, voxels * wl.sizes.itemsize * r).astype(np.int64) for r in ratios]))
    meta = {"shape": shapes, "chunk": np.tile(chunk, (len(shapes), 1))}
    return (VolumeChunks(tuple(f"a{i}" for i in range(wl.arrays))),) + _records(
        ["volume"], meta, sizes, 0, spread=spread
    )


def _video(shapes: np.ndarray, storage, wl: Workload, rng, spread=1.0):
    from ..codecs import get

    t, h, w = shapes[:, 0], shapes[:, 1], shapes[:, 2]
    if storage.codec == "jpeg":
        mcus = -(-h // 16) * -(-w // 16) * t
        segs = [
            np.maximum(8, rng.lognormal(np.log(wl.sizes.jpeg_bpp * 256), 0.5, int(m))).astype(np.int64) for m in mcus
        ]
        meta = {"T": t, "h": h, "w": w, "mcu_h": np.full(len(t), 16), "mcu_w": np.full(len(t), 16),
                "sos_end": np.full(len(t), wl.sizes.header_bytes)}  # fmt: skip
        return (get("video-jpeg"),) + _records(["frames"], meta, segs, wl.sizes.header_bytes, pad=2, spread=spread)
    key = np.arange(int(t.max()))[None, :] % storage.keyint == 0
    sizes = [np.where(key[0, :tt], wl.sizes.h264_i_bpp, wl.sizes.h264_p_bpp) * hh * ww for tt, hh, ww in zip(t, h, w)]
    meta = {"T": t, "h": h, "w": w, "transposed": np.zeros(len(t), bool),
            "first": np.full(len(t), wl.sizes.mp4_header_bytes), "keyint": np.full(len(t), storage.keyint)}  # fmt: skip
    return (get("h264"),) + _records(
        ["mp4"], meta, [s.astype(np.int64) for s in sizes], wl.sizes.mp4_header_bytes, spread=spread
    )


def _tile_shapes(wl: Workload, tile: int) -> np.ndarray:
    return np.full((len(wl.shapes), 2), tile, np.int64)


def synthesize(storage: Storage, wl: Workload, rng) -> tuple[Any, Any, np.ndarray]:
    """``(codec, records, bytes per record)`` of the store ``storage`` would write for ``wl``'s cohort."""
    shapes = np.asarray(wl.shapes, np.int64)
    spread = max(wl.records_of(storage) / max(len(shapes), 1), 1.0)
    if wl.modality == "volume":
        return _volume(shapes, storage.chunk or 64, wl, rng, spread)
    if wl.modality == "video":
        return _video(shapes, storage, wl, rng, spread)
    if wl.modality == "tiles":
        return _jpeg(_tile_shapes(wl, storage.tile), wl.sizes.tile_bpp, wl.sizes, rng, spread)
    if storage.max_side:
        shapes = np.maximum(1, np.floor(shapes * np.minimum(1.0, storage.max_side / shapes.max(axis=1))[:, None]))
    return _jpeg(shapes.astype(np.int64), wl.sizes.jpeg_bpp, wl.sizes, rng, spread)


def planner_for(storage: Storage, wl: Workload, gap: int, rng=None) -> tuple[Planner, np.ndarray]:
    """The real :class:`Planner` over the synthetic store of ``storage`` (and each record's bytes)."""
    codec, records, total = synthesize(storage, wl, rng or np.random.default_rng(wl.seed))
    kwargs: dict[str, Any] = {"gap": gap}
    if wl.modality == "video":
        windows = ClipWindows(wl.frames, wl.stride)
        kwargs.update(windows=windows, index=windows.index(records.meta["T"]))
    return Planner(codec, records, wl.chain, **kwargs), total


# -- scoring ----------------------------------------------------------------------------------------------------------


def plan_work(planner: Planner, plan) -> float:
    """The decode work of ``plan`` in MCU equivalents: its units weighed by what each costs the codec, plus a fixed
    amount per sample."""
    codec, meta = planner.codec.name, planner.records.meta
    n_units = len(plan.units.ids)
    rec = plan.record[plan.units.sample()]
    if codec == "volume-chunks":
        cut = np.minimum(np.asarray(meta["chunk"])[rec], np.asarray(meta["shape"])[rec])  # edge chunks are cut
        voxels = np.prod(cut, axis=1) if n_units else np.zeros(0)
        work = float(n_units * CHUNK_WORK + voxels.sum() * VOXEL_WORK)
    elif codec == "h264":
        pixels = (np.asarray(meta["h"])[rec].astype(np.float64) * np.asarray(meta["w"])[rec]).sum()
        work = float(pixels * PIXEL_WORK)
    else:
        work = float(n_units)
    return work + SAMPLE_WORK * len(plan)


def _batch_plans(planner: Planner, batch_size: int, rng: np.random.Generator):
    """Plans that together hold ``batch_size`` samples of distinct sampling-index rows (as a batch of a real dataset
    does), in pieces no larger than the index: a cohort smaller than the batch would otherwise repeat records, and
    repeated ranges coalesce into reads a real batch never saves."""
    n, left = len(planner.index), batch_size
    while left > 0:
        take = min(left, n)
        yield planner.plan(rng, take, rows=rng.choice(n, take, replace=False))
        left -= take


def score_planner(planner: Planner, profile: StorageProfile, *, batch_size: int, batches: int = 4, seed: int = 0):
    """``(bytes, reads, work, first batch seconds)``: bytes, reads and decode work per batch (averaged over
    ``batches`` batches) and what the first batch costs on ``profile``. Works on any planner, including the one of a
    real loader (``loader.planner``)."""
    rows = []
    for b in range(batches):
        plans = list(_batch_plans(planner, batch_size, np.random.default_rng((seed, b))))
        rows.append(tuple(sum(v) for v in zip(*(
            (float(p.reads.size.sum()), float(len(p.reads.size)), plan_work(planner, p)) for p in plans))))  # fmt: skip
    mean = np.mean(rows, axis=0)
    return (*mean, profile.seconds(*rows[0]))


def _reachable_bytes(planner: Planner, wl: Workload, seed: int) -> float:
    """Bytes of every unit the pipeline can read, found by planning draws until a batch adds under 1% new units."""
    stride = int(len(planner.records.ragged)) + 1
    known = np.zeros(0, np.int64)
    sizes = np.zeros(0, np.int64)
    headers: dict[int, int] = {}
    draws, budget = 0, max(16 * len(wl.shapes), 2048)
    while draws < budget:
        plan = planner.plan(np.random.default_rng((seed, 1000 + draws)), min(256, wl.batch_size * 4))
        draws += len(plan)
        mine = plan.piece_unit >= 0
        keys = plan.record[plan.piece_sample[mine]] * stride + plan.piece_unit[mine]
        merged = np.concatenate([known, keys])
        uniq, first = np.unique(merged, return_index=True)
        fresh = len(uniq) - len(known)
        known, sizes = uniq, np.concatenate([sizes, plan.size[mine]])[first]
        headers.update(zip(plan.record.tolist(), plan.size[~mine].tolist()))
        if draws >= 4 * len(wl.shapes) and fresh < 0.01 * max(len(known), 1):
            break
    return float(sizes.sum() + sum(headers.values()))


def simulate(wl: Workload, candidates: list[Storage], profile: StorageProfile) -> list[Score]:
    """Every candidate scored on ``profile``, cheapest batch first."""
    out = []
    for storage in candidates:
        scale = wl.records_of(storage) / max(len(wl.shapes), 1)
        planner, total = planner_for(storage, wl, profile.coalesce_gap)
        nbytes, reads, work, first = score_planner(
            planner, profile, batch_size=wl.batch_size, batches=wl.batches, seed=wl.seed
        )
        seconds = profile.seconds(nbytes, reads, work)
        epoch_batches = -(-wl.epoch_of(storage) // wl.batch_size)
        out.append(
            Score(
                storage=storage,
                label=label_of(storage),
                seconds_per_batch=seconds,
                io_s=nbytes / profile.bandwidth,
                latency_s=reads * profile.latency,
                decode_s=work * profile.decode_cost,
                bytes_per_batch=nbytes,
                reads_per_batch=reads,
                work_per_batch=work,
                epoch_s=seconds * epoch_batches,
                ttfb_s=2 * profile.latency + first,
                network_bytes_per_epoch=nbytes * epoch_batches if profile.network else 0.0,
                min_cache_bytes=_reachable_bytes(planner, wl, wl.seed) * scale,
                stored_bytes=float(total.sum()) * scale,
                batch_size=wl.batch_size,
            )
        )
    return sorted(out, key=lambda s: s.seconds_per_batch)


# -- candidates -------------------------------------------------------------------------------------------------------


KNOBS = {"volume-chunks": "chunk", "tiles": "tile", "video-store": "keyint", "resized-images": "max_side"}


def label_of(storage: Storage) -> str:
    """The knob a candidate varies, as ``chunk=64``."""
    knob = KNOBS.get(storage.layout)
    return f"{knob}={getattr(storage, knob)}" if knob else type(storage).__name__


def candidates(storage: Storage, edge: int = 0) -> list[Storage]:
    """The layouts worth scoring around ``storage`` (the one :func:`derive` chose): its knob at the usual values.

    Volume ``chunk`` 16-256; tile ``tile`` 256-2048 from the crop edge up; video ``keyint`` half to four times the
    derived (all-intra stores cost several times the disk, which the time model does not see); image ``max_side``
    from the derived one up (a smaller one would throw away resolution the pipeline asked for, which no cost model
    can price, so the derived value is the floor)."""
    layout = storage.layout
    if layout == "volume-chunks":
        values = sorted({16, 32, 64, 128, 256, *([storage.chunk] if isinstance(storage.chunk, int) else [])})
        found = [replace(storage, chunk=c) for c in values]
        return found if isinstance(storage.chunk, int) else [storage, *found]
    if layout == "tiles":
        return [replace(storage, tile=t) for t in sorted({256, 512, 1024, 2048, storage.tile}) if t >= max(edge, 16)]
    if layout == "video-store" and storage.codec == "h264":
        around = {max(1, round(storage.keyint * f)) for f in (0.5, 1, 2, 4)}
        return [replace(storage, keyint=k) for k in sorted(around)]
    if layout == "resized-images" and storage.max_side:
        base = storage.max_side
        return [replace(storage, max_side=int(-(-base * f // 16) * 16)) for f in (1.0, 1.25, 1.5, 2.0)]
    return [storage]
