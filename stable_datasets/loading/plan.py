"""Plans: a batch of samples turned into the exact byte ranges it needs, before any byte is read.

    planner = Planner(codec, records, chain, index=SamplingIndex.whole(n), sampler=Uniform())
    plan = planner.plan(rng, batch_size)       # rows, drawn params, boxes, units, coalesced reads: arrays only
    pixels = fetch_and_decode(plan, planner, source)    # the reference execution

The steps: the sampler picks sampling-index rows (a record and a box of it); the chain draws its parameters inside
each box and names the region it reads; the codec names the units of the record that cover the region and their
byte ranges; ranges of one file close together are merged into one read.
"""

from __future__ import annotations

import threading
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..codecs.base import Units
from ..storage.sources.ranges import Coalesced, coalesce
from ..transforms import Compose, MultiView, Op, RandomApply, RandomChoice, Regions
from ..transforms.compiler import CompiledPipeline
from ..transforms.node import Combinator
from ._rng import draw_params
from .sampling import ClipWindows, Sampler, SamplingIndex, Uniform


def _chain_draw(chain: Any, rng: Any, shapes: np.ndarray) -> Any:
    if chain is None or (isinstance(chain, Compose) and len(chain) == 0):
        return []
    params = draw_params(rng, chain.draw, shapes)
    if isinstance(params, dict) and "_in" not in params:
        params["_in"] = shapes
    return params


def _chain_regions(chain: Any, params: Any, shapes: np.ndarray) -> Regions:
    if chain is None or (isinstance(chain, Compose) and len(chain) == 0):
        return Regions.full(shapes)
    if isinstance(chain, CompiledPipeline):
        return _chain_regions(chain.transform, params, shapes)
    if isinstance(chain, Compose) and len(chain.sources) > 1:
        return _paired_regions(chain, params, shapes)
    if isinstance(chain, Combinator):
        return chain.regions(params, shapes=shapes)
    if isinstance(chain, Op):
        out_s = np.asarray(chain.out_shape(params, shapes), dtype=np.int64)
        return chain.regions(params, Regions.full(out_s), shapes)
    # Fallback for custom chain objects implementing .region(params)
    return Regions.from_boxes(chain.region(params))


def _paired_regions(chain: Compose, params: Any, shapes: np.ndarray) -> Regions:
    """The regions every aligned array of a multi-source chain needs: one codec fetches them all by the same plan, so
    an array a sparse mask never reads (an image and its segmentation) still gets the chunks the others do not."""
    per = [chain.regions(params, shapes=shapes, source=s) for s in chain.sources]
    first = per[0]
    if all(r.kind == first.kind and np.array_equal(r.boxes, first.boxes) for r in per[1:]):
        return first
    return Regions.union(per)


def _find_tubelet(chain: Any, params: Any):
    from ..transforms import PatchMask

    if isinstance(chain, CompiledPipeline):
        return _find_tubelet(chain.transform, params)
    if isinstance(chain, PatchMask):
        return (chain, params) if chain.is_tubelet and chain.overwrites else None
    if isinstance(chain, Compose):
        for op, p in zip(chain.ops, params):
            if isinstance(op, PatchMask) and op.is_tubelet and op.overwrites:
                return op, p
    return None


def _frame_positions(chain: Any, frames: int) -> np.ndarray | None:
    """The positions inside a clip window of ``frames`` frames the chain's ``UniformTemporalSubsample`` keeps, when it
    can be pushed into decode (see :func:`~stable_datasets.transforms.ops.temporal.pushdown_site`), else None.

    A clip shorter than ``num_frames`` repeats frames, so every frame of the window is needed anyway: no pushdown."""
    from ..transforms.ops.temporal import UniformTemporalSubsample, pushdown_site

    node = chain.transform if isinstance(chain, CompiledPipeline) else chain
    if isinstance(node, UniformTemporalSubsample):
        ops = (node,)
    elif isinstance(node, Compose):
        ops = node.ops
    else:
        return None
    site, _ = pushdown_site(ops)
    if site is None or ops[site].num_frames > frames:
        return None
    return ops[site].indices(frames)


def _lift_clip(spatial: Regions, clip: np.ndarray, tubelet) -> Regions:
    """Spatial ``Regions`` of each clip as (frame, y, x) ``Regions`` of its video: the boxes on every frame of the
    clip, or, when ``spatial`` is exactly the footprints of a tubelet ``PatchMask``'s kept tubelets, each footprint
    only on the frames of its tubelet. A clip of consecutive frames is one box per footprint spanning them all."""
    n, frames = clip.shape
    counts = spatial.counts()
    box, sid = spatial.boxes, spatial.sample_ids()
    if tubelet is not None and len(box) and np.all(counts == tubelet[0].shape[1]):
        idx, tt, grid = tubelet
        group = (idx // (int(grid[0]) * int(grid[1]))).reshape(-1)
        at = (group[:, None] * tt + np.arange(tt)[None, :]).reshape(-1)
        rep = np.repeat(np.arange(len(box)), tt)
        f = clip[sid[rep], at]
        out_counts = counts * tt
    elif len(box) and bool(np.all(np.diff(clip, axis=1) == 1)):
        lo, hi = clip[sid, 0], clip[sid, -1] + 1
        b = np.stack([lo, box[:, 0], box[:, 1], hi, box[:, 2], box[:, 3]], 1)
        return Regions(b, spatial.offsets, kind="union")
    else:
        rep = np.repeat(np.arange(len(box)), frames)
        f = clip[sid[rep], np.tile(np.arange(frames), len(box))]
        out_counts = counts * frames
    b = box[rep]
    b = np.stack([f, b[:, 0], b[:, 1], f + 1, b[:, 2], b[:, 3]], 1) if len(f) else np.zeros((0, 6), np.int64)
    return Regions(b, np.concatenate([[0], np.cumsum(out_counts)]), kind="union")


def _chain_apply(chain: Any, x: Any, params: Any, i: int, origin: np.ndarray) -> Any:
    if chain is None or (isinstance(chain, Compose) and len(chain) == 0):
        return x
    if isinstance(chain, CompiledPipeline):
        chain = chain.transform
    if isinstance(x, Mapping) and not isinstance(origin, Mapping):
        origin = dict.fromkeys(x, origin)
    return chain.apply(x, params, i, origin=origin)


def _rescale_node_params(node: Any, params: Any, scales: np.ndarray, scaled_shapes: np.ndarray) -> Any:
    """Rescale drawn transform params for the leading pre-resize segment when decoding at reduced DCT scale."""
    from ..transforms import CenterCrop, RandomCrop, RandomResizedCrop, Resize

    if node is None or params is None:
        return params
    if isinstance(node, CompiledPipeline):
        return _rescale_node_params(node.transform, params, scales, scaled_shapes)

    if isinstance(node, Compose):
        out = list(params)
        for idx, (op, p) in enumerate(zip(node.ops, params)):
            if isinstance(op, RandomResizedCrop):
                out[idx] = _rescale_node_params(op, p, scales, scaled_shapes)
                break
            if isinstance(op, Resize):
                if isinstance(p, dict) and "_in" in p:
                    p2 = dict(p)
                    p2["_in"] = scaled_shapes.copy()
                    out[idx] = p2
                break
            if isinstance(op, MultiView):
                out[idx] = _rescale_node_params(op, p, scales, scaled_shapes)
                break
            if isinstance(op, (RandomCrop, CenterCrop)):
                out[idx] = _rescale_node_params(op, p, scales, scaled_shapes)
                break
            if isinstance(op, (RandomApply, RandomChoice)):
                out[idx] = _rescale_node_params(op, p, scales, scaled_shapes)
                continue
            if isinstance(p, dict) and "_in" in p:
                p2 = dict(p)
                p2["_in"] = scaled_shapes.copy()
                out[idx] = p2
        return out

    if isinstance(node, MultiView):
        p2 = dict(params)
        p2["branches"] = [
            _rescale_node_params(br, bp, scales, scaled_shapes) for br, bp in zip(node.branches, params["branches"])
        ]
        if "_in" in p2:
            p2["_in"] = scaled_shapes.copy()
        return p2

    if isinstance(node, RandomApply):
        p2 = dict(params)
        p2["inner"] = _rescale_node_params(node.op, params["inner"], scales, scaled_shapes)
        if "_in" in p2:
            p2["_in"] = scaled_shapes.copy()
        return p2

    if isinstance(node, RandomChoice):
        p2 = dict(params)
        p2["inner"] = [
            _rescale_node_params(sub, sp, scales, scaled_shapes) for sub, sp in zip(node.ops, params["inner"])
        ]
        if "_in" in p2:
            p2["_in"] = scaled_shapes.copy()
        return p2

    if isinstance(node, RandomResizedCrop):
        p2 = dict(params)
        box = np.asarray(params["box"], dtype=np.float32).copy()
        inv = (1.0 / scales.astype(np.float32))[:, None]
        box *= inv
        h_lim = scaled_shapes[:, 0].astype(np.float32)
        w_lim = scaled_shapes[:, 1].astype(np.float32)
        box[:, 0] = np.clip(box[:, 0], 0.0, h_lim)
        box[:, 2] = np.clip(box[:, 2], box[:, 0], h_lim)
        box[:, 1] = np.clip(box[:, 1], 0.0, w_lim)
        box[:, 3] = np.clip(box[:, 3], box[:, 1], w_lim)
        p2["box"] = box
        p2["_in"] = scaled_shapes.copy()
        return p2

    if isinstance(node, (RandomCrop, CenterCrop)):
        p2 = dict(params)
        p2["start"] = np.asarray(params["start"], dtype=np.int64) // scales[:, None]
        p2["_in"] = scaled_shapes.copy()
        return p2

    if isinstance(params, dict) and "_in" in params:
        p2 = dict(params)
        p2["_in"] = scaled_shapes.copy()
        return p2
    return params


def rescale_params_for_dct(
    chain: Any,
    params: Any,
    dct_scales: np.ndarray,
    full_shapes: np.ndarray,
    base_boxes: np.ndarray,
) -> Any:
    """Adjust drawn ``params`` for per-sample DCT downscale denominators ``dct_scales`` (no-op if all 1)."""
    scales = np.asarray(dct_scales, dtype=np.int64).reshape(-1)
    if len(scales) == 0 or np.all(scales == 1):
        return params
    full = np.asarray(full_shapes, dtype=np.int64)
    base = np.asarray(base_boxes, dtype=np.int64)
    nd = base.shape[1] // 2
    s_col = scales[:, None]
    full_s = np.where(s_col == 1, full, -(-full // s_col))
    base_lo_s = np.where(s_col == 1, base[:, :nd], np.maximum(base[:, :nd], 0) // s_col)
    base_hi_s = np.where(s_col == 1, base[:, nd:], np.minimum(full_s, -(-np.maximum(base[:, nd:], 0) // s_col)))
    scaled_base_shapes = np.maximum(base_hi_s - base_lo_s, 0)
    return _rescale_node_params(chain, params, scales, scaled_base_shapes)


@dataclass(frozen=True)
class Records:
    """Where each record's bytes are and what its codec needs to address them.

    fid, pos: each record's blob (file id into ``files``, byte offset); meta: per-record arrays the codec reads
    (e.g. h, w, mcu_h, mcu_w, sos_end); ragged, ragged_off: every record's unit sizes back to back, and where each
    record's start; static: meta shared by every record (e.g. dtype, compression).
    """

    files: list[str]
    fid: np.ndarray
    pos: np.ndarray
    meta: dict
    ragged: np.ndarray
    ragged_off: np.ndarray
    static: dict
    source: tuple | None = field(default=None, repr=False, compare=False)

    def __len__(self) -> int:
        return len(self.fid)

    def __getstate__(self):
        """Records built from a RecordIndex pickle as the index (its directory), so a spawned worker memory-maps the
        node's pages instead of receiving a private copy of every column."""
        if self.source is None:
            return self.__dict__
        return {"source": self.source, "static": self.static}

    def __setstate__(self, state):
        if "files" not in state:
            index, meta_columns = state["source"]
            state = Records.from_index(index, meta_columns, state["static"]).__dict__
        self.__dict__.update(state)

    def row(self, r: int) -> dict:
        out = dict(self.static)
        for k, v in self.meta.items():
            out[k] = v[r]
        return out

    @staticmethod
    def from_index(index, meta_columns, static=None) -> Records:
        """From a RecordIndex with columns fid, pos and ``meta_columns`` and one ragged column of unit sizes."""
        meta = {k: np.asarray(index.columns[k]) for k in meta_columns}
        return Records(list(index.files), np.asarray(index.columns["fid"], np.int64),
                       np.asarray(index.columns["pos"], np.int64), meta, np.asarray(index.ragged),
                       np.asarray(index.ragged_off, np.int64), dict(static or {}),
                       (index, tuple(meta_columns)))  # fmt: skip


@dataclass(frozen=True)
class Plan:
    """One batch. Per sample: rows (sampling-index rows), record, label (or None), base (the sampling box in record
    coordinates), params (drawn inside base), boxes (the enclosing region read, record coordinates), units (CSR unit
    ids). Per piece (each sample's header, then each unit): piece_sample, piece_unit (-1 for a header), fid, offset,
    size. reads: the coalesced reads covering every piece. regions: exact multi-box CSR ``Regions`` in record
    coordinates that produced ``units``. A codec with leading axes (``lead_dims``: video's frames) has ``lead`` of
    them first in ``base`` and ``boxes``, and ``clip`` (n, frames): the frame numbers each sample's clip is."""

    rows: np.ndarray
    record: np.ndarray
    label: np.ndarray | None
    base: np.ndarray
    params: Any
    boxes: np.ndarray
    units: Units
    piece_sample: np.ndarray
    piece_unit: np.ndarray
    fid: np.ndarray
    offset: np.ndarray
    size: np.ndarray
    reads: Coalesced
    regions: Regions | None = None
    lead: int = 0
    clip: np.ndarray | None = None

    def __len__(self) -> int:
        return len(self.rows)

    def slim(self) -> Plan:
        """This plan without its per-piece arrays (pieces, units, reads, regions).

        What remains (rows, record, label, base, params, boxes) is all a consumer of an already prepared decode needs,
        and it is a few KB instead of tens of MB when a worker hands the plan to the main process.
        """
        empty = np.zeros(0, np.int64)
        return Plan(
            self.rows,
            self.record,
            self.label,
            self.base,
            self.params,
            self.boxes,
            Units(np.zeros(len(self) + 1, np.int64), empty),
            empty,
            empty,
            empty,
            empty,
            empty,
            Coalesced(empty, empty, empty, empty, empty),
            None,
            self.lead,
            self.clip,
        )

    @property
    def spatial_base(self) -> np.ndarray:
        """``base`` without the leading axes: the box the chain draws inside."""
        nd = self.base.shape[1] // 2
        return np.concatenate([self.base[:, self.lead : nd], self.base[:, nd + self.lead :]], 1)

    @property
    def spatial_boxes(self) -> np.ndarray:
        """``boxes`` without the leading axes."""
        nd = self.boxes.shape[1] // 2
        return np.concatenate([self.boxes[:, self.lead : nd], self.boxes[:, nd + self.lead :]], 1)

    @property
    def origin(self) -> np.ndarray:
        """Where each sample's region starts inside its base box: the chain's ``origin``."""
        nd = self.base.shape[1] // 2
        return self.boxes[:, self.lead : nd] - self.base[:, self.lead : nd]


# Bytes two ranges of one file may lie apart and still be read as one. A restart-coded unit (a JPEG MCU segment) ends
# 2 bytes before the next one starts (the RSTn marker between them), so a gap of 0 turns every neighbouring pair of a
# crop into its own read (~170k preads for one 128-image multi-view batch, ~3k at 16). 16 bridges the marker (and an
# odd skipped tiny unit), so the extra bytes read are about the markers themselves. Larger gaps are for storage whose
# requests cost much more than bytes; ``gap=0`` merges only ranges that touch or overlap.
COALESCE_GAP = 16


class Planner:
    def __init__(
        self,
        codec,
        records: Records,
        chain: Any = None,
        *,
        index: SamplingIndex | None = None,
        sampler: Sampler | None = None,
        gap: int = COALESCE_GAP,
        full_decode: bool = False,
        windows: ClipWindows | None = None,
    ):
        self.codec, self.records, self.chain = codec, records, chain
        self.full_decode = bool(full_decode)
        self.windows = windows
        if int(getattr(codec, "lead_dims", 0)) and windows is None:
            raise ValueError(f"{type(codec).__name__} samples clips: pass windows=ClipWindows(frames, stride)")
        self.index = index if index is not None else SamplingIndex.whole(len(records))
        self.sampler = sampler if sampler is not None else Uniform()
        self.gap = int(gap)

    def plan(
        self, rng: np.random.Generator | None, n: int, rows=None, *, full_decode: bool = False, draw_rngs: Any = None
    ) -> Plan:
        """A plan for ``n`` samples drawn by the sampler (or for the given sampling-index rows).

        When ``full_decode=True`` (used by ``reference=True``, or always for a planner built with
        ``full_decode=True``), skips selective region pushdown and plans full-base unit reads while still drawing
        identical transform parameters from ``rng``.

        ``draw_rngs`` (a :class:`~stable_datasets.loading._rng.SampleRngs`) replaces ``rng`` for the chain's parameter
        draws: each sample then draws from its own generator keyed on ``(seed, epoch, sample_pos)``, independent of
        batch composition. ``rng`` is still what the sampler uses to pick ``rows`` when none are given.
        """
        full_decode = full_decode or self.full_decode
        rec, codec = self.records, self.codec
        rows = self.sampler.draw(rng, self.index, n) if rows is None else np.asarray(rows, np.int64)
        record = np.asarray(self.index.record, np.int64)[rows]
        full = codec.shapes(rec.meta, record)
        nd = full.shape[1]
        lead = int(getattr(codec, "lead_dims", 0))
        base = self._base(rng if draw_rngs is None else draw_rngs.counter, rows, full, lead)
        base = np.concatenate([np.clip(base[:, :nd], 0, full), np.clip(base[:, nd:], 0, full)], 1)
        sd = nd - lead
        base_shapes = base[:, nd + lead :] - base[:, lead:nd]
        params = _chain_draw(self.chain, rng if draw_rngs is None else draw_rngs, base_shapes)
        clip = None if not lead else self.windows.frame_ids(base[:, 0])
        if lead and not full_decode:
            keep = _frame_positions(self.chain, clip.shape[1])
            if keep is not None:
                clip = clip[:, keep]
        tubelet = self._tubelet(params, clip.shape[1]) if lead and not full_decode else None
        if full_decode:
            local_regions = Regions.full(base_shapes)
        else:
            local_regions = _chain_regions(self.chain, params, base_shapes)
            # At reduced DCT scale 1/d (d > 1), bilinear roi_align runs in 1/d pixel space, so add a 1-scaled-pixel
            # (= d full-res pixels) margin around each region box to prevent false border edges.
            codec_scale = getattr(codec, "dct_scale", "1/1")
            if codec_scale != "1/1" and local_regions.num_boxes > 0:
                from ..codecs.jpeg import DCT_SCALE_DENOM, select_dct_scales

                if codec_scale == "auto":
                    per_sample_d = select_dct_scales(self.chain, params, base_shapes)
                else:
                    per_sample_d = np.full(len(rows), int(DCT_SCALE_DENOM.get(codec_scale, 1)), dtype=np.int64)
                if np.any(per_sample_d > 1):
                    pad = per_sample_d[local_regions.sample_ids()][:, None]
                    b = local_regions.boxes.copy()
                    b[:, :sd] -= pad
                    b[:, sd:] += pad
                    local_regions = Regions(b, local_regions.offsets, kind=local_regions.kind).clip(base_shapes)
        record_regions = local_regions.translate(base[:, lead:nd]).clip(full[:, lead:])
        if lead:
            record_regions = _lift_clip(record_regions, clip, tubelet)
        boxes = record_regions.bounding_boxes(full)
        units = codec.cover(rec.meta, record, record_regions)
        ustart, usize = codec.unit_ranges(rec.meta, rec.ragged, rec.ragged_off, record, units)
        hsize = codec.header_size(rec.meta, record)
        k = len(rows)
        piece_sample = np.concatenate([np.arange(k, dtype=np.int64), units.sample()])
        piece_unit = np.concatenate([np.full(k, -1, dtype=np.int64), units.ids])
        start = np.concatenate([np.zeros(k, np.int64), ustart])
        size = np.concatenate([hsize, usize]).astype(np.int64)
        fid = rec.fid[record][piece_sample]
        offset = rec.pos[record][piece_sample] + start
        relocate = getattr(codec, "relocate", None)
        if relocate is not None:
            fid, offset = relocate(rec, record, piece_sample, piece_unit, start, fid, offset)
        label = None if self.index.label is None else np.asarray(self.index.label)[rows]
        return Plan(
            rows,
            record,
            label,
            base,
            params,
            boxes,
            units,
            piece_sample,
            piece_unit,
            fid,
            offset,
            size,
            coalesce(fid, offset, size, self.gap),
            record_regions,
            lead,
            clip,
        )

    def _base(self, rng, rows, full, lead):
        """Each row's sampling box in record coordinates; for clips, the window the sampler placed."""
        if not lead:
            return self.index.boxes(rows, full)
        nd = full.shape[1]
        base = np.concatenate([np.zeros_like(full), full], 1)
        if self.index.box is not None:
            box = np.asarray(self.index.box, np.int64)[rows]
            if box.shape[1] == 2 * nd:
                base = box.copy()
            elif box.shape[1] == 2 * lead:
                base[:, :lead], base[:, nd : nd + lead] = box[:, :lead], box[:, lead:]
            else:
                raise ValueError(f"a clip index box has {box.shape[1]} columns, expected {2 * lead} or {2 * nd}")
        start = self.windows.start(rng, base[:, 0], base[:, nd])
        base[:, 0], base[:, nd] = start, start + self.windows.span
        return base

    def _tubelet(self, params, frames):
        """The chain's tubelet ``PatchMask`` with its kept tubelets drawn for clips of ``frames`` frames, else None."""
        found = _find_tubelet(self.chain, params)
        if found is None:
            return None
        op, p = found
        idx = op.tubelet_indices(p, frames)
        return idx, int(op.tubelet_size), p["_grid_hw"]


_scratch = threading.local()


def _scratch_buffer(n: int) -> np.ndarray:
    """A thread-owned byte buffer of at least ``n`` bytes, reused across batches: a fresh multi-megabyte allocation is
    mmap'd and page-faulted on every batch, which costs as much as the read it receives."""
    buf = getattr(_scratch, "buf", None)
    if buf is None or buf.size < n:
        buf = _scratch.buf = np.empty(max(n, 1 << 20) + (n >> 2), np.uint8)
    return buf[:n]


def fetch(plan: Plan, source, *, reuse: bool = False, out: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Every piece's bytes in one buffer and each piece's start in it, from the plan's coalesced reads.

    ``reuse=True`` reads into a buffer the calling thread keeps between calls: the caller must be done with the bytes
    (and hold no view of them) before it fetches again. ``out`` is a buffer of at least ``plan.reads.size.sum()`` bytes
    to read into instead (shared or pinned memory, so the bytes need no further copy)."""
    r = plan.reads
    at = np.concatenate(([0], np.cumsum(r.size)))
    if out is not None:
        buf = out[: int(at[-1])]
    else:
        buf = _scratch_buffer(int(at[-1])) if reuse else np.empty(int(at[-1]), np.uint8)
    if len(r.size) == 0:
        return buf, np.empty(0, dtype=np.int64)
    if hasattr(source, "read_into"):
        source.read_into(r.fid, r.offset, r.size, buf, at[:-1])
    else:
        got, start = source.read_ranges(r.fid, r.offset, r.size)
        for a, s, n in zip(at[:-1], start, r.size):
            buf[a : a + n] = got[s : s + n]
    return buf, at[r.read] + r.delta


@dataclass
class MappedBytes:
    """A batch's bytes left in place: ``piece_start`` holds each piece's address inside a memory map of its file, so a
    native reader uses the bytes with no copy. ``keep`` pins the maps; :meth:`materialize` is the ordinary ``fetch``
    for a consumer that needs a buffer."""

    plan: Plan
    source: Any
    keep: list

    def materialize(self) -> tuple[np.ndarray, np.ndarray]:
        return fetch(self.plan, self.source, reuse=True)


def fetch_mapped(plan: Plan, source) -> tuple[MappedBytes, np.ndarray] | None:
    """:class:`MappedBytes` of ``plan``'s reads and the address of each piece, or ``None`` when ``source`` cannot map
    them (a remote or wrapped source, ``direct`` reads): use :func:`fetch`."""
    mapper = getattr(source, "map_ranges", None)
    if mapper is None or len(plan.reads.size) == 0:
        return None
    r = plan.reads
    got = mapper(r.fid, r.offset, r.size)
    if got is None:
        return None
    addr, keep = got
    return MappedBytes(plan, source, keep), addr[r.read] + r.delta


def decode_sample(plan: Plan, planner: Planner, buf, piece_start, i: int):
    """Sample i's region decoded by the codec's reference decoder, as a torch tensor with channels first (images)
    or the array's own axes (volumes); a codec of several aligned arrays gives ``{name: tensor}``."""
    import torch

    mine = np.flatnonzero(plan.piece_sample == i)
    head_piece = mine[plan.piece_unit[mine] == -1][0]
    units = mine[plan.piece_unit[mine] >= 0]
    header = buf[piece_start[head_piece] : piece_start[head_piece] + plan.size[head_piece]]
    pieces = [buf[piece_start[p] : piece_start[p] + plan.size[p]] for p in units]
    r = int(plan.record[i])
    codec, row = planner.codec, planner.records.row(r)
    if plan.lead:
        x = codec.decode_units(header, pieces, plan.piece_unit[units], row, plan.boxes[i], frames=plan.clip[i])
        return torch.from_numpy(np.ascontiguousarray(x)).permute(0, 3, 1, 2)
    x = codec.decode_units(header, pieces, plan.piece_unit[units], row, plan.boxes[i])
    if isinstance(x, Mapping):
        return {k: torch.from_numpy(np.ascontiguousarray(v)) for k, v in x.items()}
    t = torch.from_numpy(np.ascontiguousarray(x))
    return t.permute(2, 0, 1) if codec.channels_last else t[None]


def prepare_decode(plan: Plan, planner: Planner, buf: np.ndarray, piece_start: np.ndarray, decode_fast: Any) -> Any:
    """The CPU half of a decode (``None`` when the selected entry has none), safe to build in a CPU worker."""
    entry = None if decode_fast is None else decode_fast.entry
    if entry is None or entry.prepare is None:
        return None
    return entry.prepare(plan, planner, buf, piece_start)


def decode_plan_canvas(
    plan: Plan,
    planner: Planner,
    buf: np.ndarray,
    piece_start: np.ndarray,
    *,
    decode_fast: Any = None,
    device: str = "cpu",
    prepared: Any = None,
) -> tuple[Any | None, list | None, Any, np.ndarray, np.ndarray]:
    """Decode ``plan`` preserving a decode-stage ``DecodedCanvas`` when matched (avoiding per-sample slicing in the view stage).

    ``prepared`` is :func:`prepare_decode`'s result when a worker already ran it (then ``plan`` may be ``Plan.slim()``).

    Returns ``(canvas_or_none, decoded_list_or_none, effective_params, effective_origins, dct_scales)``.
    """
    n = len(plan)
    if decode_fast is not None and decode_fast.entry is not None:
        extra = {} if prepared is None else {"prepared": prepared}
        canvas = decode_fast.entry.fn(plan, planner, buf, piece_start, device=device, **extra)
        dct_scales = canvas.dct_scales
        eff_origin = canvas.scaled_origin_in_base(plan.spatial_base)
        eff_params = rescale_params_for_dct(
            planner.chain, plan.params, dct_scales, canvas.full_shapes, plan.spatial_base
        )
        return canvas, None, eff_params, eff_origin, dct_scales

    decoded = [decode_sample(plan, planner, buf, piece_start, i) for i in range(n)]
    codec_denom = getattr(planner.codec, "dct_denom", None)
    if codec_denom is not None and int(codec_denom) > 1:
        d = int(codec_denom)
        dct_scales = np.full(n, d, dtype=np.int32)
        full = planner.codec.shapes(planner.records.meta, plan.record)
        nd = plan.base.shape[1] // 2
        box_lo_s = np.maximum(plan.boxes[:, :nd], 0) // d
        base_lo_s = np.maximum(plan.base[:, :nd], 0) // d
        eff_origin = box_lo_s - base_lo_s
        eff_params = rescale_params_for_dct(planner.chain, plan.params, dct_scales, full, plan.base)
        return None, decoded, eff_params, eff_origin, dct_scales

    return None, decoded, plan.params, plan.origin, np.ones(n, dtype=np.int32)


def fetch_and_decode(plan: Plan, planner: Planner, source, *, decode_fast: Any = None, device: str = "cpu") -> list:
    """Execute a plan: read, decode via decode-stage ``FAST`` (when provided) or reference, and apply the chain."""
    buf, piece_start = fetch(plan, source)
    canvas, decoded, eff_params, eff_origin, _ = decode_plan_canvas(
        plan, planner, buf, piece_start, decode_fast=decode_fast, device=device
    )
    if canvas is not None:
        decoded = [canvas.slice_sample(i) for i in range(len(plan))]
    return [_chain_apply(planner.chain, decoded[i], eff_params, i, eff_origin[i]) for i in range(len(plan))]
