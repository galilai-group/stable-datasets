"""Decode plans: which bytes a batch needs, read before any pixel is decoded.

    plan = decode_plan(codec, records, rows, index=index, windows=windows)
    buf, piece_start = fetch(plan, source)
    pixels = decode_batch(plan, buf, device, records=records, codec=codec)

``rows`` are sampling-index rows. ``regions``, when given, are record-coordinate boxes (one ``(n, 2 * ndim)`` array,
or an object with ``boxes`` and ``offsets``). Without them the plan covers each row's sampling box, and for a clip
codec the frames named by ``clip`` or by ``windows``. Nothing here draws augmentation parameters.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..codecs.base import Units
from ..storage.sources.ranges import Coalesced, coalesce


# Bytes two ranges of one file may lie apart and still be read as one. A restart-coded unit ends 2 bytes before the
# next one starts (the marker between them), so a gap of 16 bridges that marker. ``gap=0`` merges only ranges that
# touch or overlap.
COALESCE_GAP = 16


@dataclass(frozen=True)
class RegionBoxes:
    """CSR boxes in record coordinates: sample ``i`` owns ``boxes[offsets[i] : offsets[i + 1]]``.

    ``boxes`` is ``(M, 2 * ndim)`` starts then stops. Codecs accept this the same way they accept one box per sample.
    """

    boxes: np.ndarray
    offsets: np.ndarray

    def __len__(self) -> int:
        return len(self.offsets) - 1

    def counts(self) -> np.ndarray:
        return np.diff(self.offsets)

    def bounding_boxes(self, shape: np.ndarray) -> np.ndarray:
        """``(n, 2 * ndim)`` enclosing box of each sample, clipped to ``shape`` ``(n, ndim)``."""
        n = len(self)
        ndim = self.boxes.shape[1] // 2
        shape = np.asarray(shape, np.int64)
        out_lo = np.zeros((n, ndim), np.int64)
        out_hi = np.zeros((n, ndim), np.int64)
        counts = self.counts()
        if len(self.boxes) == 0:
            return np.concatenate([out_lo, out_hi], 1)
        sample = np.repeat(np.arange(n), counts)
        lo, hi = self.boxes[:, :ndim], self.boxes[:, ndim:]
        big = np.iinfo(np.int64).max
        min_lo = np.full((n, ndim), big, np.int64)
        max_hi = np.full((n, ndim), np.iinfo(np.int64).min, np.int64)
        np.minimum.at(min_lo, sample, lo)
        np.maximum.at(max_hi, sample, hi)
        empty = counts == 0
        min_lo = np.clip(np.where(empty[:, None], 0, min_lo), 0, shape)
        max_hi = np.clip(np.where(empty[:, None], 0, max_hi), 0, shape)
        return np.concatenate([min_lo, max_hi], 1)


def _as_regions(regions: Any, n: int) -> RegionBoxes:
    """One box array ``(n, 2 * ndim)`` or a ``boxes`` / ``offsets`` object, as :class:`RegionBoxes`."""
    if hasattr(regions, "boxes") and hasattr(regions, "offsets"):
        return RegionBoxes(np.asarray(regions.boxes, np.int64), np.asarray(regions.offsets, np.int64))
    boxes = np.asarray(regions, np.int64)
    if boxes.shape[0] != n:
        raise ValueError(f"regions has {boxes.shape[0]} boxes, the batch has {n}")
    return RegionBoxes(boxes, np.arange(n + 1, dtype=np.int64))


def _frame_regions(clip: np.ndarray, spatial_lo: np.ndarray, spatial_hi: np.ndarray) -> RegionBoxes:
    """One box per kept frame: ``(frame, y0, x0, frame + 1, y1, x1)``, so a strided clip does not cover the frames it skips."""
    n, frames = clip.shape
    rep = np.repeat(np.arange(n), frames)
    f = np.asarray(clip, np.int64).reshape(-1)
    lo = np.concatenate([f[:, None], spatial_lo[rep]], 1)
    hi = np.concatenate([(f + 1)[:, None], spatial_hi[rep]], 1)
    offsets = np.arange(0, n * frames + 1, frames, dtype=np.int64)
    return RegionBoxes(np.concatenate([lo, hi], 1).astype(np.int64), offsets)


@dataclass(frozen=True)
class Records:
    """Where each record's bytes are and what its codec needs to address them.

    ``fid``, ``pos``: each record's blob (file id into ``files``, byte offset). ``meta``: per-record arrays the codec
    reads. ``ragged``, ``ragged_off``: every record's unit sizes back to back, and where each record starts.
    ``static``: meta shared by every record.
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
        """Records built from a RecordIndex pickle as the index, so a spawned worker memory-maps its pages."""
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
        """From a RecordIndex with columns ``fid``, ``pos`` and ``meta_columns`` and one ragged column of unit sizes."""
        meta = {k: np.asarray(index.columns[k]) for k in meta_columns}
        return Records(
            list(index.files),
            np.asarray(index.columns["fid"], np.int64),
            np.asarray(index.columns["pos"], np.int64),
            meta,
            np.asarray(index.ragged),
            np.asarray(index.ragged_off, np.int64),
            dict(static or {}),
            (index, tuple(meta_columns)),
        )


@dataclass(frozen=True)
class DecodePlan:
    """One batch of byte ranges, with no augmentation parameters.

    Per sample: ``rows`` (sampling-index rows), ``record``, ``label`` (or None), ``base`` (the sampling box in record
    coordinates), ``boxes`` (the enclosing region, record coordinates), ``units`` (CSR unit ids). Per piece (each
    sample's header, then each unit): ``piece_sample``, ``piece_unit`` (``-1`` for a header), ``fid``, ``offset``,
    ``size``. ``reads``: the coalesced reads covering every piece. A codec with a leading axis (video frames,
    ``lead``) stores ``clip`` ``(n, frames)``: the frame ids each sample keeps. ``region_boxes`` / ``region_offsets``
    are the CSR boxes that produced ``units`` (None when each sample had one box). ``dct_scales`` is an optional
    per-sample denominator in ``{1, 2, 4, 8}`` for restart-JPEG ``"auto"`` decode.
    """

    rows: np.ndarray
    record: np.ndarray
    units: Units
    piece_sample: np.ndarray
    piece_unit: np.ndarray
    fid: np.ndarray
    offset: np.ndarray
    size: np.ndarray
    reads: Coalesced
    base: np.ndarray
    boxes: np.ndarray
    codec: str
    label: np.ndarray | None = None
    lead: int = 0
    clip: np.ndarray | None = None
    region_boxes: np.ndarray | None = None
    region_offsets: np.ndarray | None = None
    dct_scales: np.ndarray | None = None

    def __len__(self) -> int:
        return len(self.rows)

    def slim(self) -> DecodePlan:
        """This plan without its per-piece arrays. What remains is enough for a consumer of an already prepared decode."""
        empty = np.zeros(0, np.int64)
        return DecodePlan(
            self.rows,
            self.record,
            Units(np.zeros(len(self) + 1, np.int64), empty),
            empty,
            empty,
            empty,
            empty,
            empty,
            Coalesced(empty, empty, empty, empty, empty),
            self.base,
            self.boxes,
            self.codec,
            self.label,
            self.lead,
            self.clip,
            None,
            None,
            self.dct_scales,
        )

    @property
    def spatial_base(self) -> np.ndarray:
        """``base`` without the leading axes."""
        nd = self.base.shape[1] // 2
        return np.concatenate([self.base[:, self.lead : nd], self.base[:, nd + self.lead :]], 1)

    @property
    def spatial_boxes(self) -> np.ndarray:
        """``boxes`` without the leading axes."""
        nd = self.boxes.shape[1] // 2
        return np.concatenate([self.boxes[:, self.lead : nd], self.boxes[:, nd + self.lead :]], 1)

    @property
    def origin(self) -> np.ndarray:
        """Where each sample's region starts inside its base box."""
        nd = self.base.shape[1] // 2
        return self.boxes[:, self.lead : nd] - self.base[:, self.lead : nd]

    @property
    def regions(self) -> RegionBoxes | None:
        """The CSR boxes passed to ``cover``, when the plan kept more than the enclosing box."""
        if self.region_boxes is None or self.region_offsets is None:
            return None
        return RegionBoxes(self.region_boxes, self.region_offsets)


@dataclass(frozen=True)
class DecodeBinding:
    """The codec and records a :class:`DecodePlan` is decoded against. Decoders read ``.codec`` and ``.records``."""

    codec: Any
    records: Records


def _base_boxes(index, rows, full, lead, windows, rng) -> np.ndarray:
    """Each row's sampling box in record coordinates. For clips, the window placed inside it."""
    if not lead:
        return index.boxes(rows, full)
    nd = full.shape[1]
    base = np.concatenate([np.zeros_like(full), full], 1)
    if index.box is not None:
        box = np.asarray(index.box, np.int64)[rows]
        if box.shape[1] == 2 * nd:
            base = box.copy()
        elif box.shape[1] == 2 * lead:
            base[:, :lead] = box[:, :lead]
            base[:, nd : nd + lead] = box[:, lead:]
        else:
            raise ValueError(f"a clip index box has {box.shape[1]} columns, expected {2 * lead} or {2 * nd}")
    if windows is None:
        return base
    start = windows.start(rng, base[:, 0], base[:, nd])
    base = base.copy()
    base[:, 0] = start
    base[:, nd] = start + windows.span
    return base


def decode_plan(
    codec,
    records: Records,
    rows,
    *,
    index=None,
    windows=None,
    rng: np.random.Generator | None = None,
    regions=None,
    clip: np.ndarray | None = None,
    gap: int = COALESCE_GAP,
    dct_scales: np.ndarray | None = None,
) -> DecodePlan:
    """A :class:`DecodePlan` for sampling-index ``rows``.

    ``regions`` (record coordinates) selects the units. Without it, each row's sampling box is covered in full, and a
    clip codec keeps the frames of ``clip`` or of ``windows`` (every frame of the window when ``clip`` is omitted).
    ``dct_scales`` is stored for a restart-JPEG decoder configured with ``dct_scale="auto"``.
    """
    from .sampling import SamplingIndex

    rows = np.asarray(rows, np.int64)
    index = index if index is not None else SamplingIndex.whole(len(records))
    record = np.asarray(index.record, np.int64)[rows]
    full = codec.shapes(records.meta, record)
    nd = full.shape[1]
    lead = int(getattr(codec, "lead_dims", 0))
    if lead and windows is None and clip is None and regions is None:
        raise ValueError(f"{type(codec).__name__} samples clips: pass windows=ClipWindows(frames, stride) or clip=")
    if rng is None:
        rng = np.random.default_rng(0)
    base = _base_boxes(index, rows, full, lead, windows, rng)
    base = np.concatenate([np.clip(base[:, :nd], 0, full), np.clip(base[:, nd:], 0, full)], 1)
    if clip is None and lead and windows is not None:
        clip = windows.frame_ids(base[:, 0])
    if regions is None:
        spatial_lo, spatial_hi = base[:, lead:nd], base[:, nd + lead :]
        if lead:
            if clip is None:
                raise ValueError("a clip plan needs clip frame ids when regions are omitted and windows is None")
            covered = _frame_regions(clip, spatial_lo, spatial_hi)
        else:
            covered = RegionBoxes(
                np.concatenate([spatial_lo, spatial_hi], 1).astype(np.int64),
                np.arange(len(rows) + 1, dtype=np.int64),
            )
    else:
        covered = _as_regions(regions, len(rows))
    boxes = covered.bounding_boxes(full)
    units = codec.cover(records.meta, record, covered)
    ustart, usize = codec.unit_ranges(records.meta, records.ragged, records.ragged_off, record, units)
    hsize = codec.header_size(records.meta, record)
    k = len(rows)
    piece_sample = np.concatenate([np.arange(k, dtype=np.int64), units.sample()])
    piece_unit = np.concatenate([np.full(k, -1, dtype=np.int64), units.ids])
    start = np.concatenate([np.zeros(k, np.int64), ustart])
    size = np.concatenate([hsize, usize]).astype(np.int64)
    fid = records.fid[record][piece_sample]
    offset = records.pos[record][piece_sample] + start
    relocate = getattr(codec, "relocate", None)
    if relocate is not None:
        fid, offset = relocate(records, record, piece_sample, piece_unit, start, fid, offset)
    label = None if index.label is None else np.asarray(index.label)[rows]
    scales = None if dct_scales is None else np.asarray(dct_scales, np.int32).reshape(-1)
    if scales is not None and len(scales) != k:
        raise ValueError(f"dct_scales has length {len(scales)}, the batch has {k}")
    keep_regions = covered.boxes.shape[0] != k
    return DecodePlan(
        rows,
        record,
        units,
        piece_sample,
        piece_unit,
        fid,
        offset,
        size,
        coalesce(fid, offset, size, gap),
        base,
        boxes,
        str(getattr(codec, "name", type(codec).__name__)),
        label,
        lead,
        None if clip is None else np.asarray(clip, np.int64),
        covered.boxes if keep_regions else None,
        covered.offsets if keep_regions else None,
        scales,
    )


_scratch = threading.local()


def _scratch_buffer(n: int) -> np.ndarray:
    """A thread-owned byte buffer of at least ``n`` bytes, reused across batches."""
    buf = getattr(_scratch, "buf", None)
    if buf is None or buf.size < n:
        buf = _scratch.buf = np.empty(max(n, 1 << 20) + (n >> 2), np.uint8)
    return buf[:n]


def piece_starts(plan: DecodePlan) -> np.ndarray:
    """Where each piece starts in the buffer :func:`fetch` returns for ``plan``."""
    r = plan.reads
    at = np.concatenate(([0], np.cumsum(r.size)))
    if len(r.size) == 0:
        return np.empty(0, dtype=np.int64)
    return at[r.read] + r.delta


def fetch(
    plan: DecodePlan, source, *, reuse: bool = False, out: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Every piece's bytes in one buffer and each piece's start in it, from the plan's coalesced reads.

    ``reuse=True`` reads into a buffer the calling thread keeps between calls: the caller must be done with the bytes
    before it fetches again. ``out`` is a buffer of at least ``plan.reads.size.sum()`` bytes to read into instead.
    """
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
    """A batch's bytes left in place: each piece's address is inside a memory map of its file.

    ``keep`` pins the maps. :meth:`materialize` copies them into the ordinary :func:`fetch` buffer.
    """

    plan: DecodePlan
    source: Any
    keep: list

    def materialize(self) -> tuple[np.ndarray, np.ndarray]:
        return fetch(self.plan, self.source, reuse=True)


def fetch_mapped(plan: DecodePlan, source) -> tuple[MappedBytes, np.ndarray] | None:
    """:class:`MappedBytes` of ``plan``'s reads and the address of each piece, or None when ``source`` cannot map them."""
    mapper = getattr(source, "map_ranges", None)
    if mapper is None or len(plan.reads.size) == 0:
        return None
    r = plan.reads
    got = mapper(r.fid, r.offset, r.size)
    if got is None:
        return None
    addr, keep = got
    return MappedBytes(plan, source, keep), addr[r.read] + r.delta


def reference_decode(plan: DecodePlan, binding: DecodeBinding, buf: np.ndarray, piece_start: np.ndarray) -> list:
    """Each sample decoded by ``binding.codec.decode_units`` (numpy). A clip codec receives ``frames=plan.clip[i]``."""
    codec = binding.codec
    out = []
    for i in range(len(plan)):
        mine = np.flatnonzero(plan.piece_sample == i)
        head = mine[plan.piece_unit[mine] == -1][0]
        units = mine[plan.piece_unit[mine] >= 0]
        header = buf[piece_start[head] : piece_start[head] + plan.size[head]]
        pieces = [buf[piece_start[p] : piece_start[p] + plan.size[p]] for p in units]
        row = binding.records.row(int(plan.record[i]))
        kwargs = {"frames": plan.clip[i]} if plan.lead else {}
        out.append(codec.decode_units(header, pieces, plan.piece_unit[units], row, plan.boxes[i], **kwargs))
    return out


def decode_batch(
    plan: DecodePlan,
    raw_bytes,
    device: str = "cpu",
    *,
    records: Records,
    codec=None,
    reference: bool = False,
    prepared=None,
):
    """Decode ``plan`` from the buffer :func:`fetch` returned.

    The registered decoder for ``(codec, signature, device)`` runs when it is available. A missing CUDA decoder falls
    back to the CPU decoder for the same signature, then to :func:`reference_decode`. ``reference=True`` skips the
    registry. Returns the decoder's value (a ``DecodedCanvas`` for the image and video entries) or a list of arrays.

    ``prepared`` is the CPU half of that decoder (a :class:`~stable_datasets.codecs.gpu_jpeg.CanvasPlan` for JPEG, or
    the object ``entry.prepare`` returned for video) when a worker already built it. It is forwarded to the registered
    function. The reference decoder does not take one.
    """
    from ..codecs import get
    from ..codecs.registry import codec_signature, ensure_decode_paths, lookup_decode, normalize_device

    ensure_decode_paths()

    codec = codec if codec is not None else get(plan.codec)
    binding = DecodeBinding(codec, records)
    starts = piece_starts(plan)

    def _as_np():
        return np.asarray(raw_bytes, np.uint8)

    if reference:
        if prepared is not None:
            raise TypeError("reference=True decodes from the plan; it does not take prepared=")
        return reference_decode(plan, binding, _as_np(), starts)

    def _call(fn, dev: str, buf_arg):
        if prepared is None:
            return fn(plan, binding, buf_arg, starts, device=dev)
        return fn(plan, binding, buf_arg, starts, device=dev, prepared=prepared)

    dev = normalize_device(device)
    sig = codec_signature(codec)
    entry = lookup_decode(codec.name, sig, dev)
    if entry is not None and entry.is_available():
        buf_arg = raw_bytes if (dev == "cuda" and prepared is not None) else _as_np()
        return _call(entry.fn, dev, buf_arg)
    if dev != "cpu":
        cpu = lookup_decode(codec.name, sig, "cpu")
        if cpu is not None and cpu.is_available():
            from ..core.fallbacks import warn_once

            warn_once(
                f"decode:{codec.name}:{dev}",
                f"no {dev} decoder for {codec.name!r} {sig!r}: decoding this batch on the CPU",
                stacklevel=2,
            )
            return _call(cpu.fn, "cpu", _as_np())
    if prepared is not None:
        raise TypeError(f"no decoder for {codec.name!r} {sig!r} accepts prepared=")
    return reference_decode(plan, binding, _as_np(), starts)
