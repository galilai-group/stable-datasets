"""Restart-coded JPEG (a restart marker after every MCU): each MCU is a unit that decodes alone.

Per-record meta: h, w, mcu_h, mcu_w (from codecs.jpeg_restart.probe) and, to address units, sos_end (where the scan's
data starts, from the start of the record's JPEG) with the MCU segment lengths (codecs.jpeg_restart.segment_lengths).

Reduced-size DCT decode (``1/2``, ``1/4``, ``1/8``, or ``"auto"``) is configured directly on ``RestartJpeg(dct_scale=...)``
rather than via a loader flag: lossless speedups stay always on, while approximate IDCT downscaling is explicit per codec.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from .base import Units, cover_grid_or_regions, ragged_unit_ranges


VALID_DCT_SCALES: tuple[str, ...] = ("1/1", "1/2", "1/4", "1/8", "auto")
DCT_SCALE_DENOM: dict[str, int] = {"1/1": 1, "1/2": 2, "1/4": 4, "1/8": 8}
DENOM_TO_DCT_SCALE: dict[int, str] = {1: "1/1", 2: "1/2", 4: "1/4", 8: "1/8"}


def normalize_dct_scale(dct_scale: str | int | float | None) -> str:
    """Normalize a user-provided DCT scale specifier into one of ``("1/1", "1/2", "1/4", "1/8", "auto")``."""
    if dct_scale is None:
        return "1/1"
    if isinstance(dct_scale, bool):
        raise ValueError(f"dct_scale cannot be a bool, got {dct_scale!r}")
    if isinstance(dct_scale, int):
        if dct_scale in DENOM_TO_DCT_SCALE:
            return DENOM_TO_DCT_SCALE[dct_scale]
        raise ValueError(f"dct_scale denominator must be one of (1, 2, 4, 8), got {dct_scale!r}")
    if isinstance(dct_scale, float):
        for denom, label in DENOM_TO_DCT_SCALE.items():
            if abs(dct_scale - (1.0 / denom)) < 1e-9:
                return label
        raise ValueError(f"dct_scale float must be one of (1.0, 0.5, 0.25, 0.125), got {dct_scale!r}")
    if isinstance(dct_scale, str):
        s = dct_scale.strip().lower()
        if s in ("1", "1/1", "full", "none"):
            return "1/1"
        if s in ("2", "1/2"):
            return "1/2"
        if s in ("4", "1/4"):
            return "1/4"
        if s in ("8", "1/8"):
            return "1/8"
        if s == "auto":
            return "auto"
    raise ValueError(f"dct_scale must be one of {VALID_DCT_SCALES}, got {dct_scale!r}")


def dct_denom_from_ratio(ratio: float) -> int:
    """Return largest safe DCT downscale denominator in ``(1, 2, 4, 8)`` that never undersamples ``ratio``."""
    if ratio >= 8.0:
        return 8
    if ratio >= 4.0:
        return 4
    if ratio >= 2.0:
        return 2
    return 1


def choose_dct_scale(src_shape: Sequence[int], target_size: int | Sequence[int]) -> str:
    """Choose the largest safe DCT scale ``("1/1", "1/2", "1/4", "1/8")`` from source ``(H, W)`` and target size.

    Guarantees ``src_h / denom >= target_h`` and ``src_w / denom >= target_w`` so decoded images never undersample
    below the requested target resolution.
    """
    src_h, src_w = float(src_shape[0]), float(src_shape[1])
    if isinstance(target_size, int):
        tgt_h = tgt_w = float(target_size)
    else:
        tgt_h, tgt_w = float(target_size[0]), float(target_size[1])
    if tgt_h <= 0 or tgt_w <= 0:
        return "1/1"
    ratio = min(src_h / tgt_h, src_w / tgt_w)
    return DENOM_TO_DCT_SCALE[dct_denom_from_ratio(ratio)]


def _min_scale_ratios_for_node(node: Any, params: Any, in_shapes: np.ndarray) -> np.ndarray:
    """Per-sample minimum ``min(src_h / out_h, src_w / out_w)`` across all branches consuming the decoded image."""
    from ..transforms import (
        Compose,
        Flip,
        MultiView,
        RandomApply,
        RandomChoice,
        RandomResizedCrop,
        Resize,
    )
    from ..transforms.compiler import CompiledPipeline

    n = len(in_shapes)
    ones = np.ones(n, dtype=np.float64)
    if node is None:
        return ones
    if isinstance(node, CompiledPipeline):
        return _min_scale_ratios_for_node(node.transform, params, in_shapes)
    if isinstance(node, RandomResizedCrop):
        out_h, out_w = node._out_hw()
        boxes = np.asarray(params["box"], dtype=np.float64)
        crop_h = np.maximum(boxes[:, 2] - boxes[:, 0], 0.0)
        crop_w = np.maximum(boxes[:, 3] - boxes[:, 1], 0.0)
        return np.minimum(crop_h / float(out_h), crop_w / float(out_w))
    if isinstance(node, Resize):
        out_h, out_w = (node.size, node.size) if isinstance(node.size, int) else (node.size[0], node.size[1])
        return np.minimum(in_shapes[:, 0] / float(out_h), in_shapes[:, 1] / float(out_w))
    if isinstance(node, MultiView):
        branch_params = params["branches"]
        ratios = np.full(n, np.inf, dtype=np.float64)
        for br, bp in zip(node.branches, branch_params):
            ratios = np.minimum(ratios, _min_scale_ratios_for_node(br, bp, in_shapes))
        return np.where(np.isfinite(ratios), ratios, 1.0)
    if isinstance(node, RandomApply):
        inner_ratios = _min_scale_ratios_for_node(node.op, params["inner"], in_shapes)
        return np.where(np.asarray(params["apply"], dtype=bool), inner_ratios, 1.0)
    if isinstance(node, RandomChoice):
        choice = np.asarray(params["choice"], dtype=np.int64)
        out = np.ones(n, dtype=np.float64)
        for k, (sub, sp) in enumerate(zip(node.ops, params["inner"])):
            sel = choice == k
            if np.any(sel):
                sub_r = _min_scale_ratios_for_node(sub, sp, in_shapes)
                out[sel] = sub_r[sel]
        return out
    if isinstance(node, Compose):
        for op, p in zip(node.ops, params):
            if isinstance(op, (RandomResizedCrop, Resize, MultiView)):
                return _min_scale_ratios_for_node(op, p, in_shapes)
            if isinstance(op, (Flip,)) or getattr(op, "pointwise", False):
                continue
            if isinstance(op, (RandomApply, RandomChoice)):
                return _min_scale_ratios_for_node(op, p, in_shapes)
            # Any non-resizing spatial op (RandomCrop, CenterCrop, a custom callable, etc.) requires full resolution.
            return ones
        return ones
    return ones


def select_dct_scales(chain: Any, params: Any, full_shapes: np.ndarray) -> np.ndarray:
    """Compute per-sample safe DCT downscale denominators ``(B,)`` in ``{1, 2, 4, 8}`` for ``dct_scale='auto'``."""
    shapes = np.atleast_2d(np.asarray(full_shapes, dtype=np.float64))
    ratios = _min_scale_ratios_for_node(chain, params, shapes)
    return np.where(ratios >= 8.0, 8, np.where(ratios >= 4.0, 4, np.where(ratios >= 2.0, 2, 1))).astype(np.int32)


class _HybridMethod:
    """Descriptor allowing a method to be called on either the class or an instance."""

    def __init__(self, func):
        self._func = func

    def __get__(self, instance, owner=None):
        def bound(*args, **kwargs):
            return self._func(instance, *args, **kwargs)

        return bound


class RestartJpeg:
    name = "jpeg-restart"
    channels_last = True  # decode_units returns (h, w, channels)

    def __init__(self, *, dct_scale: str | int | float | None = "1/1"):
        self.dct_scale: str = normalize_dct_scale(dct_scale)

    def __repr__(self) -> str:
        if self.dct_scale == "1/1":
            return "RestartJpeg()"
        return f"RestartJpeg(dct_scale={self.dct_scale!r})"

    def __eq__(self, other: object) -> bool:
        return isinstance(other, RestartJpeg) and self.dct_scale == other.dct_scale

    def __hash__(self) -> int:
        return hash((self.name, self.dct_scale))

    def decode_signature(self) -> tuple[str, str]:
        """Exact Site-1 ``FAST`` signature for this codec configuration."""
        return ("regions", self.dct_scale)

    @property
    def dct_denom(self) -> int | None:
        """Fixed DCT denominator (1, 2, 4, 8), or ``None`` when ``dct_scale='auto'``."""
        return DCT_SCALE_DENOM.get(self.dct_scale)

    @staticmethod
    def prepare(raw, **opts) -> bytes:
        """``raw`` as restart-coded JPEG bytes, resized by ``max_side`` / ``max_size`` (see :class:`ImagePrep`)."""
        from .image import ImagePrep

        return ImagePrep.prepare(raw, **opts)

    @staticmethod
    def shapes(meta, record) -> np.ndarray:
        record = np.asarray(record, np.int64)
        return np.stack([np.asarray(meta["h"])[record], np.asarray(meta["w"])[record]], 1).astype(np.int64)

    @staticmethod
    def cover(meta, record, boxes) -> Units:
        """MCUs of each record a box ``(y0, x0, y1, x1)`` or multi-box ``Regions`` overlaps, in raster order."""
        record = np.asarray(record, np.int64)
        shape = np.stack([meta["h"][record], meta["w"][record]], 1)
        unit = np.stack([meta["mcu_h"][record], meta["mcu_w"][record]], 1)
        return cover_grid_or_regions(shape, unit, boxes)

    @staticmethod
    def header_size(meta, record) -> np.ndarray:
        """Bytes at the start of each record that every decode needs: the JPEG headers up to the scan's data."""
        return np.asarray(meta["sos_end"], np.int64)[np.asarray(record, np.int64)]

    @staticmethod
    def unit_ranges(meta, ragged, ragged_off, record, units: Units) -> tuple[np.ndarray, np.ndarray]:
        """Byte ranges inside each record's JPEG of the MCU segments ``units`` names: (start, size) per entry of
        ``units.ids``. ``ragged``/``ragged_off``: every record's MCU segment lengths and where each record's
        start. Each segment is followed by its 2-byte restart marker (not included)."""
        record = np.asarray(record, np.int64)
        rel_start, size = ragged_unit_ranges(ragged, ragged_off, record, units, stride_pad=2)
        rec = record[units.sample()]
        return np.asarray(meta["sos_end"], np.int64)[rec] + rel_start, size

    @_HybridMethod
    def decode_units(
        self, header, pieces, ids, meta_row, box, *, dct_scale: str | int | float | None = None
    ) -> np.ndarray:
        """``box`` (y0, x0, y1, x1) of a record from its header bytes and the MCU segments ``ids`` covers (bytes
        each, in the order of ids): the reference decode of fetched units.

        Honors ``dct_scale`` (or ``self.dct_scale`` when called on an instance). ``"auto"`` resolves to ``"1/1"``
        here because no target transform size is known at the raw unit-decode boundary.
        """
        from ..fast.gpu_jpeg import color_np, decode_mcus_np, idct_np, pixels_scaled_np
        from ..fast.gpu_jpeg import header as parse

        eff = normalize_dct_scale(dct_scale if dct_scale is not None else (None if self is None else self.dct_scale))
        scale = DCT_SCALE_DENOM.get(eff, 1)

        head = np.asarray(header, np.uint8)
        hdr = parse(head.tobytes() + b"\xff\xd9")
        sizes = np.array([len(p) for p in pieces], np.int64)
        data = np.concatenate([head] + [np.asarray(p, np.uint8) for p in pieces]) if len(pieces) else head
        offs = len(head) + np.concatenate(([0], np.cumsum(sizes)[:-1]))
        coefs = decode_mcus_np(data, offs, hdr)
        if scale == 1:
            tiles = color_np(idct_np(coefs, hdr), hdr)
        else:
            tiles = pixels_scaled_np(coefs, hdr, scale=scale)
        mh, mw = int(meta_row["mcu_h"]), int(meta_row["mcu_w"])
        h_full = int(meta_row["h"]) if "h" in meta_row else None
        return _assemble(tiles, np.asarray(ids), int(meta_row["w"]), mh, mw, box, scale=scale, h=h_full)

    @_HybridMethod
    def decode(
        self, jpeg, *, dct_scale: str | int | float | None = None, target_size: int | Sequence[int] | None = None
    ) -> np.ndarray:
        """The whole image, (h, w, channels) uint8, decoded at ``dct_scale`` (default ``1/1`` via PIL/libjpeg-turbo)."""
        import io

        from PIL import Image

        eff = normalize_dct_scale(dct_scale if dct_scale is not None else (None if self is None else self.dct_scale))
        raw = np.asarray(jpeg, np.uint8)
        if eff == "auto":
            if target_size is not None:
                from ..fast.gpu_jpeg import header as parse

                hdr = parse(raw)
                eff = choose_dct_scale(hdr["size"], target_size)
            else:
                eff = "1/1"
        scale = DCT_SCALE_DENOM[eff]
        if scale == 1:
            img = Image.open(io.BytesIO(bytes(raw)))
            x = np.asarray(img.convert("L" if img.mode == "L" else "RGB"))
            return x[..., None] if x.ndim == 2 else x

        # For reduced DCT scales, use our exact restart-JPEG scaled IDCT when restart markers are present,
        # falling back to simplejpeg scaled decode for non-restart JPEGs.
        try:
            from . import jpeg_restart as jr

            off = np.array([0, len(raw)], dtype=np.int64)
            info = jr.probe(raw, off)
            seg, _, ok = jr.segment_lengths(raw, off, info)
            if ok[0]:
                h, w = int(info["h"][0]), int(info["w"][0])
                return RestartJpeg(dct_scale=eff).decode_region(raw, seg, (0, 0, h, w))
        except Exception:
            pass

        import simplejpeg

        img = Image.open(io.BytesIO(bytes(raw)))
        w, h = img.size
        hs, ws = -(-h // scale), -(-w // scale)
        cs = "GRAY" if img.mode == "L" else "RGB"
        x = simplejpeg.decode_jpeg(
            bytes(raw), colorspace=cs, min_height=hs, min_width=ws, min_factor=scale, fastdct=False, fastupsample=True
        )
        return x[..., None] if x.ndim == 2 else x

    @_HybridMethod
    def decode_region(
        self,
        jpeg,
        seg_len,
        box,
        *,
        dct_scale: str | int | float | None = None,
        target_size: int | Sequence[int] | None = None,
    ) -> np.ndarray:
        """Only the MCUs under ``box = (y0, x0, y1, x1)``, decoded and cropped to it: the reference for partial
        decoding (fast.gpu_jpeg's numpy path; libjpeg-turbo's pixels with plain chroma upsampling at ``1/1``,
        and reduced-size 4x4/2x2/1x1 IDCT at ``1/2``/``1/4``/``1/8``)."""
        from ..fast.gpu_jpeg import color_np, decode_mcus_np, header, idct_np, mcu_offsets, pixels_scaled_np

        data = np.asarray(jpeg, np.uint8)
        hdr = header(data)
        _, cols = hdr["mcus"]
        h, w = hdr["size"]
        mh, mw = 8 * max(c[1] for c in hdr["comps"]), 8 * max(c[0] for c in hdr["comps"])
        if len(hdr["comps"]) == 1:
            mh = mw = 8
        y0, x0, y1, x1 = (int(v) for v in box)
        y0, y1, x0, x1 = max(y0, 0), min(y1, h), max(x0, 0), min(x1, w)

        eff = normalize_dct_scale(dct_scale if dct_scale is not None else (None if self is None else self.dct_scale))
        if eff == "auto":
            eff = (
                choose_dct_scale((max(y1 - y0, 0), max(x1 - x0, 0)), target_size) if target_size is not None else "1/1"
            )
        scale = DCT_SCALE_DENOM[eff]

        r0, r1, c0, c1 = y0 // mh, -(-y1 // mh), x0 // mw, -(-x1 // mw)
        ids = (np.arange(r0, r1)[:, None] * cols + np.arange(c0, c1)[None]).reshape(-1)
        offs = mcu_offsets(data, seg_len, hdr["sos_end"])[ids]
        coefs = decode_mcus_np(data, offs, hdr)
        if scale == 1:
            tiles = color_np(idct_np(coefs, hdr), hdr)
        else:
            tiles = pixels_scaled_np(coefs, hdr, scale=scale)
        return _assemble(tiles, ids, w, mh, mw, (y0, x0, y1, x1), scale=scale, h=h)


def _assemble(tiles, ids, w, mh, mw, box, *, scale: int = 1, h: int | None = None) -> np.ndarray:
    """MCU tiles (n, mh // scale, mw // scale, ch) of raster ids covering a box -> the box's pixels (h_s, w_s, ch)."""
    y0, x0, y1, x1 = (int(v) for v in box)
    ch = tiles.shape[-1]
    mh_s, mw_s = mh // scale, mw // scale
    if scale == 1:
        y0_s, x0_s, y1_s, x1_s = y0, x0, y1, x1
    else:
        y0_s = max(y0, 0) // scale
        x0_s = max(x0, 0) // scale
        y1_s = -(-max(y1, 0) // scale)
        x1_s = -(-max(x1, 0) // scale)
        if h is not None:
            y1_s = min(y1_s, -(-int(h) // scale))
        x1_s = min(x1_s, -(-int(w) // scale))
    out_h, out_w = max(y1_s - y0_s, 0), max(x1_s - x0_s, 0)
    if len(ids) == 0 or out_h == 0 or out_w == 0:
        return np.zeros((out_h, out_w, ch), np.uint8)
    cols = -(-w // mw)
    r, c = ids // cols, ids % cols
    r0 = min(int(r.min()), y0_s // mh_s)
    c0 = min(int(c.min()), x0_s // mw_s)
    r1 = max(int(r.max()), (y1_s - 1) // mh_s)
    c1 = max(int(c.max()), (x1_s - 1) // mw_s)
    nr, nc = r1 - r0 + 1, c1 - c0 + 1
    grid = np.zeros((nr, nc, mh_s, mw_s, ch), np.uint8)
    grid[r - r0, c - c0] = tiles
    region = grid.transpose(0, 2, 1, 3, 4).reshape(nr * mh_s, nc * mw_s, ch)
    return region[y0_s - r0 * mh_s : y1_s - r0 * mh_s, x0_s - c0 * mw_s : x1_s - c0 * mw_s]
