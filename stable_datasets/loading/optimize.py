"""``optimize=`` and ``disable=``: one switch for how aggressively a loader optimizes.

``optimize`` picks a preset and ``disable`` removes single rules from it:

============ ==========================================================================================================
``"exact"``  (default) lossless speedups only: bitwise-equal decode (partial MCU decode included) and fused views
             within one uint8 level of the reference. Nothing is approximated unless you asked for it by name
             (``RestartJpeg(dct_scale=...)``, ``ColorJitter(contrast_pivot="view")``).
``"approx"`` ``"exact"`` plus the two documented approximations: reduced-size JPEG DCT decode (``dct_scale="auto"``
             picks ``1/2``, ``1/4`` or ``1/8`` per sample) when the codec leaves ``dct_scale`` at ``"1/1"``, and the
             view-level contrast pivot (``ColorJitter(contrast_pivot="view")``) in front of a sparse
             ``PatchMask``.
``"off"``    the pure reference path (full-record decode, reference decode, ``Op.apply`` views): what
             ``reference=True`` means. ``dct_scale="auto"`` becomes ``"1/1"``; a fixed ``dct_scale`` is a decode
             setting you chose, so it is kept (use ``disable={"dct_downscale"}`` to force full resolution).
============ ==========================================================================================================

Rules for ``disable`` (each applies on top of ``"exact"`` or ``"approx"``):

* ``"dct_downscale"``: decode at full resolution (``dct_scale="1/1"``), even when the codec asks for less;
* ``"sparse_contrast_pivot"``: every ``ColorJitter`` uses the exact full-image contrast pivot (``contrast_pivot="image"``);
* ``"sparse_decode"``: plan whole base images instead of only the MCUs the views read (no partial decode);
* ``"fused_views"``: run the transform chain through the reference ``Op.apply`` instead of fused views (the
  decode stays on its fast path; on CUDA the whole batch is then produced by the CPU workers).

``reference=True`` is the same as ``optimize="off"``.
"""

from __future__ import annotations

import copy
from collections.abc import Collection
from dataclasses import dataclass, replace
from typing import Any, Literal


OptimizeMode = Literal["exact", "approx", "off"]
MODES: tuple[str, ...] = ("exact", "approx", "off")
RULES: tuple[str, ...] = ("dct_downscale", "sparse_contrast_pivot", "sparse_decode", "fused_views")
DEFAULT_MODE = "exact"


@dataclass(frozen=True)
class Optimization:
    """A resolved ``optimize=`` / ``disable=`` pair."""

    mode: str = DEFAULT_MODE
    disable: frozenset[str] = frozenset()

    @property
    def off(self) -> bool:
        """The pure reference path (``optimize="off"`` / ``reference=True``)."""
        return self.mode == "off"

    @property
    def fused_views(self) -> bool:
        return not self.off and "fused_views" not in self.disable

    @property
    def sparse_decode(self) -> bool:
        return not self.off and "sparse_decode" not in self.disable

    def dct_scale(self, codec_scale: str) -> str:
        """The DCT scale a codec configured with ``codec_scale`` runs at."""
        if "dct_downscale" in self.disable or (self.off and codec_scale == "auto"):
            return "1/1"
        if self.mode == "approx" and codec_scale == "1/1":
            return "auto"
        return codec_scale

    def contrast_pivot(self, pivot: str, *, sparse_follows: bool) -> str:
        """The pivot of a ``ColorJitter`` with ``contrast > 0`` configured with ``pivot``."""
        if self.off:
            return pivot
        if "sparse_contrast_pivot" in self.disable:
            return "image"
        if self.mode == "approx" and pivot == "image" and sparse_follows:
            return "view"
        return pivot

    def apply_to_chain(self, chain: Any) -> Any:
        """``chain`` with every ``ColorJitter`` pivot this optimization sets (the same object when nothing changes)."""
        from ..transforms.node import Node

        if not isinstance(chain, Node) or self.off:
            return chain
        if self.mode == "exact" and "sparse_contrast_pivot" not in self.disable:
            return chain
        return chain.rewrite(self._rewrite_compose)

    def _rewrite_compose(self, node: Any) -> Any:
        from ..transforms.compose import Compose
        from ..transforms.ops import ColorJitter, Flip, PatchMask

        if not isinstance(node, Compose):
            return node
        ops, changed = list(node.ops), False
        for i, op in enumerate(ops):
            if not isinstance(op, ColorJitter) or op.contrast == 0.0:
                continue
            sparse = False
            for nxt in ops[i + 1 :]:
                if isinstance(nxt, PatchMask):
                    sparse = nxt.overwrites and not nxt.is_tubelet
                    break
                if not (isinstance(nxt, Flip) or getattr(nxt, "pointwise", False)):
                    break
            pivot = self.contrast_pivot(op.contrast_pivot, sparse_follows=sparse)
            if pivot != op.contrast_pivot:
                ops[i], changed = replace(op, contrast_pivot=pivot), True
        return node._with_children(tuple(ops)) if changed else node

    def apply_to_planner(self, planner: Any) -> Any:
        """``planner`` with this optimization's codec, chain and planning policy (the same object when unchanged)."""
        codec, chain = planner.codec, self.apply_to_chain(planner.chain)
        scale = getattr(codec, "dct_scale", None)
        full_decode = not self.sparse_decode
        new_scale = None if scale is None else self.dct_scale(scale)
        if chain is planner.chain and new_scale == scale and full_decode == planner.full_decode:
            return planner
        out = copy.copy(planner)
        out.chain, out.full_decode = chain, full_decode
        if new_scale != scale:
            out.codec = copy.copy(codec)
            out.codec.dct_scale = new_scale
        return out


def resolve_optimization(
    optimize: str | None = None, disable: Collection[str] | None = None, reference: bool = False
) -> Optimization:
    """Validate ``optimize`` / ``disable`` / ``reference`` and combine them (``reference=True`` is ``"off"``)."""
    if optimize is not None and optimize not in MODES:
        raise ValueError(f"optimize must be one of {MODES}, got {optimize!r}")
    if reference:
        if optimize not in (None, "off"):
            raise ValueError(f"reference=True means optimize='off', which conflicts with optimize={optimize!r}")
        optimize = "off"
    rules = frozenset([disable] if isinstance(disable, str) else (disable or ()))
    unknown = rules - set(RULES)
    if unknown:
        raise ValueError(f"unknown disable rule(s) {sorted(unknown)}; choose from {RULES}")
    return Optimization(optimize or DEFAULT_MODE, rules)
