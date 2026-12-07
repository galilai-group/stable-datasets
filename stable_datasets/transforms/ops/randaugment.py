"""``RandAugment``: ``num_ops`` random augmentations per image at one fixed magnitude, from the ``torchvision`` op space."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .base import CPU_BLOCK_BYTES
from .geometric import _Warp, inverse_affine


_OPS = (
    "Identity",
    "ShearX",
    "ShearY",
    "TranslateX",
    "TranslateY",
    "Rotate",
    "Brightness",
    "Color",
    "Contrast",
    "Sharpness",
    "Posterize",
    "Solarize",
    "AutoContrast",
    "Equalize",
)
_GEOMETRIC = ("ShearX", "ShearY", "TranslateX", "TranslateY", "Rotate")
_FACTOR = ("Brightness", "Color", "Contrast", "Sharpness")
_SIGNED = (*_GEOMETRIC, *_FACTOR)
_COLOR = (
    "Brightness",
    "Color",
    "Contrast",
    "Posterize",
    "Solarize",
)  # the ops of the fused colour kernel, in its code order
_ORDER = (0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 11, 9, 12, 13)  # op ids in the order a round sorts the images into
_RANK = np.argsort(_ORDER)  # _RANK[op] is the position of op in _ORDER
_RANK_OF = {name: int(_RANK[_OPS.index(name)]) for name in _OPS}
_KIND = np.array([_COLOR.index(name) if name in _COLOR else 0 for name in _OPS])
_PLAIN = ((1, 6), *((k, k + 1) for k in range(6, 14)))  # rank ranges transformed together: geometric, then one op each
_FUSED = ((1, 6), (6, 11), (11, 12), (12, 13), (13, 14))  # ... with the five colour ops in one kernel


@dataclass(frozen=True)
class RandAugment(_Warp):
    """Apply ``num_ops`` operations, each drawn uniformly per image from ``Identity``, ``ShearX`` / ``ShearY``,
    ``TranslateX`` / ``TranslateY``, ``Rotate``, ``Brightness``, ``Color`` (saturation), ``Contrast``, ``Sharpness``,
    ``Posterize``, ``Solarize``, ``AutoContrast`` and ``Equalize``.

    ``magnitude`` indexes ``num_magnitude_bins`` evenly spaced strengths, the same for every image; the signed ops
    (the geometric ones and the four factor ones) take a random sign. The strengths and the geometry (shears about the
    top-left corner, translation up to ``150 / 331`` of the side) are ``torchvision.transforms.v2.RandAugment``'s. Each
    op runs on only the images that drew it, with the primitives of the single-purpose ops, so it works on every
    backend they do and keeps the pixel dtype.
    """

    num_ops: int = 2
    magnitude: int = 9
    num_magnitude_bins: int = 31
    block_bytes = None

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.num_ops < 1:
            raise ValueError(f"num_ops must be at least 1, got {self.num_ops}")
        if not 0 <= self.magnitude < self.num_magnitude_bins:
            raise ValueError(f"magnitude must be in [0, {self.num_magnitude_bins}), got {self.magnitude}")

    def _strength(self, name: str, hw: np.ndarray) -> np.ndarray | float:
        """The magnitude of ``name`` at ``self.magnitude``; ``hw`` is ``(m, 2)`` image sizes for the translations."""
        bins, k = self.num_magnitude_bins, self.magnitude
        if name in ("ShearX", "ShearY"):
            return float(np.linspace(0.0, 0.3, bins)[k])
        if name == "Rotate":
            return float(np.linspace(0.0, 30.0, bins)[k])
        if name in _FACTOR:
            return float(np.linspace(0.0, 0.9, bins)[k])
        if name == "Posterize":
            return float(8 - np.round(np.arange(bins) / ((bins - 1) / 4)).astype(int)[k])
        if name == "Solarize":
            return float(np.linspace(1.0, 0.0, bins)[k])
        side = hw[:, 1] if name == "TranslateX" else hw[:, 0]
        return np.linspace(0.0, 1.0, bins)[k] * (150.0 / 331.0) * side

    def draw(self, rng: np.random.Generator, shapes: np.ndarray) -> dict[str, np.ndarray]:
        n, rounds = len(shapes), self.num_ops
        op = rng.integers(0, len(_OPS), (n, rounds))
        sign = np.where(rng.integers(0, 2, (n, rounds)) == 1, -1.0, 1.0)
        matrix = np.tile(np.eye(3, dtype=np.float32), (n, rounds, 1, 1))
        for name in _GEOMETRIC:
            hit = op == _OPS.index(name)
            if not hit.any():
                continue
            hw = np.broadcast_to(shapes[:, None, :], (n, rounds, 2))[hit]
            strength = sign[hit] * self._strength(name, hw)
            zeros = np.zeros(len(strength))
            angle, shift, shear = zeros, np.zeros((len(strength), 2)), np.zeros((len(strength), 2))
            if name == "Rotate":
                angle = -strength
            elif name == "TranslateX":
                shift[:, 0] = np.trunc(strength)
            elif name == "TranslateY":
                shift[:, 1] = np.trunc(strength)
            else:
                shear[:, int(name == "ShearY")] = np.degrees(np.arctan(strength))
            corner = -hw[:, ::-1] / 2.0 if name.startswith("Shear") else 0.0
            matrix[hit] = inverse_affine(angle, shift, 1.0, shear, corner).astype(np.float32)
        return {"op": op, "sign": sign, "matrix": matrix}

    def device_arrays(self, params):
        return {}

    def _apply(self, ns, sub, name: str, factor):
        """``name`` on the images ``sub``; ``factor`` is the ``1 +/- strength`` of each, for the four factor ops."""
        if name in _FACTOR:
            return getattr(ns, {"Color": "saturation"}.get(name, name.lower()))(sub, factor)
        if name == "Posterize":
            return ns.posterize(sub, int(self._strength(name, None)))
        if name == "Solarize":
            return ns.solarize(sub, self._strength(name, None))
        return getattr(ns, name.lower())(sub)

    def _run(self, ns, xs, params):
        """Each round sorts the images by the op they drew (the order of ``_ORDER``), so every group of ops is one
        contiguous run of the sort: the five geometric ops share a single warp and, where ``fuses_color`` allows, the
        five colour ops share a single kernel. The sort and the per-image factors reach the device in two uploads per
        round, and a group gathers its images, transforms them and scatters them back into the batch with slices of the
        uploaded index."""
        groups = _FUSED if ns.fuses_color(xs) else _PLAIN
        cur = ns.copy(xs)
        for r in range(self.num_ops):
            op = params["op"][:, r]
            rank = _RANK[op]
            order = np.argsort(rank, kind="stable")
            edge = np.searchsorted(rank[order], np.arange(len(_OPS) + 1))
            factor = 1.0 + params["sign"][order, r] * self._strength("Brightness", None)
            index = ns.lift(order, cur)
            meta = ns.lift(np.stack((_KIND[op[order]], factor), 1).astype(np.float32), cur)
            for lo, hi in groups:
                start, stop = edge[lo], edge[hi]
                step = ns.block_images(cur, CPU_BLOCK_BYTES) if lo == 1 else max(stop - start, 1)
                for a in range(start, stop, step):
                    b = min(a + step, stop)
                    sub, rows = ns.take(cur, index[a:b]), order[a:b]
                    if lo == 1:
                        new = ns.warp(sub, params["matrix"][rows, r], self.interpolation, self.fill, None)
                    elif hi - lo > 1:
                        contrast = (edge[_RANK_OF["Contrast"]] - a, edge[_RANK_OF["Contrast"] + 1] - a)
                        new = ns.fused_color(
                            sub,
                            meta[a:b],
                            contrast,
                            int(self._strength("Posterize", None)),
                            self._strength("Solarize", None),
                        )
                    else:
                        new = self._apply(ns, sub, _OPS[_ORDER[lo]], meta[a:b, 1])
                    cur = ns.put(cur, index[a:b], new, inplace=True)
        return cur
