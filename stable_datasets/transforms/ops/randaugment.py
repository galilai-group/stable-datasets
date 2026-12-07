"""``RandAugment``: ``num_ops`` random augmentations per image at one fixed magnitude, from the ``torchvision`` op space."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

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

    def _apply_one(self, ns, sub, name: str, params: dict, rows: np.ndarray, r: int):
        if name in _GEOMETRIC:
            return ns.warp(sub, params["matrix"][rows, r], self.interpolation, self.fill, None)
        if name in _FACTOR:
            factor = 1.0 + params["sign"][rows, r] * self._strength(name, None)
            return getattr(ns, {"Color": "saturation"}.get(name, name.lower()))(sub, factor)
        if name == "Posterize":
            return ns.posterize(sub, int(self._strength(name, None)))
        if name == "Solarize":
            return ns.solarize(sub, self._strength(name, None))
        return getattr(ns, name.lower())(sub)

    def _run(self, ns, xs, params):
        cur = ns.copy(xs)
        for r in range(self.num_ops):
            for k, name in enumerate(_OPS[1:], 1):
                rows = np.flatnonzero(params["op"][:, r] == k)
                if rows.size:
                    cur = ns.put(
                        cur, rows, self._apply_one(ns, ns.take(cur, rows), name, params, rows, r), inplace=True
                    )
        return cur
