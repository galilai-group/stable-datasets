"""Segmentation mask feature codec."""

from __future__ import annotations

import io
from pathlib import Path

from .base import FeatureType


class Mask(FeatureType):
    """Lossless integer or label-map segmentation mask stored as PNG bytes in Arrow.

    Unlike :class:`Image`, ``Mask`` never normalizes pixel values to ``[0, 1]``:
    ``default`` and ``numpy`` formats return a ``np.ndarray`` with exact integer
    labels, and ``torch`` returns a ``torch.Tensor`` with exact integer values.
    """

    def __init__(self, dtype: str | None = None):
        self.dtype = dtype

    def to_arrow_type(self):
        import pyarrow as pa

        return pa.large_binary()

    def encode(self, value, *, cache_dir: Path | None = None) -> bytes | None:
        if value is None:
            return None
        if isinstance(value, bytes):
            return value
        if isinstance(value, str | Path):
            with open(value, "rb") as f:
                return f.read()

        import numpy as np
        from PIL import Image as PILImage

        if isinstance(value, PILImage.Image):
            buf = io.BytesIO()
            value.save(buf, format="PNG")
            return buf.getvalue()
        if isinstance(value, np.ndarray):
            arr = np.asarray(value, dtype=self.dtype) if self.dtype is not None else value
            buf = io.BytesIO()
            PILImage.fromarray(arr).save(buf, format="PNG")
            return buf.getvalue()
        raise TypeError(f"Cannot encode mask of type {type(value)}")

    def format(
        self,
        value,
        *,
        format_type: str,
        decode_images: bool = True,
        cache_dir: Path | None = None,
    ):
        if value is None or format_type == "raw" or not decode_images:
            return value

        import numpy as np
        from PIL import Image as PILImage

        with PILImage.open(io.BytesIO(value)) as img:
            arr = np.array(img, dtype=self.dtype) if self.dtype is not None else np.array(img)
        if format_type == "torch":
            import torch

            return torch.from_numpy(np.ascontiguousarray(arr))
        return arr

    def __repr__(self) -> str:
        return f"Mask(dtype={self.dtype!r})" if self.dtype is not None else "Mask()"
