"""Variable-length time-series feature codec."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import pyarrow as pa

from .base import FeatureType


class Series(FeatureType):
    """Variable-length N-D time-series array (typically ``(T, C)``) stored as compact bytes in Arrow."""

    def __init__(self, dtype: str = "float32"):
        self.dtype = dtype

    def to_arrow_type(self) -> pa.DataType:
        return pa.struct(
            [
                ("values", pa.large_binary()),
                ("shape", pa.list_(pa.int32())),
            ]
        )

    def encode(self, value, *, cache_dir: Path | None = None) -> dict | None:
        if value is None:
            return None
        if isinstance(value, Mapping) and isinstance(value.get("values"), bytes) and "shape" in value:
            return {"values": value["values"], "shape": [int(d) for d in value["shape"]]}
        import numpy as np

        arr = np.ascontiguousarray(value, dtype=self.dtype)
        return {"values": arr.tobytes(), "shape": list(arr.shape)}

    def format(
        self,
        value,
        *,
        format_type: str,
        decode_images: bool = True,
        cache_dir: Path | None = None,
    ):
        if value is None or format_type == "raw":
            return value
        import numpy as np

        arr = np.frombuffer(value["values"], dtype=self.dtype).reshape(tuple(value["shape"])).copy()
        if format_type == "torch":
            import torch

            return torch.from_numpy(arr)
        return arr

    def __repr__(self) -> str:
        return f"Series(dtype='{self.dtype}')"
