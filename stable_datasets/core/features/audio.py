"""Audio waveform feature codec."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import pyarrow as pa

from .base import FeatureType


class Audio(FeatureType):
    """Variable-length audio waveform plus sampling rate stored as compact bytes in Arrow.

    Encoded values are structs ``{"array": bytes, "shape": list[int], "sample_rate": int}``.
    Formatted samples return ``{"array": np.ndarray | torch.Tensor, "sample_rate": int}``
    (or raw struct dicts for ``format_type="raw"``).
    """

    def __init__(self, sample_rate: int | None = None, dtype: str = "float32"):
        self.sample_rate = sample_rate
        self.dtype = dtype

    def to_arrow_type(self) -> pa.DataType:
        return pa.struct(
            [
                ("array", pa.large_binary()),
                ("shape", pa.list_(pa.int32())),
                ("sample_rate", pa.int32()),
            ]
        )

    def encode(self, value, *, cache_dir: Path | None = None) -> dict | None:
        if value is None:
            return None
        import numpy as np

        if isinstance(value, Mapping):
            raw = value["array"]
            sr = int(value.get("sample_rate", self.sample_rate))
            if isinstance(raw, bytes) and "shape" in value:
                return {"array": raw, "shape": [int(d) for d in value["shape"]], "sample_rate": sr}
            arr = np.ascontiguousarray(raw, dtype=self.dtype)
        else:
            if self.sample_rate is None:
                raise ValueError(
                    "Audio.encode requires a dict with 'array' and 'sample_rate' when sample_rate is unset."
                )
            arr = np.ascontiguousarray(value, dtype=self.dtype)
            sr = int(self.sample_rate)
        return {"array": arr.tobytes(), "shape": list(arr.shape), "sample_rate": sr}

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

        arr = np.frombuffer(value["array"], dtype=self.dtype).reshape(tuple(value["shape"])).copy()
        sr = int(value["sample_rate"])
        if format_type == "torch":
            import torch

            return {"array": torch.from_numpy(arr), "sample_rate": sr}
        return {"array": arr, "sample_rate": sr}

    def __repr__(self) -> str:
        return f"Audio(sample_rate={self.sample_rate!r}, dtype='{self.dtype}')"
