"""3D volume feature: chunked, compressed voxel arrays with spacing and affine, one Arrow struct per volume."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa

from ..codecs.chunks import COMPRESSIONS
from ..codecs.volume import (
    VolumeData,
    VolumePrep,
    chunk_shape,
    decode_region,
    encode_volume,
    load_volume,
)
from ..codecs.volume import foreground_points as _foreground_points
from .base import FeatureType


_KINDS = ("image", "label")
_DTYPES = ("bool", "uint8", "int8", "uint16", "int16", "int32", "int64", "float16", "float32", "float64")


class Volume(FeatureType):
    """A 3D (``(D, H, W)``) or channelled (``(C, D, H, W)``) volume stored as a grid of compressed chunks, so a crop
    decompresses only the chunks it touches (see :class:`~stable_datasets.storage.VolumeStorage`).

    Accepts a numpy array or tensor, ``{"array", "spacing", "affine"}``, a nibabel image, or the path of a NIfTI
    file (``.nii`` / ``.nii.gz``, needs ``nibabel``) or a DICOM series (a directory, needs ``pydicom``).
    dtype: the stored dtype. channels: None for ``(D, H, W)`` volumes, else the channel count of ``(C, D, H, W)`` ones.
    chunk: chunk edge (or three edges) in voxels. compression: ``"zstd"``, ``"lz4"``, ``"zlib"`` or ``"none"``
    (``level``: its level). spacing: target voxel spacing in mm along (D, H, W); volumes read with another spacing
    are resampled (trilinear; nearest neighbour for ``kind="label"``). kind: ``"label"`` for segmentation masks
    (integer classes; the write also records up to ``foreground_points`` foreground voxels per class for the
    :class:`~stable_datasets.loading.Foreground` sampler).
    """

    def __init__(
        self,
        dtype: str = "float32",
        *,
        channels: int | None = None,
        chunk: int | tuple[int, int, int] = 64,
        compression: str = "zstd",
        level: int | None = None,
        spacing: float | tuple[float, float, float] | None = None,
        kind: str = "image",
        foreground_points: int = 64,
    ):
        if dtype not in _DTYPES:
            raise ValueError(f"Volume dtype must be one of {_DTYPES}, got {dtype!r}")
        if compression not in COMPRESSIONS:
            raise ValueError(f"compression must be one of {COMPRESSIONS}, got {compression!r}")
        if kind not in _KINDS:
            raise ValueError(f"kind must be one of {_KINDS}, got {kind!r}")
        if channels is not None and int(channels) < 1:
            raise ValueError(f"channels must be positive or None, got {channels!r}")
        if kind == "label" and (np.dtype(dtype).kind not in "iub" or channels not in (None, 1)):
            raise ValueError(
                "a label Volume holds integer classes in one channel: use an integer dtype, channels=None"
            )
        if int(foreground_points) < 1:
            raise ValueError(f"foreground_points must be positive, got {foreground_points!r}")
        self.dtype = str(dtype)
        self.channels = None if channels is None else int(channels)
        self.chunk = chunk_shape(chunk)
        self.compression = str(compression)
        self.level = None if level is None else int(level)
        self.kind = kind
        self.foreground_points = int(foreground_points)
        self.prep = VolumePrep(spacing=spacing, dtype=self.dtype, order=0 if kind == "label" else 1)
        self.spacing = self.prep.spacing

    def replace(self, **settings) -> Volume:
        """A copy with some settings changed (``VolumeStorage`` uses it to apply its own)."""
        kw = {"dtype": self.dtype, "channels": self.channels, "chunk": self.chunk, "compression": self.compression,
              "level": self.level, "spacing": self.spacing, "kind": self.kind,
              "foreground_points": self.foreground_points}  # fmt: skip
        return Volume(**{**kw, **settings})

    @property
    def array_spec(self) -> dict[str, Any]:
        """What a reader needs of the array besides each row: dtype, channel count and compression."""
        return {"dtype": np.dtype(self.dtype).str, "channels": self.channels or 1, "compression": self.compression}

    def to_arrow_type(self) -> pa.DataType:
        return pa.struct(
            [
                ("chunks", pa.large_binary()),
                ("chunk_sizes", pa.list_(pa.int64())),
                ("shape", pa.list_(pa.int32())),
                ("spacing", pa.list_(pa.float64())),
                ("affine", pa.list_(pa.float64())),
                ("fg_classes", pa.list_(pa.int32())),
                ("fg_counts", pa.list_(pa.int64())),
                ("fg_coords", pa.list_(pa.int32())),
            ]
        )

    def encode(self, value: Any, *, cache_dir: Path | None = None) -> dict[str, Any] | None:
        del cache_dir
        if value is None:
            return None
        if isinstance(value, Mapping) and "chunks" in value and "chunk_sizes" in value:
            return dict(value)
        vol = self.prep(load_volume(value))
        array = vol.array
        if self.channels is None and array.ndim != 3:
            raise ValueError(f"Volume(channels=None) stores (D, H, W) volumes, got shape {array.shape}")
        if self.channels is not None and (array.ndim != 4 or array.shape[0] != self.channels):
            raise ValueError(f"Volume(channels={self.channels}) stores (C, D, H, W) volumes, got shape {array.shape}")
        blobs, meta = encode_volume(array, self.chunk, self.compression, self.level)
        classes, counts, coords = _foreground_points(array, self.foreground_points) if self.kind == "label" else (
            np.zeros(0, np.int32), np.zeros(0, np.int64), np.zeros(0, np.int32))  # fmt: skip
        return {
            "chunks": b"".join(blobs),
            "chunk_sizes": [len(b) for b in blobs],
            "shape": list(meta["shape"]),
            "spacing": [] if vol.spacing is None else [float(s) for s in vol.spacing],
            "affine": [] if vol.affine is None else [float(a) for a in np.asarray(vol.affine).reshape(-1)],
            "fg_classes": classes.tolist(),
            "fg_counts": counts.tolist(),
            "fg_coords": coords.reshape(-1).tolist(),
        }

    def meta_of(self, value: Mapping[str, Any]) -> dict[str, Any]:
        """The codec meta (shape, chunk, channels, dtype, compression) of an encoded value."""
        return {"shape": tuple(int(s) for s in value["shape"]), "chunk": self.chunk, **self.array_spec}

    def decode_region(self, value: Mapping[str, Any], box=None) -> np.ndarray:
        """``box`` (starts then stops in D, H, W; default: all) of an encoded volume, decompressing only the chunks it
        touches: ``(D, H, W)``, or ``(C, D, H, W)`` for a channelled volume."""
        meta = self.meta_of(value)
        shape = np.asarray(meta["shape"], np.int64)
        box = np.concatenate([np.zeros(3, np.int64), shape]) if box is None else np.asarray(box, np.int64)
        sizes = np.asarray(value["chunk_sizes"], np.int64)
        ends = np.cumsum(sizes)
        raw = memoryview(value["chunks"])
        from ..codecs.base import grid_cover

        ids = grid_cover(shape[None], np.asarray(meta["chunk"])[None], np.clip(box, 0, np.tile(shape, 2))[None]).ids
        chunks = {int(i): bytes(raw[int(ends[i] - sizes[i]) : int(ends[i])]) for i in ids}
        out = decode_region(chunks, meta, box)
        return out[0] if self.channels is None else out

    def decode(self, value: Mapping[str, Any]) -> VolumeData:
        """The whole volume of an encoded value with its voxel spacing and affine."""
        spacing, affine = value.get("spacing") or None, value.get("affine") or None
        return VolumeData(
            self.decode_region(value),
            None if spacing is None else tuple(spacing),
            None if affine is None else np.asarray(affine, np.float64).reshape(4, 4),
        )

    def format(
        self,
        value: Any,
        *,
        format_type: str,
        decode_images: bool = True,
        cache_dir: Path | None = None,
    ):
        del cache_dir
        if value is None or format_type == "raw" or not decode_images:
            return value
        if format_type == "volume":
            return self.decode(value)
        arr = self.decode_region(value)
        if format_type == "torch":
            import torch

            return torch.from_numpy(arr)
        return arr

    def __repr__(self) -> str:
        parts = [f"dtype={self.dtype!r}"]
        if self.channels is not None:
            parts.append(f"channels={self.channels}")
        parts.append(f"chunk={self.chunk}")
        parts.append(f"compression={self.compression!r}")
        if self.level is not None:
            parts.append(f"level={self.level}")
        if self.spacing is not None:
            parts.append(f"spacing={self.spacing}")
        if self.kind != "image":
            parts.append(f"kind={self.kind!r}")
        return f"Volume({', '.join(parts)})"
