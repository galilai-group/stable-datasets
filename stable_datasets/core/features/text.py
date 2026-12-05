"""Text and chunked pre-tokenized 1D sequence feature codecs.

- :class:`Text`: raw UTF-8 text column (captions, transcripts, QA, documents) that travels cleanly
  through ``Storage``, ``PlanLoader``, and multimodal dict collation without breaking vision/audio fusion.
- :class:`Tokens`: chunked pre-tokenized 1D integer token array (``uint16``, ``uint32``, ``int32``, ``int64``)
  encoded via :mod:`stable_datasets.codecs.chunks` so long token streams support 1D partial chunk reads
  through :class:`~stable_datasets.transforms.Regions` and :class:`~stable_datasets.loading.Planner`.
"""

from __future__ import annotations

import os
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa

from ...codecs.chunks import COMPRESSIONS, Chunks
from ...codecs.chunks import encode as encode_chunks
from .base import FeatureType


_VALID_TOKEN_DTYPES = ("uint16", "uint32", "int32", "int64")


class Text(FeatureType):
    """Raw UTF-8 text column feature (captions, transcripts, QA, documents).

    Always decodes to Python ``str`` (or ``None`` for null entries) across ``default``, ``numpy``,
    ``torch``, and ``raw`` formats so text columns pass cleanly alongside image/video/audio tensors
    through ``Storage``, ``PlanLoader``, and dict collation.
    """

    def __init__(self, *, large: bool = True, encoding: str = "utf-8"):
        self.large = bool(large)
        self.encoding = str(encoding)

    def to_arrow_type(self) -> pa.DataType:
        return pa.large_string() if self.large else pa.string()

    def encode(self, value: Any, *, cache_dir: Path | None = None) -> str | None:
        del cache_dir
        if value is None:
            return None
        if isinstance(value, str):
            return value
        if isinstance(value, (bytes, bytearray, memoryview)):
            return bytes(value).decode(self.encoding)
        return str(value)

    def format(
        self,
        value: Any,
        *,
        format_type: str,
        decode_images: bool = True,
        cache_dir: Path | None = None,
    ) -> str | None:
        del format_type, decode_images, cache_dir
        if value is None:
            return None
        if isinstance(value, str):
            return value
        if isinstance(value, (bytes, bytearray, memoryview)):
            return bytes(value).decode(self.encoding)
        return str(value)

    def __repr__(self) -> str:
        if self.large and self.encoding == "utf-8":
            return "Text()"
        return f"Text(large={self.large!r}, encoding={self.encoding!r})"


class Tokens(FeatureType):
    """Chunked pre-tokenized 1D integer token array stored via :class:`~stable_datasets.codecs.Chunks`.

    Each encoded row stores compressed 1D chunks back-to-back in a compact struct:
    ``{"chunks": bytes, "chunk_sizes": list[int], "length": int, "chunk_size": int}``.

    Long token documents can be decoded selectively with :meth:`decode_region` or written to a
    ``Chunks``-indexed binary store via :meth:`write_chunk_store` for byte-range 1D partial-read
    pushdown in :class:`~stable_datasets.loading.Planner` + :class:`~stable_datasets.loading.PlanLoader`.
    """

    def __init__(
        self,
        dtype: str = "uint16",
        *,
        vocab_size: int | None = None,
        eos_token_id: int | None = None,
        pad_token_id: int | None = None,
        chunk_size: int = 4096,
        compression: str = "zstd",
        level: int | None = None,
    ):
        if dtype not in _VALID_TOKEN_DTYPES:
            raise ValueError(f"Tokens dtype must be one of {_VALID_TOKEN_DTYPES}, got {dtype!r}")
        if int(chunk_size) <= 0:
            raise ValueError(f"chunk_size must be positive, got {chunk_size}")
        if compression not in COMPRESSIONS:
            raise ValueError(f"compression must be one of {COMPRESSIONS}, got {compression!r}")
        if vocab_size is not None and int(vocab_size) <= 0:
            raise ValueError(f"vocab_size must be positive, got {vocab_size}")
        self.dtype = str(dtype)
        self.vocab_size = None if vocab_size is None else int(vocab_size)
        self.eos_token_id = None if eos_token_id is None else int(eos_token_id)
        self.pad_token_id = None if pad_token_id is None else int(pad_token_id)
        self.chunk_size = int(chunk_size)
        self.compression = str(compression)
        self.level = None if level is None else int(level)

    def to_arrow_type(self) -> pa.DataType:
        return pa.struct(
            [
                ("chunks", pa.large_binary()),
                ("chunk_sizes", pa.list_(pa.int64())),
                ("length", pa.int64()),
                ("chunk_size", pa.int32()),
            ]
        )

    def _to_1d_array(self, value: Any) -> np.ndarray:
        if hasattr(value, "detach") and hasattr(value, "cpu"):
            value = value.detach().cpu().numpy()
        arr = np.asarray(value)
        if arr.ndim != 1:
            raise ValueError(f"Tokens requires a 1D integer array, got shape {arr.shape}")
        if arr.size > 0 and not np.issubdtype(arr.dtype, np.integer):
            raise TypeError(f"Tokens requires an integer dtype, got {arr.dtype}")
        if arr.size > 0:
            lo, hi = int(arr.min()), int(arr.max())
            info = np.iinfo(self.dtype)
            if self.dtype.startswith("uint") and lo < 0:
                raise ValueError(f"Negative token id {lo} cannot be stored in unsigned dtype {self.dtype!r}")
            if lo < info.min or hi > info.max:
                raise ValueError(
                    f"Token ids [{lo}, {hi}] do not fit dtype {self.dtype!r} ([{info.min}, {info.max}]): "
                    "use a wider dtype"
                )
            if self.vocab_size is not None:
                if lo < 0 or hi >= self.vocab_size:
                    raise ValueError(f"Token ids [{lo}, {hi}] out of bounds for vocab_size={self.vocab_size}")
        return np.ascontiguousarray(arr, dtype=self.dtype)

    def encode_chunks(self, value: Any) -> tuple[list[bytes], dict[str, Any]]:
        """Encode a 1D token sequence into compressed chunks and ``Chunks`` codec metadata."""
        arr = self._to_1d_array(value)
        if arr.shape[0] == 0:
            meta = {
                "shape": (0,),
                "chunk": (self.chunk_size,),
                "dtype": np.dtype(self.dtype).str,
                "compression": self.compression,
            }
            return [], meta
        return encode_chunks(arr, chunk=(self.chunk_size,), compression=self.compression, level=self.level)

    def encode(self, value: Any, *, cache_dir: Path | None = None) -> dict[str, Any] | None:
        del cache_dir
        if value is None:
            return None
        if (
            isinstance(value, Mapping)
            and isinstance(value.get("chunks"), (bytes, bytearray, memoryview))
            and "chunk_sizes" in value
            and "length" in value
        ):
            return {
                "chunks": bytes(value["chunks"]),
                "chunk_sizes": [int(s) for s in value["chunk_sizes"]],
                "length": int(value["length"]),
                "chunk_size": int(value.get("chunk_size", self.chunk_size)),
            }
        blobs, meta = self.encode_chunks(value)
        return {
            "chunks": b"".join(blobs),
            "chunk_sizes": [len(b) for b in blobs],
            "length": int(meta["shape"][0]),
            "chunk_size": int(meta["chunk"][0]),
        }

    def decode_region(self, encoded: Mapping[str, Any], start: int, stop: int) -> np.ndarray:
        """Decode only the overlapping 1D chunks covering ``[start, stop)`` from an encoded ``Tokens`` struct."""
        length = int(encoded["length"])
        csize = int(encoded.get("chunk_size", self.chunk_size))
        lo = max(0, min(int(start), length))
        hi = max(lo, min(int(stop), length))
        if hi <= lo:
            return np.empty(0, dtype=self.dtype)

        chunk_sizes = encoded["chunk_sizes"]
        raw = memoryview(encoded["chunks"])
        first_cid = lo // csize
        last_cid = (hi - 1) // csize

        # Slice only the compressed bytes of overlapping chunks [first_cid, last_cid].
        offsets = np.empty(len(chunk_sizes) + 1, dtype=np.int64)
        offsets[0] = 0
        np.cumsum(chunk_sizes, out=offsets[1:])
        chunks_by_id = {
            cid: bytes(raw[int(offsets[cid]) : int(offsets[cid + 1])]) for cid in range(first_cid, last_cid + 1)
        }
        meta = {
            "shape": (length,),
            "chunk": (csize,),
            "dtype": np.dtype(self.dtype).str,
            "compression": self.compression,
        }
        return Chunks.decode_region(chunks_by_id, meta, np.array([lo, hi], dtype=np.int64))

    def format(
        self,
        value: Any,
        *,
        format_type: str,
        decode_images: bool = True,
        cache_dir: Path | None = None,
    ):
        del decode_images, cache_dir
        if value is None or format_type == "raw":
            return value
        arr = self.decode_region(value, 0, int(value["length"]))
        if format_type == "torch":
            import torch

            # PyTorch lacks comparison/embedding kernels on uint16/uint32; widen unsigned tokens to int64.
            if arr.dtype in (np.uint16, np.uint32):
                return torch.from_numpy(arr.astype(np.int64))
            return torch.from_numpy(np.ascontiguousarray(arr))
        return arr

    def write_chunk_store(
        self,
        path: str | os.PathLike[str],
        sequences: Iterable[Any],
    ):
        """Write pre-tokenized 1D sequences to a chunked binary store for ``Planner(Chunks(), ...)`` pushdown.

        Returns ``(records, source)`` ready for :class:`~stable_datasets.loading.Planner` and
        :class:`~stable_datasets.loading.PlanLoader`.
        """
        from ...loading.plan import Records
        from ...storage.sources import open_source

        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)

        blobs: list[bytes] = []
        shapes: list[tuple[int]] = []
        chunks_cfg: list[tuple[int]] = []
        sizes: list[np.ndarray] = []

        for seq in sequences:
            c_blobs, meta = self.encode_chunks(seq)
            blobs.append(b"".join(c_blobs))
            shapes.append((int(meta["shape"][0]),))
            chunks_cfg.append((int(meta["chunk"][0]),))
            sizes.append(np.array([len(b) for b in c_blobs], dtype=np.int64))

        n = len(blobs)
        pos = np.cumsum([0] + [len(b) for b in blobs[:-1]], dtype=np.int64) if n > 0 else np.zeros(0, np.int64)
        out_path.write_bytes(b"".join(blobs))

        meta_cols = {
            "shape": np.array(shapes, dtype=np.int64).reshape(n, 1),
            "chunk": np.array(chunks_cfg, dtype=np.int64).reshape(n, 1),
        }
        ragged = (
            np.concatenate(sizes).astype(np.int64) if sizes and any(len(s) for s in sizes) else np.zeros(0, np.int64)
        )
        off = np.cumsum([0] + [len(s) for s in sizes], dtype=np.int64)
        records = Records(
            [str(out_path)],
            np.zeros(n, dtype=np.int64),
            pos,
            meta_cols,
            ragged,
            off,
            {"dtype": np.dtype(self.dtype).str, "compression": self.compression},
        )
        return records, open_source(records.files)

    def __repr__(self) -> str:
        parts = [f"dtype={self.dtype!r}"]
        if self.vocab_size is not None:
            parts.append(f"vocab_size={self.vocab_size!r}")
        if self.eos_token_id is not None:
            parts.append(f"eos_token_id={self.eos_token_id!r}")
        if self.pad_token_id is not None:
            parts.append(f"pad_token_id={self.pad_token_id!r}")
        parts.append(f"chunk_size={self.chunk_size!r}")
        if self.compression != "zstd":
            parts.append(f"compression={self.compression!r}")
        return f"Tokens({', '.join(parts)})"
