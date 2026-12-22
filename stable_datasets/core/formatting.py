"""Formatters that convert stored values to user-facing types.

Middle layer of the three-layer split
(:class:`StorageBackend` -> :class:`Formatter` -> :class:`StableDataset`).
Formatters consume the backend's :class:`Columns` (Python values) and emit PIL
images, numpy arrays, torch tensors, or raw Python, never touching files or
storage themselves.
"""

from __future__ import annotations

from pathlib import Path

from .schema import Features, FeatureType


def _zip_cols_to_rows(cols: dict, n: int) -> list[dict]:
    """Build list of row dicts from column-oriented dict."""
    keys = list(cols.keys())
    return [{k: cols[k][i] for k in keys} for i in range(n)]


class Formatter:
    """Converts stored values to the user-facing type of ``format_type``.

    ``None``: Image -> PIL, Array3D -> numpy, scalars -> Python native. ``"numpy"``: Image -> HWC array.
    ``"torch"``: Image -> CHW float32 tensor, arrays and scalars -> tensors. ``"raw"``: values as stored (bytes for
    images and arrays), never decoded.
    """

    def __init__(
        self, format_type: str | None, features: Features, decode_images: bool = True, cache_dir: Path | None = None
    ):
        if format_type not in (None, "raw", "torch", "numpy"):
            raise ValueError(f"Unknown format type: {format_type!r}")
        self.format_type = format_type or "default"
        self.features = features
        self.decode_images = decode_images and format_type != "raw"
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None

    def format_row(self, row: dict) -> dict:
        """Format a single row dict (from backend.get_row)."""
        if self.format_type == "raw":
            return row
        return {name: self._format_value(name, value) for name, value in row.items()}

    def format_batch(self, columns) -> list[dict]:
        """Format a batch (:class:`Columns` from backend.take). Returns list of row dicts.

        Column-first: decode each column in bulk, then zip into per-row dicts at the end.
        """
        if self.format_type == "raw":
            return columns.rows()
        return _zip_cols_to_rows(self._format_columns(columns), columns.num_rows)

    def _format_value(self, name: str, value):
        feat = self.features.get(name)
        if isinstance(feat, FeatureType):
            return feat.format(
                value,
                format_type=self.format_type,
                decode_images=self.decode_images,
                cache_dir=self.cache_dir,
            )
        return value

    def _format_columns(self, cols: dict) -> dict:
        return {name: [self._format_value(name, value) for value in values] for name, values in cols.items()}
