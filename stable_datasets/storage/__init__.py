"""Storage layouts: how a split is written to its cache and read back.

    from stable_datasets.storage import VideoStorage
    ds = SomethingSomethingV2(split="train", storage=VideoStorage(fps=7.5, short_edge_px=256))

Layouts: ``RowStorage`` (one Lance row per example, the default), ``ResizedImageStorage`` (rows whose images are
reduced restart-coded JPEGs), ``TileStorage`` (slides as a grid of tiles per pyramid level), ``VideoFramesStorage``
(one WebP frame per row), ``VideoStorage`` (a store of MP4s or JPEG frames) and ``VolumeStorage`` (3D volumes as
compressed chunks). A new layout subclasses ``Storage`` and registers with ``register_layout``.
"""

import importlib


_WHERE = {
    "Storage": "base",
    "layout_class": "base",
    "layouts": "base",
    "register_layout": "base",
    "storage_of": "base",
    "ResizedImageStorage": "resized",
    "RowStorage": "rows",
    "TileStorage": "tiles",
    "VideoFramesStorage": "video_frames",
    "VideoStorage": "video",
    "VolumeStorage": "volume",
    "write_lance": "lance_writer",
}

# Names that live outside a same-named attribute of a storage submodule. The shard stream and the 1D pack
# import these from this package.
_EXTERNAL = {
    "SeriesPack": ("stable_datasets.storage.series_pack", "SeriesPack"),
    "ReadStats": ("stable_datasets.storage.series_pack", "ReadStats"),
    "Formatter": ("stable_datasets.core.formatting", "Formatter"),
    "ErrorPolicy": ("stable_datasets.core.quarantine", "ErrorPolicy"),
    "FAILED": ("stable_datasets.core.quarantine", "FAILED"),
    "report": ("stable_datasets.core.quarantine", "report"),
    "ShardFile": ("stable_datasets.storage.sources.shards", "ShardFile"),
    "ShardResolver": ("stable_datasets.storage.sources.shards", "ShardResolver"),
    "check_digest": ("stable_datasets.storage.sources.shards", "check_digest"),
    "detect_format": ("stable_datasets.storage.sources.shards", "detect_format"),
    "MiB": ("stable_datasets.storage.sources._util", "MiB"),
    "TarFormatError": ("stable_datasets.storage.sources.webdataset", "TarFormatError"),
    "TarSample": ("stable_datasets.storage.sources.webdataset", "TarSample"),
    "iter_tar_samples": ("stable_datasets.storage.sources.webdataset", "iter_tar_samples"),
    "open_tar": ("stable_datasets.storage.sources.webdataset", "open_tar"),
    "compression_of": ("stable_datasets.storage.sources.webdataset", "compression_of"),
    "iter_members": ("stable_datasets.storage.sources.webdataset", "iter_members"),
    "split_name": ("stable_datasets.storage.sources.webdataset", "split_name"),
    "SourceStats": ("stable_datasets.storage.sources.stats", "SourceStats"),
}

__all__ = sorted({*_WHERE, *_EXTERNAL, "parquet_shards", "series_pack"})


def __getattr__(name):  # lazy: the schema imports VideoStorage before the layout modules can load
    if name in ("parquet_shards", "series_pack"):
        return importlib.import_module(f"{__name__}.{name}")
    if name in _WHERE:
        return getattr(importlib.import_module(f"{__name__}.{_WHERE[name]}"), name)
    if name in _EXTERNAL:
        module, attr = _EXTERNAL[name]
        return getattr(importlib.import_module(module), attr)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted({*globals(), *_WHERE, *_EXTERNAL, "parquet_shards", "series_pack"})
