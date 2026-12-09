"""stable-datasets: datasets stored once as Lance tables and loaded in batches, from local disk or object storage.

``stable_datasets.load_dataset`` (or a builder such as ``images.CIFAR10``) returns a ``StableDataset``; the
subpackages are ``core`` (datasets, schema, builders), ``storage`` (layouts, backends, sources), ``codecs``
(image, video and audio encode/decode), ``transforms`` (ops and fused kernels) and ``loading`` (samplers, the planner
and ``PlanLoader``). The five storage classes, ``PlanLoader`` and ``MixedLoader`` (what ``ds.loader`` and
``DatasetMixer.loader`` return), ``ClipWindows``, the warning classes and ``transforms`` are exported here too.
``auto_tune``, ``stream_shards``, ``write_lance``, ``DatasetMixer``, ``PlanLoader``, ``MixedLoader``, ``ClipWindows``,
the warning classes and ``transforms`` load on first use, so ``import stable_datasets`` stays light.
"""

__version__ = "0.0.0a1"

import importlib
import importlib.util

from . import images, timeseries, video
from .codecs import AudioPrep, ImagePrep, SeriesPrep, TextPrep, VideoPrep
from .core import (
    Array3D,
    Audio,
    BaseDatasetBuilder,
    BuilderConfig,
    ClassLabel,
    DatasetInfo,
    DatasetSource,
    DownloadInfo,
    Features,
    Image,
    Mask,
    MaterializeWarning,
    PerformanceWarning,
    Sequence,
    Series,
    StableDataset,
    StableDatasetDict,
    Text,
    Tokens,
    Value,
    Version,
    Video,
    VideoDecodeConfig,
    VideoDecodeFn,
    VideoDecodeFnBatched,
    VideoRef,
    VideoStorage,
    features,
    infer_storage,
    load_dataset,
)
from .storage import ResizedImageStorage, RowStorage, Storage, TileStorage, VolumeStorage


_LAZY = {
    "auto_tune": ".loading.tuning",
    "stream_shards": ".loading.shards",
    "write_lance": ".storage.lance_writer",
    "DatasetMixer": ".loading.mixing",
    "MixedLoader": ".loading.mixing",
    "PlanLoader": ".loading.engine",
    "ClipWindows": ".loading.sampling",
    "ShmHeadroomWarning": ".loading.scaling",
    "FusionBreakWarning": ".transforms.explain",
    "CompileFallbackWarning": ".transforms.explain",
}
_LAZY_SUBPACKAGES = ("transforms",)
_NEEDS_TORCH = ("DatasetMixer", "MixedLoader", "PlanLoader", "stream_shards")


def __getattr__(name):
    # Lazy exports: each pulls in the planner or loader machinery, so import it on first use and keep
    # ``import stable_datasets`` light.
    if name in _LAZY_SUBPACKAGES:
        return importlib.import_module(f".{name}", __name__)
    if name not in _LAZY:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return getattr(importlib.import_module(_LAZY[name], __name__), name)


def __dir__():
    return sorted({*globals(), *_LAZY, *_LAZY_SUBPACKAGES})


__all__ = [
    "images",
    "features",
    "timeseries",
    "transforms",
    "video",
    "Array3D",
    "Audio",
    "AudioPrep",
    "BaseDatasetBuilder",
    "BuilderConfig",
    "ClassLabel",
    "ClipWindows",
    "CompileFallbackWarning",
    "DatasetInfo",
    "DatasetMixer",
    "DatasetSource",
    "DownloadInfo",
    "Features",
    "FusionBreakWarning",
    "Image",
    "ImagePrep",
    "infer_storage",
    "MaterializeWarning",
    "Mask",
    "MixedLoader",
    "PerformanceWarning",
    "PlanLoader",
    "ResizedImageStorage",
    "RowStorage",
    "Sequence",
    "Series",
    "SeriesPrep",
    "ShmHeadroomWarning",
    "StableDataset",
    "StableDatasetDict",
    "Storage",
    "Text",
    "TextPrep",
    "TileStorage",
    "Tokens",
    "Value",
    "Version",
    "Video",
    "VideoDecodeConfig",
    "VideoDecodeFn",
    "VideoDecodeFnBatched",
    "VideoPrep",
    "VideoRef",
    "VideoStorage",
    "VolumeStorage",
    "auto_tune",
    "load_dataset",
    "stream_shards",
    "write_lance",
]


try:
    _has_torch = importlib.util.find_spec("torch") is not None
except ImportError:
    _has_torch = False
if not _has_torch:  # ``from stable_datasets import *`` must not trip over the names that cannot load without torch
    __all__ = [name for name in __all__ if name not in _NEEDS_TORCH]
