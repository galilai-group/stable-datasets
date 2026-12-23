"""Core: the dataset class, schema and feature types, builders, caching and materialization.

Everything here is re-exported by ``stable_datasets``. ``core`` imports ``storage`` and ``codecs``.
"""

from . import features
from .dataset import StableDataset, StableDatasetDict
from .fallbacks import PerformanceWarning
from .load import load_dataset
from .materialize import MaterializeWarning
from .schema import (
    Array3D,
    Audio,
    BuilderConfig,
    ClassLabel,
    DatasetInfo,
    DatasetSource,
    DownloadInfo,
    Features,
    Image,
    Mask,
    Sequence,
    Series,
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
)
from .utils import BaseDatasetBuilder


__all__ = [
    "Array3D",
    "Audio",
    "BaseDatasetBuilder",
    "BuilderConfig",
    "ClassLabel",
    "DatasetInfo",
    "DatasetSource",
    "DownloadInfo",
    "Features",
    "Image",
    "MaterializeWarning",
    "Mask",
    "PerformanceWarning",
    "Sequence",
    "Series",
    "StableDataset",
    "StableDatasetDict",
    "Text",
    "Tokens",
    "Value",
    "Version",
    "Video",
    "VideoDecodeConfig",
    "VideoDecodeFn",
    "VideoDecodeFnBatched",
    "VideoRef",
    "VideoStorage",
    "features",
    "load_dataset",
]
