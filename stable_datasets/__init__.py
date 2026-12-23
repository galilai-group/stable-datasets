"""stable-datasets: datasets stored once as Lance tables and decoded in batches, from local disk or object storage.

``stable_datasets.load_dataset`` (or a builder such as ``images.CIFAR10``) returns a ``StableDataset``. The
subpackages are ``core`` (datasets, schema, builders), ``storage`` (layouts, backends, sources), ``codecs``
(image, video and audio encode/decode) and ``loading`` (samplers, decode plans and ``DecodeLoader``).
"""

__version__ = "0.0.0a1"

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
    load_dataset,
)
from .loading import ClipWindows, DecodeLoader
from .storage import ResizedImageStorage, RowStorage, Storage, TileStorage, VolumeStorage, write_lance


__all__ = [
    "images",
    "features",
    "timeseries",
    "video",
    "Array3D",
    "Audio",
    "AudioPrep",
    "BaseDatasetBuilder",
    "BuilderConfig",
    "ClassLabel",
    "ClipWindows",
    "DatasetInfo",
    "DatasetSource",
    "DecodeLoader",
    "DownloadInfo",
    "Features",
    "Image",
    "ImagePrep",
    "MaterializeWarning",
    "Mask",
    "PerformanceWarning",
    "ResizedImageStorage",
    "RowStorage",
    "Sequence",
    "Series",
    "SeriesPrep",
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
    "load_dataset",
    "write_lance",
]
