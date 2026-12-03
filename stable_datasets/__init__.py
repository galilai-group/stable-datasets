__version__ = "0.0.0a1"

from . import features, images, timeseries, video
from .auto import infer_storage
from .codecs import AudioPrep, ImagePrep, SeriesPrep, TextPrep, VideoPrep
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
from .storage import ResizedImageStorage
from .utils import BaseDatasetBuilder


def __getattr__(name):
    # Lazy exports: each pulls in the planner or loader machinery, so import it on first use and keep
    # ``import stable_datasets`` light.
    if name == "auto_tune":
        from .tuning import auto_tune

        return auto_tune
    if name == "stream_shards":
        from .loading.shards import stream_shards

        return stream_shards
    if name == "write_lance":
        from .storage.lance_writer import write_lance

        return write_lance
    if name == "DatasetMixer":
        from .loading.mixing import DatasetMixer

        return DatasetMixer
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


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
    "DatasetInfo",
    "DatasetMixer",
    "DatasetSource",
    "DownloadInfo",
    "Features",
    "Image",
    "ImagePrep",
    "infer_storage",
    "MaterializeWarning",
    "Mask",
    "PerformanceWarning",
    "ResizedImageStorage",
    "Sequence",
    "Series",
    "SeriesPrep",
    "StableDataset",
    "StableDatasetDict",
    "Text",
    "TextPrep",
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
    "auto_tune",
    "load_dataset",
    "stream_shards",
    "write_lance",
]
