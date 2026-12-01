__version__ = "0.0.0a1"

from . import features, images, timeseries, video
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
    # The auto-tuner pulls in the planner; import it on first use so ``import stable_datasets`` stays light.
    if name == "auto_tune":
        from .tuning import auto_tune

        return auto_tune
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
    "DatasetSource",
    "DownloadInfo",
    "Features",
    "Image",
    "ImagePrep",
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
]
