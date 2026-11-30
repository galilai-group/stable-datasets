"""The video store layout (``video-store``): the video column built as an MP4 or restart-JPEG store.

The schema imports VideoStorage, so this module imports only the standard library at import time.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from .base import Storage, register_layout


if TYPE_CHECKING:
    from ..cache import CacheOpenResult, LanceCacheMeta
    from ..schema import Features


@register_layout
@dataclass(frozen=True)
class VideoStorage(Storage):
    """How a dataset stores its videos when it is built, for fast clip reads.

    ``format="mp4"`` (the default) keeps one H.264 MP4 per video, re-encoded so that every ``keyint``-th frame is a
    keyframe a clip can start on with no earlier frame decoded, every video coded at one size (``canvas``; portrait
    videos transposed, readers return each video as it was) and decodable on the GPU (``fast.gpu_h264``) as well as
    by ffmpeg or NVDEC. ``format="jpeg"`` keeps every frame as a JPEG with a restart marker after each MCU, so any
    part of a frame decodes alone (partial decoding: the token loader).

    Which to choose, measured on an H100 with Kinetics-400 at 7.5 fps, 384 px short edge (the whole-frame loader
    alone, 224 x 224 clips of 16 frames): MP4 stores are ~half the size of JPEG ones at
    the same frame rate (about the size of the source MP4s) and load 4,131 clips/s (GPU and CPU decoding) against
    3,369 for JPEG; JPEG stores allow partial decoding, any frame stride when loading, and decode faster on the CPU
    alone. A size check never switches the format: it is what is asked for.

    fps, short_edge: frames kept per second (the clip stride is fixed then, for MP4) and the short edge in pixels
    (None: the source's). crf, keyint, canvas: MP4's libx264 quality, frames between keyframes, coded size ("auto":
    16:9 at the short edge; (H, W); None: each video's own). quality: JPEG's.
    """

    layout = "video-store"
    aliases = {"mp4": {"format": "mp4"}, "jpeg": {"format": "jpeg"}}

    format: str = "mp4"
    fps: float | None = None
    short_edge: int | None = None
    crf: int = 18
    keyint: int = 4
    canvas: str | tuple[int, int] | None = "auto"
    quality: int = 90

    def __post_init__(self):
        if self.format not in ("mp4", "jpeg"):
            raise ValueError(f"VideoStorage.format must be 'mp4' or 'jpeg', got {self.format!r}.")
        if self.keyint < 1 or self.crf < 0:
            raise ValueError("VideoStorage needs keyint >= 1 and crf >= 0.")
        if isinstance(self.canvas, list):
            object.__setattr__(self, "canvas", tuple(self.canvas))

    @classmethod
    def from_features(cls, features: Features) -> VideoStorage | None:
        from ..features.video import Video

        return next(
            (f.settings for f in features.values() if isinstance(f, Video) and f.storage in Video.STORES), None
        )

    def apply(self, features: Features) -> Features:
        from ..features.video import Video
        from ..schema import Features

        return Features(
            (name, Video(storage=self.format, allowed_extensions=f.allowed_extensions, settings=self))
            if isinstance(f, Video) else (name, f)
            for name, f in features.items()
        )  # fmt: skip

    def write(self, generator, features, cache_dir, *, lineage=None, storage_options=None) -> LanceCacheMeta:
        from ._video_store import write_video_store_cache

        return write_video_store_cache(
            generator, features, cache_dir, lineage=lineage, storage_options=storage_options
        )

    @classmethod
    def open(cls, cache_dir, features, metadata, *, backend_kwargs, storage_options=None) -> CacheOpenResult:
        from ..backends.video_store import VideoStoreBackend
        from ..cache import CacheOpenResult, _check_format_version, _check_schema_fingerprint

        backend = VideoStoreBackend(uri=cache_dir, **{"storage_options": storage_options, **backend_kwargs})
        _check_format_version(backend.metadata)
        _check_schema_fingerprint(backend.metadata["schema_fingerprint"], features, cache_dir)
        return CacheOpenResult(
            backend=backend, num_rows=backend.num_rows, layout=cls.layout, metadata=backend.metadata
        )

    def loader(
        self,
        dataset,
        batch_size: int,
        *,
        frames: int | None = None,
        stride: int | None = None,
        **kwargs,
    ):
        """Return a unified :class:`~stable_datasets.loading.PlanLoader` yielding decoded video clip batches."""
        from ..features.video import Video
        from ..loading import PlanLoader
        from ..schema import VideoDecodeConfig

        video_col = next((k for k, f in dataset.features.items() if isinstance(f, Video)), None)
        ds = dataset
        if video_col is not None:
            cur_cfg = ds._video_decode_config
            if cur_cfg is not None:
                upd = {}
                if frames is not None:
                    upd["num_frames"] = int(frames)
                if stride is not None:
                    upd["frame_stride"] = int(stride)
                if upd:
                    ds = ds.set_video_decode(cur_cfg, **upd)
            else:
                num_frames = int(frames) if frames is not None else int(getattr(ds._backend, "window_length", 1))
                frame_stride = int(stride) if stride is not None else int(getattr(ds._backend, "frame_skip", 0)) + 1
                cfg = VideoDecodeConfig(
                    column=video_col,
                    num_frames=num_frames,
                    frame_stride=frame_stride,
                    layout="TCHW",
                    dtype="float32",
                    scale="zero_one",
                    output="torch",
                )
                if ds._indices is None:
                    ds = ds.set_video_decode(cfg)
                else:
                    ds = ds._shallow_copy(_video_decode_config=cfg)
        return PlanLoader.from_dataset(ds, batch_size, **kwargs)
