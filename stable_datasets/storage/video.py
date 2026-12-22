"""The video store layout (``video-store``): the video column built as an MP4 or restart-JPEG store.

The schema imports VideoStorage, so this module imports only the standard library at import time.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from loguru import logger as logging

from .base import Storage, register_layout


if TYPE_CHECKING:
    from ..core.cache import CacheOpenResult, LanceCacheMeta
    from ..core.schema import Features


H264_PROFILES = ("baseline", "high")
PROFILE_DEFAULTS: dict[str, dict] = {
    "baseline": {"keyint": 16, "crf": 23},
    "high": {"keyint": 32, "crf": 23},
}
"""What each H.264 ``profile`` encodes when ``keyint`` and ``crf`` are left unset.

``"baseline"``: CAVLC, no B-frames, no deblocking, one slice per macroblock row and a slice index. ``gpu_h264``
decodes it. ``"high"``: libx264 High with CABAC, B-frames and one slice per frame, no slice index. ``NvdecPool``
decodes it. Both are standard MP4s.
"""


def resolve_profile(profile: str = "baseline", keyint=None, crf=None) -> dict:
    """``{"profile", "keyint", "crf"}``: the profile's defaults, each replaced by the explicit value given."""
    if profile not in PROFILE_DEFAULTS:
        raise ValueError(f"VideoStorage profile must be one of {H264_PROFILES}, got {profile!r}")
    defaults = PROFILE_DEFAULTS[profile]
    out = {
        "profile": profile,
        "keyint": defaults["keyint"] if keyint is None else int(keyint),
        "crf": defaults["crf"] if crf is None else int(crf),
    }
    if out["keyint"] < 1:
        raise ValueError(f"VideoStorage keyint must be >= 1, got {out['keyint']!r}")
    if not 0 <= out["crf"] <= 51:
        raise ValueError(f"VideoStorage crf must be in [0, 51] (libx264), got {out['crf']!r}")
    return out


@register_layout
@dataclass(frozen=True)
class VideoStorage(Storage):
    """How a dataset stores its videos when it is built, for fast clip reads.

        ds = Kinetics400(split="train", storage=VideoStorage(fps=7.5, short_edge_px=384))
        ds = Kinetics400(split="train", storage=VideoStorage(profile="high", fps=7.5, short_edge_px=384))

    ``codec="h264"`` (the default) keeps one H.264 MP4 per video. ``profile="baseline"`` (the default) is the
    Triton-decodable subset: a keyframe every ``keyint`` frames (16), ``crf`` 23, one slice per macroblock row and a
    slice index. ``profile="high"`` is libx264 High (CABAC, B-frames, one slice per frame, keyint 32): fewer bytes,
    decoded by NVDEC or PyAV. ``codec="jpeg"`` keeps every frame as a JPEG with a restart marker every
    ``restart_interval`` MCUs (1: each MCU decodes alone).

    ``keyint`` and ``crf`` replace the profile's defaults. After construction they hold the values in effect, so
    ``VideoStorage(profile="high").keyint == 32`` and ``VideoStorage(profile="high", keyint=16).crf == 23``.

    ``fps``: frames kept per second, None keeps every frame. ``short_edge_px``: the short edge in pixels (None: the
    source's). ``quality``: JPEG quality. ``canvas``: coded size (``"auto"``: 16:9 at the short edge; ``(H, W)``;
    None: each video's own).
    """

    layout = "video-store"
    aliases = {
        "mp4": {"codec": "h264"},
        "h264": {"codec": "h264"},
        "jpeg": {"codec": "jpeg"},
        "baseline": {"codec": "h264", "profile": "baseline"},
        "high": {"codec": "h264", "profile": "high"},
    }

    codec: str = "h264"
    profile: Literal["baseline", "high"] = "baseline"
    short_edge_px: int | None = None
    keyint: int | None = None
    crf: int | None = None
    fps: float | None = None
    quality: int = 90
    restart_interval: int = 1
    canvas: str | tuple[int, int] | None = "auto"

    def __post_init__(self):
        from ..codecs.video import check_codec

        check_codec(self.codec)
        if self.short_edge_px is not None and not (isinstance(self.short_edge_px, int) and self.short_edge_px >= 1):
            raise ValueError(f"short_edge_px must be a positive int or None, got {self.short_edge_px!r}")
        if not (isinstance(self.restart_interval, int) and self.restart_interval >= 1):
            raise ValueError(f"restart_interval must be an int >= 1, got {self.restart_interval!r}")
        if not (isinstance(self.quality, int) and 1 <= self.quality <= 100):
            raise ValueError(f"quality must be an int in [1, 100], got {self.quality!r}")
        for key, value in resolve_profile(self.profile, self.keyint, self.crf).items():
            object.__setattr__(self, key, value)
        if isinstance(self.canvas, list):
            object.__setattr__(self, "canvas", tuple(self.canvas))
        if self.fps is not None and not self.fps > 0:
            raise ValueError(f"fps must be positive (or None to keep every frame), got {self.fps!r}")

    def resolved(self) -> dict:
        """The configuration an MP4 store of this storage is built with.

        Keys: ``codec``, ``profile``, ``keyint``, ``crf``, ``b_frames`` (per mini-GOP), ``slices`` (``"1/frame"`` or
        ``"1/mb-row"``), ``slice_index``, ``fps``, ``short_edge_px``, ``canvas``, ``quality``, ``restart_interval``,
        and ``overrides``: the ``keyint`` / ``crf`` that differ from the profile's defaults.
        """
        defaults = PROFILE_DEFAULTS[self.profile]
        return {
            "codec": self.codec,
            "profile": self.profile,
            "keyint": self.keyint,
            "crf": self.crf,
            "b_frames": 0 if self.profile == "baseline" else 3,
            "slices": "1/mb-row" if self.profile == "baseline" else "1/frame",
            "slice_index": self.slice_index,
            "fps": self.fps,
            "short_edge_px": self.short_edge_px,
            "canvas": self.canvas,
            "quality": self.quality,
            "restart_interval": self.restart_interval,
            "overrides": {k: getattr(self, k) for k in ("keyint", "crf") if getattr(self, k) != defaults[k]},
        }

    def describe(self) -> str:
        """:meth:`resolved` as one ``key=value`` line."""
        return " ".join(f"{k}={v}" for k, v in self.resolved().items())

    @property
    def slice_index(self) -> bool:
        """Whether the store keeps the per-macroblock-row slice index ``gpu_h264`` decodes from (``profile="baseline"``)."""
        return self.profile == "baseline"

    @property
    def format(self) -> str:
        """The store format name (``Video(storage=...)``, the build's ``--format``): ``"mp4"`` or ``"jpeg"``."""
        return "mp4" if self.codec == "h264" else "jpeg"

    @classmethod
    def from_features(cls, features: Features) -> VideoStorage | None:
        from ..core.features.video import Video

        return next(
            (f.settings for f in features.values() if isinstance(f, Video) and f.storage in Video.STORES), None
        )

    def spec(self, features: Features) -> dict:
        """The ``materialize`` options that mean this layout: ``{video column: VideoPrep options}``."""
        from ..core.features.video import Video

        options = {
            "codec": self.codec,
            "profile": self.profile,
            "fps": self.fps,
            "short_edge_px": self.short_edge_px,
            "crf": self.crf,
            "keyint": self.keyint,
            "canvas": self.canvas,
            "quality": self.quality,
            "restart_interval": self.restart_interval,
        }
        columns = [name for name, f in features.items() if isinstance(f, Video)]
        if not columns:
            raise ValueError("VideoStorage needs a Video column")
        return {name: dict(options) for name in columns}

    def apply(self, features: Features) -> Features:
        from ..core.features.video import Video
        from ..core.schema import Features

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
        from ..core.cache import CacheOpenResult, _check_format_version, _check_schema_fingerprint
        from .backends.video_store import VideoStoreBackend

        backend = VideoStoreBackend(uri=cache_dir, **{"storage_options": storage_options, **backend_kwargs})
        _check_format_version(backend.metadata)
        _check_schema_fingerprint(backend.metadata["schema_fingerprint"], features, cache_dir)
        return CacheOpenResult(
            backend=backend, num_rows=backend.num_rows, layout=cls.layout, metadata=backend.metadata
        )

    def decode_session(
        self,
        dataset,
        *,
        frames: int | None = 16,
        stride: int = 1,
        windows=None,
        columns=None,
        shuffle: bool | str = False,
        seed: int = 0,
        epoch: int = 0,
        sampler=None,
        rank: int | None = None,
        world_size: int | None = None,
        drop_last: bool = False,
        label: str | None = "label",
        **kwargs,
    ):
        """A :class:`~stable_datasets.loading.decode_loader.DecodeSession` of clips.

        ``windows`` is a :class:`~stable_datasets.loading.sampling.ClipWindows`. The default is random clips of
        ``frames`` frames ``stride`` apart. ``sampler`` draws index rows (default an ``EpochSampler``: each video, or
        each fixed window, once per epoch).
        """
        import numpy as np

        from ..codecs import get
        from ..loading.sampling import ClipWindows, SamplingIndex, coerce_sampler
        from ._mp4_store import store_info
        from ._video_records import clip_records
        from .sources import open_source

        del columns  # the video column is the store's column; row columns are not planned here
        backend = dataset._backend
        if dataset._cache_dir is None:
            raise ValueError("VideoStorage.decode_session needs a dataset read from a store on local disk")
        info = store_info(backend.store_path) if backend.format == "mp4" else None
        codec_name = "jpeg" if info is None else "h264" if info["slice_index"] else "mp4-clips"
        records = clip_records(dataset._cache_dir, backend.store_path, codec_name, info)
        videos = np.arange(len(records)) if dataset._indices is None else np.unique(backend._vid[dataset._indices])
        labels = None
        if label is not None:
            found = [v.get("metadata", {}).get(label) for v in backend._videos]
            if all(isinstance(x, int | float) and not isinstance(x, bool) for x in found):
                labels = np.asarray(found)
        windows = windows or ClipWindows(16 if frames is None else int(frames), int(stride))
        windows = windows.resolve(1 if info is None else info["keyint"])
        drawn = windows.index(records.meta["T"][videos], label=None if labels is None else labels[videos])
        index = SamplingIndex(videos[drawn.record], box=drawn.box, label=drawn.label, weight=drawn.weight)
        source = open_source(records.files, storage_options=kwargs.get("storage_options"))
        resolved = coerce_sampler(
            sampler,
            num_samples=len(index),
            shuffle=shuffle,
            seed=seed,
            epoch=epoch,
            rank=rank,
            world_size=world_size,
            drop_last=drop_last,
        )
        from ..loading.decode_loader import DecodeSession

        session = DecodeSession(
            get("video-jpeg" if codec_name == "jpeg" else codec_name),
            records,
            index,
            source,
            resolved,
            backend._column,
            windows,
        )
        if info is not None:
            logging.info(f"video decode: codec={session.codec.name} profile={info['profile']} keyint={info['keyint']}")
        return session
