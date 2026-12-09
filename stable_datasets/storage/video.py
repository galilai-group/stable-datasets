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


H264_PRESETS: dict[str, dict] = {
    "fast": {"profile": "baseline", "keyint": 16, "crf": 23},
    "compact": {"profile": "high", "keyint": 32, "crf": 23},
}
"""What each ``VideoStorage`` preset encodes: the H.264 ``profile`` (``"baseline"``: the Triton-decodable subset, with a
slice index; ``"high"``: libx264 High with CABAC, B-frames and one slice per frame, no slice index), ``keyint`` and ``crf``."""
H264_PROFILES = ("baseline", "high")


def resolve_h264(preset: str = "fast", keyint=None, crf=None, profile=None) -> dict:
    """``{"preset", "profile", "keyint", "crf"}``: the preset's values, each replaced by the explicit one given."""
    if preset not in H264_PRESETS:
        raise ValueError(f"VideoStorage preset must be one of {sorted(H264_PRESETS)}, got {preset!r}")
    out = {"preset": preset, **H264_PRESETS[preset]}
    for key, value in (("keyint", keyint), ("crf", crf), ("profile", profile)):
        if value is not None:
            out[key] = value
    if out["profile"] not in H264_PROFILES:
        raise ValueError(f"VideoStorage profile must be one of {H264_PROFILES}, got {out['profile']!r}")
    if out["keyint"] < 1:
        raise ValueError(f"VideoStorage keyint must be >= 1, got {out['keyint']!r}")
    if not 0 <= out["crf"] <= 51:
        raise ValueError(f"VideoStorage crf must be in [0, 51] (libx264), got {out['crf']!r}")
    return out


@register_layout
@dataclass(frozen=True)
class VideoStorage(Storage):
    """How a dataset stores its videos when it is built, for fast clip reads.

        ds = Kinetics400(split="train", storage=VideoStorage(fps=7.5, short_edge=384))               # preset="fast"
        ds = Kinetics400(split="train", storage=VideoStorage("compact", fps=7.5, short_edge=384))    # ~25% smaller
        loader = ds.loader(64, frames=16, stride=1, transforms=Compose(RandomResizedCrop(224), Flip()), workers=8)

    ``codec="h264"`` (the default) keeps one H.264 MP4 per video, re-encoded so that every
    ``keyint``-th frame is a keyframe a clip can start on with no earlier frame decoded and every video coded at one
    size (``canvas``; portrait videos transposed, readers return each video as it was). ``codec="jpeg"`` keeps every frame
    as a JPEG with a restart marker after each MCU, so any part of a frame decodes alone: a sparse spatial and
    temporal region (a tubelet ``PatchMask``) decodes only the frames and blocks it touches.

    ``preset`` p icks how an MP4 store trades decode speed on the GPU against bytes on disk (measured on an H100 NVL,
    256p to 720p, T=16 clips of batch 32):

    =============  =========================  ===========  ======================================================
    ``preset``     H.264                      keyint, crf  loaded on ``device="cuda"`` by
    =============  =========================  ===========  ======================================================
    ``"fast"``     Baseline (CAVLC, no        16, 23       ``gpu_h264`` (Triton), 2.4x to 3.1x faster than NVDEC;
    (default)      B-frames, no deblocking),               it shares the GPU's SMs with the model
                   one slice per macroblock
                   row + a slice index
    ``"compact"``  High (CABAC, B-frames,     32, 23       ``NvdecPool``: the GPU's video engine (16 threads, one
                   one slice per frame)                    CUDA stream each), 15% to 27% fewer bytes, 1% to 10%
                                                           training slowdown (``gpu_h264``: 32% to 69%)
    =============  =========================  ===========  ======================================================

    ``loader`` dispatches on what the store records (its ``profile``), never on a guess: a ``"fast"`` store decodes with
    ``gpu_h264`` on CUDA and a ``"compact"`` one with ``NvdecPool``; with no CUDA, or no CUDA build of ``torchcodec``,
    both decode on the CPU workers with PyAV (one ``PerformanceWarning`` says why, and ``loader.explain()`` says what
    to install). Both are standard MP4s that ffmpeg, PyAV and NVDEC read.

    ``keyint``, ``crf`` and ``profile`` (``"baseline"`` or ``"high"``) override the preset's value; ``None`` keeps it.
    After construction they hold the values in effect, so ``VideoStorage("compact", keyint=16).crf == 23``. Pass
    overrides to the constructor: ``dataclasses.replace(storage, preset=...)`` keeps the already-resolved ones.

    ``loader`` reads the store through the planner (``Planner`` + ``H264`` / ``Mp4Clips`` / ``JpegFrames``): a batch is
    clips, ``frames`` frames ``stride`` apart placed by a :class:`~stable_datasets.loading.ClipWindows` (random by
    default), planned as byte ranges (a ``"fast"`` MP4 clip reads the GOPs it touches, a ``"compact"`` one its
    video's bytes; a JPEG clip the MCUs), then decoded by the fused decode and view paths or the reference
    decoders. The first ``loader`` call indexes the store once into ``_clips.*`` files next to it: small indexes only,
    the planner reads the videos' bytes where Lance keeps them (a JPEG store's frames are not copied).

    Which codec to choose, measured on an H100 with Kinetics-400 at 7.5 fps, 384 px short edge (the whole-frame loader
    alone, 224 x 224 clips of 16 frames): MP4 stores are ~half the size of JPEG ones at
    the same frame rate (about the size of the source MP4s) and load 4,131 clips/s (GPU and CPU decoding) against
    3,369 for JPEG; JPEG stores allow partial decoding, any frame stride when loading, and decode faster on the CPU
    alone. A size check never switches the codec: it is what is asked for.

    fps: frames kept per second, None (default) keeps every frame. The clip stride is fixed then, for H.264, and a
    clip of ``frames`` frames spans ``frames / fps`` seconds: ``fps=7.5`` is every 4th frame of a 30 fps video, and
    cuts the bytes by 30% to 45%. short_edge: the short edge in pixels (None: the source's). crf, keyint, profile:
    libx264's quality, frames between keyframes, and H.264 profile (overriding the preset). canvas: coded size
    ("auto": 16:9 at the short edge; (H, W); None: each video's own). quality: JPEG's.
    """

    layout = "video-store"
    aliases = {
        "mp4": {"codec": "h264"},
        "h264": {"codec": "h264"},
        "compact": {"codec": "h264", "preset": "compact"},
        "jpeg": {"codec": "jpeg"},
    }

    preset: Literal["fast", "compact"] = "fast"
    codec: str = "h264"
    fps: float | None = None
    short_edge: int | None = None
    crf: int | None = None
    keyint: int | None = None
    profile: Literal["baseline", "high"] | None = None
    canvas: str | tuple[int, int] | None = "auto"
    quality: int = 90

    def __post_init__(self):
        from ..codecs.video import check_codec

        check_codec(self.codec)
        for key, value in resolve_h264(self.preset, self.keyint, self.crf, self.profile).items():
            object.__setattr__(self, key, value)
        if isinstance(self.canvas, list):
            object.__setattr__(self, "canvas", tuple(self.canvas))
        if self.fps is not None and not self.fps > 0:
            raise ValueError(f"fps must be positive (or None to keep every frame), got {self.fps!r}")

    def resolved(self) -> dict:
        """The configuration an MP4 store of this storage is built with: ``preset``, ``codec``, ``profile``, ``keyint``,
        ``crf``, ``b_frames`` (per mini-GOP), ``slices`` (``"1/frame"`` or ``"1/mb-row"``), ``slice_index``, ``fps``,
        ``short_edge``, ``canvas``, and ``overrides``: the ``keyint`` / ``crf`` / ``profile`` that differ from the
        preset's."""
        defaults = H264_PRESETS[self.preset]
        return {
            "preset": self.preset,
            "codec": self.codec,
            "profile": self.profile,
            "keyint": self.keyint,
            "crf": self.crf,
            "b_frames": 0 if self.profile == "baseline" else 3,
            "slices": "1/mb-row" if self.profile == "baseline" else "1/frame",
            "slice_index": self.slice_index,
            "fps": self.fps,
            "short_edge": self.short_edge,
            "canvas": self.canvas,
            "overrides": {
                k: getattr(self, k) for k in ("keyint", "crf", "profile") if getattr(self, k) != defaults[k]
            },
        }

    def describe(self) -> str:
        """:meth:`resolved` as one ``key=value`` log line."""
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
            "preset": self.preset,
            "fps": self.fps,
            "short_edge": self.short_edge,
            "crf": self.crf,
            "keyint": self.keyint,
            "profile": self.profile,
            "canvas": self.canvas,
            "quality": self.quality,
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

    def loader(
        self,
        dataset,
        batch_size: int,
        *,
        frames: int = 16,
        stride: int = 1,
        windows=None,
        transforms=None,
        shuffle: bool | str = False,
        seed: int = 0,
        epoch: int = 0,
        sampler=None,
        rank: int | None = None,
        world_size: int | None = None,
        drop_last: bool = False,
        shuffle_options: dict | None = None,
        label: str | None = "label",
        **kwargs,
    ):
        """A :class:`~stable_datasets.loading.PlanLoader` of clips through the planner. Batches hold the clip (key: the
        video column; ``(B, frames, C, H, W)``, or ``(B, frames, H, W, C)`` with ``layout="NHWC"``), ``label`` (a numeric
        per-video field of that name, if the store has one) and the video ``sample_idx``. ``windows``: a
        :class:`~stable_datasets.loading.ClipWindows` (default: random clips of ``frames`` frames ``stride`` apart;
        ``ClipWindows(frames, stride, align="keyframe")`` starts them on the store's keyframes, which decodes up to 1.6x
        faster at ``keyint=32``);
        ``transforms``: a pipeline of :mod:`stable_datasets.transforms`, whose spatial and tubelet ``PatchMask`` ops
        narrow what is decoded and whose
        :class:`~stable_datasets.transforms.UniformTemporalSubsample` (after per-frame ops only) picks the frames to
        decode: ``frames`` is then the window it samples from, and only ``num_frames`` of them are decoded; ``sampler`` draws index rows (default an ``EpochSampler``: each video, or each
        fixed window, once per epoch). The rest are :class:`PlanLoader` arguments."""
        import numpy as np

        from ..codecs import get
        from ..loading import ClipWindows, PlanLoader, Planner, SamplingIndex, coerce_sampler
        from ..loading.engine import _V2_TRANSFORM_TYPES
        from ..loading.locality import layout_from_records, source_bytes
        from ..transforms.compiler import CompiledPipeline
        from ..transforms.random import fold_random_apply
        from ..transforms.sources import resolve_sources
        from ._mp4_store import store_info
        from ._video_records import clip_records
        from .sources import open_source

        backend = dataset._backend
        if dataset._cache_dir is None:
            raise ValueError("VideoStorage.loader needs a dataset read from a store on local disk")
        info = store_info(backend.store_path) if backend.format == "mp4" else None
        codec = "jpeg" if info is None else "h264" if info["slice_index"] else "mp4-clips"
        records = clip_records(dataset._cache_dir, backend.store_path, codec, info)
        videos = np.arange(len(records)) if dataset._indices is None else np.unique(backend._vid[dataset._indices])
        labels = None
        if label is not None:
            found = [v.get("metadata", {}).get(label) for v in backend._videos]
            if all(isinstance(x, int | float) and not isinstance(x, bool) for x in found):
                labels = np.asarray(found)
        windows = windows or ClipWindows(frames, stride)
        windows = windows.resolve(1 if info is None else info["keyint"])
        drawn = windows.index(records.meta["T"][videos], label=None if labels is None else labels[videos])
        index = SamplingIndex(videos[drawn.record], box=drawn.box, label=drawn.label, weight=drawn.weight)
        options = dict(shuffle_options or {})
        shard_bytes = options.pop("shard_bytes", 64 << 20)
        source = open_source(records.files)
        resolved = coerce_sampler(
            sampler,
            num_samples=len(index),
            shuffle=shuffle,
            seed=seed,
            epoch=epoch,
            rank=rank,
            world_size=world_size,
            drop_last=drop_last,
            shards=lambda: layout_from_records(records, index.record, shard_bytes),
            source=source,
            dataset_bytes=lambda: source_bytes(source),
            **options,
        )
        chain = dataset._transform if transforms is None else transforms
        if isinstance(chain, _V2_TRANSFORM_TYPES) and not isinstance(chain, CompiledPipeline):
            chain = resolve_sources(fold_random_apply(chain), features=dataset.features, columns=(backend._column,))
        planner = Planner(
            get("video-jpeg" if codec == "jpeg" else codec),
            records,
            chain,
            index=index,
            sampler=resolved,
            windows=windows,
        )
        loader = PlanLoader(
            planner,
            source,
            batch_size,
            seed=seed,
            epoch=epoch,
            key=backend._column,
            drop_last=drop_last,
            **kwargs,
        )
        if info is not None:
            logging.info(
                f"video loader: decoder={loader.video_decoder()} device={loader.device} codec={planner.codec.name} "
                f"preset={info['preset']} profile={info['profile']} keyint={info['keyint']}"
            )
        return loader
