"""Video prep: a short-GOP, downscaled MP4 (or a restart-JPEG frame list) from a source video.

    VideoPrep.prepare("clip.mkv", short_edge=256, fps=8, keyint=4)       # MP4 bytes, a keyframe every 4 frames
    VideoPrep.prepare("clip.mkv", format="jpeg", short_edge=256)         # one restart-coded JPEG per frame

The options are those of :class:`~stable_datasets.storage.VideoStorage`, which builds a whole dataset's video store
the same way (``storage()``); ``__call__`` runs one video through that builder's encoder. Needs a video decoder
(``torchcodec`` or ``decord``) and, for MP4, ``ffmpeg``.
"""

from __future__ import annotations

import os
import tempfile
from dataclasses import dataclass
from pathlib import Path

from .prepare import Prep


@dataclass(frozen=True)
class VideoPrep(Prep):
    """format: ``"mp4"`` or ``"jpeg"``. fps: frames kept per second. short_edge: the short edge in pixels. keyint:
    frames between MP4 keyframes. crf: libx264 quality (MP4). quality: JPEG quality (``"jpeg"``). canvas: the MP4's
    coded size (``"auto"``: 16:9 at the short edge; (H, W); None: each video's own)."""

    feature = "Video"
    stored_format = "raw"

    format: str = "mp4"
    fps: float | None = None
    short_edge: int | None = None
    keyint: int = 4
    crf: int = 18
    quality: int = 90
    canvas: str | tuple[int, int] | None = "auto"

    def __post_init__(self):
        if isinstance(self.canvas, list):
            object.__setattr__(self, "canvas", tuple(self.canvas))
        if self.fps is not None and not self.fps > 0:
            raise ValueError(f"fps must be positive, got {self.fps!r}")
        if self.short_edge is not None and not (isinstance(self.short_edge, int) and self.short_edge >= 1):
            raise ValueError(f"short_edge must be a positive int, got {self.short_edge!r}")
        if not (isinstance(self.quality, int) and 1 <= self.quality <= 100):
            raise ValueError(f"quality must be an int in [1, 100], got {self.quality!r}")
        self.storage()  # the VideoStorage checks the rest

    def storage(self):
        """The :class:`~stable_datasets.storage.VideoStorage` with these options."""
        from ..storage.video import VideoStorage

        return VideoStorage(
            format=self.format,
            fps=self.fps,
            short_edge=self.short_edge,
            crf=self.crf,
            keyint=self.keyint,
            canvas=self.canvas,
            quality=self.quality,
        )

    def __call__(self, raw):
        from ..storage._mp4_store import default_canvas
        from ..storage._video_build import encode_video

        canvas = default_canvas(self.short_edge) if self.canvas == "auto" else self.canvas
        mp4 = {"crf": self.crf, "keyint": self.keyint, "canvas": list(canvas) if canvas else None}
        with tempfile.TemporaryDirectory() as tmp:
            path = str(raw) if isinstance(raw, str | Path) else _write(tmp, raw)
            task = (0, path, self.short_edge, self.fps, self.quality, "auto", 1, mp4 if self.format == "mp4" else None)
            _, out, error = encode_video(task)
        if error is not None:
            raise RuntimeError(f"preparing the video failed: {error}")
        if self.format == "mp4":
            return out[1]
        buf, off = out[0], out[1]
        return [buf[off[i] : off[i + 1]].tobytes() for i in range(len(off) - 1)]


def _write(tmp: str, data: bytes) -> str:
    path = os.path.join(tmp, "video.mp4")
    with open(path, "wb") as f:
        f.write(data)
    return path
