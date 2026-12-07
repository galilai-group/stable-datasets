"""``UniformTemporalSubsample``: ``num_frames`` evenly spaced frames of a clip, decoded alone by a video store."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any

import numpy as np

from .base import Op, upload_param


def _check_num_frames(num_frames: Any) -> int:
    if isinstance(num_frames, bool) or not isinstance(num_frames, (int, np.integer)):
        raise ValueError(f"num_frames must be a positive integer, got {num_frames!r}")
    if num_frames <= 0:
        raise ValueError(f"num_frames must be positive, got {num_frames}")
    return int(num_frames)


@lru_cache(maxsize=1024)
def _indices(num_frames: int, length: int) -> np.ndarray:
    try:
        import torch
    except ImportError:
        if num_frames == 1:
            return np.zeros(1, dtype=np.int64)
        # torch.linspace runs in float32 and its ``long()`` truncates: the same arithmetic without torch.
        step = np.float32(length - 1) / np.float32(max(num_frames - 1, 1))
        i = np.arange(num_frames, dtype=np.float32)
        half = num_frames // 2
        out = np.where(i < half, step * i, np.float32(length - 1) - step * (np.float32(num_frames - 1) - i))
        idx = out.astype(np.int64)
    else:
        idx = torch.linspace(0, length - 1, num_frames).long().numpy()
    return idx


def uniform_temporal_indices(num_frames: int, length: int) -> np.ndarray:
    """The ``num_frames`` frame indices of a clip of ``length`` frames, ``torch.linspace(0, length - 1, num_frames).long()``.

    This is the selection of ``pytorchvideo.transforms.UniformTemporalSubsample``. ``num_frames == 1`` keeps the first
    frame and ``num_frames > length`` repeats frames. Returns a new ``(num_frames,)`` int64 array.
    """
    num_frames = _check_num_frames(num_frames)
    length = int(length)
    if length <= 0:
        raise ValueError(f"cannot subsample a clip with {length} frames")
    return _indices(num_frames, length).copy()


def _kind(x: Any) -> str:
    mod = type(x).__module__
    if mod.startswith("torch"):
        return "torch"
    if mod.startswith(("jax", "jaxlib")):
        return "jax"
    if isinstance(x, np.ndarray):
        return "numpy"
    return "other"


def take_frames(x: Any, idx: np.ndarray, dim: int) -> Any:
    """``x`` with axis ``dim`` replaced by its entries ``idx``: a torch tensor, jax array or numpy array (any device)."""
    kind = _kind(x)
    if kind == "torch":
        return x.index_select(dim, upload_param(idx, x.device, dtype=_torch_long()))
    if kind == "jax":
        import jax.numpy as jnp

        return jnp.take(x, jnp.asarray(idx), axis=dim)
    return np.take(np.asarray(x), idx, axis=dim)


def _torch_long():
    import torch

    return torch.long


@dataclass(frozen=True)
class UniformTemporalSubsample(Op):
    """Keep ``num_frames`` evenly spaced frames of a clip: indices ``torch.linspace(0, T - 1, num_frames).long()``.

    The selection of ``pytorchvideo.transforms.UniformTemporalSubsample``. A clip of ``T`` frames gives ``num_frames``
    frames spanning the first to the last; ``num_frames == 1`` keeps the first frame, ``num_frames == T`` is the
    identity, and ``num_frames > T`` repeats frames. A clip with no frames (or ``num_frames <= 0``) raises
    ``ValueError``.

    ``temporal_dim`` is the frame axis of one sample: ``0`` for the library's ``(T, C, H, W)`` clips (a negative value
    counts from the end, ``-4`` is the same axis). A batched tensor has the batch first, so a non-negative
    ``temporal_dim`` shifts by one. The op takes torch tensors (CPU or CUDA), numpy arrays and JAX arrays, and a batch
    of clips of different lengths as a list.

    **Decode pushdown.** In a ``VideoStorage`` loader the op does not subsample a decoded clip: the loader's planner
    draws the same ``linspace(0, frames - 1, num_frames)`` positions inside each clip window and reads and decodes
    only those ``num_frames`` frames (an MP4 clip the GOPs they sit in, a JPEG clip their MCUs), so the remaining
    frames are never turned into pixels. That needs ``temporal_dim=0`` (the frame axis) and nothing before the op that
    reads other frames of the clip (spatial ops, ``Normalize`` and per-frame photometry are fine;
    ``ColorJitter(contrast_pivot="view")`` is not). Spatial ops after it (``RandomResizedCrop``, ``Flip``,
    ``ColorJitter``, ``Normalize``, ``PatchMask``) fuse as if it were not there. ``explain()`` reports it.

        loader = ds.loader(32, frames=64, transforms=Compose(UniformTemporalSubsample(8), RandomResizedCrop(224)))
    """

    num_frames: int
    temporal_dim: int = field(default=0, kw_only=True)
    source: str | tuple[str, ...] | None = field(default=None, kw_only=True)
    target: str | tuple[str, ...] | None = field(default=None, kw_only=True)
    default_source = "video"
    modalities = ("video",)
    pointwise = True

    def __post_init__(self) -> None:
        object.__setattr__(self, "num_frames", _check_num_frames(self.num_frames))
        if isinstance(self.temporal_dim, bool) or not isinstance(self.temporal_dim, (int, np.integer)):
            raise ValueError(f"temporal_dim must be an integer, got {self.temporal_dim!r}")
        object.__setattr__(self, "temporal_dim", int(self.temporal_dim))
        self._validate_keys()

    def indices(self, length: int) -> np.ndarray:
        """The frames this op keeps of a clip of ``length`` frames."""
        return uniform_temporal_indices(self.num_frames, length)

    @property
    def is_frame_axis(self) -> bool:
        """Whether ``temporal_dim`` names the frame axis of a ``(T, C, H, W)`` clip (what decode pushdown needs)."""
        return self.temporal_dim in (0, -4)

    def _axis(self, ndim: int, *, batched: bool) -> int:
        dim = self.temporal_dim
        rank = ndim - 1 if batched else ndim
        if not -rank <= dim < rank:
            raise ValueError(f"temporal_dim={dim} is out of range for a {rank}-D {'batch' if batched else 'sample'}")
        return dim + 1 if batched and dim >= 0 else dim

    def _subsample(self, x: Any, *, batched: bool) -> Any:
        if isinstance(x, (list, tuple)) and not batched:
            if self.temporal_dim != 0:
                raise ValueError("a list of frames is subsampled along its first axis (temporal_dim=0)")
            return type(x)(x[int(j)] for j in self.indices(len(x)))
        shape = getattr(x, "shape", None)
        if shape is None:
            x = np.asarray(x)
            shape = x.shape
        axis = self._axis(len(shape), batched=batched)
        length = int(shape[axis])
        idx = self.indices(length)
        if length == self.num_frames:
            return x
        return take_frames(x, idx, axis)

    def apply(self, x, params, i, origin=None, *, key=None, interpolation=None):
        return self._subsample(x, batched=False)

    def apply_batch_tensor(self, xs, params, origins=None, *, key=None, interpolation=None):
        if isinstance(xs, (list, tuple)):
            items = [self._subsample(x, batched=False) for x in xs]
            if items and all(getattr(v, "shape", None) == getattr(items[0], "shape", 0) for v in items):
                return _stack(items)
            return items
        return self._subsample(xs, batched=True)

    def signature(self) -> tuple:
        return ("UniformTemporalSubsample", self.num_frames, self.temporal_dim)


def _stack(items: list) -> Any:
    kind = _kind(items[0])
    if kind == "torch":
        import torch

        return torch.stack(items, dim=0)
    if kind == "jax":
        import jax.numpy as jnp

        return jnp.stack(items, axis=0)
    if kind == "numpy":
        return np.stack(items, axis=0)
    return items


def _reads_across_frames(node: Any) -> str | None:
    """The name of the first op under ``node`` whose output at one frame depends on other frames of the clip."""
    from ..multiview import MultiView
    from ..node import Node, walk
    from .convert import RGB, ToImage
    from .fitted import FittedOp
    from .photometric import ColorJitter, GaussianBlur, Grayscale, Normalize, Solarize
    from .spatial import CenterCrop, Flip, RandomCrop, RandomResizedCrop, Resize

    per_frame = (
        RandomResizedCrop, Resize, CenterCrop, RandomCrop, Flip, Normalize, Grayscale, Solarize, GaussianBlur,
        ToImage, RGB, FittedOp,
    )  # fmt: skip
    if not isinstance(node, Node):
        return type(node).__name__
    for n in walk(node):
        if isinstance(n, MultiView):
            return "MultiView"
        if n.children():
            continue
        if isinstance(n, ColorJitter):
            if n.contrast > 0.0 and n.contrast_pivot == "view":
                return "ColorJitter(contrast_pivot='view')"
        elif not isinstance(n, per_frame):
            return type(n).__name__
    return None


def pushdown_site(ops: Sequence[Any]) -> tuple[int | None, str | None]:
    """``(index, None)`` of the ``UniformTemporalSubsample`` in ``ops`` a video store can decode only the frames of, or
    ``(None, reason)`` when ``ops`` has one that cannot be pushed down, or ``(None, None)`` when it has none.

    The op must be the only one, name the frame axis, write the key it reads, and follow only ops that treat every frame
    alone (so choosing the frames first changes nothing).
    """
    sites = [i for i, op in enumerate(ops) if isinstance(op, UniformTemporalSubsample)]
    if not sites:
        return None, None
    if len(sites) > 1:
        return None, "several UniformTemporalSubsample ops in one pipeline"
    i = sites[0]
    op = ops[i]
    if len(op.sources) != 1 or op.targets != op.sources:
        return None, "UniformTemporalSubsample must read and write one key"
    if not op.is_frame_axis:
        return (
            None,
            f"temporal_dim={op.temporal_dim} is not the frame axis of a (T, C, H, W) clip (use temporal_dim=0)",
        )
    for before in ops[:i]:
        blocker = _reads_across_frames(before)
        if blocker is not None:
            return None, f"{blocker} before UniformTemporalSubsample reads across the frames of the clip"
    return i, None
