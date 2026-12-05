"""``pin_ahead`` (threaded page-locking of a CUDA loader's batches) with the batches the other GPU paths hand over:
the volume chunk-bytes batch (``codec_stage="bytes"``: ``empty_bytes`` shared or pinned staging), the Restart-JPEG
clip batch (``JpegClipBatch`` of a ``CanvasPlan``) and the H.264 clip batch (``H264Batch``), each plain and packed
into one shared buffer. Pinning is replaced by a recording stand-in, so this runs on a machine without CUDA."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from stable_datasets.codecs.gpu_jpeg import CanvasGroup, CanvasPlan
from stable_datasets.codecs.video_decode import H264Batch, JpegClipBatch
from stable_datasets.loading.stages import PackedStaged, StagedBatch, empty_bytes, map_tensors, pack_staged, pin_ahead


@pytest.fixture
def fake_pinning(monkeypatch):
    """``Tensor.pin_memory`` copies and remembers the copy's storage; ``is_pinned`` looks it up."""
    pinned: set[int] = set()
    copies: list[int] = []

    def key(t):
        return t.untyped_storage().data_ptr()

    def pin_memory(self, *a, **k):
        out = self.clone()
        pinned.add(key(out))
        copies.append(self.numel())
        return out

    monkeypatch.setattr(torch.Tensor, "pin_memory", pin_memory)
    monkeypatch.setattr(torch.Tensor, "is_pinned", lambda self, *a, **k: key(self) in pinned)
    return pinned, copies


def _canvas_plan(n=2):
    groups = tuple(
        CanvasGroup(
            key=bytes([g]),
            header=b"\xff\xd8",
            scale=1,
            mh_s=8,
            mw_s=8,
            ch=3,
            buf_off=np.arange(n, dtype=np.int64) + g,
            buf_len=np.full(n, 5, np.int64),
            out_off=np.arange(n, dtype=np.int64) * 64,
        )
        for g in range(2)
    )
    return CanvasPlan(
        shape=(n, 16, 16, 3),
        origins=np.zeros((n, 2), np.int64),
        boxes=np.zeros((n, 4), np.int64),
        channels=np.full(n, 3, np.int64),
        scales=np.ones(n, np.int64),
        full_shapes=np.full((n, 2), 16, np.int64),
        groups=groups,
    )


def _h264(n=2):
    return H264Batch(
        np.arange(n * 4 * 4, dtype=np.int32).reshape(-1, 4),
        (4, 4, 0),
        np.arange(n * 3, dtype=np.int32).reshape(n, 3),
        np.ones((n, 8), np.int32),
    ).to_tensors()


def _volume_bytes(i):
    buf = empty_bytes(1 << 20, pinned=False)  # a worker's batch: shared memory
    buf.view(torch.uint8)[:] = i % 251
    return StagedBatch("codec", index=i, plan={"slim": i}, buf=buf, piece_start=torch.arange(8, dtype=torch.int64) + i)


def _jpeg_clips(i):
    buf = torch.full((1 << 20,), i % 251, dtype=torch.uint8)
    return StagedBatch(
        "codec",
        index=i,
        plan={"slim": i},
        buf=buf,
        piece_start=torch.zeros(0, dtype=torch.int64),
        canvas=JpegClipBatch(_canvas_plan().to_tensors()),
        views=torch.arange(32, dtype=torch.int32) + i,
    )


def _h264_clips(i):
    buf = torch.full((1 << 20,), i % 251, dtype=torch.uint8)
    return StagedBatch(
        "codec",
        index=i,
        plan={"slim": i},
        buf=buf,
        piece_start=torch.zeros(0, dtype=torch.int64),
        canvas=_h264(),
        views=torch.arange(32, dtype=torch.int32) + i,
    )


def _view_batch(i):
    return StagedBatch(
        "view",
        index=i,
        src={"image": torch.full((4, 3, 8, 8), i % 251, dtype=torch.uint8), "mask": torch.ones(4, 2, 2)},
        params=[{"start": np.arange(4)}],
        extras={"label": torch.arange(4) + i},
    )


def _hybrid_batch(i):
    return StagedBatch(
        "hybrid",
        index=i,
        src={"canvas": torch.full((4, 16, 16, 3), i % 251, dtype=torch.uint8)},
        params=[{"boxes": np.zeros((4, 4), np.int64)}],
        extras={"record": torch.arange(4) + i},
    )


def _tensors(obj):
    out = []
    map_tensors(obj, lambda t: out.append(t) or t)
    return out


MAKERS = {"volume-bytes": _volume_bytes, "jpeg-clips": _jpeg_clips, "h264-clips": _h264_clips}
SRC_MAKERS = {"view": _view_batch, "hybrid": _hybrid_batch}


@pytest.mark.parametrize("packed", [False, True], ids=["plain", "packed"])
@pytest.mark.parametrize("kind", MAKERS)
def test_every_tensor_of_a_staged_batch_is_pinned_and_unchanged(fake_pinning, kind, packed):
    pinned, _ = fake_pinning
    make = MAKERS[kind]
    want, got = make(3), make(3)
    if packed:
        got = pack_staged(got)
        assert isinstance(got, PackedStaged), "the small tensors travel as one buffer"
    out = got.pin_memory()
    assert isinstance(out, StagedBatch) and out.kind == "codec" and out.index == 3
    tensors = _tensors(out)
    assert tensors and all(t.untyped_storage().data_ptr() in pinned for t in tensors), "every tensor is page-locked"
    for a, b in zip(_tensors(want), tensors):
        assert a.dtype == b.dtype and torch.equal(a, b)


@pytest.mark.parametrize("packed", [False, True], ids=["plain", "packed"])
@pytest.mark.parametrize("kind", SRC_MAKERS)
def test_the_source_tensors_of_a_view_or_hybrid_batch_are_pinned_and_unchanged(fake_pinning, kind, packed):
    pinned, _ = fake_pinning
    make = SRC_MAKERS[kind]
    want, got = make(5), make(5)
    if packed:
        got = pack_staged(got)
        assert isinstance(got, PackedStaged)
    out = got.pin_memory()
    assert isinstance(out, StagedBatch) and out.kind == kind and out.index == 5
    name = "image" if kind == "view" else "canvas"
    assert out.src[name].untyped_storage().data_ptr() in pinned and out.src[name].is_pinned()
    assert not out.src[name].is_cuda
    for a, b in zip(_tensors(want), _tensors(out)):
        assert a.dtype == b.dtype and torch.equal(a, b)
    assert all(t.untyped_storage().data_ptr() in pinned for t in _tensors(out))


def test_staging_that_is_already_pinned_is_not_copied_again(fake_pinning, monkeypatch):
    pinned, copies = fake_pinning
    buf = torch.empty(1 << 20, dtype=torch.uint8)
    pinned.add(buf.untyped_storage().data_ptr())  # workers=0: empty_bytes(pinned=True) read the chunks into it
    staged = StagedBatch("codec", plan=None, buf=buf, piece_start=torch.zeros(4, dtype=torch.int64))
    out = staged.pin_memory()
    assert out.buf.untyped_storage().data_ptr() == buf.untyped_storage().data_ptr()
    assert copies == [4], "only the 4-element piece table was copied"


def test_pin_ahead_streams_the_three_kinds_in_order_with_workers_style_packing(fake_pinning):
    pinned, _ = fake_pinning
    items = []
    for i in range(9):
        staged = [_volume_bytes(i), _jpeg_clips(i), _h264_clips(i)][i % 3]
        items.append(pack_staged(staged) if i % 2 else staged)
    out = list(pin_ahead(iter(items), "cpu", threads=3))
    assert [o.index for o in out] == list(range(9))
    for o in out:
        assert all(t.untyped_storage().data_ptr() in pinned for t in _tensors(o))
        assert int(o.buf[0]) == o.index % 251, "the bytes survived the threaded copy"
        if isinstance(o.canvas, JpegClipBatch):
            assert all(isinstance(g.buf_off, torch.Tensor) for g in o.canvas.frames.groups)
