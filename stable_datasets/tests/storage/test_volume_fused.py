"""The volume gather helper: truncated chunks and windows that leave the volume."""

from __future__ import annotations

import numpy as np
import pytest


torch = pytest.importorskip("torch")
volume_gather = pytest.importorskip("stable_datasets.codecs.volume_gather")
pytestmark = pytest.mark.skipif(volume_gather.native() is None, reason="needs the C helper (a C compiler)")


def test_the_kernel_refuses_a_raw_chunk_shorter_than_its_decoded_size():
    """A truncated raw chunk is an error, never an over-read of the bytes after it."""
    lib = volume_gather.native()
    vol = np.arange(64, dtype=np.float32).reshape(4, 4, 4)
    blob = np.frombuffer(vol.tobytes(), np.uint8)
    off, length = np.zeros(1, np.int64), np.array([vol.nbytes - 4], np.int64)
    out = torch.zeros((1, 4, 4, 4))
    spec = volume_gather.GatherSpec((4, 4, 4), (4, 4, 4), 1, 4, 4, (4, 4, 4), (0, 0, 0), (1, 1, 1), 64)
    args = (np.zeros((1, 3), np.int64), np.zeros(1, np.int64))
    with pytest.raises(RuntimeError, match="shorter than its decoded size"):
        volume_gather.gather(lib, out, blob, off, length, spec, *args)
    length[0] = vol.nbytes
    assert volume_gather.gather(lib, out, blob, off, length, spec, *args) == 1
    np.testing.assert_array_equal(out[0].numpy(), vol)


def test_the_kernel_zeroes_a_missing_chunk_and_a_window_past_the_volume():
    """Chunks the plan did not fetch read as zeros and voxels outside the volume are zero."""
    lib = volume_gather.native()
    shape, chunk = (8, 8, 8), (4, 4, 4)
    vol = np.arange(512, dtype=np.float32).reshape(shape)
    blobs, off, length = [], np.full(8, -1, np.int64), np.zeros(8, np.int64)
    at = 0
    for cell in range(8):
        if cell == 3:
            continue
        z, y, x = np.unravel_index(cell, (2, 2, 2))
        raw = np.ascontiguousarray(vol[z * 4 : z * 4 + 4, y * 4 : y * 4 + 4, x * 4 : x * 4 + 4]).tobytes()
        off[cell], length[cell] = at, len(raw)
        blobs.append(raw)
        at += len(raw)
    blob = np.frombuffer(b"".join(blobs), np.uint8)
    out = torch.full((1, 8, 8, 8), 123.0)
    spec = volume_gather.GatherSpec(shape, chunk, 1, 4, 4, (8, 8, 8), (0, 0, 0), (1, 1, 1), 512)
    got = volume_gather.gather(lib, out, blob, off, length, spec, np.zeros((1, 3), np.int64), np.zeros(1, np.int64))
    assert got == 7
    want = vol.copy()
    want[0:4, 4:8, 4:8] = 0.0
    np.testing.assert_array_equal(out[0].numpy(), want)
    shifted = volume_gather.GatherSpec(shape, chunk, 1, 4, 4, (8, 8, 8), (-3, 0, 20), (1, 1, -1), 512)
    out.fill_(123.0)
    volume_gather.gather(lib, out, blob, off, length, shifted, np.zeros((1, 3), np.int64), np.zeros(1, np.int64))
    ref = np.zeros((8, 8, 8), np.float32)
    zz, yy, xx = np.indices((8, 8, 8))
    src_z, src_x = -3 + zz, 20 - xx
    in_missing = (src_z >= 0) & (src_z < 4) & (yy >= 4) & (src_x >= 4) & (src_x < 8)
    for jz in range(8):
        for jx in range(8):
            vz, vx = -3 + jz, 20 - jx
            if 0 <= vz < 8 and 0 <= vx < 8:
                ref[jz, :, jx] = vol[vz, :, vx]
    ref[in_missing] = 0.0
    np.testing.assert_array_equal(out[0].numpy(), ref)
