"""The GPU H.264 path's data-moving kernels (escape-byte removal on the device, the fused RGB canvas), run on the CPU by
Triton's interpreter, against their NumPy references. The parse and reconstruction kernels need a GPU
(test_gpu_h264.py); these need neither a GPU nor a CUDA build of torch.

    pytest stable_datasets/tests/codecs/test_gpu_h264_interpreter.py      (needs triton and ffmpeg)

Triton reads TRITON_INTERPRET when it is imported, so each check runs in a fresh interpreter.
"""

import os
import shutil
import subprocess
import sys
import textwrap

import pytest


pytest.importorskip("triton")
pytest.importorskip("torch")


def run(code):
    p = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(code)],
        env={**os.environ, "TRITON_INTERPRET": "1"},
        capture_output=True,
        text=True,
    )
    assert p.returncode == 0, p.stdout + p.stderr


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")
def test_prepare_device_equals_the_host_preparation():
    """Escape bytes removed and slices word-padded on the device give the host path's words, slice table and frame
    schedule, for a clip that starts on the second keyframe of a store-encoded video."""
    run(
        """
        import numpy as np, torch
        from stable_datasets.transforms.kernels import gpu_h264
        from stable_datasets.storage._mp4_store import encode, read_slice_index, slice_index

        rng = np.random.default_rng(0)
        base = rng.integers(0, 256, (1, 48, 80, 3), dtype=np.uint8)
        frames = np.clip(base + rng.integers(-40, 40, (12, 48, 80, 3)), 0, 255).astype(np.uint8)
        data = encode([frames], 48, 80, 30, crf=12)
        n, H, W, coff, offs, rec = read_slice_index(slice_index(data))
        first, count = 4, 8
        r = rec[first : first + count]
        table = np.empty((count * H, 4), np.int32)
        table[:, 0] = (offs[first : first + count, None].astype(np.int64) + r["off"]).reshape(-1)
        table[:, 1] = r["size"].reshape(-1)
        table[:, 2] = r["data_bit"].reshape(-1)
        table[:, 3] = r["qp_i"].reshape(-1)
        dev = gpu_h264.prepare_device(np.frombuffer(data, np.uint8), table, (H, W, coff), device="cpu")
        ref = gpu_h264.prepare([(data, first, count)])
        assert (dev.info.numpy()[:, 1:] == ref.info[:, 1:]).all()
        start = dev.info.numpy()[:, 0].astype(np.int64) * 4
        assert (np.diff(start) == np.diff(ref.info[:, 0].astype(np.int64) * 4)).all()
        assert np.array_equal(dev.data.numpy()[: len(ref.data)], ref.data)
        assert (dev.ref_of == ref.ref_of).all() and (dev.step == ref.step).all()
        """
    )


def test_to_canvas_equals_yuv420_to_rgb():
    """The canvas kernel writes ``yuv420_to_rgb``'s pixels of each clip's box (transposed back for portrait videos),
    zeros for frames that were not decoded and beyond a box."""
    run(
        """
        import numpy as np, torch
        from stable_datasets.codecs.video import yuv420_to_rgb
        from stable_datasets.transforms.kernels import gpu_h264

        rng = np.random.default_rng(0)
        F, HP, WP, T = 5, 48, 64, 3
        Y = torch.from_numpy(rng.integers(0, 256, (F, HP, WP), dtype=np.uint8))
        C = torch.from_numpy(rng.integers(0, 256, (F, 2, HP // 2, WP // 2), dtype=np.uint8))
        # h, w, transposed, y0, x0, bh, bw: a landscape clip with a sub-box, and a turned one (coded 47 x 59)
        geo = np.array([[45, 61, 0, 3, 5, 37, 45, 0], [47, 59, 1, 2, 4, 28, 40, 0]], np.int32)
        rows = np.array([[0, 1, -1], [2, 3, 4]], np.int32)
        out = torch.zeros(2, T, 37, 45, 3, dtype=torch.uint8)
        gpu_h264.to_canvas(Y, C[:, 0], C[:, 1], torch.from_numpy(rows), torch.from_numpy(geo), out, block=32)
        for i in range(2):
            h, w, turned, y0, x0, bh, bw, _ = geo[i]
            for j in range(T):
                got = out[i, j].numpy()
                if rows[i, j] < 0:
                    assert not got.any()
                    continue
                f = rows[i, j]
                y, u, v = Y[f].numpy()[:h, :w], C[f, 0].numpy()[: (h + 1) // 2, : (w + 1) // 2], C[f, 1].numpy()[: (h + 1) // 2, : (w + 1) // 2]
                box = (x0, y0, x0 + bw, y0 + bh) if turned else (y0, x0, y0 + bh, x0 + bw)
                ref = yuv420_to_rgb(y, u, v, box)
                ref = ref.transpose(1, 0, 2) if turned else ref
                assert np.array_equal(got[:bh, :bw], ref)
                assert not got[bh:].any() and not got[:, bw:].any()
        """
    )


def test_decode_scratch_pool_is_reused_and_only_grows():
    run(
        """
        import torch
        from stable_datasets.transforms.kernels import gpu_h264

        a = gpu_h264._buffers("cpu", 8, 2, 3, 16)
        b = gpu_h264._buffers("cpu", 6, 2, 3, 12)  # a smaller batch: views of the same memory
        assert a[5].data_ptr() == b[5].data_ptr() and b[5].shape[0] == 6 and b[3].shape[0] == 12
        c = gpu_h264._buffers("cpu", 11, 2, 3, 16)  # past the pool (8 frames + 25%): one reallocation, with headroom
        assert c[5].shape[0] == 11 and c[5].data_ptr() != a[5].data_ptr()
        d = gpu_h264._buffers("cpu", 12, 2, 3, 16)  # ... which the next slightly larger batch fits in
        assert d[5].data_ptr() == c[5].data_ptr()
        e = gpu_h264._buffers("cpu", 4, 3, 3, 12)  # another geometry replaces the pool
        assert e[5].shape == (4, 48, 48)
        """
    )
