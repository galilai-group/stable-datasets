"""storage._video_build on small synthetic videos (CPU): frames encoded with restart markers decode to Pillow's pixels,
a built store reads back through FrameStore with the right episodes, sizes and labels, corrupt videos are skipped,
and a build resumes but refuses other settings.

    pytest stable_datasets/tests/storage/test_video_build.py
"""

# ruff: noqa: E402  (the imports follow the importorskip checks)

import io
import shutil
import subprocess

import numpy as np
import pytest


lance = pytest.importorskip("lance")
pytest.importorskip("numba")
Image = pytest.importorskip("PIL.Image")

from stable_datasets.codecs import jpeg_restart as codec
from stable_datasets.storage._frame_store import FrameStore
from stable_datasets.storage._video_build import build_store


def test_encode_matches_pillow():
    yy, xx = np.mgrid[:100, :141]
    x = np.stack([np.stack([(xx * 2 + i) % 256, (yy * 3) % 256, ((xx + yy) * (i + 1)) % 256], -1) for i in range(3)])
    buf, off = codec.encode(x.astype(np.uint8), 90)
    info = codec.probe(buf, off)
    _, _, ok = codec.segment_lengths(buf, off, info)
    assert ok.all() and (codec.layout(info) == "4:2:0").all()
    for i in range(3):
        got = np.array(Image.open(io.BytesIO(buf[off[i] : off[i + 1]].tobytes())))
        b = io.BytesIO()
        Image.fromarray(x[i].astype(np.uint8)).save(b, "JPEG", quality=90)
        assert np.array_equal(got, np.array(Image.open(b)))


@pytest.fixture(scope="module")
def videos(tmp_path_factory):
    if shutil.which("ffmpeg") is None:
        pytest.skip("needs ffmpeg")
    pytest.importorskip("torchcodec")
    d = tmp_path_factory.mktemp("videos")
    out = []
    for i, (size, secs) in enumerate([("320x240", 2), ("320x240", 3), ("240x320", 2)]):
        p = d / f"{'ab'[i // 2]}" / f"v{i}.mp4"
        p.parent.mkdir(exist_ok=True)
        subprocess.run(
            ["ffmpeg", "-loglevel", "error", "-y", "-f", "lavfi", "-i", f"testsrc2=size={size}:rate=30",
             "-t", str(secs), "-pix_fmt", "yuv420p", str(p)],
            check=True,
        )  # fmt: skip
        out.append(p)
    bad = d / "b" / "bad.mp4"
    bad.write_bytes(b"not a video")
    return out + [bad]


def test_build_reads_back(videos, tmp_path):
    out = str(tmp_path / "v.lance")
    labels = [0, 0, 1, 1]
    s = build_store(videos, out, short_edge_px=96, fps=15, columns={"label": labels}, cpu=2, nice=0, commit_gb=1e-5)
    assert s["videos"] == 3 and len(s["failed"]) == 1
    t = lance.dataset(out).to_table(columns=["episode_idx", "h", "w", "label"])
    ep, h, w, label = (t.column(k).to_numpy() for k in ("episode_idx", "h", "w", "label"))
    first = np.unique(ep, return_index=True)[1]  # each episode's first row (videos commit as they finish)
    assert np.bincount(ep).tolist() == [30, 45, 30]
    assert (h[first[0]], w[first[0]]) == (96, 128) and (h[first[2]], w[first[2]]) == (128, 96)
    assert label[first].tolist() == [0, 0, 1]
    store = FrameStore(out)
    assert store.format is not None and sorted(store.ep_len) == [30, 30, 45]
    rows = np.array([0, 1, 29, 30, 70])
    fid, pos, size, _, _ = store.descriptors(rows)
    buf = np.empty(int(size.sum()) + 8, np.uint8)
    off, _, _ = store.copy_frames(rows, buf)
    meta = store.take_meta(rows)
    for i in range(len(rows)):
        assert buf[off[i] : off[i + 1]].tobytes() == store.frame(fid[i], pos[i], size[i]).tobytes()
        assert meta["nseg"][i] > 0 and meta["size"][i] == size[i]
    assert meta["seg"].sum() <= size.sum()


def test_build_resumes_and_refuses_other_settings(videos, tmp_path):
    out = str(tmp_path / "v.lance")
    build_store(videos[:2], out, short_edge_px=96, fps=15, cpu=2, nice=0)
    assert len(lance.dataset(out).get_fragments()) == 1  # one commit, one file (not one per video)
    rows = lance.dataset(out).count_rows()
    s = build_store(videos[:2], out, short_edge_px=96, fps=15, cpu=2, nice=0)
    assert s["videos"] == 0 and lance.dataset(out).count_rows() == rows
    with pytest.raises(ValueError, match="was built with"):
        build_store(videos[:2], out, short_edge_px=128, fps=15, cpu=2, nice=0)
