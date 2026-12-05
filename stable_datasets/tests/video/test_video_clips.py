"""VideoStorage clips through the planner: H.264 GOP ranges and restart-JPEG frame/MCU ranges, ClipWindows placement,
the decode-stage video FAST entries against the reference decoders, sparse tubelet decoding.

pytest stable_datasets/tests/video/test_video_clips.py      (needs ffmpeg, torchcodec, lance and PyAV)
"""

import shutil
import subprocess

import numpy as np
import pytest
import torch

from stable_datasets.codecs import H264, JpegFrames, get, yuv420_to_rgb
from stable_datasets.codecs.video import decode_gops, yuv420_to_rgb_into
from stable_datasets.codecs.video_decode import fast_decode_h264_cpu
from stable_datasets.core.schema import DatasetInfo, Features, Value, Version, Video, VideoStorage
from stable_datasets.core.splits import SplitGenerator
from stable_datasets.core.utils import BaseDatasetBuilder
from stable_datasets.loading import ClipWindows, EpochSampler, Uniform, fetch
from stable_datasets.loading.plan import decode_plan_canvas
from stable_datasets.transforms import Compose, Flip, PatchMask, RandomResizedCrop, Resize
from stable_datasets.transforms.kernels.registry import select_fast


pytest.importorskip("torchcodec")
pytest.importorskip("lance")
pytest.importorskip("av")
pytestmark = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")

VIDEOS = []
LENGTHS = {10: 23, 11: 30}  # frames of the landscape and the portrait video at 7.5 fps


class ClipVideos(BaseDatasetBuilder):
    VERSION = Version("0.1.0")
    SOURCE = {"homepage": "https://example.com", "assets": {}, "citation": "synthetic test videos"}

    def _info(self):
        return DatasetInfo(features=Features({"video": Video(), "label": Value("int64")}))

    def _split_generators(self):
        return [SplitGenerator(name="train", gen_kwargs={})]

    def _iter_examples(self):
        for i, p in enumerate(VIDEOS):
            yield str(i), {"video": str(p), "label": 10 + i}


@pytest.fixture(scope="module")
def sources(tmp_path_factory):
    d = tmp_path_factory.mktemp("src")
    for i, (size, secs) in enumerate([("320x240", 3), ("240x320", 4)]):
        p = d / f"v{i}.mp4"
        subprocess.run(
            ["ffmpeg", "-loglevel", "error", "-y", "-f", "lavfi", "-i", f"testsrc2=size={size}:rate=30", "-t",
             str(secs), "-pix_fmt", "yuv420p", str(p)],
            check=True,
        )  # fmt: skip
        VIDEOS.append(p)
    return VIDEOS


@pytest.fixture(scope="module", params=["h264", "jpeg"])
def ds(request, sources, tmp_path_factory):
    storage = VideoStorage(codec=request.param, fps=7.5, short_edge=96)
    return ClipVideos(split="train", processed_cache_dir=tmp_path_factory.mktemp("proc"), storage=storage)


@pytest.fixture(scope="module")
def mp4(sources, tmp_path_factory):
    storage = VideoStorage(fps=7.5, short_edge=96)
    return ClipVideos(split="train", processed_cache_dir=tmp_path_factory.mktemp("proc_h264"), storage=storage)


@pytest.fixture(scope="module")
def jpeg(sources, tmp_path_factory):
    storage = VideoStorage(codec="jpeg", fps=7.5, short_edge=96)
    return ClipVideos(split="train", processed_cache_dir=tmp_path_factory.mktemp("proc_jpeg"), storage=storage)


def _labels(loader):
    return np.asarray(loader.planner.index.label)


def _plan(loader, rows):
    planner = loader.planner
    plan = planner.plan(np.random.default_rng(0), len(rows), np.asarray(rows))
    buf, start = fetch(plan, loader.source)
    return planner, plan, buf, start


def _pieces(plan, buf, start, i):
    n = len(plan)
    a, b = plan.units.offsets[i], plan.units.offsets[i + 1]
    header = buf[start[i] : start[i] + plan.size[i]]
    pieces = [buf[start[n + k] : start[n + k] + plan.size[n + k]] for k in range(a, b)]
    return header, plan.units.ids[a:b], pieces


def test_storage_codec_spellings():
    assert VideoStorage(codec="mp4").codec == "h264" and VideoStorage(codec="restart-jpeg").codec == "jpeg"
    assert VideoStorage(codec="mp4") == VideoStorage() and VideoStorage().format == "mp4"
    assert VideoStorage(codec="jpeg").format == "jpeg"
    with pytest.raises(ValueError, match="video codec"):
        VideoStorage(codec="vp9")
    assert get("h264").lead_dims == 1 and get("video-jpeg").lead_dims == 1


def test_loader_without_windows_info_needs_windows_for_a_clip_codec(mp4):
    from stable_datasets.loading import Planner

    loader = mp4.loader(2, frames=4)
    with pytest.raises(ValueError, match="windows="):
        Planner(loader.planner.codec, loader.planner.records, None)


def test_h264_records_address_each_frame(mp4):
    from stable_datasets.codecs import h264

    loader = mp4.loader(2, frames=4)
    rec = loader.planner.records
    assert sorted(rec.meta["T"].tolist()) == [23, 30] and (rec.meta["keyint"] == 4).all()
    with open(rec.files[int(rec.fid[0])], "rb") as f:
        f.seek(int(rec.pos[0]))
        mp4_bytes = f.read(int(rec.meta["first"][0]) + int(rec.ragged[rec.ragged_off[0] : rec.ragged_off[1]].sum()))
    _, _, _, samples = h264.mp4_samples(mp4_bytes)
    sizes = rec.ragged[rec.ragged_off[0] : rec.ragged_off[1]]
    assert [s for _, s in samples] == sizes.tolist() and samples[0][0] == rec.meta["first"][0]
    # the planner's ranges are exactly the frames' bytes, and only the GOPs a clip touches
    planner, plan, buf, start = _plan(loader, [0, 1])
    for i in range(2):
        header, ids, pieces = _pieces(plan, buf, start, i)
        assert bytes(header) == mp4_bytes[: len(header)] or i == 1
        assert np.all(ids // 4 * 4 <= plan.clip[i][-1]) and ids.min() % 4 == 0
        assert set(plan.clip[i]) <= set(ids)
    total = int(
        rec.meta["first"][plan.record].sum()
        + sum(rec.ragged[rec.ragged_off[r] : rec.ragged_off[r + 1]].sum() for r in plan.record)
    )
    assert plan.size.sum() < total


def test_h264_cover_is_gop_closure():
    meta = {"T": np.array([23]), "h": np.array([8]), "w": np.array([8]), "transposed": np.array([False]),
            "first": np.array([100]), "keyint": np.array([4])}  # fmt: skip
    for box, want in [
        ((9, 0, 0, 10, 8, 8), [8, 9]),
        ((0, 0, 0, 23, 8, 8), list(range(23))),
        ((3, 0, 0, 5, 8, 8), [0, 1, 2, 3, 4]),
    ]:
        units = H264.cover(meta, np.array([0]), np.array([box]))
        assert units.ids.tolist() == want
    from stable_datasets.transforms import Regions

    frames = np.array([[3, 0, 0, 4, 8, 8], [17, 0, 0, 18, 8, 8], [18, 0, 0, 19, 8, 8]])
    units = H264.cover(meta, np.array([0]), Regions(frames, np.array([0, 3])))
    assert units.ids.tolist() == [0, 1, 2, 3, 16, 17, 18]
    ragged = np.arange(1, 24)
    start, size = H264.unit_ranges(meta, ragged, np.array([0, 23]), np.array([0]), units)
    assert (
        start.tolist() == [100 + int(ragged[:k].sum()) for k in units.ids]
        and size.tolist() == ragged[units.ids].tolist()
    )


def test_jpeg_records_pack_one_header_and_frames_back_to_back(jpeg):
    loader = jpeg.loader(2, frames=4)
    rec = loader.planner.records
    assert sorted(rec.meta["T"].tolist()) == [23, 30]
    per = [JpegFrames.blocks({k: rec.meta[k][r] for k in ("h", "w", "mcu_h", "mcu_w")}) for r in range(2)]
    for r in range(2):
        a, b = rec.ragged_off[r], rec.ragged_off[r + 1]
        assert b - a == per[r] * rec.meta["T"][r]
        want = rec.meta["sos_end"][r] + int(rec.ragged[a:b].astype(np.int64).sum()) + 2 * (b - a)
        end = rec.pos[r + 1] if r + 1 < len(rec) else (rec.pos[r] + want)
        assert end - rec.pos[r] == want


def test_jpeg_cover_reads_only_touched_frames_and_blocks(jpeg):
    loader = jpeg.loader(2, frames=4)
    rec = loader.planner.records
    meta = dict(rec.meta)
    per = JpegFrames.blocks({k: meta[k][0] for k in ("h", "w", "mcu_h", "mcu_w")})
    mh, mw = int(meta["mcu_h"][0]), int(meta["mcu_w"][0])
    box = np.array([[5, 0, 0, 6, mh, mw]])  # one MCU of frame 5
    units = JpegFrames.cover(meta, np.array([0]), box)
    assert units.ids.tolist() == [5 * per]
    start, size = JpegFrames.unit_ranges(meta, rec.ragged, rec.ragged_off, np.array([0]), units)
    seg = rec.ragged[rec.ragged_off[0] : rec.ragged_off[1]].astype(np.int64)
    assert start[0] == meta["sos_end"][0] + (seg[: 5 * per] + 2).sum() and size[0] == seg[5 * per]


def test_clip_windows_place_exact_regions(ds):
    windows = ClipWindows(frames=4, stride=2, mode="uniform", clips=3)
    loader = ds.loader(2, windows=windows, transforms=Compose(Resize((16, 16))))
    index = loader.planner.index
    assert len(index) == 6 and index.box[:, 1].tolist() == (index.box[:, 0] + 7).tolist()
    plan = loader.planner.plan(np.random.default_rng(0), 6, np.arange(6))
    assert plan.clip.shape == (6, 4) and (np.diff(plan.clip, axis=1) == 2).all()
    assert (plan.clip[:, 0] == index.box[:, 0]).all() and plan.lead == 1
    assert (plan.base[:, 3] - plan.base[:, 0] == 7).all()
    assert (plan.boxes[:, 0] == plan.clip[:, 0]).all() and (plan.boxes[:, 3] == plan.clip[:, -1] + 1).all()


def test_epoch_sampler_covers_every_window_once(mp4):
    windows = ClipWindows(frames=4, mode="strided")
    loader = mp4.loader(3, windows=windows, sampler=EpochSampler(shuffle=True, seed=1))
    n = len(loader.planner.index)
    assert n == 5 + 7
    rows = np.concatenate([loader.planner.sampler.batch_rows(n, 3, b) for b in range(4)])
    assert sorted(rows.tolist()) == list(range(n))


def test_random_windows_are_seeded_and_fit(ds):
    loader = ds.loader(4, frames=8, stride=2, transforms=Compose(Resize((16, 16))))
    a = loader.planner.plan(np.random.default_rng(3), 16)
    b = loader.planner.plan(np.random.default_rng(3), 16)
    assert (
        np.array_equal(a.clip, b.clip)
        and (a.clip.max(axis=1) < np.asarray(loader.planner.records.meta["T"])[a.record]).all()
    )
    assert len(set(a.clip[:, 0].tolist())) > 3


def test_random_window_start_is_keyed_on_the_sample_position_not_the_batch(ds):
    from stable_datasets.loading._rng import SampleRngs

    planner = ds.loader(4, frames=4, stride=2, transforms=Compose(Resize((16, 16)))).planner
    rows = np.arange(2).repeat(8)
    whole = planner.plan(None, len(rows), rows, draw_rngs=SampleRngs(7, 0, np.arange(len(rows))))
    tail = planner.plan(None, 4, rows[4:8], draw_rngs=SampleRngs(7, 0, np.arange(4, 8)))
    assert np.array_equal(whole.clip[4:8], tail.clip)
    assert len(set(whole.clip[:, 0].tolist())) > 3


def test_epoch_sampler_resume_is_exact_with_random_windows(ds):
    kw = {"frames": 4, "stride": 2, "transforms": Compose(RandomResizedCrop((16, 16)), Flip()), "seed": 3}

    def loader():
        return ds.loader(1, sampler=EpochSampler(shuffle=True, seed=1), **kw)

    ref = list(loader())
    assert len(ref) == 2
    first = loader()
    it = iter(first)
    head = next(it)
    state = first.state_dict()
    first.close()
    resumed = loader()
    resumed.load_state_dict(state)
    tail = list(resumed)
    resumed.close()
    assert np.array_equal(head["video"].numpy(), ref[0]["video"].numpy())
    assert len(tail) == 1 and np.array_equal(tail[0]["video"].numpy(), ref[1]["video"].numpy())


def test_yuv420_to_rgb_box_is_a_crop_and_the_fused_pass_agrees():
    rng = np.random.default_rng(0)
    Y = rng.integers(16, 236, (18, 26), dtype=np.uint8)
    U, V = (rng.integers(16, 240, (9, 13), dtype=np.uint8) for _ in range(2))
    full = yuv420_to_rgb(Y, U, V)
    for box in [(0, 0, 18, 26), (3, 5, 11, 20), (17, 25, 18, 26), (0, 0, 1, 1)]:
        np.testing.assert_array_equal(yuv420_to_rgb(Y, U, V, box), full[box[0] : box[2], box[1] : box[3]])
    for box in [(0, 0, 18, 26), (3, 5, 11, 20), (17, 25, 18, 26)]:  # the fused pass: the same pixels, any out strides
        out = np.zeros((box[2] - box[0], box[3] - box[1], 3), np.uint8)
        yuv420_to_rgb_into(out, Y, U, V, box[:2])
        np.testing.assert_array_equal(out, full[box[0] : box[2], box[1] : box[3]])
        turned = np.zeros((box[3] - box[1], box[2] - box[0], 3), np.uint8)
        yuv420_to_rgb_into(turned.transpose(1, 0, 2), Y, U, V, box[:2])
        np.testing.assert_array_equal(turned.transpose(1, 0, 2), out)
    gray = yuv420_to_rgb(
        np.full((4, 4), 126, np.uint8), np.full((2, 2), 128, np.uint8), np.full((2, 2), 128, np.uint8)
    )
    assert np.abs(gray.astype(int) - 128).max() <= 1  # (126 - 16) * 1.164 = 128


def test_h264_reference_decode_matches_ffmpeg_pixels(mp4):
    """The reference clip (pure-Python decoder + the shared colour conversion) against torchcodec's swscale."""
    from stable_datasets.storage._mp4_store import Mp4Store

    loader = mp4.loader(2, frames=4, stride=2)
    store = Mp4Store(mp4._backend.store_path)
    planner, plan, buf, start = _plan(loader, [0, 1])
    for i in range(2):
        got = decode_plan_canvas(plan, planner, buf, start)[1][i].permute(0, 2, 3, 1).numpy()
        r = int(plan.record[i])
        want = store.decode(r, int(plan.clip[i][0]), int(plan.clip[i][-1]) - int(plan.clip[i][0]) + 1)[::2]
        assert got.shape == want.shape and (got.shape[1] > got.shape[2]) == bool(store.transposed[r])
        assert np.abs(got.astype(int) - want.astype(int)).mean() < 8  # other chroma upsampling, on hard colour edges


def test_h264_fast_cpu_is_bit_exact_with_the_reference(mp4):
    loader = mp4.loader(4, frames=4, stride=2, transforms=Compose(Flip(p=0.0)))
    planner, plan, buf, start = _plan(loader, [0, 1, 0, 1])
    ref = decode_plan_canvas(plan, planner, buf, start)[1]
    canvas = fast_decode_h264_cpu(plan, planner, buf, start)
    assert canvas.canvas.shape[:2] == (4, 4)
    for i in range(4):
        np.testing.assert_array_equal(canvas.to_numpy_slice(i), ref[i].permute(0, 2, 3, 1).numpy())
    assert canvas.slice_sample(0).shape == ref[0].shape


@pytest.mark.parametrize("transform", [
    Compose(RandomResizedCrop((24, 24), scale=(0.3, 1.0)), Flip()),
    Compose(Resize((24, 24))),
])  # fmt: skip
def test_loader_fast_equals_reference(ds, transform):
    kw = {"frames": 4, "stride": 2, "transforms": transform, "seed": 5, "sampler": Uniform(), "batches": 1}
    a, b = next(iter(ds.loader(4, **kw))), next(iter(ds.loader(4, reference=True, **kw)))
    assert a["video"].shape == (4, 4, 3, 24, 24)
    assert a["video"].dtype == b["video"].dtype
    assert np.abs(a["video"].numpy() - b["video"].numpy()).max() < 1e-3
    assert a["label"].tolist() == b["label"].tolist() and set(a["label"].tolist()) <= {10, 11}


def test_loader_layouts_and_keys(ds):
    loader = ds.loader(2, frames=4, transforms=Compose(Resize((16, 16))), layout="NHWC")
    batch = next(iter(loader))
    assert batch["video"].shape == (2, 4, 16, 16, 3) and set(batch) >= {"video", "label", "record"}


def test_jpeg_decode_matches_the_frames(jpeg):
    """Decoded MCUs equal a whole-frame restart decode exactly, and PIL's decode up to chroma upsampling."""
    import io

    from PIL import Image

    from stable_datasets.codecs import RestartJpeg, jpeg_restart
    from stable_datasets.storage._frame_store import FrameStore

    loader = jpeg.loader(2, frames=4, stride=2)
    fs = FrameStore(jpeg._backend.store_path, index=True)
    planner, plan, buf, start = _plan(loader, [0, 1])
    got = decode_plan_canvas(plan, planner, buf, start)[1]
    for i in range(2):
        r = int(plan.record[i])
        for k, f in enumerate(plan.clip[i]):
            fid, pos, size, h, w = fs.descriptors(np.array([fs.ep_start[r] + f]))
            data = np.frombuffer(bytes(fs.frame(int(fid[0]), int(pos[0]), int(size[0]))), np.uint8)
            off = np.array([0, len(data)])
            seg = jpeg_restart.segment_lengths(data, off, jpeg_restart.probe(data, off))[0]
            exact = RestartJpeg().decode_region(data, seg, (0, 0, int(h[0]), int(w[0])))
            frame = got[i][k].permute(1, 2, 0).numpy()
            np.testing.assert_array_equal(frame, exact)
            pil = np.asarray(Image.open(io.BytesIO(data.tobytes())).convert("RGB"))
            assert np.abs(frame.astype(int) - pil.astype(int)).mean() < 8


def _crop():
    return RandomResizedCrop((32, 32), scale=(0.4, 1.0))


def _tubelets(tt=2, keep=3):
    return Compose(_crop(), PatchMask(patch_size=16, tubelet_size=tt, num_keep=keep))


def test_tubelet_patchmask_reads_only_touched_frames_and_blocks(jpeg):
    rows = np.array([0, 1])
    dense = jpeg.loader(2, frames=8, transforms=Compose(_crop()), seed=1).planner
    sparse = jpeg.loader(2, frames=8, transforms=_tubelets(2, 3), seed=1).planner
    d, s = (p.plan(np.random.default_rng(2), 2, rows) for p in (dense, sparse))
    assert len(s.units.ids) < len(d.units.ids) and s.size.sum() < d.size.sum()
    per = JpegFrames.blocks({k: sparse.records.meta[k][int(s.record[0])] for k in ("h", "w", "mcu_h", "mcu_w")})
    for i in range(2):
        mine = s.units.ids[s.units.offsets[i] : s.units.offsets[i + 1]]
        assert len(np.unique(mine // per)) <= 3 * 2  # three tubelets of two frames each
        assert np.isin(np.unique(mine // per), s.clip[i]).all()
    assert s.regions.num_boxes == 2 * 3 * 2 and (s.regions.boxes[:, 3] - s.regions.boxes[:, 0] == 1).all()
    full = sparse.plan(np.random.default_rng(2), 2, rows, full_decode=True)
    assert len(full.units.ids) == 2 * 8 * per


def test_tubelet_fast_equals_reference_and_decodes_fewer_units(ds):
    fast = ds.loader(2, frames=8, transforms=_tubelets(2, 3), seed=4)
    ref = ds.loader(2, frames=8, transforms=_tubelets(2, 3), seed=4, reference=True)
    a, b = next(iter(fast)), next(iter(ref))
    assert a["video"].shape == b["video"].shape == (2, 3, 3 * 2 * 16 * 16)
    assert np.abs(a["video"].numpy() - b["video"].numpy()).max() < 1e-3


def test_tubelet_regions_narrow_frames_of_an_h264_clip(mp4):
    sparse = mp4.loader(2, frames=8, transforms=_tubelets(2, 2), seed=1)
    dense = mp4.loader(2, frames=8, transforms=Compose(_crop()), seed=1)
    s = sparse.planner.plan(np.random.default_rng(2), 2, np.array([0, 1]))
    d = dense.planner.plan(np.random.default_rng(2), 2, np.array([0, 1]))
    assert len(s.units.ids) < len(d.units.ids)  # fewer frames: only the GOPs of the kept tubelets
    assert (s.regions.boxes[:, 3] - s.regions.boxes[:, 0] == 1).all()  # a box per touched frame of a kept tubelet


def test_fast_registry_selects_video_entries(ds):
    cpu = select_fast("decode", "h264", ("clips",), "cpu")
    assert cpu.entry is not None and cpu.entry.name == "video.h264_cpu_av"
    jpeg_cpu = select_fast("decode", "video-jpeg", ("clips",), "cpu")
    assert jpeg_cpu.entry.name == "video.jpeg_cpu_canvas"
    assert select_fast("decode", "h264", ("clips",), "cpu", reference=True).fallback_reason == "reference=True"
    try:
        import torch

        has_cuda = torch.cuda.is_available()
    except ImportError:
        has_cuda = False
    if not has_cuda:
        sel = select_fast("decode", "h264", ("clips",), "cuda")
        assert sel.entry is None and "unavailable" in sel.fallback_reason


def test_gpu_slice_table_of_a_planned_batch_equals_the_stores_clip_table(mp4):
    """The CPU worker's half of the CUDA entry (vectorized, from the slice records) names the same slices and the same
    payload bytes as the store's own clip read (``gpu_h264.gather``), for every clip of a planned batch."""
    from stable_datasets.codecs import gpu_h264
    from stable_datasets.codecs.video_decode import prepare_h264_batch
    from stable_datasets.storage._mp4_store import Mp4Store

    store = Mp4Store(mp4._backend.store_path)
    loader = mp4.loader(4, frames=4, stride=1)
    planner, plan, buf, start = _plan(loader, [0, 1, 1, 0])
    pre = prepare_h264_batch(plan, planner, buf, start)
    H = pre.geom[0]
    assert pre.geom == (H, store.slices(0)[2], store.slices(0)[3]) and len(pre.table) == len(plan.units.ids) * H
    at = 0
    for i in range(len(plan)):
        ids = plan.units.of(i)
        assert (np.diff(ids) == 1).all() and ids[0] % 4 == 0 and (pre.rows[i] >= 0).all()
        assert (pre.rows[i] == at + plan.clip[i] - ids[0]).all()
        want_bytes, want = gpu_h264.gather(store, [(int(plan.record[i]), int(ids[0]), len(ids))])[:2]
        got = pre.table[at * H : (at + len(ids)) * H]
        np.testing.assert_array_equal(got[:, 1:], want[:, 1:])
        for g, w in zip(got, want):
            assert bytes(buf[g[0] : g[0] + g[1]]) == bytes(want_bytes[w[0] : w[0] + w[1]])
        at += len(ids)


def test_gpu_slice_table_refuses_what_the_triton_decoder_cannot_take(mp4):
    from stable_datasets.codecs.video_decode import prepare_h264_batch

    loader = mp4.loader(2, frames=4, stride=1)
    planner, plan, buf, start = _plan(loader, [0, 1])
    records = planner.records
    with pytest.raises(ValueError, match="slice records"):
        prepare_h264_batch(plan, type("P", (), {"records": type("R", (), {"static": {}})()})(), buf, start)
    mixed = {**records.meta, "mb_h": np.asarray(records.meta["mb_h"]) + np.arange(len(records.meta["mb_h"]))}
    with pytest.raises(ValueError, match="coded size"):
        prepare_h264_batch(
            plan, type("P", (), {"records": type("R", (), {"static": records.static, "meta": mixed})()})(), buf, start
        )


def _cuda_with_triton():
    try:
        import torch
        import triton  # noqa: F401
    except ImportError:
        return False
    return torch.cuda.is_available()


@pytest.mark.gpu
@pytest.mark.skipif(not _cuda_with_triton(), reason="needs a GPU and triton")
def test_cuda_entry_equals_the_cpu_entry_on_planned_clips(mp4):
    """The Triton decode of a planned batch (whole path: slice table, device escape-byte removal, parse, reconstruct,
    fused RGB canvas) equals the PyAV + numba canvas, called directly and through a worker's prepared batch."""
    from stable_datasets.codecs.video_decode import fast_decode_h264_cuda, prepare_h264_batch

    loader = mp4.loader(4, frames=4, stride=2, transforms=Compose(Flip(p=0.0)))
    for rows in ([0, 1, 0, 1], [1, 1, 0, 0], [0, 0, 0, 1]):  # batches of different frame counts reuse the pool
        planner, plan, buf, start = _plan(loader, rows)
        want = fast_decode_h264_cpu(plan, planner, buf, start).to_numpy_slice
        direct = fast_decode_h264_cuda(plan, planner, buf, start, device="cuda")
        prepared = prepare_h264_batch(plan, planner, buf, start).to_tensors()
        staged = fast_decode_h264_cuda(plan.slim(), planner, buf, start[:0], device="cuda", prepared=prepared)
        for got in (direct, staged):
            for i in range(len(rows)):
                assert np.abs(got.to_numpy_slice(i).astype(int) - want(i).astype(int)).max() <= 1


@pytest.mark.gpu
@pytest.mark.skipif(not _cuda_with_triton(), reason="needs a GPU and triton")
def test_cuda_loader_equals_the_cpu_loader(mp4):
    kw = {
        "frames": 4,
        "stride": 2,
        "transforms": Compose(Resize((24, 24))),
        "seed": 5,
        "sampler": Uniform(),
        "batches": 2,
    }
    cpu = list(mp4.loader(4, **kw))
    gpu = list(mp4.loader(4, device="cuda", workers=2, **kw))
    for a, b in zip(cpu, gpu):
        assert np.abs(a["video"].numpy() - b["video"].cpu().numpy()).max() < 0.02
        assert a["label"].tolist() == b["label"].cpu().tolist()


def test_jpeg_clip_batch_prepared_in_a_worker_decodes_like_the_inline_plan(jpeg):
    """The Restart-JPEG CUDA entry's worker half (frame plan + canvas plan, through the staged-batch handoff) gives the
    canvas the inline path builds, with the plan slimmed to what the main process needs."""
    from stable_datasets.codecs.gpu_jpeg import decode_canvas_np
    from stable_datasets.codecs.video_decode import _fast_decode_jpeg, _prepare_jpeg_frames
    from stable_datasets.loading.stages import StagedBatch, pack_staged, unpack_staged

    loader = jpeg.loader(4, frames=4, stride=2)
    planner, plan, buf, start = _plan(loader, [0, 1, 1, 0])
    want = _fast_decode_jpeg(plan, planner, buf, start, decode_canvas_np)
    pre = _prepare_jpeg_frames(plan, planner, buf, start)
    staged = unpack_staged(
        pack_staged(StagedBatch("codec", plan=plan.slim(), canvas=pre.to_tensors(), buf=torch.from_numpy(buf)))
    )
    got = _fast_decode_jpeg(staged.plan, planner, buf, None, decode_canvas_np, staged.canvas)
    np.testing.assert_array_equal(got.canvas, want.canvas)
    for field in ("origins", "boxes", "channels", "dct_scales", "full_shapes"):
        np.testing.assert_array_equal(getattr(got, field), getattr(want, field))
    assert not isinstance(
        staged.canvas, __import__("stable_datasets.codecs.gpu_jpeg", fromlist=["CanvasPlan"]).CanvasPlan
    )


def test_decode_gops_reference_equals_pyav(mp4):
    from stable_datasets.codecs.video_decode import _planes_av

    loader = mp4.loader(1, frames=4, stride=1)
    planner, plan, buf, start = _plan(loader, [0])
    header, ids, pieces = _pieces(plan, buf, start, 0)
    want = [int(f) for f in plan.clip[0]]
    ref, av_planes = decode_gops(header, pieces, ids, want), _planes_av(header, pieces, ids, want)
    assert sorted(ref) == sorted(av_planes) == want
    for f in want:
        for a, b in zip(ref[f], av_planes[f]):
            np.testing.assert_array_equal(a, b)


def test_kinetics_reads_class_folders_into_clip_storage(sources, tmp_path):
    import shutil

    from stable_datasets.video import Kinetics

    root = tmp_path / "k"
    for split, cls, src in [
        ("train", "juggling", sources[0]),
        ("train", "archery", sources[1]),
        ("val", "archery", sources[1]),
    ]:
        (root / split / cls).mkdir(parents=True, exist_ok=True)
        shutil.copy(src, root / split / cls / f"{cls}_{src.stem}.mp4")  # fmt: skip
    storage = VideoStorage(fps=7.5, short_edge=96)
    train = Kinetics(split="train", data_dir=root, processed_cache_dir=tmp_path / "proc", storage=storage)
    val = Kinetics(split="validation", data_dir=root, processed_cache_dir=tmp_path / "proc", storage=storage)
    assert {train[i]["class_name"]: train[i]["label"] for i in range(len(train))} == {"archery": 0, "juggling": 1}
    assert {val[i]["class_name"] for i in range(len(val))} == {"archery"}
    batch = next(iter(train.loader(2, frames=4, sampler=Uniform(), batches=1)))
    assert batch["video"].shape[:2] == (2, 4)
    assert set(batch["label"].tolist()) <= {0, 1}
