"""Tests for multi-box CSR Regions and backward region propagation:
- Flip -> RandomCrop / Flip -> RandomResizedCrop commutation
- MultiView 2+6 union decode & MCU deduplication
- PatchMask sparse patch footprints matching levjepa_tokens token_footprints
"""

import numpy as np
import pytest


torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")

from stable_datasets.codecs.base import grid_cover, grid_cover_regions  # noqa: E402
from stable_datasets.transforms import (  # noqa: E402
    ColorJitter,
    Compose,
    Flip,
    MultiView,
    Normalize,
    PatchMask,
    RandomApply,
    RandomCrop,
    RandomResizedCrop,
    Regions,
    token_footprints,
)


def _images(n=6, seed=0, shapes=((120, 160), (97, 211), (128, 128), (300, 110), (224, 224), (80, 96))):
    g = torch.Generator().manual_seed(seed)
    return [torch.randint(0, 256, (3, h, w), generator=g, dtype=torch.uint8) for h, w in shapes[:n]]


def _crop_box(x, box):
    nd = len(box) // 2
    return x[(..., *[slice(int(a), int(b)) for a, b in zip(box[:nd], box[nd:])])]


def test_regions_csr_primitives_and_validation():
    shapes = np.array([[100, 200], [50, 80], [64, 64]], dtype=np.int64)
    full = Regions.full(shapes)
    assert len(full) == 3 and full.ndim == 2 and full.num_boxes == 3 and full.kind == "box"
    assert np.array_equal(full.bounding_boxes(), np.array([[0, 0, 100, 200], [0, 0, 50, 80], [0, 0, 64, 64]]))

    # Empty sample in middle handled cleanly by bounding_boxes, clip, and cover_grid.
    ragged = Regions.from_lists(
        [np.array([[10, 20, 30, 40], [25, 15, 50, 60]]), np.zeros((0, 4)), np.array([[5, 5, 20, 25]])],
        ndim=2,
        kind="union",
    )
    assert ragged.counts().tolist() == [2, 0, 1]
    assert np.array_equal(ragged.bounding_boxes(), np.array([[10, 15, 50, 60], [0, 0, 0, 0], [5, 5, 20, 25]]))
    units = grid_cover_regions(shapes, np.array([[16, 16]]), ragged.boxes, ragged.offsets)
    assert len(units.of(1)) == 0
    assert len(units.of(0)) > 0 and len(units.of(2)) > 0

    with pytest.raises(ValueError, match="kind"):
        Regions(np.zeros((1, 4), np.int64), np.array([0, 1], np.int64), kind="invalid")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="offsets"):
        Regions(np.zeros((2, 4), np.int64), np.array([0, 1], np.int64))


@pytest.mark.parametrize(
    "tf",
    [
        Compose(Flip(p=1.0), RandomCrop((32, 40))),
        Compose(Flip(p=0.5), RandomCrop((32, 40))),
        Compose(Flip(p=1.0, axis=-2), RandomCrop((32, 40))),
        Compose(Flip(p=1.0), RandomResizedCrop(48, scale=(0.05, 0.25))),
        Compose(Flip(p=0.5), RandomResizedCrop(48, scale=(0.05, 0.25)), ColorJitter(p=1.0), Normalize()),
        Compose(
            Normalize(mean=(0.1, 0.2, 0.3), std=(0.5, 0.6, 0.7)),
            Flip(p=1.0),
            RandomResizedCrop(48, scale=(0.05, 0.25)),
        ),
        Compose(Flip(p=1.0), Flip(p=1.0), RandomResizedCrop(48, scale=(0.05, 0.25))),
        Compose(RandomApply(Flip(p=1.0), p=0.5), RandomResizedCrop(48, scale=(0.05, 0.25))),
    ],
)
def test_flip_before_crop_or_rrc_reads_only_flipped_crop(tf):
    xs = _images()
    if isinstance(tf.ops[0], Normalize):
        xs = [x.float() / 255.0 for x in xs]
    shapes = np.array([x.shape[-2:] for x in xs], dtype=np.int64)
    params = tf.draw(np.random.default_rng(11), shapes)
    regs = tf.regions(params)
    boxes = regs.bounding_boxes(shapes)
    assert regs.kind == "box"
    assert (boxes[:, :2] >= 0).all() and (boxes[:, 2:] <= shapes).all()

    # Must strictly narrow below full image for all samples.
    full_area = np.prod(shapes, axis=1)
    crop_area = np.prod(boxes[:, 2:] - boxes[:, :2], axis=1)
    assert (crop_area < 0.75 * full_area).all()

    has_rrc = any(isinstance(op, RandomResizedCrop) for op in tf.ops)
    for i, x in enumerate(xs):
        full = tf.apply(x, params, i)
        part = tf.apply(_crop_box(x, boxes[i]), params, i, origin=boxes[i, :2])
        assert full.shape == part.shape
        if has_rrc:
            assert torch.allclose(full, part, rtol=0, atol=5e-4), f"sample {i} max diff={(full - part).abs().max()}"
        else:
            assert torch.equal(full, part), f"sample {i} mismatch"


def test_flip_before_rrc_end_to_end_with_restart_jpeg_planner(tmp_path):
    pytest.importorskip("numba")
    from stable_datasets.codecs import RestartJpeg
    from stable_datasets.codecs import jpeg_restart as fcodec
    from stable_datasets.loading import Planner, Records, fetch_and_decode
    from stable_datasets.storage.sources import LocalSource
    from stable_datasets.tests.codecs.test_gpu_jpeg import frames, restart_coded

    imgs = frames(n=3, h=200, w=240)
    coded = restart_coded(imgs, quality=85, subsampling=2)
    path = tmp_path / "frames.bin"
    path.write_bytes(b"".join(j.tobytes() for j, _ in coded))
    sizes = [len(j) for j, _ in coded]
    pos = np.cumsum([0] + sizes[:-1])
    buf = np.concatenate([j for j, _ in coded])
    off = np.concatenate(([0], np.cumsum(sizes)))
    info = fcodec.probe(buf, off)
    seg, seg_off, ok = fcodec.segment_lengths(buf, off, info)
    assert ok.all()
    meta = {k: info[k] for k in ("h", "w", "mcu_h", "mcu_w")}
    meta["sos_end"] = info["sos_end"] - off[:-1]
    records = Records([str(path)], np.zeros(len(coded), np.int64), pos, meta, seg, seg_off, {})
    full = [torch.from_numpy(RestartJpeg.decode_region(j, s, (0, 0, 10**6, 10**6))).permute(2, 0, 1) for j, s in coded]

    tf = Compose(Flip(p=1.0), RandomResizedCrop(48, scale=(0.03, 0.08)), Normalize())
    planner = Planner(RestartJpeg(), records, tf, gap=16)
    plan = planner.plan(np.random.default_rng(7), 12)

    # Reads strictly a small fraction of total MCUs because Flip commuted past RRC.
    total_mcus = sum(int(records.ragged_off[r + 1] - records.ragged_off[r]) for r in plan.record)
    assert len(plan.units.ids) < 0.35 * total_mcus

    got = fetch_and_decode(plan, planner, LocalSource(records.files))
    for i, r in enumerate(plan.record):
        want = tf.apply(full[r], plan.params, i)
        assert torch.allclose(got[i], want, rtol=0, atol=5e-4)


def test_multiview_2_plus_6_union_decode_deduplicates_mcus():
    global_view = Compose(RandomResizedCrop(96, scale=(0.4, 1.0)), Flip(p=0.5), Normalize())
    local_view = Compose(RandomResizedCrop(48, scale=(0.05, 0.25)), Flip(p=0.5), Normalize())
    mv = MultiView([global_view, global_view] + [local_view] * 6)
    assert len(mv) == 8

    n = 16
    shapes = np.tile(np.array([[256, 320]], dtype=np.int64), (n, 1))
    mcu_sizes = np.tile(np.array([[16, 16]], dtype=np.int64), (n, 1))
    params = mv.draw(np.random.default_rng(42), shapes)
    union_regs = mv.regions(params)
    assert union_regs.kind == "union"
    assert len(union_regs) == n
    assert (union_regs.counts() == 8).all()

    dedup_units = grid_cover_regions(shapes, mcu_sizes, union_regs.boxes, union_regs.offsets)
    assert len(dedup_units) == n

    # Compare against naive per-branch MCU decoding (no deduplication).
    naive_total = 0
    for i in range(n):
        per_view_sets = []
        for b, bp in zip(mv.branches, params["branches"]):
            b_box = b.regions(bp).bounding_boxes(shapes)
            u_i = grid_cover(shapes[i : i + 1], mcu_sizes[i : i + 1], b_box[i : i + 1]).of(0)
            naive_total += len(u_i)
            per_view_sets.append(set(u_i.tolist()))
        expected_union = sorted(set().union(*per_view_sets))
        got_i = dedup_units.of(i)
        assert np.array_equal(got_i, np.array(expected_union, dtype=np.int64))
        # Strictly unique and ascending.
        assert np.all(np.diff(got_i) > 0)

    # Deduplicating 2+6 overlapping views must save substantial MCU decodes.
    assert len(dedup_units.ids) < 0.65 * naive_total

    # Executing MultiView on only the union bounding-box crop matches full-image execution.
    xs = _images(n=4, shapes=((256, 320),) * 4)
    p4 = mv.draw(np.random.default_rng(99), np.tile([[256, 320]], (4, 1)))
    ubox = mv.region(p4)
    for i, x in enumerate(xs):
        full_out = mv.apply({"image": x}, p4, i)
        part_out = mv.apply({"image": _crop_box(x, ubox[i])}, p4, i, origin=ubox[i, :2])
        assert len(full_out["views"]) == 8
        for v in range(8):
            assert torch.allclose(full_out["views"][v]["image"], part_out["views"][v]["image"], rtol=0, atol=5e-4)


def test_patch_mask_backward_regions_match_levjepa_token_footprints():
    # View-level contrast pivot enables sparse-only MCU decode pushdown through ColorJitter.
    tf = Compose(
        RandomResizedCrop(224, scale=(0.4, 1.0), source="video"),
        Flip(p=0.5, source="video"),
        ColorJitter(0.4, 0.4, 0.2, 0.1, p=0.8, contrast_pivot="view", source="video"),
        Normalize(source="video"),
        PatchMask(patch_size=16, keep_ratio=0.25, source="video", target="patches", mask_target="patch_idx"),
    )
    shapes = np.array([[320, 480], [256, 384], [480, 640], [240, 320]], dtype=np.int64)
    params = tf.draw(np.random.default_rng(123), shapes)

    sparse_regs = tf.regions(params, source="video")
    assert sparse_regs.kind == "sparse_patches"

    # Default contrast_pivot="image" requires full-crop decode for exact full-frame luma mean.
    tf_exact = Compose(
        RandomResizedCrop(224, scale=(0.4, 1.0), source="video"),
        Flip(p=0.5, source="video"),
        ColorJitter(0.4, 0.4, 0.2, 0.1, p=0.8, source="video"),
        Normalize(source="video"),
        PatchMask(patch_size=16, keep_ratio=0.25, source="video", target="patches", mask_target="patch_idx"),
    )
    exact_regs = tf_exact.regions(params, source="video")
    assert exact_regs.kind == "box"

    # Expected number of kept patches: round(14 * 14 * 0.25) = 49.
    expected_s = round(14 * 14 * 0.25)
    assert (sparse_regs.counts() == expected_s).all()

    # Exact box-for-box parity with explicit token_footprints().
    want_regs = token_footprints(
        crop_boxes=params[0]["box"],
        patch_idx=params[4]["patch_idx"],
        out_size=224,
        patch_size=16,
        shapes=shapes,
        flip=params[1]["flip"],
    )
    assert sparse_regs.kind == want_regs.kind
    assert np.array_equal(sparse_regs.offsets, want_regs.offsets)
    assert np.array_equal(sparse_regs.boxes, want_regs.boxes)

    # Sparse MCU coverage must decode strictly fewer MCUs than dense RRC crop.
    mcu_sizes = np.tile(np.array([[16, 16]], dtype=np.int64), (len(shapes), 1))
    dense_rrc = Compose(RandomResizedCrop(224, scale=(0.4, 1.0)), Flip(p=0.5))
    dense_regs = dense_rrc.regions(params[:2])
    sparse_mcus = grid_cover_regions(shapes, mcu_sizes, sparse_regs.boxes, sparse_regs.offsets)
    dense_mcus = grid_cover_regions(shapes, mcu_sizes, dense_regs.boxes, dense_regs.offsets)
    assert len(sparse_mcus.ids) < 0.7 * len(dense_mcus.ids)
    # Every sparse MCU must be a subset of the dense crop's MCUs.
    for i in range(len(shapes)):
        assert set(sparse_mcus.of(i).tolist()).issubset(set(dense_mcus.of(i).tolist()))


def test_patch_mask_sparse_footprint_pixel_equivalence_and_video_clip():
    """Decoding only each kept patch's footprint box reproduces exact PatchMask output (atol=1e-5)."""
    from torchvision.ops import roi_align

    h, w = 256, 320
    g = torch.Generator().manual_seed(5)
    img = torch.randint(0, 256, (3, h, w), generator=g, dtype=torch.uint8)
    rrc = RandomResizedCrop(128, scale=(0.5, 0.9))
    flip = Flip(p=1.0)
    norm = Normalize()
    pm = PatchMask(patch_size=16, keep_ratio=0.25, target="patches", mask_target="patch_idx")
    tf = Compose(rrc, flip, norm, pm)

    shapes = np.array([[h, w]], dtype=np.int64)
    params = tf.draw(np.random.default_rng(7), shapes)
    full_out = tf.apply({"image": img}, params, 0)
    full_patches = full_out["patches"]  # (S, 3*16*16)
    patch_idx = full_out["patch_idx"]
    assert full_patches.shape == (16, 3 * 16 * 16)
    assert patch_idx.shape == (16,)

    footprints = tf.regions(params)
    assert footprints.kind == "sparse_patches" and len(footprints.of(0)) == 16

    # Reconstruct each kept patch solely from its tiny footprint box in the raw uint8 image.
    by0, bx0, by1, bx1 = (float(v) for v in params[0]["box"][0])
    sr = rrc.sampling_ratio((h, w))
    gw = 128 // 16
    bh = (by1 - by0) * (16 / 128)
    bw = (bx1 - bx0) * (16 / 128)
    is_flipped = bool(params[1]["flip"][0])

    for k in range(16):
        fp = footprints.of(0)[k]
        patch_crop = _crop_box(img, fp)[None].float().div(255)
        idx_k = int(patch_idx[k].item())
        prow = idx_k // gw
        pcol = idx_k % gw
        scol = gw - 1 - pcol if is_flipped else pcol
        py0 = by0 + prow * bh - float(fp[0])
        px0 = bx0 + scol * bw - float(fp[1])
        py1 = py0 + bh
        px1 = px0 + bw
        roi = torch.tensor([[0.0, px0, py0, px1, py1]], dtype=torch.float32)
        p_raw = roi_align(patch_crop, roi, (16, 16), 1.0, sr, aligned=True)[0]
        if is_flipped:
            p_raw = p_raw.flip(-1)
        # Before Normalize (float32 [0, 1] pixel space): within 1e-5; after Normalize (/ 0.224): within 5e-5.
        p_norm = norm.apply(p_raw, params[2], 0).reshape(-1)
        assert torch.allclose(p_norm, full_patches[k], rtol=0, atol=5e-5), (
            f"patch {k} max diff={(p_norm - full_patches[k]).abs().max()}"
        )
        # Also verify raw [0, 1] patch matches within atol=1e-5.
        raw_full = Compose(rrc, flip, pm).apply({"image": img}, [params[0], params[1], params[3]], 0)["patches"][k]
        assert torch.allclose(p_raw.reshape(-1), raw_full, rtol=0, atol=1e-5)

    # Also check 4D video clip (T, C, H, W) -> (T, S, C * P * P) and flatten=False.
    clip = torch.randint(0, 256, (4, 3, h, w), generator=g, dtype=torch.uint8)
    clip_out = tf.apply({"image": clip}, params, 0)
    assert clip_out["patches"].shape == (4, 16, 3 * 16 * 16)

    pm_unflat = PatchMask(patch_size=16, num_keep=8, flatten=False)
    unflat_out = Compose(rrc, pm_unflat)({"image": img}, rng=np.random.default_rng(3))
    assert unflat_out["image"].shape == (8, 3, 16, 16)
