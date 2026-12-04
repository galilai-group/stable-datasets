"""End-to-end tests for multi-box CSR Regions through Codec.cover(), Planner, and PlanLoader."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from stable_datasets.codecs import Chunks, RestartJpeg
from stable_datasets.loading import EpochSampler, PlanLoader, Planner, Records, fetch_and_decode
from stable_datasets.storage.sources import LocalSource
from stable_datasets.transforms import Compose, Flip, MultiView, Normalize, PatchMask, RandomCrop, RandomResizedCrop
from stable_datasets.transforms.regions import Regions


def _write_jpeg_store(tmp_path, n=6, h=128, w=128, seed=0):
    pytest.importorskip("numba")
    from stable_datasets.codecs import jpeg_restart as fcodec
    from stable_datasets.tests.codecs.test_gpu_jpeg import frames, restart_coded

    imgs = frames(n=n, h=h, w=w, seed=seed)
    coded = restart_coded(imgs, quality=92, subsampling=2)
    path = tmp_path / "jpegs.bin"
    blobs = [j.tobytes() for j, _ in coded]
    pos = np.cumsum([0] + [len(b) for b in blobs[:-1]], dtype=np.int64)
    path.write_bytes(b"".join(blobs))
    buf = np.concatenate([j for j, _ in coded])
    off = np.concatenate(([0], np.cumsum([len(b) for b in blobs], dtype=np.int64)))
    info = fcodec.probe(buf, off)
    seg, seg_off, ok = fcodec.segment_lengths(buf, off, info)
    assert ok.all()
    meta = {k: info[k] for k in ("h", "w", "mcu_h", "mcu_w")}
    meta["sos_end"] = info["sos_end"] - off[:-1]
    records = Records(
        [str(path)],
        np.zeros(n, np.int64),
        pos,
        meta,
        seg,
        seg_off,
        {},
    )
    return records, LocalSource(records.files), imgs


def _write_chunk_store(tmp_path, n=4, shape=(24, 24, 24), chunk=(8, 8, 8), seed=1):
    from stable_datasets.codecs.chunks import encode as encode_chunks

    rng = np.random.default_rng(seed)
    vols = [rng.standard_normal(shape).astype(np.float32) for _ in range(n)]
    encoded = [encode_chunks(v, chunk=chunk, compression="zstd") for v in vols]
    path = tmp_path / "chunks.bin"
    blobs = [b"".join(chunks) for chunks, _ in encoded]
    pos = np.cumsum([0] + [len(b) for b in blobs[:-1]], dtype=np.int64)
    path.write_bytes(b"".join(blobs))
    metas = [m for _, m in encoded]
    meta = {
        "shape": np.array([m["shape"] for m in metas], np.int64),
        "chunk": np.array([m["chunk"] for m in metas], np.int64),
    }
    sizes = [np.array([len(c) for c in chunks], dtype=np.int64) for chunks, _ in encoded]
    off = np.cumsum([0] + [len(s) for s in sizes], dtype=np.int64)
    records = Records(
        [str(path)],
        np.zeros(n, np.int64),
        pos,
        meta,
        np.concatenate(sizes).astype(np.int64),
        off,
        {"dtype": "float32", "compression": "zstd"},
    )
    return records, LocalSource(records.files), vols


def test_codec_cover_deduplicates_multibox_regions(tmp_path):
    records, _, _ = _write_jpeg_store(tmp_path, n=2, h=128, w=128)
    codec = RestartJpeg()
    # Two overlapping boxes on sample 0, two disjoint corner boxes on sample 1.
    boxes = np.array(
        [
            [0, 0, 24, 24],
            [8, 8, 32, 32],
            [0, 0, 16, 16],
            [112, 112, 128, 128],
        ],
        dtype=np.int64,
    )
    reg = Regions(boxes, np.array([0, 2, 4], dtype=np.int64), kind="union")
    units = codec.cover(records.meta, np.array([0, 1], dtype=np.int64), reg)

    u0 = units.of(0)
    u1 = units.of(1)
    assert len(u0) == len(np.unique(u0))
    assert np.all(np.diff(u0) > 0)
    # Sample 1 only touches opposite corners, so far fewer MCUs than the full 128x128 image.
    total_mcus_s1 = int(records.ragged_off[2] - records.ragged_off[1])
    assert len(u1) < total_mcus_s1 // 4


def test_flip_then_rrc_selective_reads_match_reference(tmp_path):
    records, source, _ = _write_jpeg_store(tmp_path, n=6, h=128, w=128)
    tf = Compose(Flip(p=1.0), RandomResizedCrop(48, scale=(0.12, 0.22), ratio=(0.9, 1.1)), Normalize())

    planner = Planner(RestartJpeg(), records, tf, sampler=EpochSampler(6, shuffle=False))
    fast_loader = PlanLoader(planner, source, batch_size=6, seed=17, reference=False)
    ref_loader = PlanLoader(planner, source, batch_size=6, seed=17, reference=True)

    fast_batch = next(iter(fast_loader))
    ref_batch = next(iter(ref_loader))
    assert torch.allclose(fast_batch["image"], ref_batch["image"], rtol=0, atol=5e-4)

    # Verify strictly fewer MCUs and bytes were read compared to reference full decode.
    fast_rep = fast_loader.explain(analyze=True)
    ref_rep = ref_loader.explain(analyze=True)
    assert fast_rep.analyze is not None and ref_rep.analyze is not None
    assert fast_rep.analyze.decoded_units < ref_rep.analyze.decoded_units
    assert fast_rep.analyze.bytes_read < ref_rep.analyze.bytes_read
    assert ref_rep.analyze.decoded_units == ref_rep.analyze.total_units
    # a full decode reads the whole record; the 2-byte restart markers between its units are read too (gap 16)
    assert 1.0 <= ref_rep.analyze.byte_ratio < 1.05


@pytest.mark.parametrize("named", [False, True])
def test_multiview_union_decode_matches_reference(tmp_path, named):
    records, source, _ = _write_jpeg_store(tmp_path, n=4, h=128, w=128)
    if named:
        tf = MultiView(
            {
                "global_a": Compose(RandomResizedCrop(48, scale=(0.2, 0.3)), Flip(p=0.5), Normalize()),
                "local_a": Compose(RandomResizedCrop(32, scale=(0.06, 0.12)), Normalize()),
                "local_b": Compose(RandomResizedCrop(32, scale=(0.06, 0.12)), Normalize()),
            }
        )
    else:
        tf = MultiView(
            [
                Compose(RandomResizedCrop(48, scale=(0.2, 0.3)), Normalize()),
                Compose(RandomResizedCrop(32, scale=(0.06, 0.12)), Normalize()),
                Compose(RandomResizedCrop(32, scale=(0.06, 0.12)), Normalize()),
            ]
        )

    planner = Planner(RestartJpeg(), records, tf, sampler=EpochSampler(4, shuffle=False))
    fast_plan = planner.plan(np.random.default_rng([9, 0, 0]), 4, rows=np.arange(4), full_decode=False)
    ref_plan = planner.plan(np.random.default_rng([9, 0, 0]), 4, rows=np.arange(4), full_decode=True)

    assert fast_plan.regions is not None and fast_plan.regions.kind == "union"
    assert len(fast_plan.units.ids) < len(ref_plan.units.ids)
    # Every sample's unit list is deduplicated (strictly increasing).
    for i in range(4):
        ui = fast_plan.units.of(i)
        assert np.all(np.diff(ui) > 0)

    fast_loader = PlanLoader(planner, source, batch_size=4, seed=9, reference=False)
    ref_loader = PlanLoader(planner, source, batch_size=4, seed=9, reference=True)
    fast_batch = next(iter(fast_loader))
    ref_batch = next(iter(ref_loader))

    if named:
        for k in ("global_a", "local_a", "local_b"):
            assert torch.allclose(fast_batch[k], ref_batch[k], rtol=0, atol=5e-4)
    else:
        assert len(fast_batch["image"]) == 3
        for v_fast, v_ref in zip(fast_batch["image"], ref_batch["image"]):
            assert torch.allclose(v_fast, v_ref, rtol=0, atol=5e-4)


def test_flip_before_multiview_matches_reference(tmp_path):
    records, source, _ = _write_jpeg_store(tmp_path, n=4, h=128, w=128)
    tf = Compose(
        Flip(p=1.0),
        MultiView(
            [
                Compose(RandomResizedCrop(40, scale=(0.1, 0.2)), Normalize()),
                Compose(RandomResizedCrop(40, scale=(0.1, 0.2)), Normalize()),
            ]
        ),
    )
    planner = Planner(RestartJpeg(), records, tf, sampler=EpochSampler(4, shuffle=False))
    fast_batch = next(iter(PlanLoader(planner, source, batch_size=4, seed=31, reference=False)))
    ref_batch = next(iter(PlanLoader(planner, source, batch_size=4, seed=31, reference=True)))
    for v_fast, v_ref in zip(fast_batch["image"], ref_batch["image"]):
        assert torch.allclose(v_fast, v_ref, rtol=0, atol=5e-4)


def test_patch_mask_token_footprints_reads_fewer_mcus_and_matches_reference(tmp_path):
    records, source, _ = _write_jpeg_store(tmp_path, n=6, h=192, w=192)
    dense_tf = Compose(RandomResizedCrop(64, scale=(0.45, 0.65), ratio=(0.95, 1.05)), Normalize())
    sparse_tf = Compose(
        RandomResizedCrop(64, scale=(0.45, 0.65), ratio=(0.95, 1.05)),
        Normalize(),
        PatchMask(patch_size=16, keep_ratio=0.1875),  # 3 of 16 patches
    )

    dense_planner = Planner(RestartJpeg(), records, dense_tf, sampler=EpochSampler(6, shuffle=False))
    sparse_planner = Planner(RestartJpeg(), records, sparse_tf, sampler=EpochSampler(6, shuffle=False))

    dense_plan = dense_planner.plan(np.random.default_rng([5, 0, 0]), 6, rows=np.arange(6))
    sparse_plan = sparse_planner.plan(np.random.default_rng([5, 0, 0]), 6, rows=np.arange(6))

    assert sparse_plan.regions is not None and sparse_plan.regions.kind == "sparse_patches"
    # Sparse token_footprints decodes strictly fewer MCUs and bytes than even dense RRC!
    assert len(sparse_plan.units.ids) < len(dense_plan.units.ids)
    assert int(sparse_plan.reads.size.sum()) < int(dense_plan.reads.size.sum())

    # And sparse partial decode matches reference=True (full image decode) to float precision!
    fast_loader = PlanLoader(sparse_planner, source, batch_size=6, seed=5, reference=False)
    ref_loader = PlanLoader(sparse_planner, source, batch_size=6, seed=5, reference=True)
    fast_batch = next(iter(fast_loader))
    ref_batch = next(iter(ref_loader))
    assert fast_batch["image"].shape == (6, 3, 3 * 16 * 16)
    assert torch.allclose(fast_batch["image"], ref_batch["image"], rtol=0, atol=5e-4)


def test_chunks_3d_multiview_union_decode_matches_reference(tmp_path):
    records, source, _ = _write_chunk_store(tmp_path, n=4, shape=(24, 24, 24), chunk=(8, 8, 8))
    tf = MultiView(
        {
            "view_a": Compose(RandomCrop((6, 6, 6))),
            "view_b": Compose(RandomCrop((6, 6, 6))),
        }
    )
    planner = Planner(Chunks(), records, tf, sampler=EpochSampler(4, shuffle=False))
    fast_plan = planner.plan(np.random.default_rng([13, 0, 0]), 4, rows=np.arange(4), full_decode=False)
    ref_plan = planner.plan(np.random.default_rng([13, 0, 0]), 4, rows=np.arange(4), full_decode=True)

    # Each 24^3 volume has 27 chunks; two 6^3 crops cover at most 16 chunks (typically 2-8).
    assert len(fast_plan.units.ids) < len(ref_plan.units.ids)
    fast_xs = fetch_and_decode(fast_plan, planner, source)
    ref_xs = fetch_and_decode(ref_plan, planner, source)
    for f_out, r_out in zip(fast_xs, ref_xs):
        for k in ("view_a", "view_b"):
            assert torch.equal(f_out[k], r_out[k])
