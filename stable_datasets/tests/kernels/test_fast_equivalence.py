"""Parametrized equivalence harness comparing every registered decode-stage ``FAST`` entry against ``reference=True``
using identical drawn parameters, plus padded-canvas multi-box ``Regions`` bitwise tests, ``explain(analyze=True)``
verification, and ``@pytest.mark.gpu`` Hydra ``qed`` equivalence & benchmark tests.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from stable_datasets.codecs import Chunks, RestartJpeg
from stable_datasets.loading import EpochSampler, PlanLoader, Planner, Records, fetch
from stable_datasets.loading.plan import decode_sample
from stable_datasets.storage.sources import LocalSource
from stable_datasets.transforms import (
    CenterCrop,
    Compose,
    Flip,
    MultiView,
    Normalize,
    PatchMask,
    RandomCrop,
    RandomResizedCrop,
    Resize,
)
from stable_datasets.transforms.kernels import DecodedCanvas, decode_canvas, decode_canvas_np, list_fast


def _psnr_torch(a: torch.Tensor, b: torch.Tensor, peak: float = 1.0) -> float:
    diff = (a.detach().float().cpu() - b.detach().float().cpu()).numpy()
    mse = float(np.mean(diff**2))
    return 99.9 if mse == 0.0 else float(10.0 * np.log10((peak**2) / mse))


def _natural_img(h: int, w: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:h, :w].astype(np.float64)
    r = 128.0 + 65.0 * np.sin(2.0 * np.pi * xx / max(w, 1)) * np.cos(np.pi * yy / max(h, 1))
    g = 120.0 + 55.0 * np.cos(2.0 * np.pi * yy / max(h, 1)) + 25.0 * (xx / max(w, 1))
    b = 110.0 + 70.0 * np.sin(np.pi * (xx + yy) / max(h + w, 1))
    img = np.stack([r, g, b], axis=-1) + rng.normal(0.0, 3.0, (h, w, 3))
    return np.clip(np.round(img), 0, 255).astype(np.uint8)


def build_heterogeneous_jpeg_store(tmp_path, *, include_gray: bool = False, large: bool = False):
    """Build a restart-JPEG store with heterogeneous (H_i, W_i) sizes, subsamplings, and Huffman tables."""
    pytest.importorskip("numba")
    pytest.importorskip("PIL")
    from stable_datasets.codecs import jpeg_restart as fcodec
    from stable_datasets.tests.codecs.test_gpu_jpeg import restart_coded

    if large:
        specs = [
            (512, 512, {"quality": 90, "subsampling": 2}, False, 0),
            (512, 640, {"quality": 90, "subsampling": 2}, False, 1),
            (640, 512, {"quality": 85, "subsampling": 1}, False, 2),
            (512, 512, {"quality": 90, "subsampling": 0}, False, 3),
        ]
    else:
        specs = [
            (192, 256, {"quality": 92, "subsampling": 2}, False, 0),
            (136, 200, {"quality": 85, "subsampling": 1}, False, 1),
            (160, 144, {"quality": 90, "subsampling": 0}, False, 2),
            (208, 192, {"quality": 90, "subsampling": 2, "optimize": True}, False, 3),
            (128, 192, {"quality": 80, "subsampling": 2}, False, 4),
            (224, 224, {"quality": 92, "subsampling": 2}, False, 5),
        ]
        if include_gray:
            specs.append((144, 176, {"quality": 90}, True, 6))

    coded = []
    for h, w, save, gray, seed in specs:
        coded.extend(restart_coded([_natural_img(h, w, seed)], gray=gray, **save))

    path = tmp_path / ("large_jpegs.bin" if large else "hetero_jpegs.bin")
    pad = 128
    blobs = [j.tobytes() for j, _ in coded]
    path.write_bytes(b"".join(b"\x00" * pad + b for b in blobs))
    pos = np.cumsum([pad] + [len(b) + pad for b in blobs[:-1]], dtype=np.int64)
    buf = np.concatenate([j for j, _ in coded])
    off = np.concatenate(([0], np.cumsum([len(b) for b in blobs], dtype=np.int64)))
    info = fcodec.probe(buf, off)
    seg, seg_off, ok = fcodec.segment_lengths(buf, off, info)
    assert ok.all()
    meta = {k: info[k] for k in ("h", "w", "mcu_h", "mcu_w")}
    meta["sos_end"] = info["sos_end"] - off[:-1]
    records = Records([str(path)], np.zeros(len(coded), np.int64), pos, meta, seg, seg_off, {})
    return records, LocalSource(records.files)


@pytest.fixture(scope="module")
def hetero_store(tmp_path_factory):
    return build_heterogeneous_jpeg_store(tmp_path_factory.mktemp("hetero"), include_gray=False)


@pytest.fixture(scope="module")
def hetero_store_with_gray(tmp_path_factory):
    return build_heterogeneous_jpeg_store(tmp_path_factory.mktemp("hetero_gray"), include_gray=True)


@pytest.fixture(scope="module")
def large_store(tmp_path_factory):
    return build_heterogeneous_jpeg_store(tmp_path_factory.mktemp("large"), large=True)


# ---------------------------------------------------------------------------------------------------------------
# 1. Direct padded-canvas bitwise equivalence for multi-box CSR Regions on heterogeneous (H_i, W_i) images
# ---------------------------------------------------------------------------------------------------------------
REGION_CHAINS = {
    "dense_rrc": Compose(RandomResizedCrop(48, scale=(0.15, 0.45)), Normalize()),
    "commuted_flip_rrc": Compose(Flip(p=1.0), RandomResizedCrop(48, scale=(0.15, 0.45)), Normalize()),
    "multiview_union": MultiView(
        {
            "global": Compose(RandomResizedCrop(48, scale=(0.25, 0.45)), Flip(p=0.5), Normalize()),
            "local_a": Compose(RandomResizedCrop(32, scale=(0.06, 0.15)), Normalize()),
            "local_b": Compose(RandomResizedCrop(32, scale=(0.06, 0.15)), Normalize()),
        }
    ),
    "sparse_patch_mask": Compose(
        RandomResizedCrop(64, scale=(0.35, 0.65)),
        Normalize(),
        PatchMask(patch_size=16, keep_ratio=0.25),
    ),
    "random_crop": Compose(RandomCrop((40, 48))),
    "center_crop": Compose(CenterCrop((48, 48))),
}


@pytest.mark.parametrize("gap", [0, 64])
@pytest.mark.parametrize("chain_name", list(REGION_CHAINS))
def test_padded_canvas_cpu_matches_reference_bitwise_on_heterogeneous_images(hetero_store_with_gray, chain_name, gap):
    """Exact uint8 bitwise equality between padded-canvas selective MCU decode and per-sample reference decode_units."""
    records, source = hetero_store_with_gray
    n = len(records)
    chain = REGION_CHAINS[chain_name]
    planner = Planner(RestartJpeg(dct_scale="1/1"), records, chain, sampler=EpochSampler(n, shuffle=False), gap=gap)
    plan = planner.plan(np.random.default_rng(123), n, rows=np.arange(n))
    buf, piece_start = fetch(plan, source)

    canvas = decode_canvas_np(plan, records, buf, piece_start)
    assert isinstance(canvas, DecodedCanvas)
    assert canvas.canvas.ndim == 4 and canvas.canvas.shape[0] == n and canvas.canvas.dtype == np.uint8

    for i in range(n):
        got = canvas.slice_sample(i)
        want = decode_sample(plan, planner, buf, piece_start, i)
        assert got.dtype == torch.uint8 and want.dtype == torch.uint8
        assert got.shape == want.shape, (chain_name, i, got.shape, want.shape)
        assert torch.equal(got, want), f"bitwise mismatch on {chain_name} sample {i}"


@pytest.mark.parametrize("dct_scale", ["1/1", "1/2"])
@pytest.mark.parametrize("chain_name", ["dense_rrc", "multiview_union", "sparse_patch_mask"])
def test_native_canvas_decode_matches_numpy_decoder(hetero_store_with_gray, chain_name, dct_scale, monkeypatch):
    """The libjpeg-turbo MCU-column decode of the CPU canvas is pixel-identical to the numpy lane-parallel decoder
    (and so to the GPU kernels) over 4:2:0 / 4:4:4 / gray images; reduced DCT scales stay on the numpy decoder."""
    import stable_datasets.codecs.gpu_jpeg as gj

    records, source = hetero_store_with_gray
    n = len(records)
    codec = RestartJpeg(dct_scale=dct_scale)
    planner = Planner(codec, records, REGION_CHAINS[chain_name], sampler=EpochSampler(n, shuffle=False), gap=0)
    plan = planner.plan(np.random.default_rng(5), n, rows=np.arange(n))
    buf, piece_start = fetch(plan, source)
    scales = np.full(n, codec.dct_denom, dtype=np.int32)

    calls = []
    real = gj.decode_mcus_native
    monkeypatch.setattr(gj, "decode_mcus_native", lambda *a, **k: calls.append(1) or real(*a, **k))
    native = decode_canvas_np(plan, records, buf, piece_start, dct_scales=scales)
    if dct_scale != "1/1":
        assert not calls
    elif not calls:
        pytest.skip("no C compiler / libjpeg headers")
    monkeypatch.setattr(gj, "decode_mcus_native", lambda *a, **k: False)
    ref = decode_canvas_np(plan, records, buf, piece_start, dct_scales=scales)
    assert np.array_equal(native.canvas, ref.canvas)


# ---------------------------------------------------------------------------------------------------------------
# 2. Reusable parametrized equivalence harness over ALL registered decode-stage FAST entries
# ---------------------------------------------------------------------------------------------------------------
def _collect_site1_entries(device: str):
    return [e for e in list_fast(stage="decode", device=device) if e.codec == "jpeg-restart"]


def _assert_batch_equivalent(
    fast_batch: dict,
    ref_batch: dict,
    *,
    approximate: bool,
    min_psnr_db: float = 20.0,
    exact_uint8: bool = False,
):
    """Reusable assertion comparing FAST output against reference=True output on identical drawn params."""
    assert torch.equal(fast_batch["record"].cpu(), ref_batch["record"].cpu())
    for key in fast_batch:
        if key in ("record", "batch", "label"):
            continue
        fv, rv = fast_batch[key], ref_batch[key]
        if isinstance(fv, dict):
            assert isinstance(rv, dict) and set(fv.keys()) == set(rv.keys())
            for sk in fv:
                _assert_tensor_pair(
                    fv[sk], rv[sk], approximate=approximate, min_psnr_db=min_psnr_db, exact_uint8=exact_uint8
                )
        elif isinstance(fv, list):
            assert isinstance(rv, list) and len(fv) == len(rv)
            for a, b in zip(fv, rv):
                _assert_tensor_pair(a, b, approximate=approximate, min_psnr_db=min_psnr_db, exact_uint8=exact_uint8)
        elif isinstance(fv, torch.Tensor):
            _assert_tensor_pair(fv, rv, approximate=approximate, min_psnr_db=min_psnr_db, exact_uint8=exact_uint8)


def _assert_tensor_pair(
    a: torch.Tensor,
    b: torch.Tensor,
    *,
    approximate: bool,
    min_psnr_db: float,
    exact_uint8: bool,
):
    a_cpu, b_cpu = a.detach().cpu(), b.detach().cpu()
    assert a_cpu.shape == b_cpu.shape, f"shape mismatch: {a_cpu.shape} vs {b_cpu.shape}"
    assert a_cpu.dtype == b_cpu.dtype, f"dtype mismatch: {a_cpu.dtype} vs {b_cpu.dtype}"
    if exact_uint8:
        assert torch.equal(a_cpu, b_cpu)
    elif not approximate:
        assert torch.allclose(a_cpu, b_cpu, rtol=0, atol=5e-4)
    else:
        # Normalized floats have range roughly [-2.5, 2.5]; evaluate PSNR against peak=4.5 (or 1.0 in [0,1]).
        peak = float(max(b_cpu.max().item() - b_cpu.min().item(), 1.0))
        psnr = _psnr_torch(a_cpu, b_cpu, peak=peak)
        assert psnr >= min_psnr_db, f"PSNR {psnr:.2f} dB < {min_psnr_db:.1f} dB"


@pytest.mark.parametrize(
    "entry",
    _collect_site1_entries("cpu"),
    ids=lambda e: e.name,
)
@pytest.mark.parametrize(
    "chain_name,chain",
    [
        ("rrc", Compose(RandomResizedCrop(48, scale=(0.45, 0.85)), Flip(p=0.5), Normalize())),
        ("flip_rrc", Compose(Flip(p=1.0), RandomResizedCrop(48, scale=(0.45, 0.85)), Normalize())),
        (
            "multiview",
            MultiView(
                {
                    "global": Compose(RandomResizedCrop(48, scale=(0.45, 0.85)), Flip(p=0.5), Normalize()),
                    "local": Compose(RandomResizedCrop(32, scale=(0.25, 0.55)), Normalize()),
                }
            ),
        ),
        (
            "sparse_patch_mask",
            Compose(RandomResizedCrop(48, scale=(0.5, 0.85)), Normalize(), PatchMask(patch_size=16, keep_ratio=0.34)),
        ),
    ],
)
def test_site1_cpu_fast_registry_equivalence(large_store, entry, chain_name, chain):
    """Parametrized equivalence test for EVERY registered CPU decode-stage FAST entry vs reference=True."""
    records, source = large_store
    n = len(records)
    dct_scale = entry.signature[1]
    codec = RestartJpeg(dct_scale=dct_scale)
    planner = Planner(codec, records, chain, sampler=EpochSampler(n, shuffle=False), gap=16)

    fast_loader = PlanLoader(planner, source, batch_size=n, seed=19, device="cpu", reference=False)
    ref_loader = PlanLoader(planner, source, batch_size=n, seed=19, device="cpu", reference=True)

    assert fast_loader.decode_fast is not None and fast_loader.decode_fast.entry is entry
    assert ref_loader.decode_fast is not None and not ref_loader.decode_fast.matched
    assert ref_loader.decode_fast.fallback_reason == "reference=True"

    fast_batch = next(iter(fast_loader))
    ref_batch = next(iter(ref_loader))

    if dct_scale == "1/1":
        # Exact fast path vs full-res reference
        _assert_batch_equivalent(fast_batch, ref_batch, approximate=False)
    elif dct_scale == "auto":
        # Auto selects safe DCT scale vs full-res 1/1 reference
        min_psnr = float((entry.tolerance or {}).get("min_psnr_db", 22.0))
        _assert_batch_equivalent(fast_batch, ref_batch, approximate=True, min_psnr_db=min_psnr)
    else:
        # 1) Exact match against the codec's own CPU reference at the same fixed dct_scale
        _assert_batch_equivalent(fast_batch, ref_batch, approximate=False)
        # 2) Numerical accuracy (PSNR) against full-resolution 1/1 reference with identical drawn params
        full_planner = Planner(RestartJpeg(dct_scale="1/1"), records, chain, sampler=EpochSampler(n, shuffle=False))
        full_ref_batch = next(iter(PlanLoader(full_planner, source, batch_size=n, seed=19, reference=True)))
        min_psnr = float((entry.tolerance or {}).get("min_psnr_db", 20.0))
        _assert_batch_equivalent(fast_batch, full_ref_batch, approximate=True, min_psnr_db=min_psnr)


def test_site1_exact_uint8_equivalence_without_resampling(hetero_store):
    """Without float resampling (RandomCrop / Flip), FAST 1/1 decode is bitwise torch.equal to reference=True."""
    records, source = hetero_store
    n = len(records)
    for chain in (Compose(RandomCrop((48, 64)), Flip(p=0.5)), Compose(CenterCrop((64, 64)))):
        planner = Planner(RestartJpeg(), records, chain, sampler=EpochSampler(n, shuffle=False), gap=16)
        fast_b = next(iter(PlanLoader(planner, source, batch_size=n, seed=7, reference=False)))
        ref_b = next(iter(PlanLoader(planner, source, batch_size=n, seed=7, reference=True)))
        _assert_batch_equivalent(fast_b, ref_b, approximate=False, exact_uint8=True)


# ---------------------------------------------------------------------------------------------------------------
# 3. PlanLoader.explain(analyze=True) integration tests
# ---------------------------------------------------------------------------------------------------------------
def test_explain_analyze_reports_site1_fast_dct_scale_preads_mcus_and_timings(large_store):
    records, source = large_store
    n = len(records)
    chain = Compose(Flip(p=1.0), RandomResizedCrop(64, scale=(0.25, 0.55)), Normalize())

    # 1) Exact 1/1 FAST entry
    planner_exact = Planner(
        RestartJpeg(dct_scale="1/1"), records, chain, sampler=EpochSampler(n, shuffle=False), gap=16
    )
    loader_exact = PlanLoader(planner_exact, source, batch_size=n, seed=11, reference=False)
    rep_exact = loader_exact.explain(analyze=True)
    assert rep_exact.decode_fast is not None and rep_exact.decode_fast.matched
    assert rep_exact.decode_fast.name == "jpeg_restart.cpu_canvas"
    assert rep_exact.dct_scale == "1/1"
    assert rep_exact.analyze is not None
    assert rep_exact.analyze.fast_decode_name == "jpeg_restart.cpu_canvas"
    assert rep_exact.analyze.effective_dct_scale == "1/1"
    assert rep_exact.analyze.bytes_read < rep_exact.analyze.full_record_bytes
    assert rep_exact.analyze.pread_calls == rep_exact.analyze.read_calls and rep_exact.analyze.pread_calls > 0
    assert rep_exact.analyze.decoded_mcus < rep_exact.analyze.total_mcus
    assert rep_exact.analyze.plan_ms >= 0.0 and rep_exact.analyze.io_ms >= 0.0
    assert rep_exact.analyze.decode_ms > 0.0 and rep_exact.analyze.total_ms > 0.0
    text_exact = str(rep_exact)
    assert "FAST[jpeg_restart.cpu_canvas]" in text_exact
    assert "dct_scale=1/1" in text_exact
    assert "pread_calls=" in text_exact
    assert "mcus=" in text_exact
    assert "timings (ms):" in text_exact

    # 2) Auto DCT scale on 512x512 -> Resize(64) selects 1/8 automatically!
    chain_resize = Compose(Resize(64), Normalize())
    planner_auto = Planner(
        RestartJpeg(dct_scale="auto"), records, chain_resize, sampler=EpochSampler(n, shuffle=False)
    )
    loader_auto = PlanLoader(planner_auto, source, batch_size=n, seed=11, reference=False)
    rep_auto = loader_auto.explain(analyze=True)
    assert rep_auto.decode_fast is not None and rep_auto.decode_fast.name == "jpeg_restart.cpu_canvas_dct_auto"
    assert rep_auto.analyze is not None
    assert rep_auto.analyze.effective_dct_scale == "1/8"
    assert rep_auto.dct_scale == "1/8"
    assert "dct_scale=1/8" in str(rep_auto)

    # 3) reference=True reports fallback_reason="reference=True" and decodes 100% of MCUs at 1/1
    loader_ref = PlanLoader(planner_auto, source, batch_size=n, seed=11, reference=True)
    rep_ref = loader_ref.explain(analyze=True)
    assert rep_ref.decode_fast is not None and not rep_ref.decode_fast.matched
    assert rep_ref.decode_fast.fallback_reason == "reference=True"
    assert rep_ref.analyze is not None
    assert rep_ref.analyze.fast_decode_name is None
    assert rep_ref.analyze.effective_dct_scale == "1/1"
    assert rep_ref.analyze.decoded_mcus == rep_ref.analyze.total_mcus
    assert "fallback: reference=True" in str(rep_ref)


def test_explain_reports_fallback_for_non_fast_codec_and_unavailable_cuda(tmp_path, hetero_store):
    # Non-FAST codec (Chunks) reports clean "no FAST entry" fallback
    from stable_datasets.codecs.chunks import encode as encode_chunks

    vol = np.zeros((16, 16, 16), dtype=np.uint8)
    blobs, meta = encode_chunks(vol, (8, 8, 8), compression="none")
    p = tmp_path / "chunks.bin"
    p.write_bytes(b"".join(blobs))
    sizes = np.array([len(b) for b in blobs], dtype=np.int64)
    rec = Records(
        [str(p)],
        np.zeros(1, np.int64),
        np.zeros(1, np.int64),
        {"shape": np.array([meta["shape"]]), "chunk": np.array([meta["chunk"]])},
        sizes,
        np.array([0, len(sizes)], np.int64),
        {"dtype": "uint8", "compression": "none"},
    )
    loader = PlanLoader(Planner(Chunks(), rec, RandomCrop((8, 8, 8))), LocalSource(rec.files), 1, batches=1)
    rep = loader.explain(analyze=True)
    assert rep.decode_fast is not None and not rep.decode_fast.matched
    assert "no FAST entry" in (rep.decode_fast.fallback_reason or "")
    assert rep.analyze is not None and rep.analyze.effective_dct_scale is None

    # device="cuda" without CUDA explains cleanly on CPU hosts (decode falls back to the workers) and fails on iteration
    if not torch.cuda.is_available():
        records, source = hetero_store
        planner = Planner(RestartJpeg(), records, Compose(RandomCrop((32, 32))))
        cuda_loader = PlanLoader(planner, source, batch_size=2, batches=1, device="cuda")
        rep_cuda = cuda_loader.explain(analyze=False)
        assert cuda_loader.codec_stage == "ready"
        assert rep_cuda.main_stages == ("h2d (non-blocking, pinned)",)
        assert "unavailable" in (rep_cuda.stage_note or "")
        with pytest.raises(RuntimeError, match="CUDA is not available"):
            next(iter(cuda_loader))


# ---------------------------------------------------------------------------------------------------------------
# 4. GPU Triton Equivalence & Hydra qed Benchmark Suite (@pytest.mark.gpu)
# ---------------------------------------------------------------------------------------------------------------
@pytest.mark.gpu
@pytest.mark.parametrize("gap", [0, 64])
@pytest.mark.parametrize("chain_name", list(REGION_CHAINS))
@pytest.mark.parametrize("dct_scale", ["1/1", "1/2", "1/4", "1/8"])
def test_gpu_padded_canvas_matches_cpu_bitwise(hetero_store_with_gray, chain_name, gap, dct_scale):
    """Triton GPU selective multi-box canvas decode equals CPU reference bitwise across all DCT scales."""
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    pytest.importorskip("triton")

    records, source = hetero_store_with_gray
    n = len(records)
    chain = REGION_CHAINS[chain_name]
    codec = RestartJpeg(dct_scale=dct_scale)
    planner = Planner(codec, records, chain, sampler=EpochSampler(n, shuffle=False), gap=gap)
    plan = planner.plan(np.random.default_rng(77), n, rows=np.arange(n))
    buf, piece_start = fetch(plan, source)
    scales = np.full(n, codec.dct_denom, dtype=np.int32)

    gpu_canvas = decode_canvas(plan, records, buf, piece_start, device="cuda", dct_scales=scales)
    cpu_canvas = decode_canvas_np(plan, records, buf, piece_start, dct_scales=scales)
    assert gpu_canvas.canvas.is_cuda
    assert np.array_equal(gpu_canvas.canvas.cpu().numpy(), cpu_canvas.canvas)
    for i in range(n):
        assert torch.equal(gpu_canvas.slice_sample(i).cpu(), cpu_canvas.slice_sample(i))
        if dct_scale == "1/1":
            assert torch.equal(gpu_canvas.slice_sample(i).cpu(), decode_sample(plan, planner, buf, piece_start, i))


@pytest.mark.gpu
@pytest.mark.parametrize("entry", _collect_site1_entries("cuda"), ids=lambda e: e.name)
@pytest.mark.parametrize(
    "chain_name,chain",
    [
        ("rrc", Compose(RandomResizedCrop(48, scale=(0.45, 0.85)), Flip(p=0.5), Normalize())),
        ("flip_rrc", Compose(Flip(p=1.0), RandomResizedCrop(48, scale=(0.45, 0.85)), Normalize())),
        (
            "multiview",
            MultiView(
                {
                    "global": Compose(RandomResizedCrop(48, scale=(0.45, 0.85)), Flip(p=0.5), Normalize()),
                    "local": Compose(RandomResizedCrop(32, scale=(0.25, 0.55)), Normalize()),
                }
            ),
        ),
        (
            "sparse_patch_mask",
            Compose(RandomResizedCrop(48, scale=(0.5, 0.85)), Normalize(), PatchMask(patch_size=16, keep_ratio=0.34)),
        ),
    ],
)
def test_site1_gpu_fast_registry_equivalence(large_store, entry, chain_name, chain):
    """Parametrized equivalence test for EVERY registered CUDA decode-stage FAST entry vs reference=True."""
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    pytest.importorskip("triton")

    records, source = large_store
    n = len(records)
    dct_scale = entry.signature[1]
    codec = RestartJpeg(dct_scale=dct_scale)
    planner = Planner(codec, records, chain, sampler=EpochSampler(n, shuffle=False), gap=16)

    fast_loader = PlanLoader(planner, source, batch_size=n, seed=23, device="cuda", reference=False)
    ref_loader = PlanLoader(planner, source, batch_size=n, seed=23, device="cpu", reference=True)

    assert fast_loader.decode_fast is not None and fast_loader.decode_fast.entry is entry
    fast_batch = next(iter(fast_loader))
    ref_batch = next(iter(ref_loader))

    if dct_scale == "1/1":
        _assert_batch_equivalent(fast_batch, ref_batch, approximate=False)
    elif dct_scale == "auto":
        min_psnr = float((entry.tolerance or {}).get("min_psnr_db", 22.0))
        _assert_batch_equivalent(fast_batch, ref_batch, approximate=True, min_psnr_db=min_psnr)
    else:
        _assert_batch_equivalent(fast_batch, ref_batch, approximate=False)
        full_planner = Planner(RestartJpeg(dct_scale="1/1"), records, chain, sampler=EpochSampler(n, shuffle=False))
        full_ref_batch = next(iter(PlanLoader(full_planner, source, batch_size=n, seed=23, reference=True)))
        min_psnr = float((entry.tolerance or {}).get("min_psnr_db", 20.0))
        _assert_batch_equivalent(fast_batch, full_ref_batch, approximate=True, min_psnr_db=min_psnr)


@pytest.mark.gpu
def test_gpu_dct_scale_benchmark_smoke(tmp_path):
    """Hydra qed GPU benchmark smoke test comparing 1/1 vs 1/2, 1/4, 1/8, and 'auto' decode_ms via explain(analyze=True)."""
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    pytest.importorskip("triton")

    records, source = build_heterogeneous_jpeg_store(tmp_path, large=True)
    chain = Compose(RandomResizedCrop(64, scale=(0.5, 0.9)), Flip(p=0.5), Normalize())
    timings: dict[str, float] = {}

    for scale in ("1/1", "1/2", "1/4", "1/8", "auto"):
        planner = Planner(RestartJpeg(dct_scale=scale), records, chain, gap=16)
        loader = PlanLoader(planner, source, batch_size=32, batches=4, seed=0, device="cuda")
        # Warmup Triton kernel compilation
        next(iter(loader))
        rep = loader.explain(analyze=True, batches=3)
        assert rep.decode_fast is not None and rep.decode_fast.matched
        assert rep.analyze is not None and rep.analyze.decode_ms > 0.0
        timings[scale] = rep.analyze.decode_ms

    assert all(v > 0.0 for v in timings.values())
