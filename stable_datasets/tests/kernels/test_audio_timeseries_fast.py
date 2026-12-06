"""Tests for 1D partial-read pushdown and the audio/1D fast paths."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from stable_datasets.codecs import Chunks
from stable_datasets.codecs.chunks import encode as encode_chunks
from stable_datasets.loading import EpochSampler, PlanLoader, Planner, Records
from stable_datasets.storage.sources import LocalSource
from stable_datasets.tests.kernels._modal_cases import MODAL_CASES
from stable_datasets.transforms import (
    Compose,
    FreqMask,
    GaussianNoise,
    InstanceNorm1D,
    LogMelSpectrogram,
    NanFill,
    RandomCrop1D,
    RandomGain,
    TimeMask,
    compile_pipeline,
)
from stable_datasets.transforms.kernels import lookup_fast


def _write_1d_chunk_store(tmp_path, arrays: list[np.ndarray], chunk: tuple[int, ...], compression: str = "zstd"):
    encoded = [encode_chunks(a, chunk=chunk, compression=compression) for a in arrays]
    path = tmp_path / "chunks_1d.bin"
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
        np.zeros(len(arrays), np.int64),
        pos,
        meta,
        np.concatenate(sizes).astype(np.int64),
        off,
        {"dtype": arrays[0].dtype.str, "compression": compression},
    )
    return records, LocalSource(records.files)


# ---------------------------------------------------------------------------
# 1. 1D partial-read pushdown through PlanLoader + Chunks
# ---------------------------------------------------------------------------


class TestPartialReadPushdown1D:
    def test_1d_waveform_chunk_partial_read_pushdown(self, tmp_path):
        rng = np.random.default_rng(0)
        # 8 waveforms of length 8192 chunked into 512-sample chunks (16 chunks each)
        wavs = [rng.standard_normal(8192).astype(np.float32) for _ in range(8)]
        records, source = _write_1d_chunk_store(tmp_path, wavs, chunk=(512,), compression="zlib")

        chain = Compose(
            RandomCrop1D(1024, time_axis=0, source="audio"),
            RandomGain((-4.0, 4.0), p=1.0, source="audio"),
            LogMelSpectrogram(sample_rate=16000, n_fft=256, hop_length=128, n_mels=40, source="audio"),
        )
        sampler = EpochSampler(num_samples=len(wavs), shuffle=False)
        planner = Planner(Chunks(), records, chain, sampler=sampler)

        fast_loader = PlanLoader(planner, source, batch_size=4, seed=42, key="audio", reference=False)
        ref_loader = PlanLoader(planner, source, batch_size=4, seed=42, key="audio", reference=True)

        fast_batches = list(fast_loader)
        ref_batches = list(ref_loader)
        assert len(fast_batches) == 2
        for fb, rb in zip(fast_batches, ref_batches):
            torch.testing.assert_close(fb["audio"], rb["audio"], atol=1e-5, rtol=1e-5)

        rep_fast = fast_loader.explain(analyze=True, batches=2)
        rep_ref = ref_loader.explain(analyze=True, batches=2)
        assert rep_fast.analyze is not None and rep_ref.analyze is not None
        # Window 1024 inside 8192 touches at most 3 of 16 chunks (~19% of chunks & bytes)
        assert rep_fast.analyze.decoded_units < rep_ref.analyze.decoded_units
        assert rep_fast.analyze.bytes_read < rep_ref.analyze.bytes_read
        assert rep_fast.analyze.unit_ratio < 0.30
        assert rep_fast.analyze.byte_ratio < 0.30

    def test_2d_multichannel_timeseries_chunk_partial_read_pushdown(self, tmp_path):
        rng = np.random.default_rng(1)
        # 6 recordings of shape (T=4096, C=12) chunked into (256, 12) (16 chunks each)
        series = [rng.standard_normal((4096, 12)).astype(np.float32) for _ in range(6)]
        records, source = _write_1d_chunk_store(tmp_path, series, chunk=(256, 12), compression="zlib")

        chain = Compose(
            RandomCrop1D(384, time_axis=0, source="series"),
            NanFill(strategy="ffill", time_axis=0, source="series"),
            InstanceNorm1D(time_axis=0, source="series"),
        )
        planner = Planner(Chunks(), records, chain, sampler=EpochSampler(num_samples=len(series), shuffle=False))

        fast_loader = PlanLoader(planner, source, batch_size=3, seed=7, key="series", reference=False)
        ref_loader = PlanLoader(planner, source, batch_size=3, seed=7, key="series", reference=True)

        for fb, rb in zip(fast_loader, ref_loader):
            # Chunks codec prepends a leading singleton axis for N-D chunked arrays -> (B, 1, T_crop, C)
            assert fb["series"].shape == (3, 1, 384, 12)
            torch.testing.assert_close(fb["series"], rb["series"], atol=1e-5, rtol=1e-5)

        rep_fast = fast_loader.explain(analyze=True, batches=2)
        rep_ref = ref_loader.explain(analyze=True, batches=2)
        assert rep_fast.analyze.decoded_units < rep_ref.analyze.decoded_units
        assert rep_fast.analyze.bytes_read < rep_ref.analyze.bytes_read
        assert rep_fast.analyze.unit_ratio < 0.30
        assert rep_fast.analyze.byte_ratio < 0.30


# ---------------------------------------------------------------------------
# 2. Registry-dispatched audio / 1D fast paths vs the reference executor
# ---------------------------------------------------------------------------

AUDIO_TS_CASES = [c for c in MODAL_CASES if c[1] in ("audio", "ts1d")]


def _assert_batches_close(got: dict, want: dict, *, atol: float = 1e-5):
    assert got.keys() == want.keys()
    for k, w in want.items():
        if isinstance(w, torch.Tensor) and w.is_floating_point():
            torch.testing.assert_close(got[k], w, atol=atol, rtol=atol, equal_nan=True)
        else:
            assert torch.equal(got[k], w), k


class TestFastPathsEquivalence:
    @pytest.mark.parametrize("name,codec,sig,build", AUDIO_TS_CASES, ids=[c[0] for c in AUDIO_TS_CASES])
    def test_apply_batch_matches_reference_eager_and_compiled(self, name, codec, sig, build):
        pipe, batch, shapes = build()
        compiled = compile_pipeline(pipe, input_keys=list(batch), warn_fusion_breaks=False)
        params = compiled.draw(np.random.default_rng(123), shapes)

        ref = compiled.apply_batch(batch, params, reference=True)
        via_registry = compiled.apply_batch(batch, params)
        _assert_batches_close(via_registry, ref)

        entry = lookup_fast("view", codec, sig, "cpu")
        direct = entry.fn(batch, tuple(pipe.ops), params, compile=False)
        _assert_batches_close(direct, ref)
        fused = entry.fn(batch, tuple(pipe.ops), params, compile=True)
        _assert_batches_close(fused, ref, atol=1e-4)

    def test_audio_batch_dispatches_to_fast_entry_not_slot_executor(self, monkeypatch):
        pipe, batch, shapes = MODAL_CASES[1][3]()
        compiled = compile_pipeline(pipe, input_keys=list(batch), warn_fusion_breaks=False)
        params = compiled.draw(np.random.default_rng(0), shapes)

        def _boom(*a, **k):
            raise AssertionError("fast path was not used")

        monkeypatch.setattr("stable_datasets.transforms.compiler._run_steps_batch", _boom)
        compiled.apply_batch(batch, params)

    @pytest.mark.gpu
    def test_gpu_fast_path_parity(self):
        if not torch.cuda.is_available():
            pytest.skip("CUDA device required for GPU benchmark")

        pipe = Compose(
            RandomCrop1D(12000, time_axis=-1, source="audio"),
            RandomGain((-6.0, 6.0), p=1.0, source="audio"),
            GaussianNoise(0.01, p=1.0, source="audio"),
            LogMelSpectrogram(sample_rate=16000, n_fft=400, hop_length=160, n_mels=80, source="audio", target="mel"),
            TimeMask(10, num_masks=2, p=1.0, source="mel"),
            FreqMask(8, num_masks=2, p=1.0, source="mel"),
        )
        wav = torch.randn(64, 16000)
        compiled = compile_pipeline(pipe, input_keys=["audio"], warn_fusion_breaks=False)
        params = compiled.draw(np.random.default_rng(0), {"audio": np.full((64, 1), 16000, dtype=np.int64)})
        out_cpu = compiled.apply_batch({"audio": wav}, params)["mel"]
        out_gpu = compiled.apply_batch({"audio": wav.cuda()}, params)["mel"]
        assert out_gpu.is_cuda
        torch.testing.assert_close(out_gpu.cpu(), out_cpu, atol=1e-4, rtol=1e-4)
