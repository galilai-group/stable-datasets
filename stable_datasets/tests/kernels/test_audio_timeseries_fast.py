"""Tests for 1D partial-read pushdown, audio/1D fast paths, GPU benchmarks, and synthetic schema smoke tests."""

from __future__ import annotations

import time

import numpy as np
import pytest
import torch

from stable_datasets.codecs import Chunks
from stable_datasets.codecs.chunks import encode as encode_chunks
from stable_datasets.core.cache import open_cache
from stable_datasets.core.dataset import StableDataset
from stable_datasets.core.schema import Audio, ClassLabel, DatasetInfo, Features, Sequence, Value
from stable_datasets.loading import EpochSampler, PlanLoader, Planner, Records
from stable_datasets.storage import RowStorage
from stable_datasets.storage.rows import write_lance_cache
from stable_datasets.storage.sources import LocalSource
from stable_datasets.tests.kernels._modal_cases import MODAL_CASES
from stable_datasets.transforms import (
    ChannelMask,
    Compose,
    FreqMask,
    GaussianNoise,
    InstanceNorm1D,
    LogMelSpectrogram,
    NanFill,
    Pad1D,
    PercentileScaler,
    PolarityInvert,
    RandomCrop1D,
    RandomGain,
    RandomScale,
    TimeMask,
    ZScoreScaler,
    compile_pipeline,
)
from stable_datasets.transforms.kernels import lookup_fast, select_view_fast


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


def _make_lance_dataset(tmp_path, name: str, features: Features, rows: list[dict]) -> StableDataset:
    cache_dir = tmp_path / name
    meta = write_lance_cache(enumerate(rows), features, cache_dir, num_encode_workers=0)
    opened = open_cache(meta.cache_dir, features)
    return StableDataset(
        features=features,
        info=DatasetInfo(features=features),
        backend=opened.backend,
        num_rows=opened.num_rows,
        storage=RowStorage(),
    )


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
    def test_registered_for_cpu_cuda_and_jax(self, name, codec, sig, build):
        for device in ("cpu", "cuda", "jax"):
            entry = lookup_fast("view", codec, sig, device)
            assert entry is not None and entry.stage == "view" and entry.codec == codec
        pipe, _, _ = build()
        top, _, plan = select_view_fast(pipe, device="cpu")
        assert top.matched and top.signature == sig and plan.matched_all
        assert not select_view_fast(pipe, device="cpu", reference=True)[0].matched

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

    def test_record_params_round_trip(self):
        pipe, batch, shapes = MODAL_CASES[0][3]()
        compiled = compile_pipeline(pipe, input_keys=list(batch), warn_fusion_breaks=False)
        out = compiled.apply_batch(batch, None, rng=np.random.default_rng(1), record_params=True)
        assert len(out["_params"]) == 8

    def test_audio_batch_dispatches_to_fast_entry_not_slot_executor(self, monkeypatch):
        pipe, batch, shapes = MODAL_CASES[1][3]()
        compiled = compile_pipeline(pipe, input_keys=list(batch), warn_fusion_breaks=False)
        params = compiled.draw(np.random.default_rng(0), shapes)

        def _boom(*a, **k):
            raise AssertionError("fast path was not used")

        monkeypatch.setattr("stable_datasets.transforms.compiler._run_steps_batch", _boom)
        compiled.apply_batch(batch, params)

    @pytest.mark.gpu
    def test_gpu_fast_path_benchmark_and_parity(self):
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

        for _ in range(3):
            compiled.apply_batch({"audio": wav.cuda()}, params)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(20):
            compiled.apply_batch({"audio": wav.cuda()}, params)
        torch.cuda.synchronize()
        assert (time.perf_counter() - t0) > 0.0


# ---------------------------------------------------------------------------
# 3. End-to-end synthetic schema smoke tests through PlanLoader (zero network)
# ---------------------------------------------------------------------------


class TestSyntheticSchemaSmokePlanLoader:
    def test_speech_commands_and_fsd50k_layouts(self, tmp_path):
        rng = np.random.default_rng(200)

        # SpeechCommands-like schema (including Audio feature dict + ragged waveform lengths)
        sc_features = Features(
            {
                "audio": Audio(sample_rate=16000),
                "label": ClassLabel(names=["yes", "no", "up", "down"]),
                "speaker_id": Value("string"),
            }
        )
        sc_rows = [
            {
                "audio": {"array": rng.standard_normal(1200 + (i % 3) * 300).astype(np.float32), "sample_rate": 16000},
                "label": i % 4,
                "speaker_id": f"spk_{i}",
            }
            for i in range(8)
        ]
        sc_ds = _make_lance_dataset(tmp_path, "speech_commands", sc_features, sc_rows)

        mel_pipe = Compose(
            RandomCrop1D(1600, time_axis=-1, source="audio"),
            RandomGain((-4.0, 4.0), source="audio"),
            LogMelSpectrogram(sample_rate=16000, n_fft=256, hop_length=128, n_mels=40, source="audio", target="mel"),
            TimeMask(4, source="mel"),
            FreqMask(4, source="mel"),
        )
        fast_loader = sc_ds.loader(4, transforms=mel_pipe, shuffle=True, seed=11)
        ref_loader = sc_ds.loader(4, transforms=mel_pipe, shuffle=True, seed=11, reference=True)
        for fb, rb in zip(fast_loader, ref_loader):
            assert fb["mel"].shape == (4, 40, 1600 // 128 + 1)
            torch.testing.assert_close(fb["mel"], rb["mel"], atol=1e-5, rtol=1e-5)
            assert torch.equal(fb["label"], rb["label"])

        # FSD50K-like schema (multi-label Sequence(ClassLabel) + 2D waveform Sequence)
        fsd_features = Features(
            {
                "series": Sequence(Sequence(Value("float32"))),
                "sample_rate": Value("int32"),
                "labels": Sequence(ClassLabel(names=["bark", "meow", "siren", "speech"])),
            }
        )
        fsd_rows = [
            {
                "series": rng.standard_normal((1, 1000 + i * 100)).astype(np.float32).tolist(),
                "sample_rate": 16000,
                "labels": [i % 4, (i + 1) % 4] if i % 2 == 0 else [i % 4],
            }
            for i in range(6)
        ]
        fsd_ds = _make_lance_dataset(tmp_path, "fsd50k", fsd_features, fsd_rows)
        raw_pipe = Compose(
            RandomCrop1D(1024, time_axis=-1, source="series"),
            RandomGain((-3.0, 3.0), source="series"),
            PolarityInvert(0.5, source="series"),
            GaussianNoise(0.01, source="series"),
        )
        batches = list(fsd_ds.loader(3, transforms=raw_pipe, seed=3))
        assert len(batches) == 2
        assert batches[0]["series"].shape == (3, 1, 1024)

    def test_ucihar_and_mhealth_layouts(self, tmp_path):
        rng = np.random.default_rng(201)

        # UCIHAR: fixed (128, 9) windows + scalar ClassLabel + subject_id
        uci_features = Features(
            {
                "series": Sequence(Sequence(Value("float32"))),
                "label": ClassLabel(
                    names=["walking", "walking_upstairs", "walking_downstairs", "sitting", "standing", "laying"]
                ),
                "subject_id": Value("int32"),
            }
        )
        uci_rows = [
            {
                "series": rng.standard_normal((128, 9)).astype(np.float32).tolist(),
                "label": i % 6,
                "subject_id": (i % 4) + 1,
            }
            for i in range(8)
        ]
        uci_ds = _make_lance_dataset(tmp_path, "uci_har", uci_features, uci_rows)
        scaler = ZScoreScaler(source="series", channel_axis=-1).fit(uci_ds)
        uci_pipe = Compose(
            RandomCrop1D(96, time_axis=0, source="series"),
            scaler,
            GaussianNoise(0.01, source="series"),
            RandomScale((0.9, 1.1), source="series"),
        )
        b_fast = next(iter(uci_ds.loader(4, transforms=uci_pipe, seed=5)))
        b_ref = next(iter(uci_ds.loader(4, transforms=uci_pipe, seed=5, reference=True)))
        assert b_fast["series"].shape == (4, 96, 9)
        torch.testing.assert_close(b_fast["series"], b_ref["series"], atol=1e-5, rtol=1e-5)

        # MHEALTH: continuous (T, 23) recordings + aligned per-step labels (T,)
        mh_features = Features(
            {
                "series": Sequence(Sequence(Value("float32"))),
                "label": Sequence(ClassLabel(names=[f"act_{k}" for k in range(13)])),
                "subject_id": Value("int32"),
            }
        )
        mh_rows = []
        for i in range(6):
            t_len = 150 + i * 20
            # Encode step index in channel 0 so we can verify exact step alignment after RandomCrop1D
            arr = rng.standard_normal((t_len, 23)).astype(np.float32)
            lbl = [t % 13 for t in range(t_len)]
            arr[:, 0] = np.asarray(lbl, dtype=np.float32)
            mh_rows.append({"series": arr.tolist(), "label": lbl, "subject_id": i + 1})
        mh_ds = _make_lance_dataset(tmp_path, "mhealth", mh_features, mh_rows)

        mh_pipe = Compose(
            RandomCrop1D(64, time_axis=0, source=["series", "label"]),
            NanFill(strategy="ffill", time_axis=0, source="series"),
        )
        batch = next(iter(mh_ds.loader(3, transforms=mh_pipe, seed=9)))
        assert batch["series"].shape == (3, 64, 23)
        assert batch["label"].shape == (3, 64)
        assert batch["label"].dtype == torch.int64
        torch.testing.assert_close(batch["series"][:, :, 0], batch["label"].to(torch.float32))

    def test_seizures_neonatal_layout(self, tmp_path):
        rng = np.random.default_rng(202)
        features = Features(
            {
                "series": Sequence(Sequence(Value("float32"))),
                "annotations": Sequence(Sequence(Value("int32"))),
                "subject_id": Value("int32"),
                "filename": Value("string"),
            }
        )
        rows = []
        for i in range(6):
            t_len = 200 + i * 16
            eeg = rng.standard_normal((19, t_len)).astype(np.float32)
            eeg[0, 5] = np.nan
            eeg[3, 12] = np.nan
            ann = rng.integers(0, 2, size=(3, t_len), dtype=np.int32)
            rows.append(
                {
                    "series": eeg.tolist(),
                    "annotations": ann.tolist(),
                    "subject_id": i + 1,
                    "filename": f"eeg{i + 1}.edf",
                }
            )
        ds = _make_lance_dataset(tmp_path, "seizures_neonatal", features, rows)
        pipe = Compose(
            RandomCrop1D(128, time_axis=-1, source=["series", "annotations"]),
            NanFill(strategy="ffill", time_axis=-1, source="series"),
            InstanceNorm1D(time_axis=-1, source="series"),
            ChannelMask(max_channels=2, channel_axis=0, p=0.5, source="series"),
        )
        b_fast = next(iter(ds.loader(3, transforms=pipe, seed=17)))
        b_ref = next(iter(ds.loader(3, transforms=pipe, seed=17, reference=True)))
        assert b_fast["series"].shape == (3, 19, 128)
        assert b_fast["annotations"].shape == (3, 3, 128)
        assert not torch.isnan(b_fast["series"]).any()
        torch.testing.assert_close(b_fast["series"], b_ref["series"], atol=1e-5, rtol=1e-5)
        assert torch.equal(b_fast["annotations"], b_ref["annotations"])

    def test_electricity_hourly_layout(self, tmp_path):
        rng = np.random.default_rng(203)
        features = Features(
            {
                "series": Sequence(Value("float32")),
                "item_id": Value("string"),
                "start": Value("string"),
            }
        )
        rows = [
            {
                "series": (rng.uniform(10.0, 500.0, size=240 + i * 12)).astype(np.float32).tolist(),
                "item_id": f"MT_{i:03d}",
                "start": "2012-01-01T00:00:00",
            }
            for i in range(8)
        ]
        ds = _make_lance_dataset(tmp_path, "electricity_hourly", features, rows)
        scaler = PercentileScaler(low=5.0, high=95.0, source="series").fit(ds)
        pipe = Compose(
            RandomCrop1D(168, time_axis=0, source="series"),
            Pad1D(length=192, side="right", mode="edge", source="series"),
            scaler,
        )
        batch = next(iter(ds.loader(4, transforms=pipe, seed=21)))
        assert batch["series"].shape == (4, 192)
        recovered = scaler.inverse(batch["series"])
        assert (recovered > 0).all()

    def test_forex_and_sp500_tabular_layouts(self, tmp_path):
        rng = np.random.default_rng(204)

        forex_features = Features(
            {
                "date": Value("string"),
                "pair": Value("string"),
                "open": Value("float64"),
                "high": Value("float64"),
                "low": Value("float64"),
                "close": Value("float64"),
                "volume": Value("int64"),
            }
        )
        forex_rows = [
            {
                "date": f"2020-01-{i + 1:02d}",
                "pair": "EUR/USD",
                "open": float(1.10 + rng.normal(0, 0.01)),
                "high": float(1.12 + rng.normal(0, 0.01)),
                "low": float(1.08 + rng.normal(0, 0.01)),
                "close": float(1.11 + rng.normal(0, 0.01)),
                "volume": int(1000 + i * 50),
            }
            for i in range(12)
        ]
        forex_ds = _make_lance_dataset(tmp_path, "forex", forex_features, forex_rows)
        close_scaler = ZScoreScaler(source="close").fit(forex_ds)
        fx_batch = next(iter(forex_ds.loader(4, transforms=close_scaler, seed=1)))
        assert fx_batch["close"].shape == (4,)
        raw_closes = torch.tensor([r["close"] for r in forex_rows[:4]], dtype=fx_batch["close"].dtype)
        torch.testing.assert_close(close_scaler.inverse(fx_batch["close"]), raw_closes, atol=1e-5, rtol=1e-5)

        sp500_features = Features(
            {
                "date": Value("string"),
                "ticker": Value("string"),
                "open": Value("float32"),
                "high": Value("float32"),
                "low": Value("float32"),
                "close": Value("float32"),
                "volume": Value("int64"),
            }
        )
        sp500_rows = [
            {
                "date": f"2020-02-{i + 1:02d}",
                "ticker": "AAPL" if i % 2 == 0 else "MSFT",
                "open": float(150.0 + i),
                "high": float(155.0 + i),
                "low": float(148.0 + i),
                "close": float(152.0 + i),
                "volume": int(1_000_000 + i * 1000),
            }
            for i in range(12)
        ]
        sp500_ds = _make_lance_dataset(tmp_path, "sp500", sp500_features, sp500_rows)
        ohlc_scaler = PercentileScaler(low=5.0, high=95.0, source=["open", "close"]).fit(sp500_ds)
        sp_batch = next(iter(sp500_ds.loader(4, transforms=ohlc_scaler, seed=2)))
        assert sp_batch["open"].shape == (4,)
        assert sp_batch["close"].shape == (4,)
        inv = ohlc_scaler.inverse(sp_batch)
        torch.testing.assert_close(
            inv["open"], torch.tensor([r["open"] for r in sp500_rows[:4]], dtype=torch.float32), atol=1e-5, rtol=1e-5
        )
        torch.testing.assert_close(
            inv["close"], torch.tensor([r["close"] for r in sp500_rows[:4]], dtype=torch.float32), atol=1e-5, rtol=1e-5
        )
