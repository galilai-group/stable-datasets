"""Comprehensive tests for axis-explicit 1D/audio ops and invertible FittedOp scalers."""

from __future__ import annotations

import json
import warnings

import numpy as np
import pytest
import torch

from stable_datasets.transforms import (
    ChannelMask,
    Compose,
    FreqMask,
    FusionBreakWarning,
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
    explain,
)


def _assert_single_vs_batch(op, batch_dict: dict[str, torch.Tensor], *, seed: int = 0, atol: float = 1e-5):
    """Compare single-sample op.apply_sample against op.apply_batch AND CompiledPipeline.apply_batch."""
    b = next(iter(batch_dict.values())).shape[0]
    samples = [{k: v[i] for k, v in batch_dict.items()} for i in range(b)]

    rng = np.random.default_rng(seed)
    shapes = op._batch_shapes(batch_dict[op.sources[0]], key=op.sources[0])
    params = op.draw(rng, shapes)
    if isinstance(params, dict) and "_in" not in params:
        params["_in"] = shapes

    ref_samples = [op.apply_sample(samples[i], params, i) for i in range(b)]
    batched = op.apply_batch(batch_dict, params)

    compiled = compile_pipeline(op, input_keys=list(batch_dict.keys()), warn_fusion_breaks=False)
    compiled_out = compiled.apply_batch(batch_dict, params)

    for key in op.targets:
        expected = torch.stack([s[key] for s in ref_samples], dim=0)
        assert batched[key].shape == expected.shape
        assert batched[key].dtype == expected.dtype
        torch.testing.assert_close(batched[key], expected, atol=atol, rtol=1e-5)

        assert compiled_out[key].shape == expected.shape
        assert compiled_out[key].dtype == expected.dtype
        torch.testing.assert_close(compiled_out[key], expected, atol=atol, rtol=1e-5)


class TestWindowingAndCleaningOps:
    def test_random_crop_1d_single_vs_batch_and_layouts(self):
        rng = torch.Generator().manual_seed(10)
        x_tc = torch.randn(6, 128, 9, generator=rng)
        _assert_single_vs_batch(RandomCrop1D(64, time_axis=0, source="series"), {"series": x_tc}, seed=1)

        x_ct = torch.randn(6, 9, 128, generator=rng)
        _assert_single_vs_batch(RandomCrop1D(64, time_axis=-1, source="series"), {"series": x_ct}, seed=2)

        x_1d = torch.randn(6, 100, generator=rng)
        _assert_single_vs_batch(RandomCrop1D(48, time_axis=0, source="audio"), {"audio": x_1d}, seed=3)

        # Short input padding (constant, edge, reflect)
        short = torch.randn(4, 20, 3, generator=rng)
        for mode in ("constant", "edge", "reflect"):
            _assert_single_vs_batch(
                RandomCrop1D(32, time_axis=0, pad_mode=mode, pad_value=-1.0, source="series"),
                {"series": short},
                seed=4,
            )

    def test_random_crop_1d_aligned_per_step_label_slicing(self):
        # Signal (B, T, C) with values encoding time index, and per-step integer labels (B, T).
        b, t_len, c = 5, 100, 4
        t_idx = torch.arange(t_len, dtype=torch.float32)
        signal = t_idx.view(1, t_len, 1).expand(b, t_len, c) + torch.arange(b).view(b, 1, 1) * 1000.0
        labels = (
            torch.arange(t_len, dtype=torch.int64).unsqueeze(0).expand(b, t_len) + torch.arange(b).unsqueeze(1) * 1000
        )

        op = RandomCrop1D(
            32,
            time_axis={"signal": 0, "step_labels": 0},
            pad_value={"signal": 0.0, "step_labels": -100},
            source=["signal", "step_labels"],
            target=["signal_crop", "labels_crop"],
        )
        batch = {"signal": signal, "step_labels": labels, "subject_id": torch.arange(b)}
        _assert_single_vs_batch(op, batch, seed=7)

        out = op.apply_batch(batch, rng=np.random.default_rng(7))
        assert out["signal_crop"].shape == (b, 32, c)
        assert out["labels_crop"].shape == (b, 32)
        assert out["labels_crop"].dtype == torch.int64
        torch.testing.assert_close(out["signal_crop"][:, :, 0], out["labels_crop"].to(torch.float32))
        assert torch.equal(out["subject_id"], torch.arange(b))

    def test_random_crop_1d_mixed_time_axis_and_short_pad_values(self):
        # Channel-first EEG (B, C, T) paired with time-first per-step mask (B, T) and shorter than target length.
        b, c, t_len = 3, 4, 16
        signal = torch.arange(t_len, dtype=torch.float32).view(1, 1, t_len).expand(b, c, t_len).clone()
        mask = torch.arange(t_len, dtype=torch.int64).view(1, t_len).expand(b, t_len).clone()
        op = RandomCrop1D(
            24,
            time_axis={"eeg": -1, "mask": 0},
            pad_value={"eeg": 0.0, "mask": -1},
            source=["eeg", "mask"],
        )
        out = op.apply_batch({"eeg": signal, "mask": mask}, rng=np.random.default_rng(0))
        assert out["eeg"].shape == (b, c, 24)
        assert out["mask"].shape == (b, 24)
        assert out["mask"].dtype == torch.int64
        assert torch.all(out["eeg"][:, :, 16:] == 0.0)
        assert torch.all(out["mask"][:, 16:] == -1)

    def test_pad_1d_modes_sides_and_aligned_keys(self):
        rng = torch.Generator().manual_seed(11)
        x = torch.randn(4, 24, 3, generator=rng)
        labels = torch.randint(0, 5, (4, 24), generator=rng, dtype=torch.int64)

        for side in ("right", "left", "both"):
            for mode in ("constant", "edge", "reflect"):
                op = Pad1D(
                    length=40,
                    side=side,
                    mode=mode,
                    value={"series": 0.0, "step_labels": -100},
                    source=["series", "step_labels"],
                )
                _assert_single_vs_batch(op, {"series": x, "step_labels": labels}, seed=5)

        op_explicit = Pad1D(pad=(4, 6), mode="reflect", time_axis=-1, source="audio")
        _assert_single_vs_batch(op_explicit, {"audio": torch.randn(4, 2, 32, generator=rng)}, seed=6)

        # Already >= length is a no-op
        op_noop = Pad1D(length=16, source="series")
        out = op_noop({"series": x[0]})
        torch.testing.assert_close(out["series"], x[0])

    def test_nan_fill_all_strategies(self):
        x = torch.tensor(
            [
                [[float("nan"), 1.0], [2.0, float("nan")], [float("nan"), float("nan")], [8.0, 5.0]],
                [[float("nan"), float("nan")], [float("nan"), 3.0], [4.0, float("nan")], [float("nan"), float("nan")]],
            ],
            dtype=torch.float32,
        )
        for strategy in ("constant", "ffill", "bfill", "mean"):
            op = NanFill(strategy=strategy, value=-1.0, time_axis=0, source="series")
            _assert_single_vs_batch(op, {"series": x}, seed=0)
            out = op.apply_batch({"series": x})["series"]
            assert not torch.isnan(out).any()

        # Verify exact ffill / bfill / mean semantics on sample 0, channel 0: [nan, 2, nan, 8]
        ff = NanFill(strategy="ffill", value=-9.0, time_axis=0)({"series": x[0]})["series"][:, 0]
        torch.testing.assert_close(ff, torch.tensor([-9.0, 2.0, 2.0, 8.0]))

        bf = NanFill(strategy="bfill", value=-9.0, time_axis=0)({"series": x[0]})["series"][:, 0]
        torch.testing.assert_close(bf, torch.tensor([2.0, 2.0, 8.0, 8.0]))

        mn = NanFill(strategy="mean", value=-9.0, time_axis=0)({"series": x[0]})["series"][:, 0]
        torch.testing.assert_close(mn, torch.tensor([5.0, 2.0, 5.0, 8.0]))

        # All-NaN channel falls back to fill value
        all_nan = torch.full((2, 8, 2), float("nan"))
        for strategy in ("constant", "ffill", "bfill", "mean"):
            res = NanFill(strategy=strategy, value=0.5).apply_batch({"series": all_nan})["series"]
            torch.testing.assert_close(res, torch.full_like(all_nan, 0.5))

    def test_instance_norm_1d_and_affine(self):
        rng = torch.Generator().manual_seed(12)
        x_tc = torch.randn(5, 64, 6, generator=rng) * 3.5 + 10.0
        op = InstanceNorm1D(time_axis=0, eps=1e-5, source="series")
        _assert_single_vs_batch(op, {"series": x_tc}, seed=0)

        out = op.apply_batch({"series": x_tc})["series"]
        torch.testing.assert_close(out.mean(dim=1), torch.zeros(5, 6), atol=1e-5, rtol=0)
        torch.testing.assert_close(out.std(dim=1, unbiased=False), torch.ones(5, 6), atol=1e-4, rtol=1e-4)

        x_ct = x_tc.transpose(1, 2).contiguous()
        op_ct = InstanceNorm1D(
            time_axis=-1,
            weight=tuple([2.0] * 6),
            bias=tuple([-1.0] * 6),
            source="series",
        )
        _assert_single_vs_batch(op_ct, {"series": x_ct}, seed=0)
        out_ct = op_ct.apply_batch({"series": x_ct})["series"]
        torch.testing.assert_close(out_ct.mean(dim=2), torch.full((5, 6), -1.0), atol=1e-5, rtol=0)

        # Dotted nested key support
        nested = {"obs": {"series": x_tc[0]}}
        nested_out = InstanceNorm1D(time_axis=0, source="obs.series", target="obs.series_norm")(nested)
        assert "series_norm" in nested_out["obs"]
        assert "series" in nested_out["obs"]


class TestWaveformAnd1DAugmentations:
    def test_random_gain_polarity_noise_scale_channel_mask(self):
        rng = torch.Generator().manual_seed(20)
        wav = torch.randn(6, 512, generator=rng)
        ts = torch.randn(6, 64, 8, generator=rng)

        _assert_single_vs_batch(RandomGain((-6.0, 6.0), p=0.8, source="audio"), {"audio": wav}, seed=11)
        _assert_single_vs_batch(PolarityInvert(p=0.5, source="audio"), {"audio": wav}, seed=12)
        _assert_single_vs_batch(GaussianNoise(std=(0.01, 0.1), p=0.9, source="audio"), {"audio": wav}, seed=13)
        _assert_single_vs_batch(GaussianNoise(std=0.05, p=1.0, source="series"), {"series": ts}, seed=14)
        _assert_single_vs_batch(
            RandomScale((0.8, 1.25), p=0.9, per_channel=False, source="series"), {"series": ts}, seed=15
        )
        _assert_single_vs_batch(
            RandomScale((0.8, 1.25), p=0.9, per_channel=True, time_axis=0, source="series"),
            {"series": ts},
            seed=16,
        )
        _assert_single_vs_batch(
            ChannelMask(max_channels=3, num_masks=2, channel_axis=-1, p=1.0, mask_value=-1.0, source="series"),
            {"series": ts},
            seed=17,
        )

    def test_channel_mask_univariate_safety(self):
        x_1d = torch.randn(4, 32)
        op = ChannelMask(max_channels=2, p=1.0, source="series")
        out = op.apply_batch({"series": x_1d}, rng=np.random.default_rng(0))["series"]
        torch.testing.assert_close(out, x_1d)

    def test_random_gain_polarity_audio_dict_preservation(self):
        wav = np.linspace(-0.5, 0.5, 160, dtype=np.float32)
        sample = {"audio": {"array": wav, "sample_rate": 16000}}
        inv = PolarityInvert(p=1.0, source="audio")(sample)
        assert isinstance(inv["audio"], dict)
        assert inv["audio"]["sample_rate"] == 16000
        np.testing.assert_allclose(inv["audio"]["array"], -wav, atol=1e-6)


class TestSpectralAndSpecAugment:
    def test_log_mel_spectrogram_pure_pytorch_and_layouts(self):
        rng = torch.Generator().manual_seed(30)
        # 1D mono waveform (B, T)
        wav_1d = torch.randn(5, 1600, generator=rng)
        for mel_scale in ("htk", "slaney"):
            op = LogMelSpectrogram(
                sample_rate=16000,
                n_fft=256,
                hop_length=128,
                n_mels=40,
                mel_scale=mel_scale,
                source="audio",
                target="mel",
            )
            _assert_single_vs_batch(op, {"audio": wav_1d}, seed=21)
            out = op.apply_batch({"audio": wav_1d})["mel"]
            assert out.shape == (5, 40, 1600 // 128 + 1)
            assert torch.isfinite(out).all()

        # 2D channel-first (B, C, T)
        wav_ct = torch.randn(4, 2, 1024, generator=rng)
        op_ct = LogMelSpectrogram(
            sample_rate=16000, n_fft=256, hop_length=128, n_mels=32, time_axis=-1, source="audio"
        )
        _assert_single_vs_batch(op_ct, {"audio": wav_ct}, seed=22)
        assert op_ct.apply_batch({"audio": wav_ct})["audio"].shape == (4, 2, 32, 1024 // 128 + 1)

        # 2D time-first (B, T, C)
        wav_tc = wav_ct.transpose(1, 2).contiguous()
        op_tc = LogMelSpectrogram(sample_rate=16000, n_fft=256, hop_length=128, n_mels=32, time_axis=0, source="audio")
        _assert_single_vs_batch(op_tc, {"audio": wav_tc}, seed=23)
        torch.testing.assert_close(
            op_tc.apply_batch({"audio": wav_tc})["audio"],
            op_ct.apply_batch({"audio": wav_ct})["audio"],
            atol=1e-5,
            rtol=1e-5,
        )

        # Audio feature dict unwrapping (sample_rate override from dict when present)
        sample = {"audio": {"array": wav_1d[0].numpy(), "sample_rate": 16000}}
        mel_from_dict = LogMelSpectrogram(n_fft=256, hop_length=128, n_mels=40, source="audio")(sample)["audio"]
        mel_from_tensor = LogMelSpectrogram(n_fft=256, hop_length=128, n_mels=40, source="audio")(
            {"audio": wav_1d[0]}
        )["audio"]
        np.testing.assert_allclose(mel_from_dict, mel_from_tensor.numpy(), atol=1e-5)

        # Amplitude power=1.0 and center=False
        op_amp = LogMelSpectrogram(n_fft=256, hop_length=128, n_mels=24, power=1.0, center=False, source="audio")
        _assert_single_vs_batch(op_amp, {"audio": wav_1d}, seed=24)
        amp_out = op_amp.apply_batch({"audio": wav_1d})["audio"]
        assert torch.isfinite(amp_out).all()

    def test_time_mask_and_freq_mask_single_vs_batch(self):
        rng = torch.Generator().manual_seed(31)
        spec_2d = torch.randn(5, 64, 50, generator=rng) + 2.0
        spec_3d = torch.randn(5, 2, 64, 50, generator=rng) + 2.0

        tm = TimeMask(max_width=10, num_masks=2, p=1.0, mask_value=-5.0, source="mel")
        fm = FreqMask(max_width=12, num_masks=2, p=1.0, mask_value=-5.0, source="mel")

        _assert_single_vs_batch(tm, {"mel": spec_2d}, seed=31)
        _assert_single_vs_batch(fm, {"mel": spec_2d}, seed=32)
        _assert_single_vs_batch(tm, {"mel": spec_3d}, seed=33)
        _assert_single_vs_batch(fm, {"mel": spec_3d}, seed=34)

        # Verify mask_value actually applied when widths > 0
        out_tm = tm.apply_batch({"mel": spec_2d}, rng=np.random.default_rng(1))["mel"]
        out_fm = fm.apply_batch({"mel": spec_2d}, rng=np.random.default_rng(1))["mel"]
        assert (out_tm == -5.0).any()
        assert (out_fm == -5.0).any()

        # p=0.0 is identity
        torch.testing.assert_close(
            TimeMask(max_width=10, p=0.0, source="mel").apply_batch({"mel": spec_2d})["mel"], spec_2d
        )
        torch.testing.assert_close(
            FreqMask(max_width=10, p=0.0, source="mel").apply_batch({"mel": spec_2d})["mel"], spec_2d
        )


class TestExplainAudioAndTimeseries:
    def test_explain_zero_warnings_and_fast_path_sites(self):
        audio_mel = Compose(
            RandomCrop1D(1600, time_axis=-1, source="audio"),
            RandomGain((-6.0, 6.0), source="audio"),
            GaussianNoise(0.01, source="audio"),
            LogMelSpectrogram(n_fft=256, hop_length=128, n_mels=40, source="audio", target="mel"),
            TimeMask(8, source="mel"),
            FreqMask(6, source="mel"),
        )
        raw_audio = Compose(
            RandomCrop1D(1600, time_axis=-1, source="audio"),
            RandomGain((-4.0, 4.0), source="audio"),
            PolarityInvert(0.5, source="audio"),
            GaussianNoise(0.005, source="audio"),
        )
        ts_pipe = Compose(
            RandomCrop1D(64, time_axis=0, source=["series", "label"]),
            NanFill(strategy="ffill", source="series"),
            InstanceNorm1D(time_axis=0, source="series"),
            GaussianNoise(0.02, source="series"),
            RandomScale((0.9, 1.1), source="series"),
            ChannelMask(2, source="series"),
        )

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            r_mel = explain(audio_mel, emit_warnings=True)
            r_raw = explain(raw_audio, emit_warnings=True)
            r_ts = explain(ts_pipe, emit_warnings=True)

        fusion_warnings = [w for w in caught if issubclass(w.category, FusionBreakWarning)]
        assert fusion_warnings == []

        assert r_mel.branches[0].partial_decode is True
        assert r_mel.branches[0].view_site == "audio.waveform_to_mel"
        assert r_raw.branches[0].partial_decode is True
        assert r_raw.branches[0].view_site == "audio.raw_waveform"
        assert r_ts.branches[0].partial_decode is True
        assert r_ts.branches[0].view_site == "ts1d.window_norm_aug"


class TestFittedOpScalers:
    def test_zscore_scaler_multichannel_nan_serialization_and_inverse(self):
        rng = np.random.default_rng(42)
        # Variable-length multi-channel 1D series (T_i, C=5) with NaNs and an all-NaN channel 4
        lengths = [30, 45, 25, 60, 40]
        records = []
        for t_len in lengths:
            arr = rng.standard_normal((t_len, 5)).astype(np.float32) * np.array([1.0, 10.0, 0.2, 5.0, 1.0]) + np.array(
                [0.0, 50.0, -3.0, 12.0, 0.0]
            )
            arr[0, 1] = np.nan
            arr[3, 2] = np.nan
            arr[:, 4] = np.nan
            records.append({"series": arr.astype(np.float32)})

        scaler = ZScoreScaler(source="series", channel_axis=-1).fit(records)
        assert scaler.is_fitted
        assert scaler.mean_.shape == (5,)
        assert scaler.scale_.shape == (5,)
        # All-NaN channel 4 falls back cleanly to identity (mean=0, scale=1)
        assert scaler.mean_[4] == pytest.approx(0.0)
        assert scaler.scale_[4] == pytest.approx(1.0)
        assert np.isfinite(scaler.mean_).all()
        assert np.isfinite(scaler.scale_).all()

        # Serialization round-trip through JSON
        sd = scaler.state_dict()
        payload = json.dumps(sd)
        restored = ZScoreScaler(source="series").load_state_dict(json.loads(payload))
        np.testing.assert_allclose(restored.mean_, scaler.mean_)
        np.testing.assert_allclose(restored.scale_, scaler.scale_)
        assert restored.channel_axis == -1

        # Exact inverse round-trip on dict, batched tensor, 1D/ND tensor, and numpy array
        clean = torch.randn(4, 32, 5, dtype=torch.float32) * 4.0 + 7.0
        scaled_t = restored(clean)
        recovered_t = restored.inverse(scaled_t)
        torch.testing.assert_close(recovered_t, clean, atol=1e-5, rtol=1e-5)

        sample_dict = {"series": clean[0], "other": torch.tensor(99)}
        scaled_d = restored(sample_dict)
        recovered_d = restored.inverse(scaled_d)
        torch.testing.assert_close(recovered_d["series"], clean[0], atol=1e-5, rtol=1e-5)
        assert recovered_d["other"].item() == 99

        # Batch dict via apply_batch + inverse
        batch_dict = {"series": clean}
        scaled_b = restored.apply_batch(batch_dict)
        recovered_b = restored.inverse(scaled_b)
        torch.testing.assert_close(recovered_b["series"], clean, atol=1e-5, rtol=1e-5)

        # Single-sample vs batched equivalence
        _assert_single_vs_batch(restored, {"series": clean}, seed=0)

        # Numpy array round-trip
        arr_np = clean[0].numpy()
        np.testing.assert_allclose(restored.inverse(restored(arr_np)), arr_np, atol=1e-5)

    def test_zscore_channel_first_and_nd_tensors(self):
        # Channel-first 1D series (B, C=3, T=40)
        x = torch.randn(10, 3, 40) * torch.tensor([1.0, 5.0, 0.5]).view(1, 3, 1) + torch.tensor(
            [0.0, 20.0, -4.0]
        ).view(1, 3, 1)
        scaler = ZScoreScaler(source="eeg", channel_axis=0).fit([{"eeg": x[i]} for i in range(10)])
        assert scaler.mean_.shape == (3,)
        out = scaler.apply_batch({"eeg": x})["eeg"]
        torch.testing.assert_close(out.mean(dim=(0, 2)), torch.zeros(3), atol=1e-5, rtol=0)
        torch.testing.assert_close(scaler.inverse(out), x, atol=1e-5, rtol=1e-5)

        # 3D tensor (C, H, W) fitted directly from raw tensor iterable
        imgs = torch.randn(8, 3, 8, 8) * 2.0 + 3.0
        img_scaler = ZScoreScaler(channel_axis=0).fit(imgs)
        torch.testing.assert_close(img_scaler.inverse(img_scaler(imgs[0])), imgs[0], atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(img_scaler.inverse(img_scaler(imgs)), imgs, atol=1e-5, rtol=1e-5)

    def test_percentile_scaler_fit_nan_serialization_inverse_and_clip(self):
        rng = np.random.default_rng(99)
        data = rng.normal(loc=[5.0, -10.0, 100.0], scale=[2.0, 0.5, 25.0], size=(64, 3)).astype(np.float32)
        data[0, 0] = np.nan
        data[5, 2] = np.nan

        scaler = PercentileScaler(low=5.0, high=95.0, clip=False, source="action", target="action_norm").fit(
            [{"action": row} for row in data]
        )
        assert scaler._fitted
        assert scaler.q_low_.shape == (3,)
        assert scaler.scale_.shape == (3,)

        # JSON state_dict round-trip
        sd = scaler.state_dict()
        restored = PercentileScaler(source="action", target="action_norm").load_state_dict(json.loads(json.dumps(sd)))
        np.testing.assert_allclose(restored.q_low_, scaler.q_low_)
        np.testing.assert_allclose(restored.scale_, scaler.scale_)

        # Exact inverse round-trip on raw tensor & dict (with target != source!)
        x_t = torch.from_numpy(np.nan_to_num(data[:8], nan=0.0))
        torch.testing.assert_close(restored.inverse(restored(x_t)), x_t, atol=1e-5, rtol=1e-5)

        d_in = {"action": x_t[0]}
        d_scaled = restored(d_in)
        assert "action_norm" in d_scaled
        d_inv = restored.inverse(d_scaled)
        torch.testing.assert_close(d_inv["action_norm"], x_t[0], atol=1e-5, rtol=1e-5)

        # Multi-channel 1D series with channel_axis=-1
        seq = torch.randn(5, 20, 4) * 3.0 + 1.0
        seq_scaler = PercentileScaler(low=1.0, high=99.0, channel_axis=-1, source="series").fit(seq)
        torch.testing.assert_close(seq_scaler.inverse(seq_scaler(seq)), seq, atol=1e-5, rtol=1e-5)
        _assert_single_vs_batch(seq_scaler, {"series": seq}, seed=0)

        # 0-D scalar column (e.g. Forex / SP500 close price)
        scalars = [{"close": float(v)} for v in np.linspace(100.0, 200.0, 50)]
        sc_scaler = PercentileScaler(low=5.0, high=95.0, source="close").fit(scalars)
        y = sc_scaler({"close": torch.tensor(150.0, dtype=torch.float32)})
        y_inv = sc_scaler.inverse(y)
        torch.testing.assert_close(y_inv["close"], torch.tensor(150.0, dtype=torch.float32), atol=1e-5, rtol=1e-5)
