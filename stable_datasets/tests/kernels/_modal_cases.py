"""Shared audio / 1D / text pipelines used by the torch (cpu, cuda) and JAX fast-path equivalence tests.

Each case is ``(name, codec, signature, build)`` where ``build()`` returns ``(pipeline, batch, shapes)``; ``shapes``
maps every source key to the ``(B, 1)`` sample lengths ``CompiledPipeline.draw`` needs.
"""

from __future__ import annotations

import numpy as np
import torch

from stable_datasets.transforms import (
    ChannelMask,
    Compose,
    FreqMask,
    GaussianNoise,
    InstanceNorm1D,
    LogMelSpectrogram,
    NanFill,
    PolarityInvert,
    RandomCrop1D,
    RandomGain,
    RandomScale,
    SpanMask,
    TimeMask,
    TokenMask,
    TokenWindow,
    ZScoreScaler,
)


def _lengths(b: int, n: int) -> np.ndarray:
    return np.full((b, 1), n, dtype=np.int64)


def audio_mel_case():
    g = torch.Generator().manual_seed(100)
    batch = {"audio": torch.randn(8, 2048, generator=g), "label": torch.arange(8, dtype=torch.int64)}
    pipe = Compose(
        RandomCrop1D(1600, time_axis=-1, source="audio"),
        RandomGain((-6.0, 6.0), p=0.9, source="audio"),
        GaussianNoise(std=(0.005, 0.02), p=0.9, source="audio"),
        LogMelSpectrogram(sample_rate=16000, n_fft=256, hop_length=128, n_mels=40, source="audio", target="mel"),
        TimeMask(max_width=6, num_masks=2, p=0.9, source="mel"),
        FreqMask(max_width=8, num_masks=2, p=0.9, source="mel"),
    )
    return pipe, batch, {"audio": _lengths(8, 2048)}


def audio_raw_case():
    g = torch.Generator().manual_seed(101)
    batch = {"audio": torch.randn(8, 2, 1024, generator=g), "label": torch.arange(8, dtype=torch.int64)}
    pipe = Compose(
        RandomCrop1D(768, time_axis=-1, source="audio"),
        RandomGain((-5.0, 5.0), p=1.0, source="audio"),
        PolarityInvert(p=0.5, source="audio"),
        GaussianNoise(std=0.01, p=1.0, source="audio"),
    )
    return pipe, batch, {"audio": _lengths(8, 1024)}


def _ts_batch():
    g = torch.Generator().manual_seed(102)
    series = torch.randn(8, 128, 9, generator=g) * 5.0 + 2.0
    series[0, 10, 2] = float("nan")
    series[3, 0, 5] = float("nan")
    labels = torch.randint(0, 13, (8, 128), generator=g, dtype=torch.int64)
    return series, {"series": series, "step_labels": labels, "subject_id": torch.arange(8)}


def _ts_pipe(norm_op):
    return Compose(
        RandomCrop1D(64, time_axis=0, source=["series", "step_labels"]),
        NanFill(strategy="ffill", time_axis=0, source="series"),
        norm_op,
        GaussianNoise(std=(0.01, 0.05), p=0.9, source="series"),
        RandomScale((0.85, 1.15), p=0.9, per_channel=True, time_axis=0, source="series"),
        ChannelMask(max_channels=2, num_masks=1, channel_axis=-1, p=0.8, source="series"),
    )


def _ts_shapes():
    return {"series": _lengths(8, 128), "step_labels": _lengths(8, 128)}


def ts1d_instance_norm_case():
    _, batch = _ts_batch()
    return _ts_pipe(InstanceNorm1D(time_axis=0, source="series")), batch, _ts_shapes()


def ts1d_zscore_case():
    series, batch = _ts_batch()
    return _ts_pipe(ZScoreScaler(source="series", channel_axis=-1).fit(series)), batch, _ts_shapes()


def text_mlm_case():
    g = np.random.default_rng(50)
    batch = {
        "tokens": torch.from_numpy(g.integers(10, 4000, size=(8, 512), dtype=np.int64)),
        "loss_mask": torch.from_numpy(g.integers(0, 2, size=(8, 512), dtype=np.int64)),
        "doc_id": torch.arange(8),
    }
    pipe = Compose(
        TokenWindow(
            128,
            pad_value={"tokens": 0, "loss_mask": 0},
            attention_mask_target="attention_mask",
            source=["tokens", "loss_mask"],
        ),
        TokenMask(
            mask_token_id=4,
            mask_ratio=0.15,
            vocab_size=4096,
            replace_probs=(0.8, 0.1, 0.1),
            ignore_index=-100,
            pad_token_id=0,
            mask_target="mask",
            source="tokens",
        ),
    )
    return pipe, batch, {"tokens": _lengths(8, 512), "loss_mask": _lengths(8, 512)}


def text_span_case(seq_len: int = 40, pad_side: str = "right", truncate_side: str = "right"):
    g = np.random.default_rng(61)
    batch = {"tokens": torch.from_numpy(g.integers(10, 2000, size=(6, seq_len), dtype=np.int64))}
    pipe = Compose(
        TokenWindow(
            96,
            mode="start" if truncate_side == "right" else "end",
            pad_value=0,
            pad_side=pad_side,
            attention_mask_target="attention_mask",
            source="tokens",
        ),
        SpanMask(
            mask_token_id=3,
            mask_ratio=0.25,
            mean_span_length=4.0,
            max_span_length=12,
            vocab_size=2048,
            replace_probs=(0.8, 0.1, 0.1),
            pad_token_id=0,
            mask_target="span_mask",
            source="tokens",
        ),
    )
    return pipe, batch, {"tokens": _lengths(6, seq_len)}


MODAL_CASES = [
    ("audio_mel", "audio", ("audio.waveform_to_mel",), audio_mel_case),
    ("audio_raw", "audio", ("audio.raw_waveform",), audio_raw_case),
    ("ts1d_instance_norm", "ts1d", ("ts1d.window_norm_aug",), ts1d_instance_norm_case),
    ("ts1d_zscore", "ts1d", ("ts1d.window_norm_aug",), ts1d_zscore_case),
    ("text_mlm", "text", ("text.tokens_window_mask",), text_mlm_case),
    ("text_span_short", "text", ("text.tokens_window_mask",), lambda: text_span_case(40)),
    ("text_span_long_left", "text", ("text.tokens_window_mask",), lambda: text_span_case(200, "left", "left")),
]
MODAL_CASE_IDS = [c[0] for c in MODAL_CASES]
