"""Tests for Text & Tokens features, Storage + PlanLoader round-trip, and text/token transform ops."""

from __future__ import annotations

import warnings

import numpy as np
import pytest
import torch

from stable_datasets import Audio, ClassLabel, DatasetInfo, Features, Image, StableDataset, Text, Tokens, Value
from stable_datasets.core.cache import open_cache
from stable_datasets.storage import RowStorage
from stable_datasets.storage.rows import write_lance_cache
from stable_datasets.transforms import (
    Compose,
    Flip,
    FusionBreakWarning,
    LogMelSpectrogram,
    MultiView,
    Normalize,
    PackSequences,
    RandomCrop1D,
    RandomResizedCrop,
    SpanMask,
    Tokenize,
    TokenMask,
    TokenWindow,
    TruncatePad1D,
    causal_doc_mask,
    compile_pipeline,
    explain,
)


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
# 1. Text & Tokens features round-trip through Storage + PlanLoader
# ---------------------------------------------------------------------------


class TestTextAndTokensFeatures:
    def test_text_feature_roundtrip_storage_and_plan_loader(self, tmp_path):
        features = Features({"text": Text(), "label": ClassLabel(names=["neg", "pos"])})
        texts = [
            "Hello, world!",
            "UTF-8 test: café, 日本語, Ελληνικά",
            "",
            b"encoded utf-8 bytes",
            "A longer document with multiple sentences. Second sentence here.",
            None,
        ]
        rows = [{"text": t, "label": i % 2} for i, t in enumerate(texts)]
        ds = _make_lance_dataset(tmp_path, "text_corpus", features, rows)

        expected = [
            "Hello, world!",
            "UTF-8 test: café, 日本語, Ελληνικά",
            "",
            "encoded utf-8 bytes",
            "A longer document with multiple sentences. Second sentence here.",
            None,
        ]
        for i, exp in enumerate(expected):
            assert ds[i]["text"] == exp
            assert ds.with_format("torch")[i]["text"] == exp
            assert ds.with_format("numpy")[i]["text"] == exp

        loader = ds.loader(batch_size=3, sampler="sequential")
        batches = list(loader)
        assert len(batches) == 2
        assert batches[0]["text"] == expected[:3]
        assert batches[1]["text"] == expected[3:]
        assert batches[0]["label"].dtype == torch.int64
        assert batches[0]["label"].tolist() == [0, 1, 0]

    @pytest.mark.parametrize("dtype", ["uint16", "uint32", "int32", "int64"])
    def test_tokens_feature_dtypes_and_selective_decode_region(self, tmp_path, dtype):
        tok_feat = Tokens(
            dtype=dtype,
            vocab_size=32000,
            eos_token_id=2,
            pad_token_id=1,
            chunk_size=128,
            compression="zstd",
        )
        features = Features({"tokens": tok_feat, "doc_id": Value("int64")})
        rng = np.random.default_rng(123)
        seqs = [
            rng.integers(3, 30000, size=600, dtype=np.int64).astype(dtype),
            rng.integers(3, 30000, size=250, dtype=np.int64).astype(dtype),
            np.array([], dtype=dtype),
            rng.integers(3, 30000, size=1024, dtype=np.int64).astype(dtype),
        ]
        rows = [{"tokens": s, "doc_id": i} for i, s in enumerate(seqs)]
        ds = _make_lance_dataset(tmp_path, f"tokens_{dtype}", features, rows)

        # Default / numpy format preserves exact storage dtype.
        for i, seq in enumerate(seqs):
            row_np = ds[i]
            assert isinstance(row_np["tokens"], np.ndarray)
            assert row_np["tokens"].dtype == np.dtype(dtype)
            np.testing.assert_array_equal(row_np["tokens"], seq)

        # Raw format exposes chunked struct & supports selective decode_region.
        raw0 = ds.with_format("raw")[0]["tokens"]
        assert raw0["length"] == 600
        assert raw0["chunk_size"] == 128
        assert len(raw0["chunk_sizes"]) == 5  # ceil(600 / 128)
        sub = tok_feat.decode_region(raw0, 150, 310)
        assert sub.dtype == np.dtype(dtype)
        np.testing.assert_array_equal(sub, seqs[0][150:310])
        assert len(tok_feat.decode_region(raw0, 500, 400)) == 0

        # PlanLoader automatically detects Tokens as ragged, emits tokens_lengths, and pads with pad_token_id=1.
        loader = ds.loader(batch_size=2, sampler="sequential")
        batches = list(loader)
        assert len(batches) == 2
        b0 = batches[0]
        assert b0["tokens"].shape == (2, 600)
        assert b0["tokens_lengths"].tolist() == [600, 250]
        assert torch.all(b0["tokens"][1, 250:] == 1)
        np.testing.assert_array_equal(b0["tokens"][0].numpy(), seqs[0].astype(np.int64))
        np.testing.assert_array_equal(b0["tokens"][1, :250].numpy(), seqs[1].astype(np.int64))

        b1 = batches[1]
        assert b1["tokens"].shape == (2, 1024)
        assert b1["tokens_lengths"].tolist() == [0, 1024]
        assert torch.all(b1["tokens"][0] == 1)

    def test_tokens_validation_errors(self):
        feat = Tokens(dtype="uint16", vocab_size=100, chunk_size=32)
        with pytest.raises(ValueError, match="out of bounds"):
            feat.encode(np.array([0, 50, 100], dtype=np.uint16))
        with pytest.raises(ValueError, match="1D"):
            feat.encode(np.zeros((4, 4), dtype=np.uint16))
        with pytest.raises(ValueError, match="Negative"):
            feat.encode(np.array([-1, 2], dtype=np.int64))

    @pytest.mark.parametrize(
        ("dtype", "bad", "ok"),
        [
            ("uint16", 65536, 65535),
            ("int32", 1 << 31, (1 << 31) - 1),
            ("int32", -(1 << 31) - 1, -(1 << 31)),
            ("uint32", 1 << 32, (1 << 32) - 1),
        ],
    )
    def test_tokens_that_do_not_fit_the_dtype_are_refused_instead_of_wrapping(self, dtype, bad, ok):
        feat = Tokens(dtype=dtype, chunk_size=32)
        with pytest.raises(ValueError, match="do not fit"):
            feat.encode(np.array([1, bad], dtype=np.int64))
        enc = feat.encode(np.array([1, ok], dtype=np.int64))
        decoded = feat.decode_region(enc, 0, 2)
        assert decoded.tolist() == [1, ok]
        with pytest.raises(ValueError, match="Tokens dtype"):
            Tokens(dtype="float32")

    def test_multimodal_image_text_pair_with_vision_transforms(self, tmp_path):
        rng = np.random.default_rng(7)
        features = Features(
            {
                "image": Image(),
                "text": Text(),
                "label": ClassLabel(names=["cat", "dog"]),
            }
        )
        rows = [
            {
                "image": rng.integers(0, 256, size=(48, 48, 3), dtype=np.uint8),
                "text": f"a photo of a {'cat' if i % 2 == 0 else 'dog'} #{i}",
                "label": i % 2,
            }
            for i in range(6)
        ]
        ds = _make_lance_dataset(tmp_path, "img_text", features, rows)

        # Single-view vision pipeline keeps raw UTF-8 text column untouched.
        tf = Compose(
            RandomResizedCrop(32, scale=(0.5, 1.0), source="image"),
            Flip(p=0.5, source="image"),
            Normalize(source="image"),
        )
        loader = ds.loader(batch_size=3, transforms=tf, sampler="sequential", seed=0)
        batches = list(loader)
        assert len(batches) == 2
        assert batches[0]["image"].shape == (3, 3, 32, 32)
        assert batches[0]["text"] == [rows[i]["text"] for i in range(3)]
        assert batches[0]["label"].tolist() == [0, 1, 0]

        # MultiView vision pipeline also preserves unused text column cleanly.
        mv = MultiView(
            {"global": tf, "local": Compose(RandomResizedCrop(16, source="image"), Normalize(source="image"))}
        )
        mv_loader = ds.loader(batch_size=3, transforms=mv, sampler="sequential", seed=1)
        b_mv = next(iter(mv_loader))
        assert b_mv["global"]["image"].shape == (3, 3, 32, 32)
        assert b_mv["local"]["image"].shape == (3, 3, 16, 16)
        assert b_mv["text"] == [rows[i]["text"] for i in range(3)]

    def test_multimodal_audio_transcript_pair(self, tmp_path):
        rng = np.random.default_rng(9)
        features = Features(
            {
                "audio": Audio(sample_rate=16000),
                "transcript": Text(),
            }
        )
        rows = [
            {
                "audio": {"array": rng.standard_normal(2048 + i * 256).astype(np.float32), "sample_rate": 16000},
                "transcript": f"spoken utterance number {i}",
            }
            for i in range(4)
        ]
        ds = _make_lance_dataset(tmp_path, "audio_text", features, rows)

        audio_tf = Compose(
            RandomCrop1D(1024, time_axis=0, source="audio"),
            LogMelSpectrogram(sample_rate=16000, n_fft=256, hop_length=128, n_mels=32, source="audio", target="mel"),
        )
        loader = ds.loader(batch_size=2, transforms=audio_tf, sampler="sequential", seed=3)
        b = next(iter(loader))
        assert b["mel"].shape == (2, 32, 9)
        assert b["transcript"] == ["spoken utterance number 0", "spoken utterance number 1"]


# ---------------------------------------------------------------------------
# 2. Tokenize op (callable & HF-style, fusion-break reporting, PlanLoader integration)
# ---------------------------------------------------------------------------


class _FakeHFTokenizer:
    bos_token_id = 1
    eos_token_id = 2

    def __call__(self, text: str) -> dict[str, list[int]]:
        ids = [10 + (ord(c) % 50) for c in text]
        return {"input_ids": ids, "attention_mask": [1] * len(ids)}


class _EncodeOnlyTokenizer:
    def encode(self, text: str) -> list[int]:
        return [ord(c) for c in text]


class TestTokenizeOp:
    def test_callable_and_hf_style_tokenizers(self):
        fn = lambda s: [ord(c) for c in s]  # noqa: E731
        op_fn = Tokenize(fn, max_length=6, truncation=True, add_bos=True, add_eos=True, bos_token_id=1, eos_token_id=2)
        out = op_fn({"text": "abcdefghij"})
        # 1 BOS + 4 body chars + 1 EOS = 6
        assert out["text"].dtype == torch.int64
        assert out["text"].tolist() == [1, ord("a"), ord("b"), ord("c"), ord("d"), 2]

        # truncation=False raises when exceeding max_length
        op_strict = Tokenize(fn, max_length=4, truncation=False)
        with pytest.raises(ValueError, match="exceeds max_length"):
            op_strict({"text": "abcdef"})

        # HF-style callable returning {"input_ids": ...} and auto-reading bos/eos attrs
        hf_op = Tokenize(_FakeHFTokenizer(), max_length=8, add_bos=True, add_eos=True, source="text", target="tokens")
        out_hf = hf_op({"text": "hello world"})
        assert out_hf["tokens"].shape == (8,)
        assert out_hf["tokens"][0].item() == 1
        assert out_hf["tokens"][-1].item() == 2

        # .encode()-only tokenizer object
        enc_op = Tokenize(_EncodeOnlyTokenizer(), source="text", target="ids")
        assert enc_op({"text": "AB"})["ids"].tolist() == [65, 66]

    def test_tokenize_is_a_python_boundary_without_a_native_alternative(self):
        tf = Compose(
            Tokenize(lambda s: [ord(c) for c in s], source="text", target="tokens"),
            TruncatePad1D(16, pad_value=0, source="tokens"),
        )
        with warnings.catch_warnings():
            warnings.simplefilter("error", FusionBreakWarning)
            rep = explain(tf, emit_warnings=True)
        assert not rep.has_fusion_breaks
        assert rep.branches[0].ops[0].role == "tokenize"
        assert rep.branches[0].view_site == "reference"

    def test_tokenize_through_plan_loader_and_slot_compiler(self, tmp_path):
        features = Features({"text": Text()})
        rows = [{"text": "hello"}, {"text": "world!"}, {"text": "stable datasets"}, {"text": "v2"}]
        ds = _make_lance_dataset(tmp_path, "tok_pipe", features, rows)

        tf = Compose(
            Tokenize(
                lambda s: [10 + (ord(c) % 80) for c in s],
                max_length=12,
                add_eos=True,
                eos_token_id=2,
                source="text",
                target="tokens",
            ),
            TruncatePad1D(12, pad_value=0, attention_mask_target="attention_mask", source="tokens"),
            TokenMask(mask_token_id=3, mask_ratio=0.25, vocab_size=100, pad_token_id=0, source="tokens"),
        )
        loader = ds.loader(batch_size=2, transforms=tf, sampler="sequential", seed=11)
        batches = list(loader)
        assert len(batches) == 2
        b0 = batches[0]
        assert b0["tokens"].shape == (2, 12)
        assert b0["attention_mask"].shape == (2, 12)
        assert b0["labels"].shape == (2, 12)
        assert b0["attention_mask"][0].sum().item() == 6  # len("hello") + 1 EOS
        assert b0["attention_mask"][1].sum().item() == 7  # len("world!") + 1 EOS
        # Padded positions are never masked (labels == -100)
        assert torch.all(b0["labels"][~b0["attention_mask"]] == -100)


# ---------------------------------------------------------------------------
# 3. TruncatePad1D & TokenWindow (shared keys, left/right, modes, single vs batch)
# ---------------------------------------------------------------------------


class TestWindowAndTruncatePad:
    def test_truncate_pad_shared_keys_and_sides(self):
        op_r = TruncatePad1D(
            8,
            pad_value={"tokens": 0, "loss_mask": 0},
            pad_side="right",
            truncate_side="right",
            attention_mask_target="attention_mask",
            source=["tokens", "loss_mask"],
        )
        short = {"tokens": torch.tensor([5, 6, 7]), "loss_mask": torch.tensor([1, 1, 0])}
        out_r = op_r(short)
        assert out_r["tokens"].tolist() == [5, 6, 7, 0, 0, 0, 0, 0]
        assert out_r["loss_mask"].tolist() == [1, 1, 0, 0, 0, 0, 0, 0]
        assert out_r["attention_mask"].tolist() == [True, True, True, False, False, False, False, False]

        op_l = TruncatePad1D(
            5,
            pad_value=9,
            pad_side="left",
            truncate_side="left",
            attention_mask_target="attention_mask",
            source="tokens",
        )
        out_short = op_l({"tokens": torch.tensor([1, 2, 3])})
        assert out_short["tokens"].tolist() == [9, 9, 1, 2, 3]
        assert out_short["attention_mask"].tolist() == [False, False, True, True, True]

        out_long = op_l({"tokens": torch.arange(10)})
        assert out_long["tokens"].tolist() == [5, 6, 7, 8, 9]
        assert out_long["attention_mask"].tolist() == [True, True, True, True, True]

    def test_token_window_modes_stride_and_batch_equivalence(self):
        x = torch.arange(100, dtype=torch.int64)
        assert TokenWindow(16, mode="start")({"tokens": x})["tokens"].tolist() == list(range(0, 16))
        assert TokenWindow(16, mode="center")({"tokens": x})["tokens"].tolist() == list(range(42, 58))
        assert TokenWindow(16, mode="end")({"tokens": x})["tokens"].tolist() == list(range(84, 100))

        # Stride alignment
        op_stride = TokenWindow(16, mode="random", stride=8, source="tokens")
        rng = np.random.default_rng(0)
        p = op_stride.draw(rng, np.full((32, 1), 100, dtype=np.int64))
        assert np.all(p["start"] % 8 == 0)
        assert np.all((p["start"] >= 0) & (p["start"] <= 84))

        # Shared keys batched vs single-sample equivalence
        op = TokenWindow(
            16,
            pad_value={"tokens": 0, "loss_mask": -1},
            attention_mask_target="attention_mask",
            source=["tokens", "loss_mask"],
        )
        batch = {
            "tokens": torch.arange(4 * 40, dtype=torch.int64).reshape(4, 40),
            "loss_mask": torch.ones((4, 40), dtype=torch.int64),
        }
        p = op.draw(np.random.default_rng(5), np.full((4, 1), 40, dtype=np.int64))
        batched = op.apply_batch(batch, p)
        compiled = compile_pipeline(op, input_keys=["tokens", "loss_mask"])
        compiled_out = compiled.apply_batch(batch, p)
        for i in range(4):
            single = op.apply_sample({"tokens": batch["tokens"][i], "loss_mask": batch["loss_mask"][i]}, p, i)
            assert torch.equal(batched["tokens"][i], single["tokens"])
            assert torch.equal(batched["loss_mask"][i], single["loss_mask"])
            assert torch.equal(batched["attention_mask"][i], single["attention_mask"])
            assert torch.equal(compiled_out["tokens"][i], single["tokens"])
            assert torch.equal(compiled_out["attention_mask"][i], single["attention_mask"])


# ---------------------------------------------------------------------------
# 4. PackSequences (eos separators, doc_ids, position_ids, cu_seqlens, no leaks)
# ---------------------------------------------------------------------------


class TestPackSequences:
    def test_pack_stream_multi_bin_and_no_cross_document_leaks(self):
        EOS = 2
        PAD = 0
        packer = PackSequences(length=12, eos_token_id=EOS, pad_token_id=PAD, add_eos=True)
        docs = [
            torch.tensor([10, 11, 12]),  # +EOS -> len 4
            torch.tensor([20, 21, 22, 23, 24]),  # +EOS -> len 6 (4+6=10 fits in bin 0)
            torch.tensor([30, 31, 32]),  # +EOS -> len 4 (overflows bin 0 -> starts bin 1)
            torch.tensor([40, 41, EOS]),  # already ends with EOS -> len 3 (4+3=7 in bin 1)
        ]
        packed = packer.pack(docs)
        assert len(packed) == 2

        # Bin 0: doc 0 (len 4) + doc 1 (len 6) + 2 pads
        b0 = packed[0]
        assert b0["tokens"].tolist() == [10, 11, 12, EOS, 20, 21, 22, 23, 24, EOS, PAD, PAD]
        assert b0["doc_ids"].tolist() == [0, 0, 0, 0, 1, 1, 1, 1, 1, 1, -1, -1]
        assert b0["position_ids"].tolist() == [0, 1, 2, 3, 0, 1, 2, 3, 4, 5, 0, 0]
        assert b0["cu_seqlens"].dtype == torch.int32
        assert b0["cu_seqlens"].tolist() == [0, 4, 10]
        assert b0["attention_mask"].tolist() == [True] * 10 + [False, False]

        # Verify causal document-boundary attention mask has ZERO cross-doc or pad leaks.
        attn = causal_doc_mask(b0["doc_ids"])
        assert attn.shape == (12, 12)
        # Doc 0 positions [0..3] attend strictly causally within [0..3]
        for q in range(4):
            for k in range(12):
                assert attn[q, k].item() == (k <= q)
        # Doc 1 positions [4..9] NEVER attend to Doc 0 [0..3] or pad [10..11]
        for q in range(4, 10):
            assert not attn[q, :4].any().item()
            assert not attn[q, 10:].any().item()
            for k in range(4, 10):
                assert attn[q, k].item() == (k <= q)
        # Pad positions [10..11] attend to nothing and nothing attends to them
        assert not attn[10:, :].any().item()
        assert not attn[:, 10:].any().item()

        # Bin 1: doc 2 (len 4) + doc 3 (len 3, no duplicate EOS) + 5 pads
        b1 = packed[1]
        assert b1["tokens"].tolist() == [30, 31, 32, EOS, 40, 41, EOS, PAD, PAD, PAD, PAD, PAD]
        assert b1["doc_ids"].tolist() == [0, 0, 0, 0, 1, 1, 1, -1, -1, -1, -1, -1]
        assert b1["position_ids"].tolist() == [0, 1, 2, 3, 0, 1, 2, 0, 0, 0, 0, 0]
        assert b1["cu_seqlens"].tolist() == [0, 4, 7]

        # pack_batch stacks bins cleanly
        batch = packer.pack_batch(docs)
        assert batch["tokens"].shape == (2, 12)
        assert batch["doc_ids"].shape == (2, 12)
        assert batch["position_ids"].shape == (2, 12)
        assert batch["attention_mask"].shape == (2, 12)
        assert [c.tolist() for c in batch["cu_seqlens"]] == [[0, 4, 10], [0, 4, 7]]

    def test_pack_drop_remainder_and_split_long_docs(self):
        EOS = 2
        docs = [torch.arange(10, 20), torch.arange(30, 35)]  # 10+1=11, 5+1=6
        p_split = PackSequences(length=8, eos_token_id=EOS, split_long_docs=True, drop_remainder=False)
        bins = p_split.pack(docs)
        # Doc 0 splits into [10..17] (8) + [18,19,EOS] (3); doc 1 (6) starts new bin -> 3 bins
        assert len(bins) == 3
        assert bins[0]["cu_seqlens"].tolist() == [0, 8]
        assert bins[1]["cu_seqlens"].tolist() == [0, 3]
        assert bins[2]["cu_seqlens"].tolist() == [0, 6]

        p_drop = PackSequences(length=8, eos_token_id=EOS, split_long_docs=True, drop_remainder=True)
        bins_drop = p_drop.pack(docs)
        # Trailing unfinished bin ([30..34, EOS]) is dropped; earlier bins are kept.
        assert len(bins_drop) == 2
        assert bins_drop[0]["attention_mask"].all().item()

        # When a single long doc splits into one full bin (8) + one remainder (3), drop_remainder drops the tail.
        bins_single_drop = p_drop.pack([torch.arange(10, 20)])
        assert len(bins_single_drop) == 1
        assert bins_single_drop[0]["attention_mask"].all().item()

        p_trunc = PackSequences(length=8, eos_token_id=EOS, split_long_docs=False)
        bins_trunc = p_trunc.pack([torch.arange(10, 30)])
        assert len(bins_trunc) == 1
        assert bins_trunc[0]["tokens"].tolist() == [10, 11, 12, 13, 14, 15, 16, EOS]

    def test_pack_single_sample_stream_and_compose_with_window(self):
        EOS = 2
        stream = torch.tensor([10, 11, EOS, 20, 21, 22, EOS, 30, 31, 32, 33, EOS, 40, 41], dtype=torch.int64)
        tf = Compose(
            TokenWindow(10, mode="start", source="tokens"),
            PackSequences(10, eos_token_id=EOS, pad_token_id=0, add_eos=False, source="tokens"),
        )
        out = tf({"tokens": stream})
        assert out["tokens"].tolist() == [10, 11, EOS, 20, 21, 22, EOS, 30, 31, 32]
        assert out["doc_ids"].tolist() == [0, 0, 0, 1, 1, 1, 1, 2, 2, 2]
        assert out["position_ids"].tolist() == [0, 1, 2, 0, 1, 2, 3, 0, 1, 2]
        assert out["cu_seqlens"].tolist() == [0, 3, 7, 10]

        # Slot-compiled execution matches reference exactly
        compiled = compile_pipeline(tf, input_keys=["tokens"])
        out_c = compiled({"tokens": stream}, rng=np.random.default_rng(0))
        assert torch.equal(out_c["tokens"], out["tokens"])
        assert torch.equal(out_c["doc_ids"], out["doc_ids"])
        assert torch.equal(out_c["position_ids"], out["position_ids"])
        assert torch.equal(out_c["cu_seqlens"], out["cu_seqlens"])


# ---------------------------------------------------------------------------
# 5. TokenMask & SpanMask (80/10/10, span lengths, ignore_index, single vs batch)
# ---------------------------------------------------------------------------


class TestTokenAndSpanMask:
    def test_token_mask_80_10_10_rule_and_special_tokens(self):
        PAD, BOS, EOS, MASK = 0, 1, 2, 3
        VOCAB = 5000
        # Large batch to verify statistical properties accurately.
        rng_np = np.random.default_rng(42)
        raw = torch.from_numpy(rng_np.integers(10, VOCAB, size=(64, 512), dtype=np.int64))
        raw[:, 0] = BOS
        raw[:, -10:] = PAD
        raw[:, 255] = EOS

        op = TokenMask(
            mask_token_id=MASK,
            mask_ratio=0.15,
            vocab_size=VOCAB,
            replace_probs=(0.8, 0.1, 0.1),
            ignore_index=-100,
            pad_token_id=PAD,
            special_token_ids=(BOS, EOS),
            mask_target="mask",
            source="tokens",
        )
        p = op.draw(np.random.default_rng(123), np.full((64, 1), 512, dtype=np.int64))
        out = op.apply_batch({"tokens": raw}, p)

        masked = out["tokens"]
        labels = out["labels"]
        sel = out["mask"]

        # Special and pad tokens are NEVER masked.
        assert not sel[:, 0].any().item()
        assert not sel[:, -10:].any().item()
        assert not sel[:, 255].any().item()
        assert torch.all(masked[:, 0] == BOS)
        assert torch.all(masked[:, -10:] == PAD)
        assert torch.all(masked[:, 255] == EOS)

        # Unmasked positions have ignore_index=-100 and unchanged tokens; masked positions store original tokens in labels.
        assert labels.dtype == torch.int64
        assert torch.all(labels[~sel] == -100)
        assert torch.all(labels[sel] == raw[sel])
        assert torch.all(masked[~sel] == raw[~sel])

        # Verify mask_ratio ~ 0.15 over eligible tokens.
        eligible = (raw != PAD) & (raw != BOS) & (raw != EOS)
        emp_ratio = sel[eligible].float().mean().item()
        assert abs(emp_ratio - 0.15) < 0.01

        # Verify 80/10/10 split over masked tokens.
        n_sel = int(sel.sum().item())
        frac_mask = (masked[sel] == MASK).float().mean().item()
        frac_keep = (masked[sel] == raw[sel]).float().mean().item()
        frac_rand = ((masked[sel] != MASK) & (masked[sel] != raw[sel])).float().mean().item()
        assert n_sel > 3000
        assert abs(frac_mask - 0.80) < 0.025
        assert abs(frac_keep - 0.10) < 0.025
        assert abs(frac_rand - 0.10) < 0.025

        # Single-sample vs batched bitwise equivalence.
        for i in range(4):
            single = op.apply_sample({"tokens": raw[i]}, p, i)
            assert torch.equal(single["tokens"], masked[i])
            assert torch.equal(single["labels"], labels[i])
            assert torch.equal(single["mask"], sel[i])

    @pytest.mark.parametrize("mask_ratio,mean_span", [(0.15, 3.0), (0.30, 5.0)])
    def test_span_mask_distribution_and_equivalence(self, mask_ratio, mean_span):
        MASK = 4
        PAD = 0
        VOCAB = 4000
        rng_np = np.random.default_rng(77)
        raw = torch.from_numpy(rng_np.integers(10, VOCAB, size=(64, 1024), dtype=np.int64))
        raw[:, -16:] = PAD

        op = SpanMask(
            mask_token_id=MASK,
            mask_ratio=mask_ratio,
            mean_span_length=mean_span,
            vocab_size=VOCAB,
            replace_probs=(0.8, 0.1, 0.1),
            ignore_index=-100,
            pad_token_id=PAD,
            mask_target="span_mask",
            source="tokens",
        )
        p = op.draw(np.random.default_rng(99), np.full((64, 1), 1024, dtype=np.int64))
        out = op.apply_batch({"tokens": raw}, p)

        masked = out["tokens"]
        labels = out["labels"]
        sel = out["span_mask"]

        # Pad tokens never masked; unmasked labels == -100; masked labels == original tokens.
        assert not sel[:, -16:].any().item()
        assert torch.all(labels[~sel] == -100)
        assert torch.all(labels[sel] == raw[sel])

        # Verify empirical mask_ratio and mean contiguous span length on eligible region [:, :-16].
        sel_e = sel[:, :-16]
        emp_ratio = sel_e.float().mean().item()
        prev = torch.cat([torch.zeros((64, 1), dtype=torch.bool), sel_e[:, :-1]], dim=1)
        run_starts = int((sel_e & ~prev).sum().item())
        emp_mean_span = float(sel_e.sum().item()) / max(run_starts, 1)

        assert abs(emp_ratio - mask_ratio) < 0.02
        assert abs(emp_mean_span - mean_span) < 0.35

        # Single-sample vs batched bitwise equivalence.
        for i in range(4):
            single = op.apply_sample({"tokens": raw[i]}, p, i)
            assert torch.equal(single["tokens"], masked[i])
            assert torch.equal(single["labels"], labels[i])
            assert torch.equal(single["span_mask"], sel[i])

    def test_mask_without_vocab_size_defaults_to_full_mask_replacement(self):
        raw = torch.arange(10, 110, dtype=torch.int64)
        op_tok = TokenMask(mask_token_id=3, mask_ratio=0.5, mask_target="m")
        out_tok = op_tok({"tokens": raw}, rng=np.random.default_rng(0))
        assert torch.all(out_tok["tokens"][out_tok["m"]] == 3)

        op_span = SpanMask(mask_token_id=3, mask_ratio=0.5, mean_span_length=4.0, mask_target="m")
        out_span = op_span({"tokens": raw}, rng=np.random.default_rng(0))
        assert torch.all(out_span["tokens"][out_span["m"]] == 3)

        with pytest.raises(ValueError, match="vocab_size is required"):
            TokenMask(mask_token_id=3, replace_probs=(0.8, 0.1, 0.1))
