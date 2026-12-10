"""Tests for 1D chunk partial-read pushdown on Tokens and the text.tokens_window_mask fast path."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from stable_datasets.codecs import Chunks
from stable_datasets.core.features import Tokens
from stable_datasets.loading import EpochSampler, PlanLoader, Planner
from stable_datasets.loading.plan import Records
from stable_datasets.storage.sources import open_source
from stable_datasets.tests.kernels._modal_cases import MODAL_CASES, text_span_case
from stable_datasets.transforms import (
    Compose,
    SpanMask,
    TokenMask,
    TokenWindow,
    compile_pipeline,
)
from stable_datasets.transforms.kernels import lookup_fast


def write_chunk_store(tok_feat, path, sequences):
    """Pre-tokenized 1D sequences in a chunked binary file: ``(records, source)`` for ``Planner(Chunks(), ...)``."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    blobs, shapes, chunks, sizes = [], [], [], []
    for seq in sequences:
        c_blobs, meta = tok_feat.encode_chunks(seq)
        blobs.append(b"".join(c_blobs))
        shapes.append((int(meta["shape"][0]),))
        chunks.append((int(meta["chunk"][0]),))
        sizes.append(np.array([len(b) for b in c_blobs], dtype=np.int64))
    n = len(blobs)
    pos = np.cumsum([0] + [len(b) for b in blobs[:-1]], dtype=np.int64) if n else np.zeros(0, np.int64)
    path.write_bytes(b"".join(blobs))
    ragged = np.concatenate(sizes).astype(np.int64) if sizes and any(len(x) for x in sizes) else np.zeros(0, np.int64)
    records = Records(
        [str(path)],
        np.zeros(n, dtype=np.int64),
        pos,
        {
            "shape": np.array(shapes, dtype=np.int64).reshape(n, 1),
            "chunk": np.array(chunks, dtype=np.int64).reshape(n, 1),
        },
        ragged,
        np.cumsum([0] + [len(x) for x in sizes], dtype=np.int64),
        {"dtype": np.dtype(tok_feat.dtype).str, "compression": tok_feat.compression},
    )
    return records, open_source(records.files)


# ---------------------------------------------------------------------------
# 1. 1D partial-read pushdown for TokenWindow on chunked Tokens
# ---------------------------------------------------------------------------


class TestTokensPartialReadPushdown:
    def test_token_window_reads_only_overlapping_1d_chunks(self, tmp_path, dtype="uint16"):
        rng = np.random.default_rng(10)
        # 6 long pre-tokenized documents of 16,384 tokens each, chunked into 512-token chunks (32 chunks/doc).
        tok_feat = Tokens(
            dtype=dtype, vocab_size=32000, eos_token_id=2, pad_token_id=0, chunk_size=512, compression="zstd"
        )
        docs = [rng.integers(5, 30000, size=16384, dtype=np.int64).astype(dtype) for _ in range(6)]
        records, source = write_chunk_store(tok_feat, tmp_path / f"tokens_{dtype}.bin", docs)

        chain = Compose(TokenWindow(2048, source="tokens"))
        sampler = EpochSampler(num_samples=len(docs), shuffle=False)
        planner = Planner(Chunks(), records, chain, sampler=sampler)

        fast_loader = PlanLoader(planner, source, batch_size=3, seed=42, key="tokens", reference=False)
        ref_loader = PlanLoader(planner, source, batch_size=3, seed=42, key="tokens", reference=True)

        fast_batches = list(fast_loader)
        ref_batches = list(ref_loader)
        assert len(fast_batches) == 2
        for fb, rb in zip(fast_batches, ref_batches):
            assert fb["tokens"].shape == (3, 1, 2048)
            assert torch.equal(fb["tokens"], rb["tokens"])

        rep_fast = fast_loader.explain(analyze=True, batches=2)
        rep_ref = ref_loader.explain(analyze=True, batches=2)
        assert rep_fast.analyze is not None and rep_ref.analyze is not None
        # Window 2048 inside 16384 touches at most 5 of 32 chunks (~15.6% of chunks & bytes).
        assert rep_fast.analyze.decoded_units < rep_ref.analyze.decoded_units
        assert rep_fast.analyze.bytes_read < rep_ref.analyze.bytes_read
        assert rep_fast.analyze.unit_ratio < 0.20
        assert rep_fast.analyze.byte_ratio < 0.25

    def test_token_window_plus_mlm_and_span_mask_partial_read_equivalence(self, tmp_path):
        rng = np.random.default_rng(21)
        tok_feat = Tokens(dtype="int32", vocab_size=10000, chunk_size=512, compression="zlib")
        docs = [rng.integers(10, 9000, size=8192, dtype=np.int32) for _ in range(4)]
        records, source = write_chunk_store(tok_feat, tmp_path / "tokens_masked.bin", docs)

        for mask_op in (
            TokenMask(mask_token_id=4, mask_ratio=0.15, vocab_size=10000, source="tokens"),
            SpanMask(mask_token_id=4, mask_ratio=0.20, mean_span_length=3.0, vocab_size=10000, source="tokens"),
        ):
            chain = Compose(TokenWindow(1024, source="tokens"), mask_op)
            planner = Planner(Chunks(), records, chain, sampler=EpochSampler(num_samples=len(docs), shuffle=False))

            fast_loader = PlanLoader(planner, source, batch_size=2, seed=7, key="tokens", reference=False)
            ref_loader = PlanLoader(planner, source, batch_size=2, seed=7, key="tokens", reference=True)

            for fb, rb in zip(fast_loader, ref_loader):
                assert fb["tokens"].shape == (2, 1, 1024)
                assert torch.equal(fb["tokens"], rb["tokens"])

            rep_fast = fast_loader.explain(analyze=True, batches=2)
            rep_ref = ref_loader.explain(analyze=True, batches=2)
            assert rep_fast.analyze is not None and rep_ref.analyze is not None
            # 1024 inside 8192 touches at most 3 of 16 chunks (< 25%).
            assert rep_fast.analyze.decoded_units < rep_ref.analyze.decoded_units
            assert rep_fast.analyze.bytes_read < rep_ref.analyze.bytes_read
            assert rep_fast.analyze.unit_ratio < 0.25

    def test_token_window_edges_partial_read_pushdown(self, tmp_path):
        rng = np.random.default_rng(33)
        tok_feat = Tokens(dtype="uint16", vocab_size=20000, chunk_size=256, compression="zstd")
        docs = [rng.integers(5, 19000, size=4096, dtype=np.uint16) for _ in range(4)]
        records, source = write_chunk_store(tok_feat, tmp_path / "tokens_trunc.bin", docs)

        for side in ("right", "left"):
            chain = Compose(TokenWindow(512, mode="start" if side == "right" else "end", source="tokens"))
            planner = Planner(Chunks(), records, chain, sampler=EpochSampler(num_samples=len(docs), shuffle=False))
            fast_loader = PlanLoader(planner, source, batch_size=2, seed=0, key="tokens", reference=False)
            ref_loader = PlanLoader(planner, source, batch_size=2, seed=0, key="tokens", reference=True)

            for fb, rb in zip(fast_loader, ref_loader):
                assert torch.equal(fb["tokens"], rb["tokens"])

            rep_fast = fast_loader.explain(analyze=True, batches=2)
            assert rep_fast.analyze is not None
            # 512 inside 4096 (chunk_size=256) reads exactly 2 of 16 chunks = 12.5%!
            assert rep_fast.analyze.unit_ratio == pytest.approx(2 / 16)


# ---------------------------------------------------------------------------
# 2. text.tokens_window_mask fast path matching & reference equivalence
# ---------------------------------------------------------------------------


class TestTextFastPath:
    @pytest.mark.parametrize(
        ("use_compile", "dtype"), [(False, torch.int64), (True, torch.int32), (False, torch.uint16)]
    )
    def test_tokens_window_mask_mlm_exact_reference_equivalence(self, use_compile, dtype):
        pipe, batch, shapes = MODAL_CASES[4][3]()
        batch = {**batch, "tokens": batch["tokens"].to(dtype)}
        compiled = compile_pipeline(pipe, input_keys=list(batch), warn_fusion_breaks=False)
        params = compiled.draw(np.random.default_rng(7), shapes)

        ref = compiled.apply_batch(batch, params, reference=True)
        via_registry = compiled.apply_batch(batch, params)
        entry = lookup_fast("view", "text", ("text.tokens_window_mask",), "cpu")
        direct = entry.fn(batch, tuple(pipe.ops), params, compile=use_compile)

        for candidate in (via_registry, direct):
            for k in ("tokens", "loss_mask", "attention_mask", "labels", "mask"):
                assert torch.equal(candidate[k], ref[k]), k
            assert torch.equal(candidate["doc_id"], batch["doc_id"])

    @pytest.mark.parametrize(("pad_side", "truncate_side", "seq_len"), [("right", "right", 40), ("left", "left", 200)])
    def test_truncate_pad_and_span_mask_fast_vs_reference(self, pad_side, truncate_side, seq_len):
        pipe, batch, shapes = text_span_case(seq_len, pad_side, truncate_side)
        compiled = compile_pipeline(pipe, input_keys=list(batch), warn_fusion_breaks=False)
        params = compiled.draw(np.random.default_rng(19), shapes)
        ref = compiled.apply_batch(batch, params, reference=True)
        fast = compiled.apply_batch(batch, params, record_params=True)

        for k in ("tokens", "attention_mask", "labels", "span_mask"):
            assert torch.equal(fast[k], ref[k]), k
        assert len(fast["_params"]) == 6

        # Padding positions must never be masked and always carry ignore_index=-100.
        if seq_len < 96:
            assert not fast["span_mask"][~fast["attention_mask"]].any().item()
            assert torch.all(fast["labels"][~fast["attention_mask"]] == -100)

    @pytest.mark.gpu
    def test_tokens_window_mask_cuda_parity(self):
        if not torch.cuda.is_available():
            pytest.skip("CUDA GPU not available")
        pipe, batch, shapes = MODAL_CASES[4][3]()
        compiled = compile_pipeline(pipe, input_keys=list(batch), warn_fusion_breaks=False)
        params = compiled.draw(np.random.default_rng(5), shapes)
        cpu_out = compiled.apply_batch(batch, params)
        gpu_out = compiled.apply_batch({k: v.cuda() for k, v in batch.items()}, params)
        assert gpu_out["tokens"].is_cuda
        for k in ("tokens", "labels", "attention_mask"):
            assert torch.equal(gpu_out[k].cpu(), cpu_out[k])
