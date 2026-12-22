"""Text prep: tokenize a string into a 1D id array, which a ``Tokens`` column stores as ``Chunks``.

    TextPrep.prepare("hello world", tokenizer=lambda s: [ord(c) for c in s])
    TextPrep.prepare("hello world", tokenizer="gpt2", add_eos=True)        # a Hugging Face tokenizer by name

``tokenizer`` is a callable ``str -> ids``, an object with ``encode`` (Hugging Face tokenizers and ``tiktoken``), or the
name of a Hugging Face tokenizer (``transformers`` is imported only then).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .chunks import COMPRESSIONS
from .prepare import Prep


@dataclass(frozen=True)
class TextPrep(Prep):
    """tokenizer: see above. dtype: the stored id dtype (default: uint16 for a vocabulary of up to 65,536 ids, else
    uint32; int64 when the vocabulary size is unknown). add_eos: append ``eos_token_id`` (default: the tokenizer's).
    max_tokens: truncate to this many ids. chunk_size, compression: the ``Tokens`` chunking."""

    feature = "Text"

    tokenizer: Any = None
    dtype: str | None = None
    vocab_size: int | None = None
    add_eos: bool = False
    eos_token_id: int | None = None
    max_tokens: int | None = None
    chunk_size: int = 4096
    compression: str = "zstd"

    def __post_init__(self):
        if self.tokenizer is None:
            raise ValueError("TextPrep needs tokenizer= (a callable, an object with encode, or a Hugging Face name)")
        encode, name, vocab, eos = _resolve(self.tokenizer)
        object.__setattr__(self, "_encode", encode)
        object.__setattr__(self, "vocab_size", self.vocab_size if self.vocab_size is not None else vocab)
        object.__setattr__(self, "eos_token_id", self.eos_token_id if self.eos_token_id is not None else eos)
        object.__setattr__(self, "tokenizer", name)
        if self.add_eos and self.eos_token_id is None:
            raise ValueError("add_eos needs eos_token_id= (the tokenizer does not name one)")
        if self.max_tokens is not None and self.max_tokens < 1:
            raise ValueError(f"max_tokens must be positive, got {self.max_tokens!r}")
        if self.compression not in COMPRESSIONS:
            raise ValueError(f"compression must be one of {COMPRESSIONS}, got {self.compression!r}")
        if self.chunk_size < 1:
            raise ValueError(f"chunk_size must be positive, got {self.chunk_size!r}")
        object.__setattr__(self, "dtype", self.dtype or _default_dtype(self.vocab_size))

    def __call__(self, raw) -> np.ndarray:
        ids = list(self._encode(raw))
        if self.max_tokens is not None:
            ids = ids[: self.max_tokens - int(self.add_eos)]
        if self.add_eos:
            ids.append(self.eos_token_id)
        return np.asarray(ids, dtype=self.dtype)

    def output_feature(self, feature):
        from ..core.features.text import Tokens

        return Tokens(
            self.dtype,
            vocab_size=self.vocab_size,
            eos_token_id=self.eos_token_id,
            chunk_size=self.chunk_size,
            compression=self.compression,
        )


def _default_dtype(vocab_size: int | None) -> str:
    if vocab_size is None:
        return "int64"
    return "uint16" if vocab_size <= 1 << 16 else "uint32"


def _first(obj, *names):
    """The first of ``names`` that ``obj`` has and is not None (0 is a real token id)."""
    return next((v for v in (getattr(obj, n, None) for n in names) if v is not None), None)


def _resolve(tokenizer):
    """(encode function, a name for the provenance, vocabulary size, eos id) of a tokenizer spec."""
    if isinstance(tokenizer, str):
        try:
            from transformers import AutoTokenizer
        except ImportError as e:
            raise ImportError(f"tokenizer={tokenizer!r} needs transformers (pip install transformers)") from e
        tok = AutoTokenizer.from_pretrained(tokenizer)
        return (lambda s: tok.encode(s, add_special_tokens=False)), tokenizer, len(tok), tok.eos_token_id
    if hasattr(tokenizer, "encode"):
        name = getattr(tokenizer, "name_or_path", None) or getattr(tokenizer, "name", None) or type(tokenizer).__name__
        vocab = _first(tokenizer, "n_vocab", "vocab_size")
        eos = _first(tokenizer, "eos_token_id", "eot_token")
        return _encode_method(tokenizer), str(name), vocab, eos
    if callable(tokenizer):
        return tokenizer, getattr(tokenizer, "__name__", type(tokenizer).__name__), None, None
    raise TypeError(f"tokenizer must be a name, a callable or an object with encode, got {type(tokenizer).__name__}")


def _encode_method(tok):
    def encode(s):
        try:
            return tok.encode(s, add_special_tokens=False)
        except TypeError:  # tiktoken's encode has no add_special_tokens
            return tok.encode(s)

    return encode
