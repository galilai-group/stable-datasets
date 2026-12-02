"""Pure ``jax.jit`` + ``jax.vmap`` Site-2 lowering for 1D token pipelines (``text.tokens_window_mask``).

Implements exact JAX equivalents matching M2.5 PyTorch ops:

- ``TokenWindow``: dynamic 1D window slice + left/right constant padding + boolean ``attention_mask``
- ``TruncatePad1D``: left/right truncate + left/right constant padding + boolean ``attention_mask``
- ``TokenMask``: BERT MLM 80/10/10 masking with special-token exclusion (bit-exact with M2.5 ``_token_mask_core``
  via ``stateless_uniform_jax``, or driven by a JAX ``rng_key``)
- ``SpanMask``: T5/UL2 contiguous geometric span masking using ``jax.lax.associative_scan(jnp.maximum, ...)``
  (bit-exact with M2.5 ``_span_mask_core``, or driven by a JAX ``rng_key``)

Uses op-name / duck-typed hooks so M2.5 ops connect automatically into ``FAST[("view", "text", ...)]`` once
branches merge, while remaining directly callable and testable standalone.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

from ._core import require_jax, stateless_uniform_jax, to_jax_array


_TEXT_JIT_CACHE: dict[tuple[Any, ...], Any] = {}


def _resolve_seq_axis(ndim: int, time_axis: int) -> int:
    sample_ndim = ndim - 1
    if sample_ndim <= 1:
        return 1
    return 1 + (time_axis % sample_ndim)


def _pad_tokens_jax(x, pad_left: int, pad_right: int, axis: int, pad_value: int | float):
    _, jnp = require_jax()
    if pad_left == 0 and pad_right == 0:
        return x
    pad_width = [(0, 0)] * x.ndim
    pad_width[axis] = (pad_left, pad_right)
    return jnp.pad(x, pad_width, mode="constant", constant_values=jnp.asarray(pad_value, dtype=x.dtype))


def jax_make_attention_mask(valid_lens, length: int, *, pad_side: str = "right"):
    """Pure ``jax.jit`` boolean ``attention_mask`` of shape ``(B, length)``."""
    jax, jnp = require_jax()
    vl = jnp.asarray(valid_lens, dtype=jnp.int32)
    key = ("attn_mask", int(length), pad_side)
    fn = _TEXT_JIT_CACHE.get(key)
    if fn is None:

        @jax.jit
        def _mask_jit(v):
            v_c = jnp.clip(v, 0, length)[:, None]
            pos = jnp.arange(length, dtype=jnp.int32)[None, :]
            return (pos < v_c) if pad_side == "right" else (pos >= (length - v_c))

        _TEXT_JIT_CACHE[key] = fn = _mask_jit
    return fn(vl)


def jax_token_window(
    tokens,
    starts,
    length: int,
    *,
    time_axis: int = -1,
    pad_side: str = "right",
    pad_value: int | float = 0,
    valid_lens=None,
    return_attention_mask: bool = False,
):
    """Pure ``jax.jit`` + ``jax.vmap`` 1D token windowing (``TokenWindow``)."""
    jax, jnp = require_jax()
    arr = to_jax_array(tokens)
    st = jnp.asarray(starts, dtype=jnp.int32)
    ax = _resolve_seq_axis(arr.ndim, time_axis)
    length = int(length)
    t_len = arr.shape[ax]

    key = ("token_window", length, ax, pad_side, pad_value, t_len < length)
    fn = _TEXT_JIT_CACHE.get(key)
    if fn is None:

        @jax.jit
        def _win_jit(x, s):
            if x.shape[ax] < length:
                pad_amt = length - x.shape[ax]
                pl, pr = (pad_amt, 0) if pad_side == "left" else (0, pad_amt)
                return _pad_tokens_jax(x, pl, pr, ax, pad_value)
            sample_ax = ax - 1
            max_st = x.shape[ax] - length

            def _one(x_i, st_i):
                st_c = jnp.clip(st_i, 0, max_st)
                start_indices = [0] * x_i.ndim
                slice_sizes = list(x_i.shape)
                start_indices[sample_ax] = st_c
                slice_sizes[sample_ax] = length
                return jax.lax.dynamic_slice(x_i, tuple(start_indices), tuple(slice_sizes))

            return jax.vmap(_one)(x, s)

        _TEXT_JIT_CACHE[key] = fn = _win_jit

    out = fn(arr, st)
    if return_attention_mask:
        vl = jnp.full((arr.shape[0],), min(t_len, length), dtype=jnp.int32) if valid_lens is None else valid_lens
        return out, jax_make_attention_mask(vl, length, pad_side=pad_side)
    return out


def jax_truncate_pad_1d(
    tokens,
    length: int,
    *,
    time_axis: int = -1,
    truncate_side: str = "right",
    pad_side: str = "right",
    pad_value: int | float = 0,
    valid_lens=None,
    return_attention_mask: bool = False,
):
    """Pure ``jax.jit`` 1D truncate-and-pad (``TruncatePad1D``)."""
    jax, jnp = require_jax()
    arr = to_jax_array(tokens)
    ax = _resolve_seq_axis(arr.ndim, time_axis)
    length = int(length)
    t_len = arr.shape[ax]

    key = ("trunc_pad", length, ax, truncate_side, pad_side, pad_value, t_len)
    fn = _TEXT_JIT_CACHE.get(key)
    if fn is None:

        @jax.jit
        def _tp_jit(x):
            if t_len >= length:
                st = 0 if truncate_side == "right" else (t_len - length)
                return jax.lax.slice_in_dim(x, st, st + length, axis=ax)
            pad_amt = length - t_len
            pl, pr = (pad_amt, 0) if pad_side == "left" else (0, pad_amt)
            return _pad_tokens_jax(x, pl, pr, ax, pad_value)

        _TEXT_JIT_CACHE[key] = fn = _tp_jit

    out = fn(arr)
    if return_attention_mask:
        vl = jnp.full((arr.shape[0],), min(t_len, length), dtype=jnp.int32) if valid_lens is None else valid_lens
        return out, jax_make_attention_mask(vl, length, pad_side=pad_side)
    return out


def _eligible_mask_jax(tokens_i32, special_ids: tuple[int, ...]):
    _, jnp = require_jax()
    eligible = jnp.ones_like(tokens_i32, dtype=jnp.bool_)
    for sid in special_ids:
        eligible = eligible & (tokens_i32 != jnp.asarray(sid, dtype=tokens_i32.dtype))
    return eligible


def _apply_replacement_rule_jax(
    tokens,
    selected,
    seeds_u32,
    *,
    mask_token_id: int,
    vocab_size: int | None,
    replace_probs: tuple[float, float, float],
    ignore_index: int,
    rng_key=None,
):
    """Apply BERT 80/10/10 (or custom) token replacement rule deterministically in pure JAX."""
    jax, jnp = require_jax()
    p_mask, p_rand, _ = replace_probs
    out_dtype = tokens.dtype
    labels = jnp.where(
        selected,
        tokens.astype(jnp.int64 if tokens.dtype == jnp.int64 else jnp.int32),
        jnp.asarray(ignore_index, dtype=jnp.int64 if tokens.dtype == jnp.int64 else jnp.int32),
    )
    mask_fill = jnp.full_like(tokens, mask_token_id, dtype=out_dtype)

    if p_mask >= 1.0:
        return jnp.where(selected, mask_fill, tokens), labels

    if seeds_u32 is not None:
        rule_seeds = seeds_u32 ^ jnp.uint32(0x243F6A88)
        u_rule = stateless_uniform_jax(tokens.shape, rule_seeds, dtype=jnp.float32)
    else:
        assert rng_key is not None
        k_rule, rng_key = jax.random.split(rng_key)
        u_rule = jax.random.uniform(k_rule, tokens.shape, dtype=jnp.float32)

    do_mask = selected & (u_rule < jnp.float32(p_mask))
    masked_tokens = jnp.where(do_mask, mask_fill, tokens)

    if p_rand > 0.0:
        assert vocab_size is not None
        do_rand = selected & (u_rule >= jnp.float32(p_mask)) & (u_rule < jnp.float32(p_mask + p_rand))
        if seeds_u32 is not None:
            tok_seeds = seeds_u32 ^ jnp.uint32(0x85A308D3)
            u_tok = stateless_uniform_jax(tokens.shape, tok_seeds, dtype=jnp.float32)
        else:
            assert rng_key is not None
            u_tok = jax.random.uniform(rng_key, tokens.shape, dtype=jnp.float32)
        rand_tok = jnp.clip(jnp.floor(u_tok * jnp.float32(vocab_size)).astype(jnp.int32), 0, vocab_size - 1)
        masked_tokens = jnp.where(do_rand, rand_tok.astype(out_dtype), masked_tokens)

    return masked_tokens, labels


def jax_token_mask(
    tokens,
    seeds=None,
    *,
    mask_ratio: float = 0.15,
    mask_token_id: int = 103,
    vocab_size: int | None = None,
    replace_probs: tuple[float, float, float] = (0.8, 0.1, 0.1),
    ignore_index: int = -100,
    special_ids: tuple[int, ...] = (),
    rng_key=None,
):
    """Pure ``jax.jit`` BERT-style MLM token masking matching M2.5 ``TokenMask`` bit-for-bit.

    Returns ``(masked_tokens, labels, selected_mask)``.
    """
    jax, jnp = require_jax()
    arr = to_jax_array(tokens)
    sp_ids = tuple(int(s) for s in special_ids)
    r_probs = (float(replace_probs[0]), float(replace_probs[1]), float(replace_probs[2]))

    if seeds is not None:
        sd = jnp.asarray(seeds, dtype=jnp.uint32)
        key = (
            "token_mask_seed",
            float(mask_ratio),
            int(mask_token_id),
            vocab_size,
            r_probs,
            int(ignore_index),
            sp_ids,
            arr.shape,
        )
        fn = _TEXT_JIT_CACHE.get(key)
        if fn is None:

            @jax.jit
            def _tm_jit(toks, s_arr):
                eligible = _eligible_mask_jax(toks, sp_ids)
                if mask_ratio <= 0.0 or toks.size == 0:
                    selected = jnp.zeros_like(eligible)
                elif mask_ratio >= 1.0:
                    selected = eligible
                else:
                    u_sel = stateless_uniform_jax(toks.shape, s_arr, dtype=jnp.float32)
                    selected = eligible & (u_sel < jnp.float32(mask_ratio))
                masked, labels = _apply_replacement_rule_jax(
                    toks,
                    selected,
                    s_arr,
                    mask_token_id=int(mask_token_id),
                    vocab_size=vocab_size,
                    replace_probs=r_probs,
                    ignore_index=int(ignore_index),
                )
                return masked, labels, selected

            _TEXT_JIT_CACHE[key] = fn = _tm_jit
        return fn(arr, sd)

    if rng_key is None:
        raise ValueError("jax_token_mask requires either `seeds` or `rng_key`")

    key = (
        "token_mask_prng",
        float(mask_ratio),
        int(mask_token_id),
        vocab_size,
        r_probs,
        int(ignore_index),
        sp_ids,
        arr.shape,
    )
    fn = _TEXT_JIT_CACHE.get(key)
    if fn is None:

        @jax.jit
        def _tm_prng_jit(toks, k):
            k_sel, k_rep = jax.random.split(k)
            eligible = _eligible_mask_jax(toks, sp_ids)
            if mask_ratio <= 0.0 or toks.size == 0:
                selected = jnp.zeros_like(eligible)
            elif mask_ratio >= 1.0:
                selected = eligible
            else:
                u_sel = jax.random.uniform(k_sel, toks.shape, dtype=jnp.float32)
                selected = eligible & (u_sel < jnp.float32(mask_ratio))
            masked, labels = _apply_replacement_rule_jax(
                toks,
                selected,
                None,
                mask_token_id=int(mask_token_id),
                vocab_size=vocab_size,
                replace_probs=r_probs,
                ignore_index=int(ignore_index),
                rng_key=k_rep,
            )
            return masked, labels, selected

        _TEXT_JIT_CACHE[key] = fn = _tm_prng_jit
    return fn(arr, rng_key)


def solve_span_params(
    mask_ratio: float, mean_span_length: float, max_span_length: int | None = None
) -> tuple[float, float]:
    """Solve stationary ``(p_start, q_geom)`` matching M2.5 ``_solve_span_params``."""
    if mask_ratio <= 0.0:
        return 0.0, 1.0
    if mask_ratio >= 1.0:
        return 1.0, 1e-6
    p_start = mask_ratio / ((1.0 - mask_ratio) * mean_span_length)
    if p_start >= mask_ratio:
        return mask_ratio, 1.0
    target = 1.0 - mask_ratio
    max_d = 10000 if max_span_length is None else int(max_span_length)
    lo, hi = 1e-6, 1.0
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        prod = 1.0
        term = p_start
        for _ in range(max_d):
            prod *= 1.0 - term
            term *= 1.0 - mid
            if term < 1e-12:
                break
        if prod < target:
            lo = mid
        else:
            hi = mid
    return p_start, 0.5 * (lo + hi)


def jax_span_mask(
    tokens,
    seeds=None,
    *,
    mask_ratio: float = 0.15,
    mean_span_length: float = 3.0,
    max_span_length: int | None = None,
    p_start: float | None = None,
    q_geom: float | None = None,
    mask_token_id: int = 103,
    vocab_size: int | None = None,
    replace_probs: tuple[float, float, float] = (1.0, 0.0, 0.0),
    ignore_index: int = -100,
    special_ids: tuple[int, ...] = (),
    seq_axis: int = -1,
    rng_key=None,
):
    """Pure ``jax.jit`` T5/UL2 contiguous span masking using ``lax.associative_scan(jnp.maximum)``.

    Matches M2.5 ``SpanMask`` / ``_span_mask_core`` bit-for-bit when given identical ``seeds``.
    Returns ``(masked_tokens, labels, selected_mask)``.
    """
    jax, jnp = require_jax()
    arr = to_jax_array(tokens)
    ax = seq_axis % arr.ndim
    sp_ids = tuple(int(s) for s in special_ids)
    r_probs = (float(replace_probs[0]), float(replace_probs[1]), float(replace_probs[2]))
    if p_start is None or q_geom is None:
        p_st, q_g = solve_span_params(mask_ratio, mean_span_length, max_span_length)
    else:
        p_st, q_g = float(p_start), float(q_geom)

    if seeds is not None:
        sd = jnp.asarray(seeds, dtype=jnp.uint32)
        key = (
            "span_mask_seed",
            float(mask_ratio),
            p_st,
            q_g,
            max_span_length,
            int(mask_token_id),
            vocab_size,
            r_probs,
            int(ignore_index),
            sp_ids,
            ax,
            arr.shape,
        )
        fn = _TEXT_JIT_CACHE.get(key)
        if fn is None:

            @jax.jit
            def _sm_jit(toks, s_arr):
                eligible = _eligible_mask_jax(toks, sp_ids)
                seq_len = toks.shape[ax]
                if mask_ratio <= 0.0 or seq_len == 0 or toks.size == 0:
                    selected = jnp.zeros_like(eligible)
                elif mask_ratio >= 1.0:
                    selected = eligible
                else:
                    t_moved = jnp.moveaxis(eligible, ax, -1)
                    shape_m = t_moved.shape
                    u_start = stateless_uniform_jax(shape_m, s_arr, dtype=jnp.float32)
                    starts = (u_start < jnp.float32(p_st)) & t_moved
                    if q_g >= 1.0:
                        lens = jnp.ones(shape_m, dtype=jnp.int32)
                    else:
                        len_seeds = s_arr ^ jnp.uint32(0x13198A2E)
                        u_len = jnp.clip(
                            stateless_uniform_jax(shape_m, len_seeds, dtype=jnp.float32),
                            jnp.float32(1e-7),
                            jnp.float32(1.0 - 1e-7),
                        )
                        lens = 1 + jnp.floor(jnp.log(u_len) / jnp.float32(math.log(1.0 - q_g))).astype(jnp.int32)
                        if max_span_length is not None:
                            lens = jnp.minimum(lens, jnp.int32(max_span_length))
                    pos = jnp.arange(seq_len, dtype=jnp.int32).reshape(*([1] * (len(shape_m) - 1)), seq_len)
                    ends = jnp.where(starts, pos + lens, jnp.full(shape_m, -1, dtype=jnp.int32))
                    cum_ends = jax.lax.associative_scan(jnp.maximum, ends, axis=-1)
                    covered = cum_ends > pos
                    selected = jnp.moveaxis(covered & t_moved, -1, ax)

                masked, labels = _apply_replacement_rule_jax(
                    toks,
                    selected,
                    s_arr,
                    mask_token_id=int(mask_token_id),
                    vocab_size=vocab_size,
                    replace_probs=r_probs,
                    ignore_index=int(ignore_index),
                )
                return masked, labels, selected

            _TEXT_JIT_CACHE[key] = fn = _sm_jit
        return fn(arr, sd)

    if rng_key is None:
        raise ValueError("jax_span_mask requires either `seeds` or `rng_key`")

    key = (
        "span_mask_prng",
        float(mask_ratio),
        p_st,
        q_g,
        max_span_length,
        int(mask_token_id),
        vocab_size,
        r_probs,
        int(ignore_index),
        sp_ids,
        ax,
        arr.shape,
    )
    fn = _TEXT_JIT_CACHE.get(key)
    if fn is None:

        @jax.jit
        def _sm_prng_jit(toks, k):
            k_st, k_len, k_rep = jax.random.split(k, 3)
            eligible = _eligible_mask_jax(toks, sp_ids)
            seq_len = toks.shape[ax]
            if mask_ratio <= 0.0 or seq_len == 0 or toks.size == 0:
                selected = jnp.zeros_like(eligible)
            elif mask_ratio >= 1.0:
                selected = eligible
            else:
                t_moved = jnp.moveaxis(eligible, ax, -1)
                shape_m = t_moved.shape
                u_start = jax.random.uniform(k_st, shape_m, dtype=jnp.float32)
                starts = (u_start < jnp.float32(p_st)) & t_moved
                if q_g >= 1.0:
                    lens = jnp.ones(shape_m, dtype=jnp.int32)
                else:
                    u_len = jnp.clip(
                        jax.random.uniform(k_len, shape_m, dtype=jnp.float32),
                        jnp.float32(1e-7),
                        jnp.float32(1.0 - 1e-7),
                    )
                    lens = 1 + jnp.floor(jnp.log(u_len) / jnp.float32(math.log(1.0 - q_g))).astype(jnp.int32)
                    if max_span_length is not None:
                        lens = jnp.minimum(lens, jnp.int32(max_span_length))
                pos = jnp.arange(seq_len, dtype=jnp.int32).reshape(*([1] * (len(shape_m) - 1)), seq_len)
                ends = jnp.where(starts, pos + lens, jnp.full(shape_m, -1, dtype=jnp.int32))
                cum_ends = jax.lax.associative_scan(jnp.maximum, ends, axis=-1)
                selected = jnp.moveaxis((cum_ends > pos) & t_moved, -1, ax)

            masked, labels = _apply_replacement_rule_jax(
                toks,
                selected,
                None,
                mask_token_id=int(mask_token_id),
                vocab_size=vocab_size,
                replace_probs=r_probs,
                ignore_index=int(ignore_index),
                rng_key=k_rep,
            )
            return masked, labels, selected

        _TEXT_JIT_CACHE[key] = fn = _sm_prng_jit
    return fn(arr, rng_key)


def jax_tokens_window_mask(
    tokens,
    *,
    length: int,
    starts=None,
    valid_lens=None,
    truncate_side: str = "right",
    pad_side: str = "right",
    pad_value: int = 0,
    mask_mode: str = "mlm",
    mask_ratio: float = 0.15,
    mean_span_length: float = 3.0,
    max_span_length: int | None = None,
    mask_token_id: int = 103,
    vocab_size: int | None = None,
    replace_probs: tuple[float, float, float] = (0.8, 0.1, 0.1),
    ignore_index: int = -100,
    special_ids: tuple[int, ...] = (0,),
    seeds=None,
    rng_key=None,
) -> dict[str, Any]:
    """Fused pure-JAX ``text.tokens_window_mask``: 1D window/pad + ``attention_mask`` + MLM/span masking."""
    if starts is not None:
        win, attn = jax_token_window(
            tokens,
            starts,
            length,
            pad_side=pad_side,
            pad_value=pad_value,
            valid_lens=valid_lens,
            return_attention_mask=True,
        )
    else:
        win, attn = jax_truncate_pad_1d(
            tokens,
            length,
            truncate_side=truncate_side,
            pad_side=pad_side,
            pad_value=pad_value,
            valid_lens=valid_lens,
            return_attention_mask=True,
        )

    if mask_mode == "mlm":
        masked, labels, selected = jax_token_mask(
            win,
            seeds=seeds,
            mask_ratio=mask_ratio,
            mask_token_id=mask_token_id,
            vocab_size=vocab_size,
            replace_probs=replace_probs,
            ignore_index=ignore_index,
            special_ids=special_ids,
            rng_key=rng_key,
        )
    elif mask_mode == "span":
        masked, labels, selected = jax_span_mask(
            win,
            seeds=seeds,
            mask_ratio=mask_ratio,
            mean_span_length=mean_span_length,
            max_span_length=max_span_length,
            mask_token_id=mask_token_id,
            vocab_size=vocab_size,
            replace_probs=replace_probs,
            ignore_index=ignore_index,
            special_ids=special_ids,
            rng_key=rng_key,
        )
    else:
        raise ValueError(f"Unsupported mask_mode {mask_mode!r}; expected 'mlm' or 'span'")

    return {"tokens": masked, "labels": labels, "attention_mask": attn, "mask": selected}


# ===============================================================================================================
# Op-Name / Duck-Typed Matcher & Site-2 FAST Runner (auto-connects when M2.5 merges!)
# ===============================================================================================================
_TEXT_ALLOWED_NAMES = frozenset({"TokenWindow", "TruncatePad1D", "TokenMask", "SpanMask"})


def match_text_ops(ops: tuple[Any, ...]) -> tuple[str, tuple[str, ...]] | None:
    """Duck-typed matcher returning ``('text', ('text.tokens_window_mask',))`` for M2.5 text pipelines."""
    if not ops:
        return None
    if all(type(op).__name__ in _TEXT_ALLOWED_NAMES for op in ops):
        return "text", ("text.tokens_window_mask",)
    return None


def fast_jax_text_tokens_window_mask(
    batch: Mapping[str, Any],
    ops: tuple[Any, ...],
    params: Any,
    *,
    is_single_op: bool = False,
    **_kwargs,
) -> dict[str, Any]:
    """Site-2 JAX ``FAST`` runner for ``text.tokens_window_mask`` (duck-typed for M2.5 ops)."""
    from ...transforms._paths import get_path, set_path

    p_list = [params] if is_single_op else params
    out = dict(batch)

    for op, p in zip(ops, p_list):
        name = type(op).__name__
        if name == "TokenWindow":
            for src, tgt in zip(op.sources, op.targets):
                t_ax = op.time_axis_for(src) if hasattr(op, "time_axis_for") else getattr(op, "time_axis", -1)
                pv = op.pad_value_for(src) if hasattr(op, "pad_value_for") else getattr(op, "pad_value", 0)
                res = jax_token_window(
                    get_path(out, src),
                    p["start"],
                    op.length,
                    time_axis=t_ax,
                    pad_side=getattr(op, "pad_side", "right"),
                    pad_value=pv,
                )
                out = set_path(out, tgt, res)
            attn_tgt = getattr(op, "attention_mask_target", None)
            if attn_tgt is not None:
                out = set_path(
                    out,
                    attn_tgt,
                    jax_make_attention_mask(p["valid_len"], op.length, pad_side=getattr(op, "pad_side", "right")),
                )
        elif name == "TruncatePad1D":
            for src, tgt in zip(op.sources, op.targets):
                t_ax = op.time_axis_for(src) if hasattr(op, "time_axis_for") else getattr(op, "time_axis", -1)
                pv = op.pad_value_for(src) if hasattr(op, "pad_value_for") else getattr(op, "pad_value", 0)
                res = jax_truncate_pad_1d(
                    get_path(out, src),
                    op.length,
                    time_axis=t_ax,
                    truncate_side=getattr(op, "truncate_side", "right"),
                    pad_side=getattr(op, "pad_side", "right"),
                    pad_value=pv,
                )
                out = set_path(out, tgt, res)
            attn_tgt = getattr(op, "attention_mask_target", None)
            if attn_tgt is not None:
                out = set_path(
                    out,
                    attn_tgt,
                    jax_make_attention_mask(p["valid_len"], op.length, pad_side=getattr(op, "pad_side", "right")),
                )
        elif name == "TokenMask":
            src, tgt = op.sources[0], op.targets[0]
            masked, labels, selected = jax_token_mask(
                get_path(out, src),
                seeds=p["seed"],
                mask_ratio=op.mask_ratio,
                mask_token_id=op.mask_token_id,
                vocab_size=getattr(op, "vocab_size", None),
                replace_probs=getattr(op, "_replace_probs", getattr(op, "replace_probs", (0.8, 0.1, 0.1))),
                ignore_index=getattr(op, "ignore_index", -100),
                special_ids=getattr(op, "_special_ids", getattr(op, "special_token_ids", ())),
            )
            out = set_path(out, tgt, masked)
            if getattr(op, "labels_target", None) is not None:
                out = set_path(out, op.labels_target, labels)
            if getattr(op, "mask_target", None) is not None:
                out = set_path(out, op.mask_target, selected)
        elif name == "SpanMask":
            src, tgt = op.sources[0], op.targets[0]
            masked, labels, selected = jax_span_mask(
                get_path(out, src),
                seeds=p["seed"],
                mask_ratio=op.mask_ratio,
                mean_span_length=getattr(op, "mean_span_length", 3.0),
                max_span_length=getattr(op, "max_span_length", None),
                p_start=getattr(op, "_p_start", None),
                q_geom=getattr(op, "_q_geom", None),
                mask_token_id=op.mask_token_id,
                vocab_size=getattr(op, "vocab_size", None),
                replace_probs=getattr(op, "_replace_probs", getattr(op, "replace_probs", (1.0, 0.0, 0.0))),
                ignore_index=getattr(op, "ignore_index", -100),
                special_ids=getattr(op, "_special_ids", getattr(op, "special_token_ids", ())),
                seq_axis=getattr(op, "time_axis", -1),
            )
            out = set_path(out, tgt, masked)
            if getattr(op, "labels_target", None) is not None:
                out = set_path(out, op.labels_target, labels)
            if getattr(op, "mask_target", None) is not None:
                out = set_path(out, op.mask_target, selected)

    return out
