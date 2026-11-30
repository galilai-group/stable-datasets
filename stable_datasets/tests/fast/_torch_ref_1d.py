"""Pure-PyTorch reference math for audio / 1D time-series (M2.3) and text-token (M2.5) ops.

The JAX kernels in ``stable_datasets.fast.jax`` are verified against these references (identical drawn params /
seeds) without importing the M2.3 / M2.5 op classes, which live on parallel branches that are not part of this
stack. The math is a faithful port of those branches' ``_token_mask_core`` / ``_span_mask_core`` /
``compute_log_mel_spectrogram`` / stateless Murmur3 generator contracts.
"""

from __future__ import annotations

import math

import numpy as np
import torch


_MASK32 = 0xFFFFFFFF


def mix32(z):
    z = ((z ^ (z >> 16)) * 0x85EBCA6B) & _MASK32
    z = ((z ^ (z >> 13)) * 0xC2B2AE35) & _MASK32
    return (z ^ (z >> 16)) & _MASK32


def stateless_uniform(shape, seeds):
    seeds = torch.as_tensor(seeds, dtype=torch.int64)
    if seeds.ndim == 0:
        numel = math.prod(shape)
        idx = torch.arange(numel, dtype=torch.int64) & 0x7FFFFFFF
        s = seeds & _MASK32
        h = mix32((s ^ ((idx * 0x9E3779B1) & _MASK32)) & _MASK32)
        return ((h.to(torch.float32) + 0.5) * (1.0 / 4294967296.0)).reshape(shape)
    per_sample = math.prod(shape[1:])
    idx = (torch.arange(per_sample, dtype=torch.int64) & 0x7FFFFFFF).unsqueeze(0)
    s = (seeds & _MASK32).unsqueeze(1)
    h = mix32((s ^ ((idx * 0x9E3779B1) & _MASK32)) & _MASK32)
    return ((h.to(torch.float32) + 0.5) * (1.0 / 4294967296.0)).reshape(shape)


def stateless_randn(shape, seeds):
    seeds = torch.as_tensor(seeds, dtype=torch.int64)
    b = shape[0]
    per_sample = math.prod(shape[1:])
    half = (per_sample + 1) // 2
    idx = (torch.arange(half, dtype=torch.int64) & 0x7FFFFFFF).unsqueeze(0)
    s = (seeds & _MASK32).unsqueeze(1)
    k1 = (s ^ ((idx * 0x9E3779B1) & _MASK32)) & _MASK32
    k2 = (((s + 0x7F4A7C15) & _MASK32) ^ (((idx + half) * 0x85EBCA6B) & _MASK32)) & _MASK32
    u1 = (mix32(k1).to(torch.float32) + 0.5) * (1.0 / 4294967296.0)
    u2 = (mix32(k2).to(torch.float32) + 0.5) * (1.0 / 4294967296.0)
    r = torch.sqrt(-2.0 * torch.log(u1))
    theta = (2.0 * math.pi) * u2
    z = torch.cat([r * torch.cos(theta), r * torch.sin(theta)], dim=1)[:, :per_sample]
    return z.reshape(b, *shape[1:])


def band_mask(x, starts, widths, active, axis, mask_value=0.0):
    ax = axis % x.ndim
    length = x.shape[ax]
    b = x.shape[0]
    pos = torch.arange(length, dtype=torch.int64).view(1, 1, length)
    st = torch.as_tensor(starts, dtype=torch.int64).unsqueeze(2)
    wd = torch.as_tensor(widths, dtype=torch.int64).unsqueeze(2)
    act = torch.as_tensor(active, dtype=torch.bool).view(b, 1)
    mask = ((pos >= st) & (pos < st + wd)).any(dim=1) & act
    shape = [1] * x.ndim
    shape[0] = b
    shape[ax] = length
    fill = torch.tensor(mask_value, dtype=x.dtype)
    return torch.where(mask.view(*shape), fill, x)


def ffill_last(t, fill_value):
    length = t.shape[-1]
    valid = ~torch.isnan(t)
    idx = torch.arange(length, dtype=torch.long).view(*([1] * (t.ndim - 1)), length).expand_as(t)
    valid_idx = torch.where(valid, idx, torch.zeros_like(idx))
    last_idx, _ = torch.cummax(valid_idx, dim=-1)
    gathered = torch.gather(t, dim=-1, index=last_idx)
    has_seen = torch.cummax(valid.to(torch.int8), dim=-1).values.bool()
    return torch.where(has_seen, gathered, torch.tensor(fill_value, dtype=t.dtype))


def instance_norm(y, t_ax, eps=1e-5):
    mean = y.mean(dim=t_ax, keepdim=True)
    var = ((y - mean) ** 2).mean(dim=t_ax, keepdim=True)
    return (y - mean) * torch.rsqrt(var + eps)


def hz_to_mel(freq_hz, scale):
    if scale == "htk":
        return 2595.0 * np.log10(1.0 + freq_hz / 700.0)
    f_sp = 200.0 / 3.0
    min_log_hz = 1000.0
    min_log_mel = min_log_hz / f_sp
    logstep = math.log(6.4) / 27.0
    mels = freq_hz / f_sp
    return np.where(
        freq_hz >= min_log_hz, min_log_mel + np.log(np.maximum(freq_hz, min_log_hz) / min_log_hz) / logstep, mels
    )


def mel_to_hz(mels, scale):
    if scale == "htk":
        return 700.0 * (10.0 ** (mels / 2595.0) - 1.0)
    f_sp = 200.0 / 3.0
    min_log_hz = 1000.0
    min_log_mel = min_log_hz / f_sp
    logstep = math.log(6.4) / 27.0
    return np.where(mels >= min_log_mel, min_log_hz * np.exp(logstep * (mels - min_log_mel)), f_sp * mels)


def mel_filterbank(n_freqs, sample_rate, n_mels, f_min=0.0, f_max=None, *, mel_scale="htk", norm=None):
    f_hi = sample_rate / 2.0 if f_max is None else float(f_max)
    all_freqs = np.linspace(0.0, sample_rate / 2.0, n_freqs, dtype=np.float64)
    m_pts = np.linspace(
        float(hz_to_mel(np.array([f_min]), mel_scale)[0]),
        float(hz_to_mel(np.array([f_hi]), mel_scale)[0]),
        n_mels + 2,
        dtype=np.float64,
    )
    f_pts = mel_to_hz(m_pts, mel_scale)
    f_diff = f_pts[1:] - f_pts[:-1]
    slopes = f_pts[None, :] - all_freqs[:, None]
    down = -slopes[:, :-2] / np.maximum(f_diff[:-1], 1e-12)
    up = slopes[:, 2:] / np.maximum(f_diff[1:], 1e-12)
    fb = np.maximum(0.0, np.minimum(down, up))
    if norm == "slaney":
        fb = fb * (2.0 / np.maximum(f_pts[2 : n_mels + 2] - f_pts[:n_mels], 1e-12))[None, :]
    return fb.astype(np.float32)


def log_mel(
    waveforms,
    *,
    sample_rate=16000,
    n_fft=512,
    hop_length=None,
    win_length=None,
    n_mels=80,
    f_min=0.0,
    f_max=None,
    power=2.0,
    log_eps=1e-6,
    center=True,
    mel_scale="htk",
    norm=None,
):
    """``(B, T)`` waveforms -> ``(B, n_mels, frames)`` log-mel via ``torch.stft``."""
    win_length = win_length or n_fft
    hop_length = hop_length or win_length // 4
    t_len = waveforms.shape[-1]
    pad_mode = "reflect" if (center and t_len > n_fft // 2) else "constant"
    window = torch.hann_window(win_length, periodic=True, dtype=waveforms.dtype)
    stft = torch.stft(
        waveforms,
        n_fft=n_fft,
        hop_length=hop_length,
        win_length=win_length,
        window=window,
        center=center,
        pad_mode=pad_mode,
        normalized=False,
        onesided=True,
        return_complex=True,
    )
    spec = stft.real**2 + stft.imag**2 if power == 2.0 else torch.abs(stft).pow(power)
    fb = torch.from_numpy(
        mel_filterbank(n_fft // 2 + 1, sample_rate, n_mels, f_min, f_max, mel_scale=mel_scale, norm=norm).T.copy()
    ).to(waveforms.dtype)
    mel = torch.matmul(fb.unsqueeze(0), spec)
    return torch.log(mel.clamp_min(log_eps))


def solve_span_params(mask_ratio, mean_span_length, max_span_length):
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
        prod, term = 1.0, p_start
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


def _eligible(tokens_i64, special_ids):
    eligible = torch.ones_like(tokens_i64, dtype=torch.bool)
    for sid in special_ids:
        eligible = eligible & (tokens_i64 != sid)
    return eligible


def _replace(tokens, tokens_i64, selected, seeds, *, mask_token_id, vocab_size, replace_probs, ignore_index):
    p_mask, p_rand, _ = replace_probs
    labels = torch.where(selected, tokens_i64, torch.full_like(tokens_i64, ignore_index))
    if p_mask >= 1.0:
        return torch.where(selected, torch.full_like(tokens, mask_token_id), tokens), labels
    seeds = torch.as_tensor(seeds, dtype=torch.int64)
    u_rule = stateless_uniform(tuple(tokens.shape), seeds ^ 0x243F6A88)
    do_mask = selected & (u_rule < p_mask)
    masked = torch.where(do_mask, torch.full_like(tokens, mask_token_id), tokens)
    if p_rand > 0.0:
        do_rand = selected & (u_rule >= p_mask) & (u_rule < (p_mask + p_rand))
        u_tok = stateless_uniform(tuple(tokens.shape), seeds ^ 0x85A308D3)
        rand_tok = torch.floor(u_tok * float(vocab_size)).to(torch.int64).clamp(0, vocab_size - 1)
        masked = torch.where(do_rand, rand_tok.to(tokens.dtype), masked)
    return masked, labels


def token_mask(tokens, seeds, *, mask_ratio, mask_token_id, vocab_size, replace_probs, ignore_index, special_ids):
    tokens_i64 = tokens.to(torch.int64)
    eligible = _eligible(tokens_i64, special_ids)
    u_sel = stateless_uniform(tuple(tokens.shape), torch.as_tensor(seeds, dtype=torch.int64))
    selected = eligible & (u_sel < mask_ratio)
    masked, labels = _replace(
        tokens,
        tokens_i64,
        selected,
        seeds,
        mask_token_id=mask_token_id,
        vocab_size=vocab_size,
        replace_probs=replace_probs,
        ignore_index=ignore_index,
    )
    return masked, labels, selected


def span_mask(
    tokens,
    seeds,
    *,
    p_start,
    q_geom,
    max_span_length,
    mask_token_id,
    vocab_size,
    replace_probs,
    ignore_index,
    special_ids,
):
    seeds = torch.as_tensor(seeds, dtype=torch.int64)
    tokens_i64 = tokens.to(torch.int64)
    eligible = _eligible(tokens_i64, special_ids)
    seq_len = tokens.shape[-1]
    u_start = stateless_uniform(tuple(eligible.shape), seeds)
    starts = (u_start < p_start) & eligible
    if q_geom >= 1.0:
        lens = torch.ones(eligible.shape, dtype=torch.int64)
    else:
        u_len = stateless_uniform(tuple(eligible.shape), seeds ^ 0x13198A2E).clamp(1e-7, 1.0 - 1e-7)
        lens = 1 + torch.floor(torch.log(u_len) / math.log(1.0 - q_geom)).to(torch.int64)
        if max_span_length is not None:
            lens = lens.clamp(max=max_span_length)
    pos = torch.arange(seq_len, dtype=torch.int64).view(1, seq_len)
    ends = torch.where(starts, pos + lens, torch.full_like(lens, -1))
    covered = torch.cummax(ends, dim=-1).values > pos
    selected = covered & eligible
    masked, labels = _replace(
        tokens,
        tokens_i64,
        selected,
        seeds,
        mask_token_id=mask_token_id,
        vocab_size=vocab_size,
        replace_probs=replace_probs,
        ignore_index=ignore_index,
    )
    return masked, labels, selected
