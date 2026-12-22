"""Regression tests for bounded-cache read amplification, auto block/shard sizing, thrash bypass, and diagnostics."""

from __future__ import annotations

import pickle
import warnings

import numpy as np
import pytest

from stable_datasets.core.fallbacks import PerformanceWarning, reset_fallbacks
from stable_datasets.loading.decode_loader import DecodeLoader, DecodeSession
from stable_datasets.loading.locality import (
    DEFAULT_WINDOW,
    check_windowed_cache_fit,
    default_shard_bytes,
    layout_from_records,
    window_working_set_bytes,
)
from stable_datasets.loading.plan import Records
from stable_datasets.loading.sampling import EpochSampler, SamplingIndex, coerce_sampler
from stable_datasets.storage.sources import CachedSource, CacheStats, LocalSource, ObjectSource
from stable_datasets.storage.sources.cached import (
    DEFAULT_BLOCK_SIZE,
    MIN_BLOCK_SIZE,
    MIN_CACHE_BLOCKS,
    default_block_size,
)


class _CountingSource:
    """Minimal ByteSource wrapper around an in-memory buffer that records exact upstream range reads."""

    def __init__(self, blobs: list[bytes], *, honor_gap: bool = False, default_gap: int = 1 << 20):
        self._blobs = blobs
        self.files = [f"mem://{i}.bin" for i in range(len(blobs))]
        self.honor_gap = honor_gap
        self.default_gap = default_gap
        if honor_gap:
            self.coalesce_gap = default_gap
        self.calls: list[tuple[int, int, int]] = []
        self.bytes_fetched = 0

    def file_size(self, file_id: int) -> int:
        return len(self._blobs[int(file_id)])

    def read_ranges(self, file_id, offset, size, *, gap: int | None = None):
        fid = np.asarray(file_id, np.int64)
        off = np.asarray(offset, np.int64)
        sz = np.asarray(size, np.int64)
        n = len(fid)
        starts = np.empty(n, np.int64)
        chunks = []
        pos = 0
        eff_gap = self.default_gap if gap is None else int(gap)
        if self.honor_gap and n > 0:
            # Simulate ObjectSource coalescing with ``eff_gap`` to verify CachedSource passes ``gap=0``.
            order = np.lexsort((off, fid))
            cur_f, cur_lo, cur_hi = int(fid[order[0]]), int(off[order[0]]), int(off[order[0]] + sz[order[0]])
            for idx in order[1:]:
                f, lo, hi = int(fid[idx]), int(off[idx]), int(off[idx] + sz[idx])
                if f == cur_f and lo <= cur_hi + eff_gap:
                    cur_hi = max(cur_hi, hi)
                else:
                    self.calls.append((cur_f, cur_lo, cur_hi - cur_lo))
                    self.bytes_fetched += cur_hi - cur_lo
                    cur_f, cur_lo, cur_hi = f, lo, hi
            self.calls.append((cur_f, cur_lo, cur_hi - cur_lo))
            self.bytes_fetched += cur_hi - cur_lo
        else:
            for f, o, s in zip(fid.tolist(), off.tolist(), sz.tolist()):
                self.calls.append((f, o, s))
                self.bytes_fetched += s
        for i in range(n):
            f, o, s = int(fid[i]), int(off[i]), int(sz[i])
            starts[i] = pos
            chunks.append(self._blobs[f][o : o + s])
            pos += s
        out = np.frombuffer(b"".join(chunks), dtype=np.uint8) if chunks else np.empty(0, np.uint8)
        return out, starts

    def close(self) -> None:
        pass


def _make_pack(size: int, seed: int = 7) -> bytes:
    rng = np.random.default_rng(seed)
    return rng.integers(0, 256, size, dtype=np.uint8).tobytes()


def test_default_block_size_scales_with_cache_limit():
    assert default_block_size(500 << 30) == DEFAULT_BLOCK_SIZE
    assert default_block_size(512 << 20) == DEFAULT_BLOCK_SIZE
    assert default_block_size(64 << 20) == 512 << 10
    assert default_block_size(32 << 20) == 256 << 10
    assert default_block_size(16 << 20) == 128 << 10
    assert default_block_size(1 << 20) == 8 << 10
    assert default_block_size(16 << 10) == MIN_BLOCK_SIZE
    for limit in (64 << 10, 1 << 20, 12 << 20, 30 << 20, 128 << 20, 1 << 30):
        bs = default_block_size(limit)
        assert bs & (bs - 1) == 0
        assert MIN_BLOCK_SIZE <= bs <= DEFAULT_BLOCK_SIZE
        if limit >= MIN_BLOCK_SIZE * MIN_CACHE_BLOCKS:
            assert limit // bs >= MIN_CACHE_BLOCKS


def test_block_size_string_and_eviction_validation_and_pickle(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    path = data / "f.bin"
    path.write_bytes(b"a" * 65536)

    src = CachedSource(
        LocalSource([str(path)]),
        str(tmp_path / "cache"),
        cache_limit="1MiB",
        block_size="16KiB",
        eviction="pin",
    )
    assert src.block_size == 16384
    assert src.eviction == "pin"
    assert "eviction=pin" in src.describe()

    restored = pickle.loads(pickle.dumps(src))
    assert restored.block_size == 16384
    assert restored.eviction == "pin"
    src.close()
    restored.close()

    with pytest.raises(ValueError, match="eviction must be"):
        CachedSource(LocalSource([str(path)]), str(tmp_path / "bad"), cache_limit="1MiB", eviction="fifo")


def test_cache_stats_read_amplification_property():
    st = CacheStats(hits=2, misses=8, requested_bytes=100_000, cached_bytes=20_000, upstream_bytes=250_000)
    assert st.read_amplification == pytest.approx(2.5)
    assert "amp=2.50x" in str(st)
    assert CacheStats().read_amplification == 0.0


def test_intra_batch_resident_blocks_are_read_before_eviction(tmp_path):
    """A batch touching resident blocks plus enough misses to overflow cache_limit must not evict its own hits."""
    bs = 16384
    blob = _make_pack(10 * bs, seed=11)
    upstream = _CountingSource([blob])
    cached = CachedSource(
        upstream,
        str(tmp_path / "cache"),
        cache_limit=4 * bs,
        block_size=bs,
        eviction="lru",
        touch_interval=0,
    )
    try:
        # Warm blocks 0, 1, 2, 3 (fills the 4-block cache).
        warm_off = np.array([0, 1, 2, 3], np.int64) * bs
        warm_sz = np.full(4, 1000, np.int64)
        cached.read_ranges(np.zeros(4, np.int64), warm_off, warm_sz)
        assert cached.stats().misses == 4

        # Next batch reads resident blocks 0 & 1 AND 4 missing blocks 4, 5, 6, 7.
        # Previously, filling 4..7 first evicted 0 & 1 before reading them, forcing a second upstream download!
        upstream.calls.clear()
        upstream.bytes_fetched = 0
        cached.reset_stats()
        req_blocks = np.array([0, 1, 4, 5, 6, 7], np.int64)
        req_off = req_blocks * bs + 123
        req_sz = np.full(6, 2000, np.int64)
        buf, starts = cached.read_ranges(np.zeros(6, np.int64), req_off, req_sz)

        # Verify exact bytes returned.
        for i in range(6):
            o, s = int(req_off[i]), int(req_sz[i])
            assert buf[starts[i] : starts[i] + s].tobytes() == blob[o : o + s]

        # Blocks 0 & 1 must be hits and NEVER fetched upstream in this batch.
        fetched_blocks = {o // bs for _, o, _ in upstream.calls}
        assert 0 not in fetched_blocks
        assert 1 not in fetched_blocks
        assert cached.stats().hits == 2
        assert upstream.bytes_fetched <= 4 * bs
    finally:
        cached.close()


def test_fetch_blocks_does_not_coalesce_skipped_blocks_across_gap(tmp_path):
    """CachedSource must pass gap=0 when fetching missing blocks so ObjectSource doesn't download skipped blocks."""
    bs = 16384
    blob = _make_pack(16 * bs, seed=19)
    upstream = _CountingSource([blob], honor_gap=True, default_gap=1 << 20)
    cached = CachedSource(
        upstream,
        str(tmp_path / "cache"),
        cache_limit=32 * bs,
        block_size=bs,
        eviction="lru",
    )
    try:
        # Read block 0 and block 5 (80 KiB apart — well within ObjectSource's 1 MiB coalesce_gap).
        off = np.array([100, 5 * bs + 200], np.int64)
        sz = np.array([500, 500], np.int64)
        buf, starts = cached.read_ranges(np.zeros(2, np.int64), off, sz)
        assert buf[starts[0] : starts[0] + 500].tobytes() == blob[100:600]
        assert buf[starts[1] : starts[1] + 500].tobytes() == blob[5 * bs + 200 : 5 * bs + 700]
        # Exactly 2 blocks fetched (not 6!).
        assert upstream.bytes_fetched == 2 * bs
    finally:
        cached.close()


def test_fetch_blocks_with_real_object_source_does_not_overfetch_skipped_blocks(tmp_path):
    obstore = pytest.importorskip("obstore")
    bs = 16384
    data = tmp_path / "data"
    data.mkdir()
    blob = _make_pack(16 * bs, seed=23)
    (data / "pack.bin").write_bytes(blob)

    remote = ObjectSource(["pack.bin"], store=obstore.store.LocalStore(str(data)), coalesce_gap=1 << 20)
    cached = CachedSource(remote, str(tmp_path / "cache"), cache_limit=32 * bs, block_size=bs, eviction="lru")
    try:
        off = np.array([100, 6 * bs + 200], np.int64)
        sz = np.array([500, 500], np.int64)
        buf, starts = cached.read_ranges(np.zeros(2, np.int64), off, sz)
        assert buf[starts[0] : starts[0] + 500].tobytes() == blob[100:600]
        assert buf[starts[1] : starts[1] + 500].tobytes() == blob[6 * bs + 200 : 6 * bs + 700]
        assert remote.stats().fetched_bytes == 2 * bs
    finally:
        cached.close()


def test_eviction_pin_never_evicts_and_reads_straddling_records_exactly(tmp_path):
    """With eviction='pin', filled blocks stay resident and misses read exact ranges without amplification."""
    bs = 65536
    rec_size = 10_000
    n_recs = 200  # 2,000,000 bytes (~1.91 MiB), many records straddle 64 KiB boundaries
    blob = _make_pack(n_recs * rec_size, seed=31)
    upstream = _CountingSource([blob], honor_gap=True, default_gap=1 << 20)
    cache_limit = 8 * bs  # ~26% of dataset
    cached = CachedSource(upstream, str(tmp_path / "cache"), cache_limit=cache_limit, block_size=bs, eviction="pin")
    try:
        rng = np.random.default_rng(0)
        # Epoch 0 fills the 8 blocks, then reads the rest through.
        for ep in range(2):
            order = rng.permutation(n_recs)
            cached.reset_stats()
            upstream.bytes_fetched = 0
            for b in range(0, n_recs, 20):
                rows = order[b : b + 20]
                off = rows * rec_size
                sz = np.full(len(rows), rec_size, np.int64)
                buf, starts = cached.read_ranges(np.zeros(len(rows), np.int64), off, sz)
                for i in range(len(rows)):
                    o = int(off[i])
                    assert buf[starts[i] : starts[i] + rec_size].tobytes() == blob[o : o + rec_size]
            if ep == 1:
                st = cached.stats()
                assert st.evictions == 0
                assert st.hit_ratio >= 0.20
                assert st.read_amplification <= 1.05
    finally:
        cached.close()


def test_eviction_auto_detects_uniform_thrash_warns_and_recovers_on_dense_access(tmp_path):
    """eviction='auto' stops read amplification under uniform random thrashing and recovers when access turns dense."""
    reset_fallbacks()
    bs = 131072  # 128 KiB blocks
    rec_size = 8_000  # 16 records per block
    n_recs = 640  # 5.12 MB (40 blocks)
    blob = _make_pack(n_recs * rec_size, seed=41)
    cache_limit = 10 * bs  # 25% of dataset (10 blocks)

    upstream = _CountingSource([blob], honor_gap=True, default_gap=1 << 20)
    cached = CachedSource(
        upstream, str(tmp_path / "cache"), cache_limit=cache_limit, block_size=bs, eviction="auto", touch_interval=0
    )
    try:
        rng = np.random.default_rng(123)
        saw_bypass = False
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            for ep in range(2):
                order = rng.permutation(n_recs)
                cached.reset_stats()
                upstream.bytes_fetched = 0
                for b in range(0, n_recs, 8):
                    rows = order[b : b + 8]
                    off = rows * rec_size
                    sz = np.full(len(rows), rec_size, np.int64)
                    buf, starts = cached.read_ranges(np.zeros(len(rows), np.int64), off, sz)
                    if cached._thrash is not None and cached._thrash.bypass:
                        saw_bypass = True
                    for i in range(len(rows)):
                        o = int(off[i])
                        assert buf[starts[i] : starts[i] + rec_size].tobytes() == blob[o : o + rec_size]
                if ep == 1:
                    st = cached.stats()
                    # Without thrash guard, 128 KiB LRU on 8 KB records pays >6x amplification; auto stays <= 1.5x.
                    assert st.read_amplification <= 1.50
                    assert upstream.bytes_fetched <= int(len(blob) * 1.50)

        perf_warnings = [w for w in caught if issubclass(w.category, PerformanceWarning)]
        assert any("eviction thrashing" in str(w.message) for w in perf_warnings)
        assert saw_bypass is True

        # Switch to dense full-block reads of uncached blocks -> guard must recover and re-enable caching.
        dense_off = np.array([35 * bs, 36 * bs, 37 * bs], np.int64)
        dense_sz = np.full(3, bs, np.int64)
        cached.read_ranges(np.zeros(3, np.int64), dense_off, dense_sz)
        assert cached._thrash is not None and cached._thrash.bypass is False
        # Re-reading those blocks must now hit local cache!
        cached.reset_stats()
        cached.read_ranges(np.zeros(3, np.int64), dense_off, dense_sz)
        assert cached.stats().hits == 3
    finally:
        cached.close()


def test_default_shard_bytes_and_windowed_cache_fit_warning(tmp_path):
    reset_fallbacks()
    dataset_bytes = 32 << 20  # 32 MiB
    cache_limit = 8 << 20  # 8 MiB (25%)
    blob = b"\x00" * 4096
    upstream = _CountingSource([blob])
    cached = CachedSource(upstream, str(tmp_path / "cache"), cache_limit=cache_limit)
    try:
        # Auto block size for 8 MiB cache: 64 KiB (128 blocks in cache).
        assert cached.block_size == 65536
        sbytes = default_shard_bytes(cached, window=DEFAULT_WINDOW)
        assert sbytes % cached.block_size == 0
        # Active working set for default 8 streams * window 4 = 32 shards fits in half the cache (4 MiB).
        assert 32 * sbytes <= cache_limit // 2

        n = 512
        offsets = np.arange(n, dtype=np.int64) * (dataset_bytes // n)
        records = Records(
            files=["pack.bin"],
            fid=np.zeros(n, np.int32),
            pos=offsets,
            meta={},
            ragged=np.empty(0, np.int64),
            ragged_off=np.zeros(n + 1, np.int64),
            static={},
        )
        # Default shard_bytes fits -> no warning.
        good_layout = layout_from_records(records, np.arange(n), sbytes)
        assert window_working_set_bytes(good_layout, sbytes) <= cache_limit
        assert check_windowed_cache_fit(cached, good_layout, sbytes, dataset_bytes=dataset_bytes, warn=True) is None

        # Oversized shard_bytes (1 MiB -> 32 MiB working set > 8 MiB cache) -> emits PerformanceWarning.
        big_shard = 1 << 20
        bad_layout = layout_from_records(records, np.arange(n), big_shard)
        with pytest.warns(PerformanceWarning, match="exceeds the node cache"):
            msg = check_windowed_cache_fit(cached, bad_layout, big_shard, dataset_bytes=dataset_bytes, warn=True)
        assert msg is not None and "exceeds the node cache" in msg

        # When dataset itself fits in cache, no warning even with large shard_bytes.
        assert (
            check_windowed_cache_fit(cached, bad_layout, big_shard, dataset_bytes=cache_limit // 2, warn=True) is None
        )
    finally:
        cached.close()


def test_windowed_bounded_cache_achieves_low_amp_and_high_locality(tmp_path):
    """End-to-end bounded-cache (25%) check: windowed + auto defaults keep read amplification low with few requests."""
    n = 2048
    rec_size = 8_192  # 16 MiB total; 25% cache = 4 MiB -> 32 KiB blocks (4 records/block)
    dataset_bytes = n * rec_size
    cache_limit = dataset_bytes // 4  # 25% cache
    blob = _make_pack(dataset_bytes, seed=53)
    offsets = np.arange(n, dtype=np.int64) * rec_size
    sizes = np.full(n, rec_size, np.int64)
    fids = np.zeros(n, np.int32)
    records = Records(
        files=["pack.bin"],
        fid=fids,
        pos=offsets,
        meta={},
        ragged=np.empty(0, np.int64),
        ragged_off=np.zeros(n + 1, np.int64),
        static={},
    )
    index = SamplingIndex(np.arange(n, dtype=np.int64))

    upstream = _CountingSource([blob], honor_gap=True, default_gap=1 << 20)
    cached = CachedSource(upstream, str(tmp_path / "cache"), cache_limit=cache_limit)
    try:
        sbytes = default_shard_bytes(cached, window=DEFAULT_WINDOW)
        layout = layout_from_records(records, index.record, sbytes)
        for ep in range(2):
            sampler = coerce_sampler(
                None,
                num_samples=n,
                shuffle="auto",
                seed=0,
                epoch=ep,
                shards=layout,
                source=cached,
                dataset_bytes=dataset_bytes,
            )
            assert sampler.order == "windowed"
            cached.reset_stats()
            upstream.bytes_fetched = 0
            upstream.calls.clear()
            for b in range(sampler.num_batches(n, 32)):
                rows = sampler.batch_rows(n, 32, b)
                buf, starts = cached.read_ranges(fids[rows], offsets[rows], sizes[rows])
                for i, r in enumerate(rows.tolist()):
                    o = int(offsets[r])
                    assert buf[starts[i] : starts[i] + rec_size].tobytes() == blob[o : o + rec_size]
        st = cached.stats()
        assert st.hit_ratio >= 0.40
        assert st.read_amplification <= 1.35
        assert len(upstream.calls) < n // 2
    finally:
        cached.close()


def test_decode_loader_explain_reports_bounded_cache_diagnostics(tmp_path):
    """DecodeLoader.explain() surfaces source, stats, cache ratio, and thrashing/window warnings."""
    dataset_bytes = 32 << 20
    cache_limit = 8 << 20
    blob = b"\x00" * dataset_bytes
    upstream = _CountingSource([blob])
    cached = CachedSource(upstream, str(tmp_path / "cache"), cache_limit=cache_limit, eviction="lru")

    class _DummyStorage:
        layout = "packed-images"

        def __init__(self, session):
            self._session = session

        def decode_session(self, dataset, **kw):
            return self._session

    class _DummyDataset:
        def __init__(self, session):
            self.storage = _DummyStorage(session)

    n = 128
    records = Records(
        files=["pack.bin"],
        fid=np.zeros(n, np.int32),
        pos=np.arange(n, dtype=np.int64) * (dataset_bytes // n),
        meta={},
        ragged=np.empty(0, np.int64),
        ragged_off=np.zeros(n + 1, np.int64),
        static={},
    )
    index = SamplingIndex(np.arange(n, dtype=np.int64))
    try:
        # Case 1: uniform + bounded LRU -> warning in explain()
        sess_uniform = DecodeSession(
            codec=object(),
            records=records,
            index=index,
            source=cached,
            sampler=EpochSampler(n, shuffle="uniform"),
            column="image",
        )
        # Perform one small read so stats include read amplification.
        cached.read_ranges(np.array([0]), np.array([0]), np.array([4096]))
        text_uniform = DecodeLoader(_DummyDataset(sess_uniform), batch_size=16).explain()
        assert "bounded (25% of dataset" in text_uniform
        assert "uniform random order on a bounded LRU block cache thrashes" in text_uniform
        assert "amp=" in text_uniform

        # Case 2: windowed with oversized shard_bytes -> window warning in explain()
        big_shard = 1 << 20
        bad_layout = layout_from_records(records, index.record, big_shard)
        sess_window = DecodeSession(
            codec=object(),
            records=records,
            index=index,
            source=cached,
            sampler=EpochSampler(n, shuffle="windowed", shards=bad_layout),
            column="image",
            shard_bytes=big_shard,
        )
        text_window = DecodeLoader(_DummyDataset(sess_window), batch_size=16).explain()
        assert "exceeds the node cache" in text_window
    finally:
        cached.close()


def test_image_session_cache_knobs_validation(tmp_path):
    """image_session validates explicit cache_limit / block_size / cache_eviction against cache_dir and cache_options."""
    from stable_datasets.storage.packed import image_session

    class _FakeDataset:
        _indices = None
        features = {}

    # Mock packed_records to avoid needing full JPEG pack on disk; test only the cache knob wiring.
    import stable_datasets.storage.packed as packed_mod

    blob = tmp_path / "pack.bin"
    blob.write_bytes(b"\x00" * 65536)
    fake_records = Records(
        files=[str(blob)],
        fid=np.zeros(4, np.int32),
        pos=np.arange(4, dtype=np.int64) * 16384,
        meta={},
        ragged=np.empty(0, np.int64),
        ragged_off=np.zeros(5, np.int64),
        static={},
    )
    orig = packed_mod.packed_records
    packed_mod.packed_records = lambda ds, col: fake_records
    try:
        with pytest.raises(TypeError, match="need cache_dir"):
            image_session(_FakeDataset(), "image", block_size="16KiB")
        with pytest.raises(TypeError, match="not both"):
            image_session(
                _FakeDataset(),
                "image",
                cache_dir=str(tmp_path / "c1"),
                block_size="16KiB",
                cache_options={"block_size": 8192},
            )
        sess = image_session(
            _FakeDataset(),
            "image",
            cache_dir=str(tmp_path / "c2"),
            cache_limit="1MiB",
            block_size="16KiB",
            cache_eviction="pin",
            shuffle="windowed",
        )
        assert isinstance(sess.source, CachedSource)
        assert sess.source.cache_limit == 1 << 20
        assert sess.source.block_size == 16384
        assert sess.source.eviction == "pin"
        assert sess.shard_bytes is not None and sess.shard_bytes % 16384 == 0
        sess.source.close()
    finally:
        packed_mod.packed_records = orig
