"""Request and byte counters of a remote ``ByteSource``: what a batch cost on the network.

    before = source.stats()
    ...read a batch...
    print(source.stats() - before)      # requests, bytes asked for vs fetched, wasted-byte ratio, requests/s

A decode that calls ``stats()`` can print this difference for any source that has the method
(``ObjectSource``; ``CachedSource`` returns a :class:`CacheStats`, which carries its upstream's ``SourceStats``).
"""

from __future__ import annotations

from dataclasses import dataclass, fields


def _mb(n: float) -> str:
    return f"{n / 1e6:,.2f} MB"


@dataclass(frozen=True)
class SourceStats:
    """Counters since the source was made (or ``reset_stats()``); ``a - b`` is what happened between two snapshots.

    ``requests``: successful range GETs. ``retries``: attempts repeated after a transient error. ``useful_bytes``: bytes
    the callers asked for (overlaps counted once). ``fetched_bytes``: bytes received, including the gaps merged between
    ranges and prefetched reads nobody has used. ``io_seconds``: time with at least one request in flight (so
    overlapping requests count once). ``prefetch_hits``: reads served by an earlier ``prefetch()``.
    """

    requests: int = 0
    retries: int = 0
    useful_bytes: int = 0
    fetched_bytes: int = 0
    io_seconds: float = 0.0
    prefetch_requests: int = 0
    prefetch_hits: int = 0

    @property
    def wasted_bytes(self) -> int:
        return max(self.fetched_bytes - self.useful_bytes, 0)

    @property
    def wasted_ratio(self) -> float:
        """Fraction of the fetched bytes nobody asked for (0 when nothing was fetched)."""
        return self.wasted_bytes / self.fetched_bytes if self.fetched_bytes > 0 else 0.0

    @property
    def requests_per_sec(self) -> float:
        """Requests per second of time with a request in flight (the rate the store sustained)."""
        return self.requests / self.io_seconds if self.io_seconds > 0 else 0.0

    @property
    def mb_per_sec(self) -> float:
        return self.fetched_bytes / 1e6 / self.io_seconds if self.io_seconds > 0 else 0.0

    def __sub__(self, other: SourceStats) -> SourceStats:
        return SourceStats(**{f.name: getattr(self, f.name) - getattr(other, f.name) for f in fields(self)})

    def __str__(self) -> str:
        text = (
            f"requests={self.requests} ({self.requests_per_sec:,.0f}/s), useful={_mb(self.useful_bytes)}, "
            f"fetched={_mb(self.fetched_bytes)}, wasted={self.wasted_ratio * 100:.1f}%"
        )
        if self.retries:
            text += f", retries={self.retries}"
        if self.prefetch_requests or self.prefetch_hits:
            text += f", prefetch_hits={self.prefetch_hits}"
        return text


@dataclass(frozen=True)
class CacheStats:
    """What a ``CachedSource`` did in this process since it was made (or ``reset_stats()``); ``a - b`` is the difference
    of two snapshots.

    ``hits``: blocks (or fragments) already on local disk when a read wanted them; ``misses``: the others, of which
    ``coalesced`` were fetched by another thread or process while this one waited (one upstream fetch served both) and
    ``fills`` this process fetched. ``requested_bytes``: bytes the callers asked for; ``cached_bytes``: of those, bytes
    read from blocks that were already local; ``upstream_bytes``: bytes fetched from the upstream (whole blocks, so more
    than was asked for on a cold read). ``evictions`` / ``evicted_bytes``: blocks this process removed to stay in budget.
    ``passthrough_bytes``: bytes read straight from the upstream without caching (fragment mode before a fragment is
    warm, a block larger than the budget). ``resident_bytes`` / ``cache_limit`` are the cache's size on disk (node-wide) and
    budget when the snapshot was taken (not differenced). ``upstream``: the upstream's own ``SourceStats``, if it keeps them.
    """

    hits: int = 0
    misses: int = 0
    coalesced: int = 0
    fills: int = 0
    requested_bytes: int = 0
    cached_bytes: int = 0
    upstream_bytes: int = 0
    passthrough_bytes: int = 0
    evictions: int = 0
    evicted_bytes: int = 0
    fill_seconds: float = 0.0
    prefetch_blocks: int = 0
    resident_bytes: int = 0
    cache_limit: int = 0
    upstream: SourceStats | None = None

    _GAUGES = ("resident_bytes", "cache_limit")

    @property
    def lookups(self) -> int:
        return self.hits + self.misses

    @property
    def hit_ratio(self) -> float:
        """Fraction of block lookups served from local disk (0 when nothing was read)."""
        return self.hits / self.lookups if self.lookups else 0.0

    @property
    def read_amplification(self) -> float:
        """Upstream bytes fetched per requested byte (0 when nothing was requested; <= 1.0 means no amplification)."""
        return self.upstream_bytes / self.requested_bytes if self.requested_bytes > 0 else 0.0

    def __sub__(self, other: CacheStats) -> CacheStats:
        values = {}
        for f in fields(self):
            a, b = getattr(self, f.name), getattr(other, f.name)
            if f.name in self._GAUGES:
                values[f.name] = a
            elif f.name == "upstream":
                values[f.name] = a - b if a is not None and b is not None else a
            else:
                values[f.name] = a - b
        return CacheStats(**values)

    def __str__(self) -> str:
        text = (
            f"hits={self.hits} misses={self.misses} (hit ratio {self.hit_ratio * 100:.1f}%), "
            f"requested={_mb(self.requested_bytes)}, from cache={_mb(self.cached_bytes)}, "
            f"upstream={_mb(self.upstream_bytes)}, evictions={self.evictions}"
        )
        if self.requested_bytes > 0:
            text += f", amp={self.read_amplification:.2f}x"
        if self.coalesced:
            text += f", coalesced={self.coalesced}"
        if self.passthrough_bytes:
            text += f", uncached={_mb(self.passthrough_bytes)}"
        if self.cache_limit:
            text += f"; on disk {_mb(self.resident_bytes)} of {_mb(self.cache_limit)}"
        return text
