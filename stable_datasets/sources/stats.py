"""Request and byte counters of a remote ``ByteSource``: what a batch cost on the network.

    before = source.stats()
    ...read a batch...
    print(source.stats() - before)      # requests, bytes asked for vs fetched, wasted-byte ratio, requests/s

``PlanLoader.explain(analyze=True)`` prints this difference for any source that has a ``stats()`` method
(``ObjectSource`` today, the block cache of M4.3 next).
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
