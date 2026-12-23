Node-local block cache
======================

``CachedSource`` wraps any :class:`~stable_datasets.storage.sources.ByteSource` with a shared LRU block cache on disk.
By default, ``block_size`` scales automatically as a power of two up to 4 MiB so at least 128 blocks fit within
``cache_limit``, and ``eviction="auto"`` switches misses to exact range read-through if eviction thrashing causes read
amplification (explicit ``block_size`` and ``eviction="lru" | "pin"`` override the defaults). Every decode plan that
reads through ``open_source`` can wrap the source:

.. code-block:: python

    from stable_datasets.storage.sources import CachedSource, open_source

    remote = open_source(files, storage_options=opts)
    cached = CachedSource(remote, "/nvme/sds-cache", cache_limit="500GB")

When ``cache_limit`` is smaller than the dataset, pair ``CachedSource`` with ``shuffle="windowed"`` (or ``"auto"``):
``image_session`` / ``ds.decode_loader(..., cache_dir=..., cache_limit=..., block_size=...)`` aligns virtual shard sizes
to fit the active window inside the cache. Cache stats (including ``hit_ratio`` and ``read_amplification``) appear on
``CacheStats`` via ``source.stats()``, and ``loader.explain()`` diagnoses cache-fit and thrashing configurations.