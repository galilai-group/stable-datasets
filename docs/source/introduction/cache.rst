Node-local block cache
======================

``CachedSource`` wraps any :class:`~stable_datasets.storage.sources.ByteSource` with a shared LRU block cache on disk
(8 MiB blocks by default). Every decode plan that reads through ``open_source`` can wrap the source:

.. code-block:: python

    from stable_datasets.storage.sources import CachedSource, open_source

    remote = open_source(files, storage_options=opts)
    cached = CachedSource(remote, "/nvme/sds-cache", cache_limit="500GB")

``DecodeLoader`` and manual ``fetch`` calls benefit the same way: fewer round trips to NFS or object storage. Cache stats
appear on ``SourceStats`` / ``CacheStats`` when a source exposes ``stats()``.