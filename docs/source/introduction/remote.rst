Remote object stores
====================

A dataset does not have to sit on the training node. ``ObjectSource`` is a byte source that reads the same packs,
fragments and tiles with **range GETs** from S3, GCS, Azure or any HTTP server, through
`obstore <https://developmentseed.org/obstore/>`_. The planner already knows which bytes of which file a batch needs
(``RecordIndex`` offsets, restart-JPEG MCU spans, volume chunks), so a remote read fetches exactly those bytes, not the
object. Nothing above the byte source changes: the loader, transforms and decoders produce **bitwise-identical** batches
to ``LocalSource`` (including partial, selective-MCU reads).

.. code-block:: bash

    pip install 'stable-datasets[remote]'        # obstore

``LocalSource`` stays the source for local paths; a dataset on disk never touches obstore.

Reading
-------

Stage a packed dataset once, then train from the bucket:

.. code-block:: python

    from stable_datasets.storage.packed import pack_loader, stage_pack

    stage_pack(ds, "image", "s3://my-bucket/imagenet/train")          # pack + index, meta.json last
    loader = pack_loader(
        ds, "image", 256, transforms=tf, shuffle=True, seed=0,
        remote="s3://my-bucket/imagenet/train",                       # also gs://, az://, http(s)://
        source_options={"coalesce_gap": 1 << 20, "max_concurrency": 64},
    )
    print(loader.explain(analyze=True))

``stage_pack`` uploads the store's Lance data files (the restart-coded JPEG bytes) and the ``RecordIndex`` that addresses them; ``pack_loader(remote=...)``
downloads the (small) index once per node and reads the images' bytes with ranges. Credentials come from the usual
environment variables or ``storage_options={"aws_region": ..., ...}`` (obstore's config keys); ``client_options``,
``retry_config`` and ``credential_provider`` are passed through. Any obstore store works too, in place of a URL:

.. code-block:: python

    from obstore.store import S3Store
    from stable_datasets.storage.sources import ObjectSource

    source = ObjectSource(index.files, store=S3Store("my-bucket", region="us-east-1"))

``open_source(files, store=..., storage_options=...)`` picks the source: ``ObjectSource`` for ``s3://``, ``gs://``,
``az://``, ``http(s)://`` URIs or a ``store``, ``LocalSource`` otherwise (``file://`` URIs are local paths).

Requests: coalescing, concurrency, retries
------------------------------------------

One round trip costs far more than a few wasted KiB, so reads are coalesced before they leave the process:

.. list-table::
   :header-rows: 1
   :widths: 24 76

   * - Knob
     - Meaning
   * - ``coalesce_gap`` (1 MiB)
     - Ranges closer than this share a request; the gap bytes are fetched and discarded. ``0`` merges only ranges that
       touch or overlap, so a selective MCU read fetches no extra byte
   * - ``max_merged_size`` (16 MiB)
     - A bridged gap never grows a request past this; a single read above it is split into equal parallel requests
   * - ``max_concurrency`` (32)
     - Requests in flight in this process (a semaphore)
   * - ``retries`` (4), ``backoff`` (0.1 s), ``backoff_max`` (5 s)
     - Transient failures (timeouts, connection resets, 5xx, throttling) are retried with exponential backoff;
       permanent ones (404, 403, a read past the end) are raised at once. ``retry_if`` replaces the test
   * - ``timeout`` (60 s)
     - Per request attempt

obstore also retries inside its HTTP client (``retry_config``); ``retries`` covers what gets through that and the
short-read check. A read that fails cancels its sibling requests before it raises.

Seeded prefetch
---------------

A batch is a pure function of ``(seed, epoch, batch index, cursor)``. While a worker builds batch ``b``, it has already
planned ``b + 1 ... b + prefetch_batches`` (the batches it will build next, ``b + num_workers`` ... with several
workers) and handed their reads to the source, which fetches them in the background:

.. code-block:: python

    ObjectSource(files, store=store, prefetch_batches=2, prefetch_bytes=256 << 20)    # 0 turns it off

The prefetched requests are exactly those the batch will issue, so none is wasted and the plan is not recomputed.
``prefetch_bytes`` bounds what sits fetched but unread. Network latency then hides behind the training step instead of
adding to it.

Metrics
-------

``source.stats()`` returns a ``SourceStats`` (``requests``, ``useful_bytes``, ``fetched_bytes``, ``wasted_ratio``,
``requests_per_sec``, ``retries``, ``prefetch_hits``); ``source.reset_stats()`` zeroes it. ``explain(analyze=True)`` reads
a batch and reports the difference:

.. code-block:: text

      source: ObjectSource(1 object(s) in s3://my-bucket/imagenet/train; coalesce_gap=1.0 MiB, max_merged_size=16.0 MiB, ...)
      remote (1 batch(es)): requests=31 (96.4/s), useful=5.2 MB, fetched=6.0 MB, wasted=13.3%

``wasted`` is ``1 - useful / fetched``: raise ``coalesce_gap`` to trade it for fewer requests, lower it to fetch fewer
bytes. Counters are per process; DataLoader workers each keep their own.

Staging to a bucket
-------------------

``stage_files`` and ``stage_tree`` upload to any obstore destination: parts in parallel (multipart above ``chunk_size``),
retried, sizes verified with a ``HEAD``, and the **commit files last** (``_versions/``, ``meta.json``, ``_metadata.json``,
``_SUCCESS``), so a reader that finds a dataset finds all of it.

.. code-block:: python

    from stable_datasets.storage.sources import stage_tree

    print(stage_tree("/data/lance/train.lance", "gs://my-bucket/train.lance"))    # staged 412 object(s), 8120.0 MB to gs://... (183 MB/s)

``RecordIndex.upload(dest)`` / ``RecordIndex.open_remote(dest)`` stage and fetch an index the same way.

Processes: use ``spawn``
------------------------

``ObjectSource`` pickles as its files, URI and options and reconnects in the child (an obstore store *instance* pickles
if obstore can pickle it; ``MemoryStore`` cannot, so use it only in one process). It owns one asyncio loop per process on
a daemon thread, started on first use, and restarts it after ``close()``.

obstore's async runtime does not survive ``fork()``. A process **forked after its parent used obstore** raises an error
that says so (instead of hanging); fork before the first read, or start workers with the ``spawn`` or ``forkserver``
context. PyTorch's ``DataLoader`` workers should use ``multiprocessing_context="spawn"`` with remote sources.

Without obstore
---------------

``http(s)://`` URLs still work without obstore, one request per read on a ``requests`` thread pool, and warn once with
the install hint (see :doc:`fallbacks`). ``s3://``, ``gs://`` and ``az://`` raise an ``ImportError`` that names
``pip install 'stable-datasets[remote]'``.

Raw shards
----------

Data that is already sharded as WebDataset ``.tar`` or HuggingFace Parquet needs no ``stage_pack``: ``stream_shards``
reads those shards from the bucket with ranged requests and no index (:doc:`shards`).

Example
-------

``examples/remote.py`` runs the whole path offline against an obstore ``LocalStore`` standing in for a bucket.

Caching
-------

Every epoch of a remote dataset re-pays the network unless a cache sits in front of it. ``CachedSource`` is a node-local
block cache over any byte source (NVMe or ``/dev/shm``, shared by every process of the node, bounded by ``cache_limit``),
and ``shuffle="windowed"`` keeps each node's share of a bigger-than-cache dataset warm across epochs: see :doc:`cache`.
