Node-local cache and locality-aware shuffling
=============================================

A remote dataset read straight from the bucket pays the network on every epoch, and a dataset on a shared file system
pays the file server. ``CachedSource`` puts a **node-local block cache** between the loader and any byte source
(``ObjectSource``, ``LocalSource`` on NFS, ...): the first epoch fetches each block once, every later read is a ``pread``
from NVMe or ``/dev/shm``. When the dataset is bigger than the cache, the epoch **order** decides whether that cache helps
or thrashes, so the sampler has a locality-aware order, ``shuffle="windowed"``, that keeps each node to its share.

.. code-block:: python

    from stable_datasets.storage.packed import pack_loader

    loader = pack_loader(
        ds, "image", 256, transforms=tf, seed=0,
        remote="s3://my-bucket/imagenet/train",
        cache_dir="/local-nvme/sds-cache",                  # or /dev/shm/sds-cache
        cache_options={"cache_limit": "500GB"},
        shuffle="auto",                                     # uniform if the pack fits the cache, else windowed
    )
    print(loader.explain(analyze=True))                     # cache (...) and upstream (...) lines

``examples/cached.py`` runs all of this offline against an obstore ``LocalStore`` standing in for the bucket.

``CachedSource``
----------------

.. code-block:: python

    from stable_datasets.storage.sources import CachedSource, ObjectSource

    source = CachedSource(
        ObjectSource(files, "s3://my-bucket/demo"),
        "/local-nvme/sds-cache",
        cache_limit="500GB",          # bytes the cached blocks may take; least recently used blocks are evicted
        block_size=8 << 20,           # 4 to 16 MiB recommended (at least 4 KiB): the unit of fetching, caching, eviction
    )

It is a ``ByteSource`` like any other (``read_ranges``, ``read_into``, ``prefetch``, ``stats``, pickling), so everything
above it, the planner, decoders and ``PlanLoader``, is unchanged and produces **bitwise-identical** batches. A read is
split at block boundaries; blocks not yet local are fetched whole in one upstream call (the upstream coalesces and
parallelises it), written next to their final name and renamed into place, then served by ``pread``. ``PlanLoader``'s
seeded prefetch schedules the blocks of the next batches in background threads, so the fetch of batch ``k + 2`` overlaps
the step on batch ``k``.

Two modes pick the unit:

.. list-table::
   :header-rows: 1
   :widths: 14 43 43

   * - ``mode``
     - Unit
     - Use it for
   * - ``"block"`` (default)
     - Fixed-size blocks keyed by ``(file, block index)``; a read touches only the blocks it needs
     - Packs, fragments and tiles read in parts (partial JPEG reads, volume chunks): the cache holds what is read, which
       is often much less than the files
   * - ``"fragment"``
     - Whole files, copied in the background while the first reads are served from the upstream (or, with
       ``warm_blocking=True``, after the copy). ``warm()`` copies files ahead of training
     - Warming 50 GB to 1 TB progressively when every byte of every file will be read anyway; a file bigger than
       ``cache_limit`` is never copied

State lives on disk
~~~~~~~~~~~~~~~~~~~

Every block is in one of three states, recorded in the file system and nowhere else (**no ``/dev/shm`` segments, no daemon,
no coordinator**), so any number of processes on a node share one ``cache_dir``:

- ``REMOTE``: no ``<block>.blk`` file.
- ``FILLING``: a ``<block>.filling`` file whose ``flock`` is held by the process downloading it. The kernel drops the lock
  when that process dies, so a killed downloader never blocks anyone.
- ``LOCAL``: ``<block>.blk``, written under a temporary name and renamed, so it is either absent or complete.

A process that wants a ``FILLING`` block waits for it (nothing held meanwhile), then reads it, or takes the download over
if the downloader died or gave up (``wait_timeout``). A block is therefore fetched **once per node** however many ranks,
workers and threads want it. Downloads run outside every lock; the only lock held across more than a ``stat`` is a
short critical section that renames a finished block into place and evicts to make room, and no code path holds one
block's claim while waiting for another.

**Eviction** removes the least recently used blocks (modification time, refreshed on reads at most every
``touch_interval`` seconds) to stay within ``cache_limit``. Blocks being downloaded add at most one block per downloading
thread. **Crash safety**: the first process to find no other user rebuilds the usage count from the files on disk and
deletes what a killed process left behind (``*.tmp``, unlocked ``*.filling``, blocks of the wrong length), so a
``SIGKILL`` mid-download costs one block, not the cache; ``rebuild()`` does the same on demand and is safe while other
processes use the cache.

Local data is never evicted
~~~~~~~~~~~~~~~~~~~~~~~~~~~

A cache deletes files, so it must never be able to delete a copy that exists nowhere else. ``CachedSource`` refuses (with a
``ValueError``, before writing anything) a ``cache_dir`` that is, or contains, the directory of any local dataset file it
reads or the directory of an obstore ``LocalStore`` it caches, and a non-empty directory it did not create. It only ever
counts or removes ``*.blk`` files inside the hash-named subdirectories it made, each marked by its own ``meta.json``;
anything else in ``cache_dir`` is left alone.

Metrics
~~~~~~~

``source.stats()`` is a ``CacheStats`` (``stats_after - stats_before`` is what happened between two points):

.. code-block:: text

    cache (4 batch(es)): hits=133 misses=0 (hit ratio 100.0%), requested=0.37 MB, from cache=0.37 MB, upstream=0.00 MB, evictions=0; on disk 0.37 MB of 1,073.74 MB
    upstream (4 batch(es)): requests=0 (0/s), useful=0.00 MB, fetched=0.00 MB, wasted=0.0%

``PlanLoader.explain(analyze=True)`` prints both lines: the cache's hits, misses, hit ratio, bytes served from the cache
and fetched from upstream, and evictions, and the upstream's own request statistics (``SourceStats`` of an
``ObjectSource``).

Shuffling: ``shuffle=``
-----------------------

A uniform shuffle is the best statistically and the worst access pattern for data bigger than the cache: every rank
draws from the whole dataset each epoch, so every node touches every block, and a cache of ``1 / nodes`` of the dataset
evicts a block before it is read again. ``EpochSampler`` (and ``ds.loader``, ``pack_loader`` and the other loaders, through
``shuffle=``) has one ordering argument:

.. list-table::
   :header-rows: 1
   :widths: 16 84

   * - ``shuffle``
     - Order
   * - ``False``
     - Sequential (``0 .. n - 1``), unchanged
   * - ``True``
     - Strictly uniform. Warns once (``PerformanceWarning``, shown in ``explain()``) when that would thrash: a remote
       dataset bigger than ``cache_limit``, or a dataset on a shared file system (NFS, Lustre, ...) read by several nodes
       whose memory is smaller than it
   * - ``"uniform"``
     - The same uniform order, silent: you chose it
   * - ``"windowed"``
     - Locality-aware: each node reads about ``1 / nodes`` of the shards, the same ones every epoch, a few at a time
   * - ``"auto"``
     - ``"uniform"`` when the dataset fits the cache (or the size is unknown), else ``"windowed"``

Windowed order
~~~~~~~~~~~~~~

The order follows MosaicML Streaming's ``py1e`` with canonical nodes, restated as one array so elastic resume stays exact:

1. Shards (Lance fragments, or byte ranges of a pack, ``shuffle_options={"shard_bytes": ...}``) are dealt once per run
   (from ``seed`` only) into ``num_streams`` contiguous *streams* of equal sample count. A stream always covers the same
   shards, so a node's cache stays warm across epochs.
2. Each epoch every stream visits its shards in a new random order, and the samples of ``window`` consecutive shards are
   shuffled together, so a stream has at most ``window`` shards in flight (``shuffle_options={"window": 4}``).
3. Position ``p`` of the epoch order is the ``p // num_streams``-th sample of stream ``p % num_streams``.

Ranks take positions ``cursor + slot, cursor + slot + world_size, ...`` of the order, where ``slot`` is the rank
transposed to be node-major (``rank_slot``): the ranks of node ``j`` of ``N`` take slots congruent to ``j`` modulo ``N``,
hence the same ``num_streams / N`` streams, hence about ``1 / N`` of the shards. The node of a rank comes from
``LOCAL_WORLD_SIZE`` (torchrun) or ``SLURM_NTASKS_PER_NODE``, or ``shuffle_options={"ranks_per_node": ...}``. The default
``num_streams`` is the largest power of two up to 8 that the number of shards allows, so 1, 2, 4 and 8 nodes divide it; pass
a multiple of your node count for others. Locality needs the node count to divide ``num_streams`` (or the reverse); the
order is a valid permutation, and resumes exactly, for any values.

Elastic resume
~~~~~~~~~~~~~~

``state_dict()["samples_consumed"]`` is still a **global cursor into one order**, and the order is a function of
``(seed, epoch, shards, num_streams, window)`` alone, never of the world size. After a stop on ``W`` ranks, the first
``cursor`` positions were consumed by all ranks together (the slots partition them), and a restart on any ``W'`` ranks
deals ``order[cursor:]`` to the new slots: every sample is read exactly once, whether you go from 2 to 4 ranks, 4 to 2, or
change nodes. A same-world resume continues each rank's own sequence. The state records the order's identity
(``"order"``); loading it into a loader with another order, shard layout, ``num_streams`` or ``window`` raises instead of
silently reading a different permutation.

A changed ``shard_bytes``, fragment count, ``num_streams`` or ``window`` is a different order: keep them fixed for a run,
as you keep ``seed``.

The order as a function
~~~~~~~~~~~~~~~~~~~~~~~

The ordering is a pure helper, so other readers (raw ``.tar`` / Parquet shard streaming, once their per-shard sample counts
are known from the footers) get the same locality and the same resume property:

.. code-block:: python

    from stable_datasets.loading import windowed_epoch_order

    order = windowed_epoch_order(shard_sizes, seed=0, epoch=3, num_streams=8, window=4)   # a permutation of range(sum(sizes))
    # items of shard s are the ids cumsum(sizes)[s] ... cumsum(sizes)[s + 1] - 1

When it helps
-------------

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Situation
     - Use
   * - Dataset fits the node cache (or RAM)
     - ``shuffle=True`` or ``"uniform"``: nothing to protect, the best shuffle
   * - Dataset bigger than ``cache_limit`` on several nodes
     - ``shuffle="windowed"`` (or ``"auto"``), ``cache_limit`` about ``1.3 / nodes`` of the dataset or more
   * - Dataset bigger than the cache and you want a uniform order anyway
     - ``shuffle="uniform"``: every epoch re-reads most of the dataset; the warning is silenced because you asked
   * - One node, dataset bigger than its cache
     - Windowed bounds the working set to a few shards at a time; a uniform order re-reads each epoch

Windowed shuffles within ``window`` shards of a stream rather than across the whole dataset; with shards that are
themselves ordered (by class, by time) a larger ``window`` or more shards per stream keeps more mixing.

Fork and processes
------------------

``CachedSource`` pickles as its upstream and options and reopens the same directory in ``spawn``-ed workers; the live
state is the directory, so workers and ranks share blocks. A forked child gets fresh threads and counters. Use ``spawn`` or
``forkserver`` workers with an ``ObjectSource`` upstream (see :doc:`remote`).
