Scaling to many ranks and workers
=================================

A node that runs 8 ranks with 8 DataLoader workers each is 64 reader processes sharing one ``/dev/shm``, one file
descriptor limit per process and one copy of every index. Three guards keep that flat; each has a test at 8 ranks x 8
workers (``stable_datasets/tests/test_scaling_guards.py``, CPU only).

``/dev/shm`` headroom
---------------------

Workers hand batches to the training process through ``/dev/shm``. At most ``local_ranks * workers * prefetch`` batches
are in flight, so a node needs

.. code-block:: text

    peak = local_ranks * num_workers * prefetch_factor * batch_bytes        # batch_bytes: measured on one real batch

When ``workers > 0``, ``PlanLoader`` measures one batch in the main process before it starts its workers, compares that
peak with the free space of ``/dev/shm`` (``os.statvfs``) and, above 80 % of it, emits one ``ShmHeadroomWarning`` (a
``UserWarning``) with the numbers and what to change: ``workers`` or ``prefetch`` (``ds.loader(..., workers=, prefetch=)``)
or the size of ``/dev/shm`` (``docker run --shm-size=...``, a larger tmpfs mount). A full ``/dev/shm`` otherwise kills a
worker with ``SIGBUS`` mid-epoch. The warning is printed once per configuration and process, and only by local rank 0.

``local_ranks`` is ``LOCAL_WORLD_SIZE`` (``torchrun``), else Slurm's ``SLURM_NTASKS_PER_NODE``, else 1. Read the estimate
without iterating:

.. code-block:: python

    loader = ds.loader(256, workers=8, prefetch=2)
    print(loader.shm_estimate())    # 8 rank(s) x 8 worker(s) x prefetch 2 x 154 MB batches = 19.7 GB peak in /dev/shm, ...
    print(loader.explain())         # includes a "shared memory:" line (and what to change when it is tight)

Silence it by filtering ``stable_datasets.loading.ShmHeadroomWarning``, or by sizing ``/dev/shm`` for the estimate.

Open file descriptors
---------------------

``LocalSource`` (the byte source behind packed, tiled, volume and video stores) keeps at most ``max_open_files`` descriptors
open **per process**, closing the least recently used ones to open others. The default is a quarter of the soft
``RLIMIT_NOFILE`` within [8, 256], so a store of thousands of fragments or packs read by 64 processes never exhausts the
limit. A single read spanning more files than the cap is served in groups of at most the cap.

.. code-block:: python

    from stable_datasets.storage.sources import LocalSource

    source = LocalSource(files, max_open_files=64)    # default: min(256, RLIMIT_NOFILE // 4)

A ``RecordIndex`` holds one more descriptor per mapped column for its lifetime (Python's ``mmap`` keeps a duplicate), a
small constant per index.

Shared index memory
-------------------

A ``RecordIndex`` maps its files read-only and ``MAP_SHARED``, so N workers cost one copy of the index in physical memory:
``Pss`` in ``/proc/<pid>/smaps_rollup`` is about ``Rss / N``. A ``RecordIndex`` and the ``Records`` built from it pickle as
the index directory, so spawned workers map the same pages instead of unpickling a private copy of every column.

Where the index lives (``$SDS_INDEX_DIR``, else ``/dev/shm`` if it takes at most half of the free shared memory, else
local disk) is described in ``stable_datasets.storage.record_index``.
