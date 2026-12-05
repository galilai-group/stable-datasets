Streaming raw shards: WebDataset ``.tar`` and Parquet
=====================================================

Most public data is already sharded: WebDataset ``.tar`` files (LAION, DataComp, ImageNet mirrors) and HuggingFace
Parquet. ``stream_shards`` trains from those shards **where they are**, local or ``s3://`` / ``gs://`` / ``az://`` /
``http(s)://``: ranged reads, no download of the dataset, no Lance index, no conversion. The batches go through the same
transforms, slot compiler and CPU/GPU ``FAST`` views as ``PlanLoader``.

.. code-block:: bash

    pip install 'stable-datasets[remote]'        # obstore, for s3:// gs:// az:// http(s)://
    pip install 'stable-datasets[chunks]'        # zstandard, for .tar.zst

.. code-block:: python

    import stable_datasets.transforms as T
    from stable_datasets import stream_shards

    stream = stream_shards(
        "s3://my-bucket/imagenet/train-{000000..001281}.tar",      # a brace pattern, a glob, a prefix or a list
        256,
        fields={"image": "jpg;jpeg", "label": "cls"},              # column -> member extension (first one present wins)
        transforms=T.Compose(T.RandomResizedCrop(224), T.Flip(p=0.5), T.Normalize()),
        shuffle="windowed", seed=0, device="cuda",
    )
    for epoch in range(90):
        stream.set_epoch(epoch)
        for batch in stream:                       # {"image": (256, 3, 224, 224) cuda tensor, "label": (256,)}
            ...

    stream = stream_shards("gs://my-bucket/hf/data/", 256, format="parquet", transforms=..., shuffle="windowed")
    print(stream.explain())                        # transforms, FAST views, stages, the shard order

``examples/shards.py`` runs everything on this page offline, against local files and an obstore ``LocalStore``.

What a stream is (and is not)
-----------------------------

A stream is an **iterable of batches**: it has no ``len`` of samples for tars, no random access, and no
``materialize()`` or ``to_map_style()``. That boundary is deliberate. A map-style dataset needs a cheap random read, and
raw shards only have that after they are indexed; ``stream_shards`` never converts anything behind your back. Two ways
across it, both explicit:

- ``write_lance(stream.take(N), path)`` writes a *bounded* piece of a stream as a Lance store (below);
- convert the whole dataset once with a dataset builder, and train from Lance (it streams sequentially for free).

``shuffle`` is ``False`` or ``"windowed"`` (``"auto"`` means windowed). ``True`` and ``"uniform"`` raise: a uniform
shuffle of shards needs random reads of the whole dataset, and a shuffle *buffer* (a reservoir of samples) cannot be
resumed exactly, so neither is offered.

Reading
-------

- **Where**: ``shards`` is a path or URL pattern (braces, ``*``, a directory or a store prefix that is listed), a list of
  them, or keys inside ``store=``, an ``obstore`` store instance (``LocalStore``, ``S3Store``, ``MemoryStore``, ...) or the
  URL of one; ``storage_options`` carries credentials. ``format`` is read from the extensions (``.tar``, ``.tar.gz``,
  ``.tar.zst``, ``.parquet``) unless given.
- **Parquet**: the footer of each shard (one tail read) gives the row count of every row group, so the epoch order is
  known before a data page is read. A row group is fetched as the byte ranges of the columns asked for (``columns=``),
  decoded once, and kept in a small cache (``cache_row_groups``) while the order interleaves its neighbours. HuggingFace
  ``datasets`` metadata (``Image``, ``ClassLabel``, ...) in the footer becomes the stream's features; ``features=``
  overrides it.
- **tar**: a shard is read front to back in ``chunk_size`` ranges (8 MiB by default), skipping members no column wants.
  A tar has no sample count and no member offsets without reading it, so ordering is per **shard**: the samples of a
  shard come in file order and ``shuffle="windowed"`` permutes the shards. Samples of one WebDataset key (``000123.jpg``,
  ``000123.cls``) form one sample; ``fields`` picks the columns, and without it every member of the first sample is one.
  ``.tar.gz`` and ``.tar.zst`` are decompressed as they stream.
- ``prefetch`` batches are read and decoded on a background thread (threads, not processes: obstore does not survive
  ``fork``), ``decode_threads`` decodes the samples of a batch in parallel (each is submitted as it is read, so reading and
  decoding overlap), and CPU transforms run in the consumer exactly as in ``PlanLoader(workers=0)``. With
  ``device="cuda"`` the transforms run on the GPU instead and ``decode_threads`` defaults to about half the cores:
  decoding is the CPU's whole job, so it runs in the prefetch thread.

``stream.stats()`` is the requests and bytes fetched so far, and ``explain(analyze=True)`` prints them next to the stage
timings. ``stream.total_bytes()`` is the size of every shard (a HEAD each).

Order, epochs and data parallelism
----------------------------------

The order is :func:`~stable_datasets.loading.windowed_epoch_order`, the same locality-aware order ``EpochSampler`` uses
(see :doc:`cache`): ``num_streams`` contiguous groups of shards, ``window`` shards in flight per group. ``set_epoch(e)``
(or ``epoch=``) reshuffles; the same ``(seed, epoch)`` gives the same order on every node.

``rank`` and ``world_size`` default to ``torch.distributed``.

- **Parquet** deals the rows of the windowed order round-robin to the ranks, so every rank sees the same number of rows
  (``drop_last=True`` makes it exact) and the ranks together see every row once.
- **tar** deals whole shards to the ranks, so a stream needs at least one shard per rank, and ranks see different
  sample counts when the shards differ in size.

Exact resume
------------

.. code-block:: python

    state = stream.state_dict()                # JSON-safe; batches handed to you, never the prefetched ones
    ...
    stream = stream_shards(..., shuffle="windowed", seed=0)
    stream.load_state_dict(state)              # the next iter() continues the epoch mid-shard, exactly

.. list-table::
   :header-rows: 1
   :widths: 14 43 43

   * -
     - Parquet
     - tar
   * - State
     - ``samples_consumed``: one global cursor into the epoch order
     - ``position``: ``{"shard", "sample", "offset"}`` of the next sample of this rank
   * - Cost of resuming
     - Reads the row group the cursor is in
     - A plain tar: one ranged read from the byte ``offset``. ``.tar.gz`` / ``.tar.zst``, and a shard with a ``sha256``:
       the shard is read from its start and the samples already served are skipped
   * - Changes allowed
     - ``batch_size``, ``world_size``, ``prefetch``, ``decode_threads`` (elastic resume: 2 ranks to 4, or back)
     - ``batch_size``, ``prefetch``, ``decode_threads``. ``world_size`` must match: the state is per rank

A state records the seed, the shard list and the order (``state_dict()["order"]`` for Parquet), and
``load_state_dict`` refuses one saved under another. Augmentation randomness is keyed on ``(seed, epoch, sample
position)``, not on the batch, so a resumed epoch applies the same random crops and flips as an uninterrupted one. A
state saved after the last batch makes the next ``iter()`` start the next epoch.

Integrity
---------

A shard can say what it must be:

.. code-block:: python

    from stable_datasets.storage.sources.shards import ShardSpec

    shards = [ShardSpec("s3://b/train-000.tar", size=1_073_741_824, etag="9b2cf5...", sha256="1f0a...")]
    stream = stream_shards(shards, 256, fields=...)

``size`` and ``etag`` are checked with a HEAD when a shard is first opened, and any mismatch raises
``ShardIntegrityError``. ``sha256`` is computed while the shard streams and checked when it ends (a tar is read front to
back anyway, so this costs nothing extra; a Parquet shard is read in full once to be hashed). ``verify=False`` skips the
checks, and ``stream.verify()`` runs them over every shard now.

Bad data
--------

``on_error`` and ``max_corrupt_ratio`` are the same :class:`~stable_datasets.core.quarantine.ErrorPolicy` as in dataset
builds and ``materialize``:

.. code-block:: python

    stream = stream_shards(shards, 256, fields=..., on_error="quarantine", max_corrupt_ratio=0.01,
                           quarantine_dir="runs/q")          # quarantine.jsonl; CorruptRatioExceeded past 1%

A member that does not decode, a sample missing a column, a truncated tar or an unreadable row group is dropped (and
recorded) with ``"skip"`` / ``"quarantine"``, and raises at once with the default ``"raise"``. A network error is retried
(``retries``) before it counts. ``stream.quarantine_report()`` summarises ``quarantine.jsonl``.

``take(N)`` and ``write_lance``
-------------------------------

``stream.take(N)`` is a bounded iterable of the next ``N`` samples **as stored** (encoded image bytes, ints, strings;
nothing transformed), from the start of the epoch or a loaded state, without moving the stream. ``write_lance`` writes any
bounded iterable of sample dicts into a Lance store that ``StableDataset`` opens:

.. code-block:: python

    from stable_datasets import write_lance

    ds = write_lance(stream.take(50_000), "subset")            # features come from the stream
    loader = ds.loader(256, transforms=tf, shuffle=True, seed=0)      # random access from here on

    ds = write_lance(({"image": b, "label": y} for b, y in rows), "rows", overwrite=True)   # any iterable of dicts

Features are taken from ``samples.features`` when it has them (a ``take`` has), else inferred from the first sample
(``bytes`` that start like an image become ``Image``); pass ``features=`` for anything else. ``(key, dict)`` pairs are
accepted as well. The iterable is consumed once, in ``batch_size`` rows at a time, so memory stays bounded.

Limits
------

- A tar stream shuffles shards, not samples; WebDataset shards are usually already shuffled at write time. Sample-level
  shuffling needs an offset index of the members, which is not built (a sidecar index is future work).
- The CUDA path is the same code as ``PlanLoader``'s (staging on the prefetch thread, the ``FAST`` views on the device).
  Images of different sizes are padded into one canvas that the view kernels read with each sample's own bounds, so a
  raw shard of unequal images crops, resizes and augments on the GPU like a uniform one (a batch that mixes channel
  counts runs its transforms per sample on the CPU and warns once). With ``device="cuda"`` the state still counts
  batches handed to you, not batches staged ahead.
- Streams read in the main process (a thread feeds it). ``workers=`` of ``PlanLoader`` is not offered; raise
  ``decode_threads`` and ``prefetch`` instead.
