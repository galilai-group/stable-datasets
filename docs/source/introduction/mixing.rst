Mixing datasets
===============

``DatasetMixer`` draws batches from several datasets or streams by weight, under one loader, one ``explain()`` and one
``state_dict()``. Each source keeps its own loader, so its GPU ``FAST`` decode, views and transforms run unchanged on its
share of the batch; the mixer slices the finished sub-batches and concatenates them on the target device.

.. code-block:: python

    from stable_datasets import DatasetMixer

    mixer = DatasetMixer({"imagenet": imagenet, "laion": laion}, weights={"imagenet": 0.7, "laion": 0.3})
    loader = mixer.loader(256, epoch_size=1_000_000, batching="stratified", transforms=tf, device="cuda")
    for epoch in range(90):
        loader.set_epoch(epoch)
        for batch in loader:
            ...

``examples/mixing.py`` runs everything on this page offline: a local Lance dataset, a remote one behind a
``CachedSource`` (an obstore ``LocalStore`` stands in for the bucket) and a duck-typed stream.

Configuring it (Hydra)
----------------------

A mixer is built from plain mappings, so it needs no schema and a command line edits it:

.. code-block:: yaml

    mixer:
      _target_: stable_datasets.DatasetMixer
      datasets:
        imagenet: ${imagenet}                  # any StableDataset, PlanLoader, factory or iterable
        laion: ${laion_stream}
      weights: {imagenet: 0.7, laion: 0.3}     # +mixer.weights.imagenet=0.5 on the command line

``weights`` are relative sampling probabilities and ``counts`` are relative sample counts (the epoch then holds
``sum(counts)`` rows); pass at most one. Every dataset needs a value, positive and finite, and a name that is not a
dataset is an error that lists the datasets (a typo in an override never silently becomes a new source). With neither,
the weights are uniform.

Sources
-------

``datasets`` maps a name to any of:

- a ``StableDataset``: the mixer calls ``ds.loader(...)``, so local Lance, ``ObjectSource`` and ``CachedSource`` datasets
  all work;
- a callable ``f(batch_size, *, rank, world_size, seed, shuffle, drop_last, device, ...) -> loader``, e.g.
  ``functools.partial(pack_loader, ds, "image", remote="s3://...", cache_dir="/local-nvme/cache")``;
- a ``PlanLoader`` or any iterable of batches, used as given. If it has ``state_dict()`` / ``load_state_dict()`` it takes
  part in resume, and an optional ``set_epoch`` and ``describe()`` are called when present.

Children the mixer builds use ``drop_last=False`` and the mixer decides where each source's epoch ends, so pass prebuilt
``PlanLoader`` sources with ``drop_last=False`` too.

Batching modes
--------------

.. list-table::
   :header-rows: 1
   :widths: 16 52 32

   * - ``batching``
     - Each step
     - Ratios
   * - ``"random"``
     - Every rank draws the same per-source row counts from ``multinomial(batch_size, weights)``, seeded by
       ``(seed, epoch, step)``
     - Right in expectation; exact only over many steps. Epoch quotas are still exact
   * - ``"stratified"``
     - The same mix in every batch, ``batch_size * weight`` rows per source, remainders carried between steps
     - Every source's count is within one row of its quota at every step, and exact at the end of the epoch
   * - ``"per_source"``
     - The whole batch comes from one source, on a smooth weighted schedule
     - Exact over the epoch; sources whose batches differ in shape or modality never meet in one tensor

``include_source=True`` adds ``batch["source"]``: the source name in ``"per_source"`` batches, a ``(batch,)`` tensor of
indices into ``loader.names`` otherwise. ``keys=[...]`` keeps only those keys of every batch; mixed sources must yield
the same keys, and the same shapes unless ``batching="per_source"``.

Epochs
------

``epoch_size`` is the number of rows per epoch over all ranks (default: ``sum(counts)``, or the total size of the
datasets). It is rounded down to a whole number of steps of ``batch_size * world_size``. Each source gets a quota of
``epoch_size * weight`` rows (largest-remainder rounding, so quotas add up). Every rank takes the same number of rows from
every source at every step, so the ranks together read each source's epoch exactly once. A source smaller than its quota
wraps into its next epoch, and the rows of a source's epoch that do not fill every rank (under ``world_size``) are
dropped. ``loader.set_epoch(e)`` selects the schedule and the child epochs; a source's epoch advances when it is used up,
not when the mixer's does.

Transforms
----------

``transforms=tf`` is one pipeline for every source. A mapping whose keys are all dataset names gives each source its own,
and a missing name keeps that dataset's own pipeline:

.. code-block:: python

    loader = mixer.loader(256, batching="per_source", transforms={"imagenet": tf_224, "laion": tf_256})

``loader_kwargs`` go to every child the mixer builds (``workers``, ``shuffle``, ``optimize``, ...) and
``source_kwargs={"laion": {...}}`` to one of them.

Resume and elastic training
---------------------------

.. code-block:: python

    state = loader.state_dict()           # plain data: JSON, pickle, Lightning checkpoints
    ...
    loader.load_state_dict(state)         # continues at the next batch

The state holds the epoch, the step, the rows consumed from each source and each child's own state, positioned at what the
mixer consumed and never at what a child had prefetched. Three things can happen to a child on resume:

- ``PlanLoader`` and ``StableDataset`` children resume **exactly**: from the consumed row count, the batches after
  resume equal the uninterrupted run's bit for bit, for any ``workers``, and also under a different ``world_size`` or
  ``batch_size``. The unconsumed rows of every source are dealt to the new ranks and the rest of the epoch is
  rescheduled from the remaining quotas, so 2 to 4 and 4 to 2 ranks read each row exactly once (see
  :doc:`resume`);
- an iterable with ``state_dict()`` / ``load_state_dict()`` restores its own snapshot (plus the rows consumed since);
- an iterable without them is replayed to the saved position.

The last two need the same world size and batch layout, and loading refuses a state saved under another mix
(weights, ``epoch_size``, ``batching``, seed or sources) instead of resuming something different.

Observability
-------------

.. code-block:: python

    print(loader.explain())               # plan, per-source share and rows per epoch, resume mode, first steps
    print(loader.explain(analyze=True))   # also runs batches and adds each source's own explain(analyze=True)

.. code-block:: text

    DatasetMixer(batching='stratified', batch_size=16, rank=0/1, device='cpu', seed=0)
      epoch: 256 rows = 16 step(s) x 16 rows (batch_size x world_size); 0 left over are dropped
      how: every batch holds the same mix; remainders carry across steps so each source's quota is exact
      source  weight   share   rows/epoch  batch  samples    resume
      local   0.5       50.0%         128      8         96  PlanLoader positions
      remote  0.4       40.0%         102      7         64  PlanLoader positions
      stream  0.1       10.0%          26      -          -  own state_dict

The report is also a dataclass (``MixerExplainReport``, with one ``MixerSourceReport`` per source) for programmatic use.
With ``analyze=True`` every source's timing, bytes and cache lines (hits, misses, upstream bytes) appear under its name.

Limits
------

- Under ``"random"`` the per-epoch ratios are statistical; use ``"stratified"`` or ``"per_source"`` when they must be
  exact at every step.
- Iterables without ``state_dict()`` resume by replay, so only at the same world size.
- Each child holds its own prefetch and workers; the memory and thread budget is the sum of the children's.
