Decode loading
==============

This package stops at **bytes in, tensors out**. It plans which byte ranges a batch needs, reads them, and runs the
codec registry. Augmentation, fused GPU views, multi-dataset mixing, and shard streams with transforms are in
`stable-pretraining <https://github.com/sami-bg/stable-SSL>`_ (``PlanLoader``, pipelines, ``DatasetMixer``,
``stream_shards``).

High-level API: ``DecodeLoader``
--------------------------------

``StableDataset.decode_loader(batch_size, *, frames=None, stride=1, windows=None, columns=None, device="cpu", ...)``
returns an iterable of batch dicts. Each batch includes decoded column arrays plus ``sample_idx`` (and ``label`` when
present). Layout-specific options (``shuffle``, ``sampler``, ``mpp``, ``level``, …) are forwarded to the storage
decode session.

.. code-block:: python

    loader = ds.decode_loader(32, shuffle=True, seed=0, device="cpu")
    for batch in loader:
        ...

On video stores, pass ``frames`` and ``stride``, or a :class:`~stable_datasets.loading.sampling.ClipWindows` as
``windows=``.

Low-level contract
------------------

1. **Records and plan** — ``Records`` holds per-row file ids and codec metadata. ``decode_plan(codec, records, rows, ...)``
   builds a :class:`~stable_datasets.loading.plan.DecodePlan` (byte ranges, boxes, codec name).
2. **Fetch** — ``fetch(plan, source)`` returns ``(buf, piece_start)``.
3. **Decode** — ``decode_batch(plan, buf, device, records=records, codec=codec, prepared=None)`` runs the registered
   decoder. Image and video fast paths return a :class:`~stable_datasets.codecs.gpu_jpeg.DecodedCanvas`.
   ``prepared=`` forwards a CPU-built canvas plan from a worker.
4. **GPU lifecycle** — ``finish_deferred_h264(device)`` raises deferred H.264 errors after the last batch;
   ``close_pools()`` shuts down NVDEC pools (both on ``stable_datasets.codecs`` and ``stable_datasets.loading``).

``select_dct_scales`` in ``stable_datasets.codecs`` maps numeric downscale ratios to JPEG DCT denominators when a
decoder is configured with automatic DCT scales.

Imports used by training code
-----------------------------

Series columns: ``from stable_datasets.storage.series_pack import series_pack, SeriesPack, ReadStats``.

Volume gather: ``native``, ``gather``, ``GatherSpec``, ``MODE_*``, and nvcomp helpers on ``stable_datasets.codecs`` /
``stable_datasets.codecs.volume_gather``.

Shard bytes (without augmentation): ``ShardFile``, ``ShardResolver``, tar helpers, and ``parquet_shards`` on
``stable_datasets.storage``.

Cache path: ``default_processed_cache_dir()`` in ``stable_datasets.core.cache``. Chunk grid:
``chunk_boxes`` on ``stable_datasets.codecs``.