Auto-tune: the layout a pipeline wants
======================================

How a dataset is stored (volume chunk, slide tile, video keyframe interval, image size) decides how many bytes and
reads a loader pays for each crop, and the best setting depends on the transforms and on where the files live.
``auto_tune`` derives the layout from the pipeline and the storage, prices it and its neighbours with the real
planner, and reports what it costs:

.. code-block:: python

    import stable_datasets.transforms as T
    from stable_datasets import auto_tune          # lazy: the same function as stable_datasets.loading.tuning.auto_tune

    pipeline = T.Compose(T.RandomCrop((128, 128, 128)), T.Normalize(mean=0.0, std=400.0))
    report = auto_tune(pipeline, storage="auto", path="s3://bucket/kits23", shapes=(256, 256, 256), num_samples=500)
    print(report)                                        # layout, time to first batch, network bytes, minimum cache
    ds = KiTS23(split="train", storage=report.storage)   # the chosen layout, ready to build

``examples/auto_tune.py`` runs it offline and checks the prediction against stores it builds.

Storage: ``"auto" | "nvme" | "nfs" | "s3"``
-------------------------------------------

``storage`` is one word, or a ``StorageProfile``. ``"auto"`` looks at ``path`` (default: the processed-dataset cache
directory) with ``detect_storage``:

=================================================================  ========
``s3://``, ``gs://``, ``az://``, ``http://``, ``https://``, ...    ``"s3"``
a path on NFS, NFSv4, Lustre, GPFS, Ceph, BeeGFS, CIFS or sshfs    ``"nfs"``
anything else (local NVMe or SSD, tmpfs, no ``/proc/mounts``)      ``"nvme"``
=================================================================  ========

Paths are looked up in the Linux mount table by longest mount point; ``$SDS_STORAGE`` forces an answer for local
paths. The three default profiles are typical numbers, not measurements of your machine:

======  ===========  ============  ==========  ===================
name    bandwidth    read latency  merge gap   unit scale
======  ===========  ============  ==========  ===================
nvme    2.5 GB/s     0.02 ms       0           x1
nfs     0.6 GB/s     1.5 ms        256 KiB     x2
s3      0.25 GB/s    30 ms         1 MiB       x4
======  ===========  ============  ==========  ===================

*Unit scale* is how many times larger than on NVMe a chunk, tile or GOP should be to amortise the latency
(``bandwidth x latency`` over a local disk's, rounded to a power of two). Measure your own and pass it:
``StorageProfile("lustre", bandwidth=2e9, latency=4e-3, decode_cost=1.5e-6, coalesce_gap=1 << 20, network=True)`` or
``PROFILES["s3"].replace(latency=0.08)``. ``decode_cost`` is the seconds one 16 x 16 JPEG MCU takes; every codec's
work is weighed in MCUs (a volume chunk, a video frame), so one measured number rescales all modalities. The default
is for the compiled decoder: the Pillow and numba fallbacks are an order of magnitude slower.

``derive``: the pure rules
--------------------------

``derive(pipeline, storage=..., shapes=...)`` reads nothing. It draws the pipeline's parameters for a few hundred
samples and measures the box its backward ``Regions`` read from a record of ``shapes`` (the 90th percentile of its
extent per axis, the *typical region*), then applies one rule per modality:

* **Volumes** (``VolumeStorage.chunk``): half the typical region times the unit scale, in multiples of 16, at most
  the region. ``RandomCrop((128, 128, 128))``: chunk 64 on NVMe, 128 on NFS and S3.
* **Tiles** (``TileStorage.tile``, ``levels``): the smallest power of two holding the typical region times the unit
  scale (at most 2048); with ``mpp``, the level whose microns per pixel (``slide_mpp x downsample``) is nearest.
* **Video** (``VideoStorage.keyint``, ``codec``, ``short_edge``): ``max(stride, frames / 4)`` times the unit scale
  (a power of two, at most 64), so a clip spans few GOPs and a strided clip decodes few skipped frames; a
  ``PatchMask`` selects restart-JPEG frames (``codec="jpeg"``) so only the kept blocks decode; a resize target
  gives ``short_edge``.
* **Images** (``ResizedImageStorage.max_side``): the first spatial op's target times the zoom a
  ``RandomResizedCrop`` can ask for, rounded to 16 (``RandomResizedCrop(224)``: 320); native resolution when the
  first op is a crop. ``restart_interval=1`` always, since only restart-coded rows decode by region.

The result is a ``Derived``: ``storage``, the ``reasons`` for each setting, ``cache_key``.

The cost model
--------------

Rules are a prior. ``auto_tune`` then writes the *metadata* of a store for each candidate (``chunk`` in 16 to 256,
tile sizes, 0.5x to 4x the keyint, 1x to 2x the image side; unit sizes from a ``SizeModel`` of bytes per pixel or
voxel, ``shapes`` and ``num_samples``) and runs the real ``Planner`` over it: the same sampler, draws, regions, codec
cover and coalescing as the loader. No payload byte is read or written. A batch's plan costs

.. code-block:: text

    seconds = bytes / bandwidth + reads * latency + work * decode_cost

Reads pay their latency one after another; a loader that keeps many in flight hides some, which
``profile.replace(latency=latency / in_flight)`` models. Beyond that the report gives, for the chosen layout:

* **time to first batch**: two read latencies plus the first batch's cost;
* **network bytes per epoch**: the bytes of every plan of an epoch, for profiles that cross a network;
* **minimum cache**: the bytes of every unit the pipeline can read, scaled to the dataset: what a local cache must
  hold for every later epoch to read nothing remote. It is the number to give a ``CachedSource`` as ``cache_limit``
  (rounded up to its ``block_size``), read through an ``EpochSampler(shuffle="windowed")`` or ``shuffle="auto"``.

``report.storage`` is the derived layout unless a candidate is more than 15% faster per batch (a rebuilt store is
costly and a model's small differences are noise). The model can overrule the rule: a crop at a random offset
touches up to 2 chunks per axis, so a chunk as large as the crop reads up to 8 times its volume, and on a slow link
that bandwidth can outweigh the latency a larger chunk saves.

Cache keys
----------

The layout's settings are part of the cache key, so tuned variants coexist and never overwrite each other:
``VolumeStorage``, ``TileStorage`` and ``VideoStorage`` declare their settings in the features' fingerprint (the cache
directory name); ``ResizedImageStorage`` is a ``materialize`` whose digest includes it. ``report.cache_key`` is a
12-hex digest of the layout and its settings, for logs and experiment names.

Tests compare the simulator with measured ``explain(analyze=True)`` timings of local stores
(``stable_datasets/tests/loading/tuning``): its bytes and reads agree with the planner's, and its ranking of chunk sizes and
image sizes matches the measured one wherever predictions differ by more than 20 to 30%.
