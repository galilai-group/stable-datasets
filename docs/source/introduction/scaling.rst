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

Decoding on CPU workers and the GPU at once
-------------------------------------------

A CUDA loader over a JPEG or H.264 store normally ships each batch's *compressed* bytes to the training process, where
the GPU decoder (``gpu_jpeg``, ``gpu_h264``) decodes them on the loader's CUDA stream, so the CPU workers only read
bytes while the decoder takes SMs from the training step. ``cpu_decode_offload`` lets the idle CPU cores decode some batches
too. Workers decode with the native CPU decoders (libjpeg-turbo MCU decode, PyAV), ship the decoded canvas, and the
main-process stream runs only the fused views on it (the same ``hybrid`` stage a loader without a GPU decoder uses).
Workers never touch CUDA, so the loader needs no NVIDIA MPS and runs under Slurm as any CPU-worker loader does.

.. code-block:: python

    ds.loader(64, device="cuda", workers=8)                      # default: every batch decodes on the GPU
    ds.loader(64, device="cuda", workers=8, cpu_decode_offload=0.25)     # a fixed quarter of the batches decode on CPU workers
    ds.loader(64, device="cuda", workers=8, cpu_decode_offload="auto")   # the share follows the training step
    ds.loader(64, device="cuda", workers=8, cpu_decode_offload=1.0)      # all decoding on the CPU workers

It works for ``ResizedImageStorage``, ``TileStorage`` (planner path) and ``VideoStorage`` (H.264 and JPEG frames) loaders.
A loader that cannot split raises with the reason: a row-storage dataset, ``device="cpu"``, ``optimize="off"``, or a
pipeline with a CPU-only op, where the workers already decode every batch (``cpu_decode_offload=1.0`` is then the same as the
default).

``cpu_decode_offload=share`` is **deterministic**. Whether step ``k`` of an epoch decodes on the CPU depends on ``(seed, epoch,
k)`` only (a low-discrepancy spread: ``share`` of any run of batches to within a batch or two, with a per-epoch phase, and no
tendency to put every CPU batch on the same worker, which would stall the ordered stream behind it), never on ``workers``, timing or the
resume point, so batches, ``state_dict`` resume and ``samples_consumed`` stay exact across worker counts. Pixels of
JPEG batches are identical on either device; an H.264 batch can differ by one level between PyAV and ``gpu_h264``, so
H.264 pixels are reproducible for the same ``cpu_decode_offload``.

``cpu_decode_offload="auto"`` is **adaptive**: the same per-batch rule, with a share the main process tunes every 8
batches from what the consumer sees. It starts at 0 (GPU decode) and

- raises the share by 0.1 while the consumer's own step takes over half of each batch interval (the GPU decoder competes
  with it) and the consumer waits under 10% of the time on the workers (they have spare time);
- halves it when the consumer waits on the workers more than 10% of the time (the CPU decoders cannot keep up);
- otherwise holds it.

A consumer that does nothing between batches, as in a loader benchmark, never raises the share, so ``"auto"`` stays at
GPU-only speed; a consumer with a long step and idle workers climbs to ``1.0``. ``loader.offload_share()`` and
``explain()`` show the current share. Which batch takes which route depends on timing, so ``"auto"`` is not
reproducible run to run (the samples and their transform parameters still are; H.264 pixels can differ in the last
level). Use a share when you need identical epochs.

Tradeoffs of ``"auto"``: it sees only the consumer's host-side time, not the GPU, so it assumes that taking decode work
off the GPU helps whenever the step is long and the workers idle. If the step is bound by something else, the offload
costs a little (decoded batches use more ``/dev/shm`` and CPU), and an asynchronous training loop that never blocks the
host looks like a consumer with no step and keeps GPU decode. Queue depth is deliberately not the signal: with ordered
delivery a slow CPU-decoded batch holds finished batches behind it, which would read as "the consumer is slow" and send
even more batches to the CPU. When the best split is known, pass a share.

Each worker also decodes its first batch once on the CPU path before it starts, and drops the result: a spawned worker
spends about half a second starting numba and PyAV on its first CPU-decoded batch, which would otherwise land mid-run once
per worker and stall the ordered batch stream (and read as starvation to ``"auto"``).

``/dev/shm`` is budgeted for the mix: ``shm_estimate()`` measures a compressed and a decoded batch and counts the decoded
size for ``share`` of the batches in flight (all of them for ``"auto"``). A CPU-only or Resize-only video pipeline has no
fused CUDA view stage, so a loader with an offload says so (``no fused CUDA view stage matches this pipeline: ...``). ``explain()`` shows both decode backends and,
after iterating, what each device decoded; ``decode_stats()`` returns the same counts:

.. code-block:: python

    loader = ds.loader(64, device="cuda", workers=8, cpu_decode_offload=0.25)
    print(loader.explain())     # decode split: cpu_decode_offload=0.25 (deterministic: ...)
                                #   cpu workers: FAST[jpeg_restart.cpu_canvas] ... via libjpeg-turbo MCU decode
                                #   cuda stream: FAST[jpeg_restart.gpu_canvas] ... via gpu_jpeg (Triton)
    print(loader.decode_stats())  # cpu 25 batch(es) (25.0%), gpu 75 batch(es) (75.0%)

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
