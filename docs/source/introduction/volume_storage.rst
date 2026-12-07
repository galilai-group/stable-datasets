Volume storage: chunked 3D volumes
==================================

CT, MRI and other 3D scans are large, differ in shape and voxel spacing, and are trained on as small crops. A
``Volume`` feature stores a volume as a grid of compressed chunks, and ``VolumeStorage`` reads back only the chunks
a crop touches:

.. code-block:: python

    import stable_datasets.transforms as T
    from stable_datasets.images import KiTS23
    from stable_datasets.loading import Foreground
    from stable_datasets.storage import VolumeStorage

    ds = KiTS23(split="train", storage=VolumeStorage(chunk=64, spacing=1.5, compression="zstd"))
    crop = T.Compose(T.RandomCrop((96, 96, 96), source=["image", "mask"]), T.Normalize(mean=0.0, std=400.0, source="image"))
    loader = ds.loader(2, transforms=crop, sampler=Foreground(classes=[2], p=0.33), shuffle=True, workers=4)

``examples/volumes.py`` runs the same loader offline on synthetic data. The storage settings are part of the cache key.

The ``Volume`` feature
----------------------

``Volume(dtype, *, channels=None, chunk=64, compression="zstd", level=None, spacing=None, kind="image")`` is a
variable-shape ``(D, H, W)`` volume (``(C, D, H, W)`` with ``channels=C``). ``kind="label"`` stores a segmentation:
resampled with nearest neighbour, and with the coordinates of its foreground voxels per class, so a loader can centre
a crop on one without reading the volume. Each value is anything ``load_volume`` reads: a NumPy array or torch
tensor; a path to a NIfTI file (``.nii``, ``.nii.gz``; ``pip install nibabel``), a DICOM file or series folder
(``pip install pydicom``) or ``.npy``; or a ``VolumeData(array, spacing, affine)``. ``pip install
"stable-datasets[volumes]"`` installs all of them and the compressors. ``ds[i]`` returns the whole volume as an array.

``spacing`` (mm, a number or ``(D, H, W)``) resamples every volume to one voxel size as it is written, from the
spacing the reader found (NIfTI header, DICOM tags) or the one given as ``VolumeData``; without it volumes keep
their own. Voxel spacing and the affine are stored with each volume.

``VolumeStorage``
-----------------

``VolumeStorage(chunk=None, spacing=None, compression=None, level=None, dtype=None, foreground_points=None)``
overrides those settings on every ``Volume`` column of the dataset (``None`` keeps the column's own). It is the row
layout (one Lance row per example, so ``ds[i]`` and the other readers work) with each volume cut into ``chunk``-voxel
cubes (an int or ``(D, H, W)``) compressed with ``"zstd"``, ``"lz4"``, ``"zlib"`` or ``"none"``.

Loading
-------

``ds.loader(batch_size, transforms=...)`` reads the store through the planner: a crop is mapped to the chunks it
covers, only their bytes are read and only those chunks are decompressed, whatever the volume's size. Batches hold one
``(B, C, D, H, W)`` tensor per column. Columns are aligned: ``RandomCrop(..., source=["image", "mask"])`` crops them
at the same place (the planner treats a volume and its mask as one chunk grid), and ``Normalize(source="image")``
touches only the image.

On CPU a ``VolumeStorage`` batch is built by one native pass per sample (``codecs/csrc/volume_gather.c``, compiled on
first use like the other helpers and shipped prebuilt in wheels): each touched chunk is decompressed once into a per-thread
arena (libzstd) and the crop, the flips, the dtype cast, a scalar ``Normalize`` and, with a ``PatchMask3D``, the kept-cubelet
gather are written straight into the output tensor, which a ``DataLoader`` worker allocates in shared memory.
Raw and zstd chunks of local files are not even read: the loader keeps each store file memory-mapped (read-only, at most
half the open-file cap per process, released with the batch) and the native pass reads the bytes where the page cache holds
them, so a crop moves only the pages it touches, once. Remote or wrapped sources, ``direct=True`` reads and other
compressors read into a per-thread buffer as before. Nothing is
materialised in between, and the result equals ``reference=True`` (exactly for copies and 1- and 2-byte dtypes, within 1e-5
for float32). Without a C compiler the torch kernels below run instead, with a one-time ``PerformanceWarning``.

``vol3d.chunk_crop_norm`` is the ``FAST`` view path of 3D flips, one 3D ``RandomCrop`` and ``Normalize``:
it gathers the crop out of the decoded chunks and normalizes in one fused kernel (torch on CPU or CUDA,
``torch.compile`` when requested), equal to ``reference=True`` within 1e-5. On CUDA tensors the crop indices are built
on the device from one packed, pinned upload (no host index tensors, no synchronisation).

``device="cuda"`` loaders do the whole decode on the GPU when Triton is available and the
chunks are raw or zstd with ``nvcomp`` installed: with ``workers=0`` for raw and zstd volumes, with ``workers > 0`` only
when some column is compressed. All-raw volumes with ``workers > 0`` keep the CPU workers' native gather (below): they
ship only the crop or the kept cubelets, while whole raw chunks through worker IPC and the host-to-device copy measured
0.36x (masked) to 0.74x (dense) of that. The CPU workers only read the batch's chunk bytes, straight into shared
memory (``workers=0``: pinned memory), plus the small per-batch plan. The CUDA stream copies those bytes once, ``nvcomp``
decompresses every zstd chunk of an array in one call into one device arena (plain frames, nvcomp 5.x and 6.x), and one
Triton launch per array (``transforms/kernels/volume_triton.py``) gathers all samples' crops or kept cubelets, with flips and
``Normalize`` fused, into device tensors, with no per-chunk host round trip and no synchronisation. A batch the kernel cannot take (a dtype outside float32/float16/int8/uint8/int16/int32, lz4 or zlib
chunks, zstd chunks without ``nvcomp``, a pipeline it does not fuse) keeps the old route: the workers decode on the CPU and
send finished batches (for a masked pipeline only the kept cubelets) to the stream. A failed ``nvcomp`` call falls back to
the CPU decompressors with a ``PerformanceWarning`` that names the exception. ``loader.explain()`` shows which route runs.

Choosing ``chunk``: an unaligned random crop touches ``ceil(crop / chunk) + 1`` chunks per axis, so a 96-voxel crop reads
``7^3`` chunks of 16 voxels (1.6x its own bytes) but ``5^3`` chunks of 32 voxels (4.5x). Small chunks (16) are
fastest for random crops; larger chunks compress better and suit aligned or whole-volume reads.

Masked volume pretraining
-------------------------

A pipeline that ends in a 3D :class:`~stable_datasets.transforms.PatchMask` (3D MAE, I-JEPA, V-JEPA style) reads only the
chunks its kept cubelets touch, not the whole crop:

.. code-block:: python

    tf = T.Compose(
        T.RandomCrop((96, 96, 96), source="image"),
        T.Flip(p=0.5, axis=-1, source="image"),
        T.Normalize(mean=0.0, std=400.0, source="image"),
        T.PatchMask3D(16, keep_ratio=0.25),                                               # MAE: random cubelets
        # T.PatchMask3D(16, num_keep=64, block_size=(2, 2, 2)),                           # I-JEPA: contiguous blocks
    )
    batch = next(iter(ds.loader(4, transforms=tf)))
    batch["image"]   # (4, S, C * 16 * 16 * 16): kept cubelets in PatchEmbed (c, pd, ph, pw) order
    batch["mask_visible"]   # (4, S) int64: raster index of each kept cubelet in the (6, 6, 6) patch grid

``PatchMask`` is one op for every modality; ``PatchMask1D``, ``PatchMask2D`` and ``PatchMask3D`` are aliases (subclasses
that only fix ``dims``): ``PatchMask`` on ``Series`` windows, images, video tubelets (``tubelet_size``) and volumes
differ only in the number of patch axes, which is the length of ``patch_size`` (``PatchMask(16)`` is 2D; ``PatchMask3D(16)``
is the cube ``(16, 16, 16)``, ``PatchMask3D((8, 16, 16))`` a cuboid). ``keep_ratio`` or ``num_keep`` count patches;
``block_size`` (an int or one size per axis, in patches) keeps whole aligned blocks of patches instead of single ones.
The kept indices are written under ``mask_target``, ``"mask_visible"`` by default (``None`` writes nothing).

Two stages cooperate, and both equal ``reference=True`` exactly:

* **Decode stage (the plan).** The kept cubelets' boxes flow backward through the scalers, flips and the crop into volume
  coordinates, and the codec reads and decompresses only the chunks that intersect at least one of them.
  ``explain(analyze=True)`` shows it as ``decoded_units`` / ``unit_ratio`` and ``byte_ratio``. A cubelet no larger than a
  chunk and aligned to the chunk grid reads exactly one chunk per kept cubelet, and a block mask reads whole blocks of
  chunks; patches much smaller than a chunk skip a chunk only when none of the patches in it is kept, so match
  ``chunk`` to ``patch_size`` (or a block of patches) when masking aggressively. A mask that opens the chain (no crop)
  skips chunks too.
* **View stage.** ``vol3d.sparse_patches`` (torch on CPU or CUDA, ``reference=True`` equal within 1e-5) gathers
  the kept cubelets' voxels directly from the decoded chunks through the flips and crop offset, runs ``Normalize`` and the
  fitted scalers on them, and writes the tokens; dropped patches are never materialized. The ops are any flips, one 3D
  crop, more flips, scalers, then the mask.

Overwrite or keep the source
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The mask above *overwrites* ``image`` (``target`` is its ``source``), which is what lets the loader skip the unkept
cubelets: it decodes only the kept chunks and logs once, at ``INFO``, that selective decoding is active and replaced
``image`` with the kept tokens. To keep the whole crop next to the tokens, give the mask a separate ``target``:

.. code-block:: python

    T.PatchMask3D(16, keep_ratio=0.25, target="cubelets")
    batch["image"]          # (4, C, 96, 96, 96): the dense crop, decoded once through the usual fused view stage
    batch["cubelets"]       # (4, S, C * 16 * 16 * 16): the same tokens the overwriting mask gives for the same seed
    batch["mask_visible"]   # (4, S)

Nothing is decoded selectively then (the crop is read in full, once) and the mask gathers its cubelets from the result in
memory, on CPU and CUDA; the same holds for images, video clips and 1D series. JAX gathers on the reference path.

Aligned arrays share one chunk plan: ``RandomCrop(source=["image", "mask"])`` before ``PatchMask3D(source="image")`` crops
the mask densely, so the arrays then read the union of both footprints (the whole crop).

``Foreground(classes, p=0.33, size=None)`` is a sampler: with probability ``p`` a crop is centred on a recorded
foreground voxel of one of ``classes`` (a class is chosen uniformly among those present, a voxel uniformly among its
recorded ones), otherwise on a random position. ``batch["label"]`` is the class a crop was centred on, -1 for a
random crop. The crop size is taken from the transforms (or ``size``). Only the recorded coordinates are read, never
the volumes. Like the other drawing samplers it is an endless stream: bound it with ``batches=``.

The loader packs the chunks of each row, volume and mask side by side, into ``_pack.<columns>.bin`` next to the Lance
dataset the first time it is called (this duplicates the stored chunk bytes on disk), and indexes their sizes in a
shared in-memory ``RecordIndex``.

Datasets
--------

Builders choose their volumes' dtype and kind; :doc:`../datasets/kits23` reads the KiTS23 CT data (a manual download).
MedMNIST's 3D variants are fixed 28 x 28 x 28 volumes of about 22 KB and keep their ``Array3D`` feature: chunking
would not help them.
