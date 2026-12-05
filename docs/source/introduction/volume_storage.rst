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

``vol3d.chunk_crop_norm`` is the ``FAST`` view path of 3D flips, one 3D ``RandomCrop`` and ``Normalize``:
it gathers the crop out of the decoded chunks and normalizes in one fused kernel (torch on CPU or CUDA,
``torch.compile`` when requested), equal to ``reference=True`` within 1e-5. ``gpu_decode=True`` decompresses chunks
on the GPU when NVIDIA ``nvcomp`` is installed (``workers=0``), and falls back to the CPU decompressors with a
warning when it is not.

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
