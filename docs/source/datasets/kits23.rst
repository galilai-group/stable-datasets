KiTS23
======

Overview
--------

KiTS23 is the 2023 Kidney and Kidney Tumor Segmentation challenge: 489
publicly annotated contrast-enhanced abdominal CT volumes with voxel-level
segmentations of kidneys, tumors and cysts. Scan shapes and voxel spacings
vary from case to case. The challenge test labels are withheld, so the
builder has a single ``train`` split.

.. image:: teasers/kits23_teaser.png
   :align: center
   :width: 90%

*The figure is a schematic drawn from a synthetic phantom, not KiTS23 data: three orthogonal slices with kidney (green)
and tumor (red) labels, the chunk grid, and a foreground-centered crop that reads only the chunks it touches.*

The data is not downloaded automatically. Clone
`neheller/kits23 <https://github.com/neheller/kits23>`_, run
``kits23_download_data`` and place the resulting ``dataset`` folder
(``case_*/imaging.nii.gz`` and ``case_*/segmentation.nii.gz``) in the
builder's download directory (``download_dir``, default
``~/.stable-datasets/downloads``) as ``kits23/dataset``. Reading the NIfTI
files needs ``pip install "stable-datasets[volumes]"``.

Data Structure
--------------

Each ``ds[i]`` returns:

.. list-table::
   :header-rows: 1

   * - Key
     - Type
     - Description
   * - ``image``
     - ``numpy.ndarray``
     - CT volume in Hounsfield units, ``int16``, shape ``(slices, H, W)``
   * - ``mask``
     - ``numpy.ndarray``
     - Aligned ``uint8`` segmentation: 0 background, 1 kidney, 2 tumor,
       3 cyst
   * - ``case``
     - ``str``
     - Case id such as ``case_00000``

Usage Example
-------------

.. code-block:: python

    from stable_datasets.images import KiTS23
    from stable_datasets.loading import Foreground
    from stable_datasets.storage import VolumeStorage
    import stable_datasets.transforms as T

    ds = KiTS23(split="train", storage=VolumeStorage(chunk=64, spacing=1.5, compression="zstd"))
    loader = ds.loader(
        2,
        transforms=T.Compose(T.RandomCrop((96, 96, 96), source=["image", "mask"])),
        sampler=Foreground(classes=[2], p=0.33),
        shuffle=True,
    )

See :doc:`../introduction/volume_storage` for the chunked layout.

License and Terms of Use
------------------------

CC BY-NC-SA 4.0 (non-commercial, share-alike); see the
`KiTS23 challenge page <https://kits-challenge.org/2023/>`_.

Source and Citation
-------------------

- Source: https://kits-challenge.org/2023/
- N. Heller et al., *The KiTS21 Challenge: Automatic segmentation of
  kidneys, renal tumors, and renal cysts in corticomedullary-phase CT*,
  arXiv:2307.01984.
