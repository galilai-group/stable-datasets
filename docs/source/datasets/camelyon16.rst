CAMELYON16
==========

.. raw:: html

   <p style="display: flex; gap: 10px;">
   <img src="https://img.shields.io/badge/Task-Whole--slide%20Classification%20%2F%20Segmentation-blue" alt="Task: WSI classification and segmentation">
   <img src="https://img.shields.io/badge/Classes-2-green" alt="Classes: 2">
   <img src="https://img.shields.io/badge/Slides-399-orange" alt="Slides: 399">
   <img src="https://img.shields.io/badge/License-CC0%201.0-lightgrey" alt="License: CC0 1.0">
   </p>

Overview
--------

CAMELYON16 (Bejnordi et al., 2017) contains 399 whole-slide images (WSIs) of H&E-stained sentinel lymph node sections
of breast cancer patients from two Dutch centers, with pixel-level annotations of the metastases. A slide is a pyramid of
levels (level 0 is 0.226-0.243 microns per pixel and often 100,000 x 200,000 pixels), mostly glass.

- Train: 270 slides (160 ``normal_NNN``, 110 ``tumor_NNN``), each tumor slide with a ground-truth mask
- Test: 129 slides (``test_NNN``), labelled by the challenge's ``reference.csv``

The dataset is stored as tiles (see :doc:`../introduction/tile_storage`), so ``ds[i]`` is one tile of one pyramid level.

.. image:: teasers/camelyon16_teaser.png
   :align: center
   :width: 90%

*The figure is a schematic drawn from a synthetic slide, not CAMELYON16 data: the tile grid on three pyramid levels (green:
tiles ``Tissue`` samples), and image and mask crops on one grid.*

Download
--------

The slides are about 700 GB and are not downloaded for you. Get them from the
`challenge page <https://camelyon16.grand-challenge.org/Data/>`_ (also on GigaDB and the AWS Open Data registry) and
unpack them into ``<download_dir>/camelyon16/`` (``download_dir`` defaults to ``~/.stable-datasets/downloads``). Any
folder layout works if the files keep their names: ``normal_NNN.tif`` and ``tumor_NNN.tif`` (train), ``test_NNN.tif``
(test), ``<slide>_mask.tif`` (masks) and ``reference.csv`` (test labels). Reading them needs
``pip install tifffile imagecodecs``, or ``openslide-python`` with the OpenSlide library. A missing folder or file
raises an error that says what to download.

Data Structure
--------------

When accessing an example using ``ds[i]``, you will receive a dictionary with the following keys:

.. list-table::
   :header-rows: 1
   :widths: 20 20 60

   * - Key
     - Type
     - Description
   * - ``image``
     - ``PIL.Image.Image``
     - ``tile`` x ``tile`` RGB tile (512 by default; smaller at a slide's right and bottom edge)
   * - ``mask``
     - ``numpy.ndarray``
     - the metastasis mask of the same tile (all zero for a normal slide)
   * - ``label``
     - int
     - slide label: ``0`` = ``normal``, ``1`` = ``tumor``
   * - ``slide``, ``level``, ``mpp``
     - str, int, float
     - source slide, its pyramid level and the microns per pixel of the level
   * - ``row``, ``col``, ``y``, ``x``, ``height``, ``width``
     - int
     - position and size of the tile at its level
   * - ``tissue``
     - float
     - fraction of the tile that is tissue

By default levels 1 and 2 (about 0.45 and 0.9 microns per pixel) are stored, in 512 x 512 tiles with at least 5% tissue.

Usage Example
-------------

.. code-block:: python

    from stable_datasets.images import CAMELYON16
    from stable_datasets.loading import Tissue
    from stable_datasets.storage import TileStorage
    from stable_datasets.transforms import Compose, Flip, Normalize, RandomCrop

    ds = CAMELYON16(split="train", storage=TileStorage(tile=512, levels=(1,), min_tissue=0.1))
    loader = ds.loader(64, transforms=Compose(RandomCrop(224), Flip(), Normalize()), sampler=Tissue(0.5), workers=4)

References
----------

- Challenge: https://camelyon16.grand-challenge.org/
- Data: https://camelyon16.grand-challenge.org/Data/
- Paper: https://jamanetwork.com/journals/jama/fullarticle/2665774
- License: CC0 1.0

Citation
--------

.. code-block:: bibtex

    @article{bejnordi2017diagnostic,
      title   = {Diagnostic Assessment of Deep Learning Algorithms for Detection of Lymph Node Metastases in Women With Breast Cancer},
      author  = {Ehteshami Bejnordi, Babak and others},
      journal = {JAMA},
      volume  = {318},
      number  = {22},
      pages   = {2199--2210},
      year    = {2017},
      doi     = {10.1001/jama.2017.14585}
    }
