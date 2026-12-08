Tile storage: slides as a grid of tiles
=======================================

A whole-slide image (WSI) is a pyramid of huge images (often 100,000 x 200,000 pixels at level 0) that is mostly glass.
``TileStorage`` stores each pyramid level as a grid of restart-coded JPEG tiles, one Lance row per tile, with the
tile's position, its resolution and its tissue fraction. A loader then samples tiles of tissue at a chosen
resolution and decodes only the part of a tile a crop covers.

.. code-block:: python

    from stable_datasets.images import CAMELYON16
    from stable_datasets.loading import Tissue
    from stable_datasets.storage import TileStorage
    from stable_datasets.transforms import Compose, Flip, Normalize, RandomCrop

    ds = CAMELYON16(split="train", storage=TileStorage(tile=512, levels=(1, 2), min_tissue=0.05))
    loader = ds.loader(64, transforms=Compose(RandomCrop(224), Flip(), Normalize()),
                       mpp=0.5, sampler=Tissue(min_fraction=0.5), workers=4)

``examples/tiles.py`` runs the same steps offline on a synthetic slide.

The store
---------

``TileStorage(tile=512, levels=None, quality=90, min_tissue=0.0, saturation=None, reader="auto")``. A dataset whose
``image`` column holds slides (and optionally a ``mask`` column) is written with one row per tile and level:

==============================  ============================================================================
Column                          Content
==============================  ============================================================================
``slide``, ``level``            the slide's name; the pyramid level in the source (0 = finest)
``mpp``                         microns per pixel of the level (``mpp`` of the example times the downsample)
``row``, ``col``, ``y``, ``x``  grid position of the tile and its pixel origin at the level
``height``, ``width``           tile size (``tile``, or less at a slide's right and bottom edge)
``tissue``                      the fraction of the tile that is tissue
``image``                       the tile as a restart-coded JPEG (one restart marker per MCU)
``mask``                        the mask tile on the same grid, a lossless PNG (all zero when a slide has none)
others                          the example's other columns (the slide's ``label``)
==============================  ============================================================================

A slide's ``image`` and ``mask`` are a path (read with ``tifffile``, else OpenSlide; ``reader=`` forces one), a list of
NumPy pyramid levels (finest first), or one array or PIL image. The readers are optional: without them reading a TIFF
raises an ``ImportError`` naming ``pip install tifffile imagecodecs`` or ``openslide-python``. ``levels`` selects source
levels, ``min_tissue`` drops mostly empty tiles when writing. The microns per pixel of level 0 come from the file
(TIFF resolution tags, OpenSlide's ``mpp-x``) or the example's own ``"mpp"``, which takes precedence; unknown is NaN.

* **Lossless where possible.** A tile that the source stores as exactly the same YCbCr JPEG tile is re-coded to restart
  markers without decoding it: the pixels are those of the source. Other tiles (a different tile size, other
  compression, the slide's edge) are encoded once at ``quality``.
* **Aligned lossless masks.** Mask tiles are PNG on the image's grid, so a label survives exactly, whatever its value.
* **Tissue.** A pixel is tissue when its HSV saturation exceeds ``saturation`` (default: Otsu's threshold over the
  slide's coarsest level, never below 15). The fraction is stored per tile, so choosing a threshold later needs no
  re-read of the slides.

Loading
-------

``ds.loader(batch_size, transforms=..., level=None, mpp=None, full_tiles=True, sampler=None, ...)`` returns a
:class:`~stable_datasets.loading.PlanLoader` over the tiles of one level: ``level=`` as in the source, or ``mpp=`` (the
stored level within ``mpp_tol`` of it; default the finest). ``full_tiles`` leaves out the partial tiles at the edge. A
request that matches nothing raises with the stored ``(level, mpp)`` pairs. Without a sampler every tile is visited once
per epoch.

``Tissue(min_fraction=0.5, background=0.0)`` draws tiles uniformly among those with at least ``min_fraction`` tissue
(``background`` is the share drawn from the others). It also works on any ``SamplingIndex`` with a ``tissue`` column.

Two read paths, chosen from the transforms:

* **Image only** (the default). The planner reads each tile through the
  :class:`~stable_datasets.storage.record_index.RecordIndex` and the fused decode stage: a crop reads only the
  restart segments of the MCUs it covers and decodes only those (``loader.explain(analyze=True)`` reports the bytes read
  and MCUs decoded). The fused view stage applies. Crops stay inside their tile. Batches hold ``image`` (uint8 before
  ``Normalize``), ``label`` and the tile's ``sample_idx``.
* **Image and mask** (``source=["image", "mask"]`` on an op). Whole tiles of both columns are decoded (a PNG mask has no
  partial decode) and the fused ``img2d.paired_spatial`` view crops them together: bilinear for the image, nearest for
  the mask, so a mask never gains a label.

  .. code-block:: python

      RandomResizedCrop(224, source=["image", "mask"], interpolation={"mask": "nearest"})

The tile column is a Lance blob column, so the first ``loader`` call only indexes it: the planner addresses each tile by its
byte offset in the Lance data files, as with ``ResizedImageStorage``, and nothing is copied.

Notes
-----

* A decoded patch equals the same region read from the slide at that level (``OpenSlide.read_region``, ``tifffile``) when
  the tile has full-resolution chroma; with 4:2:0 chroma the partial decode upsamples chroma per MCU (as ``nvJPEG``
  does), so pixels differ from a whole-tile ``libjpeg`` decode at sharp colour edges by a few levels, luma exactly.
* Tiles are never stitched: a crop is inside one tile, so sample ``tile`` larger than the crop.
