:orphan:

Tile storage: slides as a grid of tiles
=======================================

Whole-slide images are stored as restart-coded JPEG tiles per pyramid level. ``TileStorage`` writes one Lance row per tile
with grid position, microns-per-pixel, and tissue fraction.

.. code-block:: python

    from stable_datasets.images import CAMELYON16
    from stable_datasets.loading import Tissue
    from stable_datasets.storage import TileStorage

    ds = CAMELYON16(split="train", storage=TileStorage(tile=512, levels=(1, 2), min_tissue=0.05))
    loader = ds.decode_loader(64, mpp=0.5, sampler=Tissue(min_fraction=0.5), shuffle=True)

``examples/tiles.py`` runs the same steps offline on a synthetic slide. Training transforms (random crops fused with decode)
are applied in `stable-pretraining <https://github.com/sami-bg/stable-SSL>`_; this package decodes the bytes each plan
selects.