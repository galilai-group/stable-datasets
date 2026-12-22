Volume storage: chunked 3D volumes
==================================

``VolumeStorage`` stores each volume as a grid of compressed chunks (zstd, lz4, zlib, or none). A crop reads only the
chunks it intersects.

.. code-block:: python

    from stable_datasets.images import KiTS23
    from stable_datasets.loading import Foreground
    from stable_datasets.storage import VolumeStorage

    ds = KiTS23(split="train", storage=VolumeStorage(chunk=64, spacing=1.5, compression="zstd"))
    loader = ds.decode_loader(2, sampler=Foreground(classes=[2], p=0.33), shuffle=True)

``examples/volumes.py`` runs decode-only batches on synthetic data. GPU gather and nvcomp helpers are on
``stable_datasets.codecs`` (see :doc:`decode_loading`). Masked 3D pretraining pipelines live in
`stable-pretraining <https://github.com/sami-bg/stable-SSL>`_.