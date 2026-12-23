stable-datasets
===============

.. rst-class:: lead

   Lance-backed datasets for images, time series/audio, and video: explicit storage, materialize, and decode-only loading.

Welcome to the docs for stable-datasets. We recommend Python 3.10+.

.. tab-set::

    .. tab-item:: pip

        .. code-block:: bash

            pip install stable-datasets

    .. tab-item:: from source

        .. code-block:: bash

            git clone https://github.com/sami-bg/stable-datasets-sami.git
            cd stable-datasets-sami
            pip install -e ".[dev,docs]"

Training pipelines (transforms, fused views, ``PlanLoader``, mixing) are documented in
`stable-pretraining <https://github.com/sami-bg/stable-SSL>`_.

Runnable scripts live in the repository's `examples/ <https://github.com/sami-bg/stable-datasets-sami/tree/main/examples>`_ directory.

.. toctree::
   :maxdepth: 2
   :caption: Contents:
   :hidden:

   datasets/index
   introduction/decode_loading
   introduction/materialize
   introduction/reencode
   introduction/mixing
   introduction/auto_materialize
   introduction/auto_tune
   introduction/video_storage
   introduction/volume_storage
   introduction/tile_storage
   introduction/remote
   introduction/cache
   introduction/shards
   introduction/scaling
   introduction/resume
   introduction/fallbacks
   introduction/contributing

.. toctree::
   :maxdepth: 2
   :caption: API Reference
   :hidden:

   modules

Citation
--------

If you find this library useful in your research, please consider citing us:

.. code-block:: bibtex

    @misc{stable-datasets,
      author = {},
      title = {},
      year = {2025},
      howpublished = {}
    }