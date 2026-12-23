Auto materialize (removed)
============================

``loader.materialize("separate")`` and ``materialize="in_place"`` on the old training loader are gone. Pick a layout
(``ResizedImageStorage``, ``VideoStorage``, …) and call ``ds.materialize(storage=layout, path=...)`` or
``inplace=True`` before you train. Training loaders in `stable-pretraining <https://github.com/sami-bg/stable-SSL>`_ read
the resulting store.