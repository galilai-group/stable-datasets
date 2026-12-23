Mixing datasets (moved)
=======================

``DatasetMixer`` and weighted multi-source loaders lived in this package; they now live in
`stable-pretraining <https://github.com/sami-bg/stable-SSL>`_. Use that package when several datasets or shard streams
should share one training loader with ``explain()`` and resume state.

This package still provides the Lance stores and byte sources each source reads.