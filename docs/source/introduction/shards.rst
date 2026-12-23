Raw shard bytes
===============

Tar WebDataset shards and Parquet shards can be opened through helpers on ``stable_datasets.storage``:
``ShardFile``, ``ShardResolver``, ``check_digest``, ``detect_format``, ``open_tar``, ``iter_tar_samples``,
``compression_of``, and the ``parquet_shards`` module (footer-driven row-group reads).

Those APIs read bytes where the data lives; they do not run an augmentation pipeline.

**Iterable shard training** (windowed shard order, transform pipelines, CUDA view fusion, ``explain()``) is in
`stable-pretraining <https://github.com/sami-bg/stable-SSL>`_ ``stream_shards``. To keep a bounded subset, use
``stable_datasets.write_lance`` on samples you have already decoded or on a map-style dataset.