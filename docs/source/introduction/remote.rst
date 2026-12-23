Remote and object-store bytes
=============================

``open_source(records.files, storage_options=...)`` returns a :class:`~stable_datasets.storage.sources.ByteSource` for
local paths or ``s3://``, ``gs://``, ``az://``, and HTTP(S) URIs (with the ``remote`` extra: ``obstore``). Range reads are
coalesced; optional ``CachedSource`` (see :doc:`cache`) adds a node-local block cache.

Nothing above the byte source changes decode output: the same ``fetch`` / ``decode_batch`` contract applies. Training
loaders that stage packs or mix remote sources live in `stable-pretraining <https://github.com/sami-bg/stable-SSL>`_.

``stage_pack`` / ``stage_files`` in ``stable_datasets.storage.sources`` upload Lance fragments or arbitrary trees when
you need a copy on object storage before repeated training runs.