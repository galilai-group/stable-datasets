Resume and randomness
=====================

``DecodeLoader`` uses :class:`~stable_datasets.loading.sampling.EpochSampler` for ordered epochs when ``shuffle=False``.
With ``shuffle=True``, epoch order is deterministic from ``seed`` and ``epoch`` but ``DecodeLoader`` is a single-process
iterator without worker-pool checkpointing.

Exact mid-epoch resume across workers, stratified mixing, and shard-stream cursors are implemented in
`stable-pretraining <https://github.com/sami-bg/stable-SSL>`_ ``PlanLoader`` and ``stream_shards``.

For reproducible decode-only smoke tests, fix ``seed`` and ``epoch`` on ``decode_loader`` and avoid callables that draw
from global ``random`` / ``numpy`` state outside the sampler.