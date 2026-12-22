Scaling decode loading
======================

``DecodeLoader`` runs in the main process: one iterator, optional ``device="cuda"`` decode, no ``workers=`` pool. Throughput
comes from coalesced byte reads (:doc:`remote`, :doc:`cache`), GPU JPEG/H.264 decoders, and layout choice (restart JPEG,
H.264 baseline with slice index, volume chunk size).

For multi-process training loaders with CPU decode workers, GPU view fusion, and prefetch tuning, use
`stable-pretraining <https://github.com/sami-bg/stable-SSL>`_.

``ResizedImageStorage``, ``TileStorage``, and ``VideoStorage`` layouts each expose a decode session tuned to their bytes.
Profile ``baseline`` vs ``high`` on ``VideoStorage`` trades slice-indexed GOP decoding (Triton) against whole-clip NVDEC
(high profile).