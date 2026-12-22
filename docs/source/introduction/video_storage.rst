:orphan:

Video storage: MP4 or JPEG
==========================

Video datasets can be cached as a **video store**: clip windows read byte ranges and decode on CPU or CUDA. Pick the layout
when you build the dataset:

.. code-block:: python

    from stable_datasets.storage import VideoStorage
    from stable_datasets.video import SomethingSomethingV2

    ds = SomethingSomethingV2(split="train", storage=VideoStorage(fps=7.5, short_edge_px=384))
    ds = SomethingSomethingV2(
        split="train",
        storage=VideoStorage(codec="h264", profile="baseline", short_edge_px=384, keyint=16, crf=23),
    )
    ds = SomethingSomethingV2(
        split="train",
        storage=VideoStorage(codec="h264", profile="high", short_edge_px=384),
    )
    ds = SomethingSomethingV2(split="train", storage=VideoStorage(codec="jpeg", fps=15, quality=90))

Profiles ``baseline`` and ``high``
----------------------------------

``profile="baseline"`` (the default for H.264) encodes baseline streams with a per-macroblock-row slice index so the Triton
``gpu_h264`` decoder can run on CUDA. ``profile="high"`` encodes High-profile MP4s decoded by ``NvdecPool`` (whole-clip
NVDEC). ``keyint`` and ``crf`` override profile defaults; they are recorded in store metadata so decoders never guess.

CUDA decode lifecycle helpers ``finish_deferred_h264`` and ``close_pools`` are on ``stable_datasets.codecs`` and
``stable_datasets.loading``.

Decode-only batches
-------------------

.. code-block:: python

    from stable_datasets.loading import ClipWindows

    loader = ds.decode_loader(64, frames=16, stride=2, shuffle=True, device="cpu")
    loader = ds.decode_loader(64, windows=ClipWindows(16, stride=2, mode="uniform", clips=4))

Batches contain decoded frames (layout depends on the decoder) plus ``sample_idx``. Augmentation and fused views belong in
`stable-pretraining <https://github.com/sami-bg/stable-SSL>`_.

Row-wise decode without a store layout still uses ``VideoDecodeConfig`` / ``set_video_decode`` on ordinary video rows.