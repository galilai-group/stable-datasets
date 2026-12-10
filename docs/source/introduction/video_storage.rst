Video storage: MP4 or JPEG
==========================

Video datasets can be stored, when they are built, as a video store whose samples are clip
windows, read fast from RAM, local disk or network storage and decoded on the GPU and the CPU at once. One argument
picks it:

.. code-block:: python

    from stable_datasets.storage import VideoStorage

    ds = SomethingSomethingV2(split="train", storage="mp4")                    # the defaults (preset "fast")
    ds = SomethingSomethingV2(split="train", storage=VideoStorage(fps=7.5, short_edge=384))
    ds = SomethingSomethingV2(split="train", storage=VideoStorage("compact", fps=7.5, short_edge=384))
    ds = SomethingSomethingV2(split="train", storage=VideoStorage(codec="jpeg", fps=15))

    clips = ds.set_video_decode(num_frames=16, resize=224)   # each sample: a 16-frame window

The storage settings are part of the cache key, so each choice is its own cache, and a dataset never switches
format by itself (no size check decides it). A builder can set a default with its ``STORAGE`` class attribute.
``storage=`` takes any layout of ``stable_datasets.storage``: ``"frames"`` gives the WebP frame layout.

Which to choose
---------------

Measured on an H100 node (23 usable CPUs) with Kinetics-400 at 7.5 fps, 384 px short edge, the whole-frame loader
alone delivering 224 x 224 clips of 16 frames:

=========================  =================  ================  ==================================================
Store                      Size               Loader, clips/s   What it allows
=========================  =================  ================  ==================================================
``mp4`` (default)          1x (~the source)   4,131             compact; any decoder reads it (GPU, NVDEC, ffmpeg)
``jpeg``                   ~2x at the fps     3,369             partial decoding (token loader); any frame stride
=========================  =================  ================  ==================================================

On the CPU alone, JPEG decodes faster (MP4: about 600 clips/s on the same node). MP4 is decoded on the GPU: a
``"fast"`` store by Triton kernels on the CUDA cores (``codecs.gpu_h264``, bit-exact with ffmpeg; needs Triton 3.6 or
newer), a ``"compact"`` one by NVDEC, the GPU's video engine (see :ref:`video-presets`).

.. _video-presets:

Presets: ``"fast"`` and ``"compact"``
-------------------------------------

``VideoStorage(preset=...)`` picks how an MP4 store is encoded, and so how it is decoded when loaded on a CUDA device.
Nothing else changes: the same ``fps``, ``short_edge`` and ``canvas`` apply to both.

==============  ==========================  ===========  ======================================================
``preset``      H.264                       keyint, crf  decoded on ``device="cuda"`` by
==============  ==========================  ===========  ======================================================
``"fast"``      Baseline (CAVLC, no         16, 23       ``gpu_h264`` (Triton): 2.4x to 3.1x faster than NVDEC,
(default)       B-frames, no deblocking),                but it runs on the GPU's SMs, shared with the model
                one slice per macroblock
                row, plus a slice index
``"compact"``   High (CABAC, B-frames,      32, 23       ``NvdecPool``: the video engine, so the model keeps
                closed GOPs), one slice                  its SMs (1% to 10% training slowdown, against 32% to
                per frame, no slice index                69% for ``gpu_h264``); 15% to 27% fewer bytes
==============  ==========================  ===========  ======================================================

Both presets are standard MP4s that ffmpeg, PyAV and NVDEC read. ``keyint``, ``crf`` and ``profile`` (``"baseline"``
or ``"high"``) override the preset's value, and ``None`` keeps it; ``fps`` has no preset (``None`` keeps every frame, as
before, ``fps=7.5`` is every 4th frame of a 30 fps video):

.. code-block:: python

    VideoStorage(fps=7.5, short_edge=384)                              # fast: baseline, keyint 16, crf 23
    VideoStorage("compact", fps=7.5, short_edge=384)                   # compact: High, keyint 32, crf 23
    VideoStorage("compact", keyint=16, crf=20)                         # compact, with a keyframe every 16 and a higher quality
    VideoStorage(keyint=4, crf=18)                                     # the previous defaults of the fast preset

The store records what it holds (``preset``, ``profile``, ``slice_index``, ``keyint``, ``crf`` in its schema
metadata, read by ``storage._mp4_store.store_info``), so the loader picks its decoder from the store and never guesses:

``device="cuda"``, a ``"fast"`` store
    ``gpu_h264`` (Triton), as before.

``device="cuda"``, a ``"compact"`` store
    ``NvdecPool``: a pool of up to 16 Python threads, each with its own CUDA stream and its own torchcodec NVDEC
    decoder, decoding the batch's clips concurrently (one NVDEC thread alone is latency bound and never reaches the
    hardware's throughput). The pool is shared by the process and ``loader.close()`` shuts it down; a later decode
    starts a new one. A clip reads its whole video (a B-frame stream is not addressable per frame) and seeks to the
    closed GOP it starts in.

no CUDA device, or no CUDA build of ``torchcodec``
    The CPU workers decode with PyAV (both presets), after one ``PerformanceWarning`` that names what is missing and
    how to fix it. ``loader.explain()`` shows the same under ``video decoder fallback``.

``loader.explain()`` reports the store, the decoder in use and the fallback if any:

.. code-block:: text

    video store: preset='compact', profile=high (CABAC, B-frames, no slice index), keyint=32, crf=23
    video decoder: nvdec_pool (up to 16 threads, a CUDA stream and NVDEC decoder each)
    video hint: clips start on any frame but the store has a keyframe every 32, so each decodes up to 31 leading frames it drops; ClipWindows(..., align='keyframe') starts them on keyframes

A clip that starts off a keyframe decodes up to ``keyint - 1`` leading frames it then drops, which grows with
``keyint``. ``ClipWindows(frames, stride, align="keyframe")`` starts every clip on a keyframe of the store it reads
(``align=8``: on a multiple of 8 frames); random starts stay uniform among the aligned ones.

A store built before the presets (video store format 1) is refused with a message to rebuild it.

How an MP4 store is written
---------------------------

Each video is re-encoded once, when the dataset is built, so that reading a clip is cheap:

- **A keyframe every** ``keyint`` **frames** (the preset's: 16 for ``"fast"``, 32 for ``"compact"``), closed GOPs: a
  window decodes only the GOPs it touches. ``ClipWindows(..., align="keyframe")`` starts windows on keyframes, and the
  backend's fixed windows start every ``keyint`` frames.
- **The frame rate is fixed when built** (``fps``): a clip's frames are consecutive stored frames, so the stride is
  chosen then (frameskip 4 at 30 fps: ``fps=7.5``). JPEG stores choose the stride when loading.
- **One coded size** (``canvas``, 16:9 at the short edge by default): narrower videos are padded with their edge,
  portrait ones transposed, wider ones scaled to fit; readers return every video in its own size and orientation.
  The GPU decoder and NVDEC reuse their state across videos of one size.
- ``"fast"``, **a subset of H.264 the GPU decodes in parallel**: baseline profile (CAVLC), one reference frame, no
  B-frames, a slice per macroblock row (each row decodes independently), no deblocking (``-tune fastdecode``). The
  ``"compact"`` preset needs 15% to 27% fewer bytes. It is a standard MP4: ffmpeg, PyAV and NVDEC read it like any
  other. The store also keeps a
  *slice index* (``_clips.h264.slices.npy``: each slice's payload offset, size, data bit and qp, in the order of the
  frames), so the GPU path never parses a bitstream on the host. A stream outside the subset (CABAC, B-frames,
  deblocking, one slice per frame, several coded sizes in one batch) is decoded by libavcodec instead, with one warning.
- ``"compact"``, **libx264 High** with CABAC, 3 B-frames, one slice per frame and closed GOPs, and no slice index.
- **crf** 23 by default in both presets (``crf=18, keyint=4``, the previous defaults, kept about 40 dB PSNR
  against the source frames at several times the bytes).

JPEG stores keep every frame as a JPEG with a restart marker after each MCU for partial decoding.

Clip loaders
------------

``ds.loader(batch_size, frames=16, ...)`` on a video store plans each batch of clips through the same
``Planner`` / ``PlanLoader`` / ``FAST`` stack as images. Windows come from ``ClipWindows``:

.. code-block:: python

    from stable_datasets.loading import ClipWindows
    from stable_datasets.transforms import Compose, PatchMask, RandomResizedCrop

    loader = ds.loader(
        64,
        frames=16,
        stride=2,
        transforms=Compose(RandomResizedCrop((224, 224)), PatchMask(patch_size=16, tubelet_size=2, num_keep=98)),
        shuffle=True,
    )
    windows = ClipWindows(16, stride=2, mode="uniform", clips=4)       # 4 evenly spaced clips per video
    loader = ds.loader(64, windows=windows)   # `windows=` overrides frames/stride; the default sampler is an EpochSampler

A tubelet ``PatchMask`` overwrites the clip with its tokens, so only the kept frames and blocks are decoded (the loader
logs that once at ``INFO``). ``PatchMask(..., tubelet_size=2, target="tokens")`` keeps the dense clip under ``video``
next to the tokens: the clip is decoded in full once and the tubelets are gathered from it.

- ``mode="random"`` (default) draws a start frame per visit; ``"uniform"`` and ``"strided"`` (every ``hop``
  frames) give ``clips`` fixed windows per video, one sampling row each, so an ``EpochSampler`` covers every window
  once per epoch.
- ``codec="h264"`` reads GOP-aligned byte ranges from a ``"fast"`` store: a window seeks to the nearest keyframe and
  fetches only the GOPs it needs (``_clips.h264.npz`` indexes the stored blobs, no copy). A ``"compact"`` store has one
  unit per video (``Mp4Clips``, ``_clips.mp4-clips.npz``): the window reads the whole MP4 and the decoder seeks to its
  GOP. ``codec="jpeg"`` stores every frame as a blob and ``_clips.jpeg.npz`` / ``_clips.jpeg.frames.npy`` index their
  restart-coded scan data in place, so a window reads its frames, and a ``PatchMask(tubelet_size=t)`` loader fetches
  and decodes only the frames and MCU blocks the kept tubelets touch.
- ``UniformTemporalSubsample(num_frames)`` picks the frames a model sees from the window, and a video loader pushes
  that choice into decode: the planner draws the same ``torch.linspace(0, frames - 1, num_frames).long()`` positions
  inside every window and reads and decodes only those frames, so ``frames`` is the window to sample from, not what is
  decoded:

  .. code-block:: python

      from stable_datasets.transforms import Compose, RandomResizedCrop, UniformTemporalSubsample

      loader = ds.loader(32, frames=64, transforms=Compose(UniformTemporalSubsample(8), RandomResizedCrop((224, 224))))
      print(loader.explain())   # "temporal: UniformTemporalSubsample(num_frames=8) @ 0 pushed into video decode ..."

  A JPEG store decodes the MCUs of the 8 frames only. An MP4 store converts only those 8 frames to RGB, but a
  P-frame needs the frames since its keyframe, so each selected frame's GOP prefix (up to ``keyint - 1`` frames) is still
  entropy-decoded and read. ``RandomResizedCrop``, ``Flip``, ``ColorJitter``, ``Normalize`` and ``PatchMask`` after
  (or before) it fuse as without it. The op is pushed down when it is the only one in the pipeline, ``temporal_dim=0``,
  and nothing before it reads across frames (``ColorJitter(contrast_pivot="view")`` or an unrecognized callable
  does); otherwise it runs on the decoded clip and ``explain()`` warns with the reason. A window shorter than
  ``num_frames`` (frames repeat) decodes the whole window. ``pytorchvideo``'s ``UniformTemporalSubsample`` (or any
  class of that name, with ``num_samples`` / ``num_frames`` and a ``temporal_dim`` on the frame axis) is lowered to
  the native op.
- FAST entries: ``video.mp4_cpu_av`` (PyAV seeks the clip's GOP in the whole MP4 of a ``"compact"`` store) and
  ``video.mp4_nvdec_pool`` (``NvdecPool``, approximate: NVDEC's own colour conversion), ``video.h264_cpu_av`` (PyAV, required; bit-exact planes, RGB of each clip's box in one numba pass), ``video.h264_gpu_triton`` (a CPU worker builds the batch's slice table from the slice index;
  the main process copies the bytes to the device once, removes the emulation prevention bytes there, parses all
  slices with one 8-lane kernel per slice, reconstructs the GOPs step by step and writes the RGB canvas with one
  fused kernel; scratch buffers are pooled across batches; within +-1 of the reference), ``video.jpeg_cpu_canvas`` and
  ``video.jpeg_gpu_canvas`` (restart-JPEG canvas decode). The view stage is the existing ``video.dense_clips`` /
  ``video.sparse_patches`` fused path (on the CPU, a numba ``roi_align`` over the uint8 canvas, equal to torchvision's
  up to float rounding and about twice as fast). ``reference=True`` bypasses every FAST path; missing dependencies or a CPU-only
  host fall back to the reference decode.
- The reference RGB conversion is ``yuv420_to_rgb`` (BT.601, limited range, centered bilinear chroma).
- The Triton decode kernels and NVDEC need a GPU: CI covers the data movement kernels (escape-byte removal, the RGB
  canvas, the buffer pool) with Triton's interpreter, the pool's threads, streams and shutdown with a fake NVDEC backend
  on the CPU, and the ``@pytest.mark.gpu`` tests cover the decode against ffmpeg.
