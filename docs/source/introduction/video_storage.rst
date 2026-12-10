Video storage: MP4 or JPEG
==========================

Video datasets can be stored, when they are built, as a video store whose samples are clip
windows, read fast from RAM, local disk or network storage and decoded on the GPU and the CPU at once. One argument
picks it:

.. code-block:: python

    from stable_datasets.storage import VideoStorage

    ds = SomethingSomethingV2(split="train", storage="mp4")                    # the defaults
    ds = SomethingSomethingV2(split="train", storage=VideoStorage(fps=7.5, short_edge=384))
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

On the CPU alone, JPEG decodes faster (MP4: about 600 clips/s on the same node). MP4 is decoded on the GPU's CUDA
cores by Triton kernels (``fast.gpu_h264``, bit-exact with ffmpeg; needs Triton 3.6 or newer), with the CPU
joining in.

How an MP4 store is written
---------------------------

Each video is re-encoded once, when the dataset is built, so that reading a clip is cheap:

- **A keyframe every** ``keyint`` **frames** (4), closed GOPs, no B-frames: every window starts on a keyframe and
  decodes only its own frames. Windows start every ``keyint`` frames.
- **The frame rate is fixed when built** (``fps``): a clip's frames are consecutive stored frames, so the stride is
  chosen then (frameskip 4 at 30 fps: ``fps=7.5``). JPEG stores choose the stride when loading.
- **One coded size** (``canvas``, 16:9 at the short edge by default): narrower videos are padded with their edge,
  portrait ones transposed, wider ones scaled to fit; readers return every video in its own size and orientation.
  The GPU decoder and NVDEC reuse their state across videos of one size.
- **A subset of H.264 the GPU decodes in parallel**: baseline profile, one reference frame, a slice per macroblock
  row (each row decodes independently), no deblocking. About 7% more bytes than unconstrained settings.
- **crf** 18 by default (about 40 dB PSNR against the kept frames; ``crf=14``: ~41 dB, ~1.5x the bytes).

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

- ``mode="random"`` (default) draws a start frame per visit; ``"uniform"`` and ``"strided"`` (every ``hop``
  frames) give ``clips`` fixed windows per video, one sampling row each, so an ``EpochSampler`` covers every window
  once per epoch.
- ``codec="mp4"`` reads GOP-aligned byte ranges: a window seeks to the nearest keyframe and fetches only the GOPs it
  needs (``_clips.h264.npz`` indexes the stored blobs, no copy). ``codec="jpeg"`` packs every frame's restart-coded
  scan data in ``_clips.jpeg.bin``, so a window reads its frames, and a ``PatchMask(tubelet_size=t)`` loader fetches
  and decodes only the frames and MCU blocks the kept tubelets touch.
- FAST entries: ``video.h264_cpu_av`` (PyAV; bit-exact planes, pure-Python fallback without PyAV),
  ``video.h264_gpu_triton`` (Triton decode plus torch RGB, within +-1 of the reference), ``video.jpeg_cpu_canvas`` and
  ``video.jpeg_gpu_canvas`` (restart-JPEG canvas decode). The Site-2 view is the existing ``video.dense_clips`` /
  ``video.sparse_patches`` fused path. ``reference=True`` bypasses every FAST path; missing dependencies or a CPU-only
  host fall back to the reference decode.
- The reference RGB conversion is ``yuv420_to_rgb`` (BT.601, limited range, centered bilinear chroma).
- Not in the planner path yet: NVDEC / torchcodec decode. The Triton entries are covered host-side only (no GPU in
  CI).
