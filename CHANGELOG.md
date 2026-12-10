# Unreleased (v2)

Detailed per-change notes for this release live in the git history; this is the summary.

## Breaking

- `stable_datasets/` is split into layers with no aliases at the old paths: `core/` (dataset class, schema, builders,
  caches, `core/features/`), `storage/` (layouts, `backends/`, `sources/`), `codecs/` (JPEG and H.264 decoders,
  `video_decode`), `transforms/` (ops and fused `kernels/`) and `loading/` (planner, samplers, loaders, `tuning/`).
  `from stable_datasets import ...` is unchanged.
- `MultiView` follows stable-pretraining's view layout: the output is only the views (`{"views": [...]}` or
  `{name: view}`), and every view holds the input keys no branch consumes (`label`, `sample_idx`, metadata), so
  `views[i]["label"]` works. They no longer appear at the top level. `keep_unused=False` still drops them. Loaders
  built on the planner (`pack_loader`, the tile, volume, video and resized stores) name the row index `sample_idx`
  instead of `record`, and give a `MultiView` the same view dicts, with `sample_idx` and `label` inside each view.
- `Solarize(threshold)` is a fraction of the full range in `[0, 1]` on every dtype (uint8 level `t` is `t / 255`), and a
  threshold outside it raises. `torchvision.transforms.RandomSolarize(128)` lowers to `Solarize(128 / 255)`, so it still
  inverts pixels after a resample has turned uint8 into floats.
- `Normalize` scales `uint8` input to `[0, 1]` before `(x - mean) / std` on every path (reference, batched, fused view
  and volume kernels, Triton, JAX), as the fused image kernels always did; before, the reference and volume paths
  normalized the raw 0..255 values, so `Normalize(0.5, 0.5)` gave values up to 509. Other integer dtypes (`int16` CT
  volumes) are cast unscaled.
- `Resize(int)` sets the shorter edge to the size and keeps the aspect ratio, as `torchvision`'s `Resize` does (it made a
  square before); `Resize((h, w))` is still exact. A batch whose images resize to different shapes comes back as a list
  of exact outputs instead of a stacked tensor. `torchvision.transforms.Resize(256)` now lowers to it instead of
  falling back (a `max_size` still falls back). `derive` sizes a stored image's `max_side` from the longer edge.
- Calling a pipeline or op on a collated batch dict (`tf(batch)`) raises `ValueError` pointing to `apply_batch`; it used
  to draw one random parameter for every row. A tensor's rank cannot tell a video clip from a batch of images, so a
  batch is recognised by a source of rank 2 or more beside a `label` or `sample_idx` vector of the same length.
- `PatchMask` (and `PatchMask1D` / `2D` / `3D`) writes the kept patch indices under `mask_visible` by default, the key
  stable-pretraining's MAE reads; `mask_target` was `None`, so nothing was written unless it was named. Pass
  `mask_target=None` to write nothing, or another name to keep an old key.
- A lossy copy has three spellings: `ds.materialize(...)`, `ds.reencode(...)` and `ds.loader(..., materialize=...)`. The
  builder keywords `materialize=`, `path=`, `overwrite=` and `workers=` are gone, and `storage=ResizedImageStorage(...)`
  on a builder raises instead of silently making a lossy copy; `storage=` there picks a canonical layout.
- Caches are Lance datasets only: `storage_format=`, `STORAGE_FORMAT`, the Arrow IPC writer and `ArrowBackend` are gone.
- `stable_datasets.framestore`, its extra and `SharedClipLoader` are removed; video and frame caches are read through
  the storage layouts (`VideoStorage`, `ds.loader()`).
- `VideoStorage` defaults changed: the default `"fast"` preset encodes `keyint=16, crf=23` (it was `keyint=4, crf=18`),
  about 3x smaller. MP4 stores record their preset and profile (video store format 2); one built before is refused with
  a message to rebuild it. Pass `keyint=4, crf=18` for the old encoding.

## Storage and codecs

- `VideoStorage(preset=...)`: `"fast"` (default; Baseline H.264 with a slice index, decoded on CUDA by `gpu_h264`) and
  `"compact"` (libx264 High with CABAC, B-frames and one slice per frame, `keyint=32, crf=23`, no slice index: 15% to
  27% fewer bytes than `"fast"`, decoded on CUDA by NVDEC). `keyint`, `crf` and `profile` override the preset; `fps`
  stays explicit. `storage._video_build` takes `--preset` and `--profile`.
- `NvdecPool` (`codecs.nvdec`): up to 16 Python threads, each with its own CUDA stream and torchcodec NVDEC decoder,
  decode a batch's clips of a `"compact"` store concurrently. `PlanLoader` dispatches on what the store records: `"fast"`
  keeps `gpu_h264`, `"compact"` uses the pool, and with no NVDEC (no CUDA, a CPU `torchcodec`) the CPU workers decode with
  PyAV after one `PerformanceWarning`. `loader.close()` shuts the pool down.
- `loader.explain()` of a video loader reports the store (preset, profile, keyint, crf), the decoder (`gpu_h264`,
  `nvdec_pool`, `cpu_pyav`), why a faster one is not in use, and a hint to align clip starts when `keyint >= 16`.
- `ClipWindows(..., align="keyframe")` (or a frame multiple) starts clips on the store's keyframes.
- A `Storage` class per cache layout: `RowStorage`, `ResizedImageStorage`, `VideoStorage` (GOP-aligned H.264 and
  restart-JPEG clips), `TileStorage` (WSI pyramids), `VolumeStorage` (chunked 3D volumes).
- Byte sources (`ObjectSource` async range reads on `obstore`, `CachedSource`) and record indexes feed the loaders.
- Codecs: JPEG re-coder, parallel pread and volume gather as C helpers shipped in platform wheels, with zero-compile
  CPU fallbacks; GPU JPEG and a Triton H.264 decoder that is bit-exact with ffmpeg.

## Loading and transforms

- `Planner` turns a batch into arrays before any byte is read; `PlanLoader` / `ds.loader(..., device=)` builds batches
  ahead in spawned CPU workers, with elastic exact-step preemption resume.
- `RandomChoice` and `RandomApply` run each branch only on the rows that chose it (parameters sliced to those rows,
  results scattered back) instead of running every branch on the whole batch and blending with `torch.where`; each row
  is bit-identical to the per-sample `apply`, branches with different dtypes promote, and different output shapes come
  back as a list.
- `PatchMask` has two fast paths. With `target == source` (the default) it overwrites the source with the kept tokens,
  the codec decodes only those patches (images, tubelets, volumes, 1D series), and the loader logs once at `INFO` that
  selective decoding replaced the source. With a separate `target` (`PatchMask(target="patches")`) the source is decoded
  in full once, through the same fast decode and fused views, and the mask gathers into `target` in memory: the batch
  holds the dense source, `target` and `mask_visible`. Codec-planned image and video loaders now write `mask_visible`
  too, and a fused dataset view no longer drops the dense source when the mask has its own `target`.
- `cpu_decode_offload=` on `ds.loader(..., device="cuda")` decodes some batches on the CPU workers while the CUDA stream decodes
  the rest, without NVIDIA MPS, for JPEG and H.264 stores: a share in `(0, 1]` is deterministic (the route of batch `k`
  depends on `(seed, epoch, k)` only, so resume stays exact across worker counts), `"auto"` is adaptive and not
  reproducible run to run (it starts on the GPU decoder, raises the CPU share while the training step dominates and the
  workers keep up, and halves it when the consumer waits on them). `explain()` shows both decoders and `decode_stats()` the per-device batch counts;
  `shm_estimate()` budgets compressed and decoded batches.
- Transforms draw their random parameters per batch; fused CPU (numba), CUDA (Triton) and JAX view kernels cover images,
  video clips, EEG / 1D series (`PatchMask(dims=1)`) and 3D volumes (`PatchMask3D`).
- `ToImage` (PIL image, HWC array or uint8 / float tensor to a float32 CHW tensor in `[0, 1]`) and `RGB` (grayscale
  repeated, RGBA drops alpha). `torchvision` `ToTensor`, `v2.ToImage`, `v2.ToDtype(torch.float32, scale=True)` and `v2.RGB`
  lower to them. An op whose per-sample outputs differ in shape now returns a list instead of failing to stack.
- `UniformTemporalSubsample(num_frames, temporal_dim=0)` keeps `torch.linspace(0, T - 1, num_frames).long()` frames of a
  clip (single sample, batched CPU / CUDA tensors, ragged clip lists and JAX arrays). In a `VideoStorage` loader it is
  pushed into decode: the planner reads and decodes only the `num_frames` selected frames of each window (restart-JPEG
  MCUs, or the GOPs they sit in for H.264; CPU and CUDA), spatial ops and tubelet `PatchMask` after it still fuse into
  the view stage, and `explain()` reports the pushdown (`ExplainReport.temporal_pushdown`) or warns with the reason when
  it cannot be pushed. `pytorchvideo.transforms.UniformTemporalSubsample` and any class of that name lower to the native
  op. `VideoStorage.loader` now binds unset op sources to the video column, as the volume loader does.
- Image augmentations missing next to the fused kernels, each one class that runs per sample, batched on CPU / CUDA
  tensors and natively on `jax.numpy` arrays, and agrees with `torchvision.transforms.v2`: `RandomRotation`,
  `RandomAffine`, `RandomPerspective` (one batched `grid_sample` / JAX gather warp, `fill` a fraction of the full range),
  `RandomErasing` (scalar, per-channel or `"random"` value), `RandomInvert` (a `Solarize` with a zero threshold),
  `RandomPosterize`, `RandomEqualize`, `RandomAutocontrast`, `RandomAdjustSharpness`, `RandomChannelPermutation` and
  `RandAugment` (the `torchvision` op space and magnitudes). `GaussianNoise(time_axis=None)` adds noise to images and
  volumes (with `mean=` and `clip=` for series too). Their `torchvision` / `v2` counterparts lower to them, so they
  trail a fused view kernel without a `FusionBreakWarning`, and a `ToImage` right after the crop (`RandomResizedCrop`,
  `ToImage`, `ToDtype(float32, scale=True)`, `Normalize`) no longer leaves `Normalize` outside the view kernel.
- The three GPU image augmentations that trailed Kornia run in a handful of launches, with the same stateless
  randomness (a sample's pixels depend on its seed alone, so resumed runs reproduce them). `GaussianNoise` is one
  Triton kernel on CUDA that hashes the noise in registers and writes `x + std * z + mean` in a single pass (Murmur3 +
  Box-Muller, the values of the torch generator up to float32 rounding). `RandomChannelPermutation` is one Triton
  launch that hashes, ranks and copies. `RandAugment` is two Triton launches per round whatever the mix of ops (a
  statistics kernel for contrast, autocontrast and equalize, then one kernel that resamples, recolours, sharpens or
  copies each image as its op says), fed by one `(B, rounds, 8)` parameter tensor that a batch stager copies once; its
  draw is vectorized, with the geometric matrices looked up per image size. CPU, JAX and no-Triton keep the torch paths
  (`RandAugment` sorts by op there). `RandomRotation`, `RandomAffine` and `RandomPerspective` are one Triton kernel on
  CUDA for `uint8`, `float16`, `bfloat16` and `float32` (source coordinates, bilinear or nearest taps, coverage fill
  blend and the dtype cast in one read and one write, strided inputs read in place) where the torch warp runs two
  `grid_sample`s and a blend. `benchmarks/augmentation_ab.py` measures old against new, stateless against
  stateful, and Kornia and `torchvision` v2, on CUDA and CPU.
- `DatasetMixer` for weighted mixing, `auto_tune(...)` and the planner cost model, and a `PerformanceWarning` once per
  reason whenever a slower fallback path is taken.

## Datasets and materialization

- Datasets are lazy: a split builds on first access, and `ds.materialize(...)` makes a lossy task-specific copy once and
  reuses it (straight from the download when the dataset is not built); `ds.reencode(...)` re-encodes a store fragment
  by fragment.
- `on_error="skip" | "quarantine"` with `max_corrupt_ratio`, raw shard streaming (`stream_shards`, `write_lance`).
- Builders share helpers (`_idx`, `_cifar`, `_cifar_c`, `_arff`, `_uea`, `_dsprites`) instead of per-dataset copies; the
  DSprites variants render from one base class, and UCR no longer silently drops series that fail to parse.
- Removed: `CelebA` and `Places365Small` (unfinished builders).

## Docs

- Guides under `docs/source/introduction/` for each storage layout, materialization, resume, scaling, remote and cached
  sources, shards, mixing and tuning.

# V0.0.0

- file locking for concurrent downloads
- download recovery from partially downloaded files
- datasets:
  - CIFAR10/CIFAR10C
  - CIFAR100/CIFAR100C
  - KMNIST
  - MedMNISTv2
  - FashionMNIST
  - Food101
  - FGVCAircraft
  - TinyImagenet/TinyImagenetC
