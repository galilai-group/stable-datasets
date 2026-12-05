# Unreleased

- **Breaking:** `stable_datasets/` is reorganized into layers, with no aliases left at the old paths. `core/` holds the
  dataset class, schema, builders, caches, materialization and loading entry points (`core/features/` replaces
  `features/`); `storage/` also holds `backends/` and `sources/` (with `csrc/pread_many.c`); `codecs/` gains the GPU JPEG
  and H.264 decoders and `video_decode` (from `fast/`); `transforms/kernels/` holds the rest of `fast/` (registry, fused
  view kernels, JAX backend); `loading/` gains `samplers`, `iterable` and `tuning/`. `from stable_datasets import ...`
  is unchanged. The unused TLA+ specs under `storage/` are removed, and the test folders follow the new layout
  (`tests/codecs`, `tests/kernels`, `tests/core/features`, `tests/storage/{backends,sources}`, `tests/loading/tuning`).

- `infer_storage` aligns the chunks of a `VolumeStorage` to the cubelets of a 3D `PatchMask` (with or without a crop)
  (`stable_datasets/core/auto.py`, `stable_datasets/tests/loading/test_auto_materialize.py`)

- Unified `PatchMask(dims=1)` is fused exactly like `PatchMask1D` (`stable_datasets/transforms/kernels/timeseries.py`,
  `stable_datasets/transforms/explain.py`, `stable_datasets/tests/loading/test_series_site1.py`): the `ts1d` kernel
  (`_fold_stage` / `_fold_run`), `explain()` (`view_1d_fused`) and the Site-1 sparse byte-range `SeriesPack` read
- EEG / `ts1d` on `device="cuda"`: no stream-synchronising copies and a smaller supply bottleneck
  (`stable_datasets/transforms/kernels/timeseries.py`, `stable_datasets/loading/stages.py`, `stable_datasets/loading/series.py`,
  `stable_datasets/storage/series_pack.py`, `stable_datasets/tests/kernels/test_ts1d_device.py`,
  `stable_datasets/tests/loading/test_pin_ahead.py`)
  - every per-batch parameter of a fused chain (starts, noise seeds and std, scale factors, `patch_idx`, norm weight and
    bias) rides the one packed pinned `stage_trailing` upload instead of a pageable `torch.as_tensor` each, and the
    fitted-scaler statistics and the NanFill constant no longer build device tensors from host scalars
  - a 1D `PatchMask` chain ships only the kept patches (a quarter of the bytes at 75% masking): the worker computes the
    NanFill / `InstanceNorm1D` statistics over the full window, gathers the patches into a shared-memory batch, and the
    device applies the affine, noise and mask-value steps to the gathered patches
  - `SeriesPack.read` allocates a dense hand-off window in shared memory in the worker, so nothing is copied when the
    batch is put on the result queue; a CUDA loader pins batches on a small thread pool (`pin_ahead`) instead of the
    `DataLoader` pin thread, so the copies out of shared memory overlap; only for batches of 16 MB or more
    (`PIN_AHEAD_MIN_BYTES`, A6000 A/B: 1.26x at 32 MB), smaller ones keep `DataLoader(pin_memory=True)`, which won or
    tied every 3-9 MB cell; a bare `device="cuda"` is resolved to `torch.cuda.current_device()` for the pin threads

- Video CPU Site-2 on the fused numba views, and the overnight cross-PR seams
  (`stable_datasets/transforms/kernels/views/cpu.py`, `stable_datasets/transforms/kernels/views/runners.py`, `stable_datasets/codecs/video.py`,
  `stable_datasets/tests/kernels/test_cpu_video_views.py`)
  - dense clips and sparse tubelet `PatchMask` run on the CPU through `view_dense_clips` / `view_sparse_clips` /
    `view_tubelets`: bilinear `roi_align` (the GPU / reference coordinate math, within 1/255), flip, color jitter,
    grayscale, solarize, normalize and the direct tubelet gather from the uint8 canvas are one pass into the final
    output, with no float `[B, T, 3, H, W]` intermediate; a clip's frames share one box / flip / jitter draw, so the taps
    are computed once per clip; outputs are allocated in shared memory inside `DataLoader` workers
  - the resample uses 4-row fused vertical passes and unsigned-index horizontal taps (about 16x and 2x faster than the
    first fused version); `yuv420_to_rgb_into` caches chroma-row blends (bit-identical output)
  - unified `PatchMask(dims=1)` is fused exactly like `PatchMask1D`: the `ts1d` kernel (`_fold_stage` / `_fold_run`),
    `explain()` (`view_1d_fused`) and the Site-1 sparse byte-range `SeriesPack` read
  - CUDA loaders pin their batches through `pin_ahead` (3 threads): the volume chunk-bytes batch (shared or pinned
    `empty_bytes` staging), the Restart-JPEG `JpegClipBatch` and the `H264Batch` are pinned whole, plain or packed, and
    already-pinned staging is not copied again (`stable_datasets/tests/loading/test_pin_ahead_seams.py`)
  - CPU view kernels compile with `fastmath={"nnan", "ninf", "nsz", "arcp"}` so a worker that loads a kernel from the
    numba cache computes the bits of the process that compiled it
  - `infer_storage` aligns the chunks of a `VolumeStorage` to the cubelets of a 3D `PatchMask` (with or without a crop)

- Fused 3D volume decode: `VolumeStorage` batches are built by one native pass per sample and the GPU path has no host
  round trips (`stable_datasets/codecs/csrc/volume_gather.c`, `stable_datasets/transforms/kernels/volume_triton.py`,
  `profiling/vol3d_bench.py`, `stable_datasets/tests/storage/test_volume_fused.py`,
  `stable_datasets/tests/storage/test_volume_gpu.py`)
  - CPU: touched chunks are decompressed once into a per-thread arena (libzstd through ctypes, GIL released) and the crop,
    flips, cast, scalar `Normalize` (bit-exact lookup table for 1- and 2-byte dtypes) and the `PatchMask3D` cubelet gather
    are written straight into the output tensors, which workers allocate in shared memory; the old per-axis gather path
    stays as the fallback (no C compiler, unsupported dtype or pipeline)
  - GPU: `vol3d` Site-2 kernels build crop and cubelet indices on the device from one packed pinned upload (no
    `(B, S, P)` host index, no pageable copies, no `.all()` sync); `gpu_decode=True` decompresses with nvcomp into one
    device arena and gathers with one Triton launch per array instead of copying each chunk back to the CPU;
    `device_param` uploads (e.g. the mask's `patch_idx`) go through pinned memory with a non-blocking copy, so a
    batch makes no stream-synchronising pageable copy
  - zero-copy reads: `LocalSource.map_ranges` memory-maps the store files (cached per process within half the open-file
    cap, kept alive by the batch that uses them) and the native gather reads raw and zstd chunks straight from the
    mapping; volume batches that still need a buffer use a per-thread scratch buffer instead of a fresh allocation
  - `device="cuda"` is fast by default: CPU workers (or the calling process for `workers=0`) only read each batch's chunk
    bytes into a pinned, reused staging tensor; the CUDA prefetch stream runs nvcomp zstd (or raw chunks) plus the
    Triton gather/flip/normalise/`PatchMask3D` kernels with no `pin_memory()` per batch and no stream sync, with no
    `gpu_decode=True` needed (it now works with `workers>0`); stores without nvcomp (zstd) or with unsupported
    pipelines fall back to the CPU workers, and `explain()`/`analyze()` name the active GPU stage
  - `workers > 0` with only raw volume columns keeps the CPU workers' native gather (`gpu_gather_ok(..., workers)`);
    shipping whole raw chunks over worker IPC and H2D was 0.36x (masked) / 0.74x (dense) on an L40S. `workers=0`
    (raw or zstd) and zstd with any `workers` still use the GPU gather
  - nvcomp 5.x and 6.x: zstd frames decode as `BitstreamKind.RAW` through either the list (5.x) or `BatchArray` (6.x)
    API; a failed GPU decode falls back to CPU zstd with a `PerformanceWarning` naming the exception, never silently
  - `volume_triton._kernel` is cached per `TRITON_INTERPRET` setting, so switching the variable never returns a stale
    kernel
  - `profiling/vol3d_bench.py`: dense and masked 3D benchmark against Torch mmap / full / patch-only / zstd baselines

- 3D volumetric patch masking and one unified `PatchMask` (`docs/source/introduction/volume_storage.rst`,
  `stable_datasets/tests/storage/test_volume_patch_mask.py`, `stable_datasets/tests/transforms/test_patch_mask_unified.py`)
  - `PatchMask` is the single patch-masking primitive for 1D (`ts1d` series windows), 2D (`img2d`), video (tubelets)
    and 3D (`vol3d` cubelets); the number of patch axes is `dims` (inferred from the length of a tuple `patch_size`, `2`
    for an int). `PatchMask1D`, `PatchMask2D` and `PatchMask3D` are thin subclasses that only pin `dims` (no duplicated
    implementation); `PatchMask1D` keeps its constructor arguments (`patch_size`, `keep_ratio`, `num_keep`,
    `block_size`, `flatten`, `time_axis`, ...), signature and draws
  - `block_size` (int or per axis, in patches) keeps whole aligned blocks in every dimension: 3D block masks for I-JEPA
    next to 3D random masks for MAE
  - Site 1: a `VolumeStorage` pipeline ending in a 3D `PatchMask` reads and decompresses only the chunks that
    intersect a kept cubelet (`explain(analyze=True)` reports the byte and unit ratios); an aligned volume and its mask
    read the union of both footprints; the crops are origin-aware, so the reference chain also runs on a sparse decode
  - Site 2: `vol3d.sparse_patches` (torch CPU and CUDA entries) fuses flips, the crop offset, `Normalize` / fitted
    scalers and the cubelet gather without materializing dropped patches; equal to `reference=True` within 1e-5 and
    deterministic under the counter RNG, `EpochSampler` and preemption resume
- H.264 clip loading: the GPU decoder's host cost removed, the CPU path made cheaper
  (`stable_datasets/codecs/gpu_h264.py`, `codecs/video_decode.py`, `transforms/kernels/views/cpu_roi.py`,
  `profiling/video_h264_microbench.py`)
  - `VideoStorage(codec="h264")` is the co-designed stream by construction (baseline CAVLC, one slice per macroblock row,
    no deblocking, closed keyint-4 GOPs, one coded size): `mp4.encode` loses its `gpu` flag, and the store keeps the
    slice index in `_clips.h264.slices.npy` next to the planner's `_clips.h264.npz` (stale indexes rebuild)
  - GPU decode: a worker builds each batch's slice table from that index with a few numpy operations
    (`prepare_h264_batch`, the `FastEntry.prepare` of `video.h264_gpu_triton`), the main process copies the raw bytes
    once and runs `prepare_device` (emulation prevention bytes removed on the GPU), pooled grow-only scratch buffers
    (`gpu_h264._buffers`), one step-ordered frame index, and `to_canvas`: one kernel from the Y/U/V planes to the clip
    canvas (replaces the per-clip torch conversion and its float temporaries). The per-batch CPU unescape and slice
    header parse (`prepare_samples`) and `yuv420_to_rgb_torch` are gone; a batch the decoder cannot take (several
    coded sizes, a store without slice records, a stream outside the subset) decodes on the CPU with one warning
  - CPU: `yuv420_to_rgb_into` (numba, same pixels as `yuv420_to_rgb`, one pass over the clip's box, ~4x faster) and
    `transforms.kernels.views.cpu_roi` (numba `roi_align` over the uint8 canvas for the dense view: no float copy of the canvas, equal
    to torchvision's up to float rounding, ~2x faster); on 4 vCPUs, in-process, 16 clips x 16 frames: 11.7 -> 17-19
    clips/s (decode stage 556 -> 362 ms per batch)
  - worker hand-off (RTX 3090 / L40S profiling): the Restart-JPEG clip entry now has a worker half too
    (`_prepare_jpeg_frames`: the frame plan and canvas plan were ~8-10 ms/batch of the main process, which capped the
    loader near 1.5k clips/s whatever the worker count; now 2.7 ms in a worker, header parse once per clip instead of per
    frame, searchsorted instead of a clips x units compare); the H.264 decode of a worker-prepared batch no longer
    stalls the host: one pinned copy of the frame schedule instead of two pageable ones, and the unsupported-stream
    flag is read one batch later (`decode(defer=True)`; a loud `UnsupportedStream`, no CPU fallback for a slimmed
    plan). `profiling/video_h264_microbench.py` times a long epoch: with 24 videos and batch 16 an epoch was one
    batch, so every worker row measured a cold pipeline's latency (on CPU: 17 vs 63 clips/s with 4 workers)
  - tests: slice table equals the store's clip table, numba RGB and `roi_align` parity, the data-movement kernels and
    buffer pool under Triton's interpreter, `@pytest.mark.gpu` end-to-end decode and loader parity

- `ts1d` loader speed-up (EEG on the L40S 2x2 benchmark ran 0.26x of PyTorch on CPU)
  - Site-1: a dataset loader whose chain starts with `RandomCrop1D` on a `Series` column reads only the window by byte
    range from a flat `_series.*.bin` pack built once next to the Lance store (`storage/series_pack.py`,
    `loading/series.py`); `PatchMask1D` after pointwise ops narrows the reads to the kept patches. The other columns
    still come from Lance (`Storage.read_rows(..., columns=)`). `byte_ratio` is the window's share (0.25 for 1024 of
    4000 steps), `io_ms` a few ms per 128-row batch instead of about 350
  - Site-2: `ts1d.window_norm_aug` folds `NanFill`, `InstanceNorm1D`, `GaussianNoise`, `RandomScale` and a final
    `PatchMask1D` into one in-cache pass (CPU) or one pass per batch (CUDA); `PatchMask1D` is `view_1d_fused`, not
    `trailing_eager`, in `explain()`; the stateless noise stream is unchanged bit for bit but about 3x faster
- Lazy datasets and loader-driven materialization (`docs/source/introduction/auto_materialize.rst`,
  `stable_datasets/core/auto.py`, `lazy.py`, `recipe.py`, `stable_datasets/tests/loading/test_auto_materialize.py`)
  - **Breaking:** creating a builder dataset (`CIFAR10(split="train")`) no longer downloads or builds anything: it
    returns a `LazyStableDataset` that holds its recipe, binds to the store when one is on disk, and builds the
    canonical store once on first access (`ds[0]`, `len(ds)`, `iter(loader)`) or `ds.download()`. Code that assumed
    the cache exists after construction calls `.download()`. An invalid `split` raises at the first access. The first
    build of a dataset of baseline JPEGs writes restart-coded JPEG (lossless, `ResizedImageStorage()`); other datasets keep
    the row layout
  - `loader.materialize(mode, *, into=None, storage=None, **overrides)` and `ds.loader(..., materialize=False |
    "separate" | "in_place")`: `mode` is required (`True` and `"auto"` raise), `"separate"` delegates to
    `ds.materialize` (provenance lookup, a repeat call is a no-op, `ds` untouched), `"in_place"` replaces the store `ds`
    reads (lossless `ds.reencode()` when restart markers are enough, else a staged build swapped in by rename), `into=`
    belongs to `"separate"`, `storage=` replaces the inferred layout and `**overrides` change only the fields they name;
    a dataset that already has the layout returns the same loader at once
  - on a dataset that is not built, `materialize` downloads and converts straight into the target layout (no raw copy);
    `ds.loader(...)` of such a dataset returns a loader that waits until it is used
  - `infer_storage(loader, **overrides)` reads the transform chain: restart-coded JPEG for images (never downscaled),
    `VideoStorage(codec, short_edge)` for video (`"jpeg"` for `PatchMask` or `stride > 1`, else `"h264"`),
    `VolumeStorage(chunk)` aligned to a 3D crop; `explain()` prints a one-line `tip: call loader.materialize(...)` when
    it would help
  - multi-rank: rank 0 writes once, the others wait on `torch.distributed.barrier()` (or the file lock) and open the
    result; `VolumeStorage` and volume features can be materialized (`ds.materialize(storage=VolumeStorage(...))`)
  - `ds.materialize(path, ..., storage=...)`, `StableDataset.download()` and `StableDataset.is_built`

- M4.1 `ds.reencode(...)`: change how a store's media are encoded one Lance fragment at a time, so the disk never holds
  a second copy (`docs/source/introduction/reencode.rst`, `examples/reencode.py`,
  `stable_datasets/tests/storage/test_reencode.py`)
  - in place (the default): each fragment is rewritten (`codec.prepare`, e.g. raw JPEG to restart-coded, resized or
    re-quality JPEG) and swapped in by one Lance `Rewrite` transaction, then `cleanup_old_versions` frees the old file.
    Lance owns atomicity and crash safety (no journal, no TLA+ spec); peak disk is the store plus about one fragment. A
    killed run leaves a readable store (rows in a rotated order until the last fragment) and calling again with the same
    options finishes only the remaining fragments. Same Arrow schema only; `materialize.json` records the options and
    chain (`"in_place": true`); `on_error="skip"|"quarantine"` and `max_corrupt_ratio` behave as in `materialize`;
    the planner's `_pack.*` copies and `RecordIndex` of the old bytes are removed and rebuilt by the next `loader()`
  - `ds.reencode(into=path, ...)`: a resumable sibling store for schema changes (a tokenizer, series windows), one source
    fragment per commit, progress read back from the commits' transaction properties; `free_source=True` deletes each
    source fragment once converted, for a disk too small for both stores
  - `StableDatasetDict.reencode`, `convert(..., finish=False)`, `RowStorage.layout_meta`, `storage.rows.encoded_batches`
    and `cache_metadata`; the schema-fingerprint error of a cache that was re-encoded in place says so
- `ObjectSource`: async remote range reads on `obstore` (`stable_datasets.storage.sources`, `docs/source/introduction/remote.rst`,
  `examples/remote.py`)
  - a `ByteSource` over `s3://`, `gs://`, `az://`, `http(s)://` or any obstore store, driven by the planner's
    `RecordIndex` offsets, so partial and selective-MCU reads fetch only the bytes they need; batches are bitwise
    identical to `LocalSource`'s (`read_ranges` and `read_into` keep the same contract, so a cache can wrap it)
  - coalescing (`coalesce_gap`, `max_merged_size`; larger reads split into parallel requests), a `max_concurrency`
    semaphore, retries with exponential backoff for transient errors, a per-attempt timeout
  - seeded prefetch (`prefetch_batches`, `prefetch_bytes`): `PlanLoader` plans the batches a worker builds next from the
    same `(seed, epoch, batch, cursor)` and the source fetches them in the background, so network latency hides behind
    the training step; a read two upcoming batches share is fetched once
  - `SourceStats` (requests, useful and fetched bytes, wasted-byte ratio, requests/sec, retries, prefetch hits);
    `explain()` names the source and `explain(analyze=True)` adds a `remote (...)` line
  - lifecycle: one asyncio loop per process on a daemon thread; pickles as its files and options and reconnects in
    spawned workers; **a process forked after its parent used obstore raises** (obstore's runtime does not survive
    `fork()`), so use `spawn`/`forkserver` workers; `MemoryStore` instances cannot be pickled
  - `stage_files`, `stage_tree`, `RecordIndex.upload` / `RecordIndex.open_remote`, `storage.packed.stage_pack` and
    `pack_loader(..., remote=...)`: staged uploads (parallel, multipart, retried, size-verified) with the commit files
    (`_versions/`, `meta.json`, `_metadata.json`, `_SUCCESS`) written last
  - `open_source(files, store=..., storage_options=...)` picks `ObjectSource` for remote URIs and `LocalSource`
    otherwise; the pack, volume, video and text readers use it
  - optional: `pip install 'stable-datasets[remote]'` (obstore). Without it, `http(s)://` reads fall back to a
    `requests` thread pool with a `PerformanceWarning`; `s3://`, `gs://` and `az://` raise an `ImportError` naming the extra
- `CachedSource` and the locality-aware `EpochSampler` (`stable_datasets.storage.sources.CachedSource`,
  `stable_datasets.loading.windowed_epoch_order`, `docs/source/introduction/cache.rst`, `examples/cached.py`)
  - `CachedSource(upstream, cache_dir, cache_limit=..., block_size=..., mode=...)`: a node-local, immutable block cache
    (NVMe or `/dev/shm`) over any `ByteSource`, usually an `ObjectSource`; bitwise-identical bytes, one upstream fetch per
    block per node however many ranks, workers and threads want it, `PlanLoader` prefetch into the cache; the upstream is
    read into a buffer the cache owns (`read_into`), so background fetchers never share `LocalSource`'s reused buffer. `mode="block"`
    caches fixed blocks keyed by `(file, block)`; `mode="fragment"` copies whole files in the background (progressive warm-up)
  - state lives on disk, with no `/dev/shm` coordination: a block is absent (`REMOTE`), a `.filling` file held by an `flock`
    (`FILLING`, released by the kernel if the downloader dies) or a `.blk` file written under a temporary name and renamed
    (`LOCAL`); downloads run outside every lock; least-recently-used eviction within `cache_limit`
  - crash-safe: the first process to find no other user rebuilds the usage count and removes `.tmp` / unlocked `.filling`
    files and blocks of the wrong length after a `SIGKILL` or `os._exit`; `rebuild()` does it on demand
  - owned-data guard: a `cache_dir` that is or contains a local dataset file's directory, overlaps an obstore `LocalStore`
    directory, or is a non-empty directory the cache did not make is refused; only `*.blk` files in directories it made are
    ever counted or evicted, so eviction can never delete a local-only dataset
  - `CacheStats` (hits, misses, hit ratio, cached vs upstream bytes, evictions); `explain(analyze=True)` prints `cache (...)`
    and `upstream (...)` lines; `pack_loader(cache_dir=..., cache_options=...)`
  - `shuffle: bool | "uniform" | "windowed" | "auto"` on `EpochSampler`, `coerce_sampler`, `ds.loader`, `pack_loader` and
    the volume, video and tile loaders (`shuffle_options`: `shard_bytes` / `shard_rows`, `num_streams`, `window`,
    `ranks_per_node`). `True` stays uniform and warns once (`PerformanceWarning`, key `shuffle:uniform-exceeds-cache`) when
    a remote dataset exceeds `cache_limit` or a shared file system dataset exceeds each node's memory; `"uniform"` is the
    same order, silent; `"windowed"` keeps each node to about `1 / nodes` of the shards (MosaicML `py1e` with canonical
    nodes), the same ones every epoch; `"auto"` picks uniform when the data fits, else windowed
  - the windowed order is one array of `(seed, epoch, shards, num_streams, window)` and `samples_consumed` is a global
    cursor into it, so elastic resume across world sizes stays exact (2 to 4 and 4 to 2 ranks, with and without
    `drop_last`); `state_dict()` records `"order"` and `load_state_dict` refuses a state saved under another order.
    `windowed_epoch_order(...)` is a pure helper other shard readers can call
- `auto_tune(pipeline, storage="auto" | "nvme" | "nfs" | "s3")` and the planner cost-model simulator
  (`stable_datasets.loading.tuning`, `docs/source/introduction/auto_tune.rst`, `examples/auto_tune.py`)
  - `detect_storage(path_or_url)`: object-store URLs (`s3://`, `gs://`, `az://`, `http(s)://`) are `"s3"`; paths on
    NFS, Lustre, GPFS, Ceph, BeeGFS, CIFS or sshfs mounts (Linux `/proc/mounts`) are `"nfs"`; the rest is `"nvme"`.
    `storage=` takes one word, a `StorageProfile` (bandwidth, read latency, decode cost, coalescing gap) or
    `$SDS_STORAGE`
  - `derive(pipeline, storage=...)`: a pure function from the pipeline's backward `Regions`, crop, clip and `mpp`
    parameters and the profile to a `VolumeStorage` chunk (`RandomCrop((128,)*3)`: 64 on NVMe, 128 on NFS and S3),
    `TileStorage` tile and level, `VideoStorage` `keyint`, `codec` and `short_edge`, `ResizedImageStorage`
    `max_side`. The settings are part of the cache key, so tuned variants coexist in one cache directory
  - `auto_tune(...)` runs the real `Planner` over synthetic metadata (no payload bytes) for each candidate layout,
    scores `bytes / bandwidth + reads * latency + work * decode_cost` and returns a `TuningReport` with every
    candidate's score, the minimum cache size, the time to first batch and the network bytes per epoch
  - `stable_datasets.auto_tune` is a lazy top-level export; the minimum cache size is what a `CachedSource` needs as
    `cache_limit` for a second epoch that reads nothing remote
- Raw shard streaming and `write_lance` (`stable_datasets.stream_shards`, `stable_datasets.write_lance`,
  `docs/source/introduction/shards.rst`, `examples/shards.py`)
  - `stream_shards(shards, batch_size, fields=..., transforms=..., shuffle="windowed", ...)` streams WebDataset `.tar`
    (also `.tar.gz`, `.tar.zst`) and HuggingFace Parquet shards straight from local paths or `s3://`, `gs://`, `az://`,
    `http(s)://` URLs or `obstore` store instances: ranged reads, no download of the dataset, no Lance index, no
    conversion. Brace patterns, globs, directories, store prefixes and lists of `ShardSpec` are accepted. The batches use
    the `PlanLoader` pipeline (transforms, slot compiler, CPU and GPU `FAST` views, `device`, `backend`, `explain()`);
    `engine.py` now builds that pipeline through `_dataset_pipeline` / `build_samples_batch` / `stage_samples_batch`,
    which `PlanLoader.from_dataset` uses as well
  - iterable only, on purpose: no `materialize()` / `to_map_style()`, no random access, `shuffle=True` / `"uniform"` raise.
    `stream.take(N)` gives the next `N` stored samples, and `write_lance(stream.take(N), path)` writes that bounded piece
    as a `StableDataset` Lance store
  - Parquet reads footers only to size the epoch (rows per row group) and orders row groups exactly as `EpochSampler`
    orders Lance fragments (`windowed_epoch_order`), so `samples_consumed` is a global cursor and resume is exact across
    `batch_size` and `world_size` changes; a bounded cache of decoded row groups serves the interleaving. tar orders whole
    shards (no sample counts without reading them) with a per-rank `{shard, sample, offset}` state: a plain `.tar` resumes
    with one ranged read from the byte offset, a compressed or hashed shard skips the samples already served
  - `state_dict()` / `load_state_dict()`, `set_epoch()`, `rank` / `world_size` (shards dealt to ranks for tar, rows
    interleaved for Parquet) and transform randomness keyed on `(seed, epoch, position)`, so a resumed epoch applies the
    same augmentation as an uninterrupted one
  - integrity: `ShardSpec(path, size=, etag=, sha256=)` is checked when a shard is opened (size, ETag) and while it
    streams (SHA-256); `ShardIntegrityError`; `verify=False`, `stream.verify()`
  - `on_error="raise" | "skip" | "quarantine"` and `max_corrupt_ratio` are the dataset-build `ErrorPolicy` (corrupt members,
    undecodable cells, truncated tars, unreadable row groups); `stream.quarantine_report()`
  - `write_lance(iterable, path, features=None, overwrite=False, ...)`: any bounded iterable of sample dicts (or
    `(key, dict)` pairs), consumed once in batches, features taken from the iterable, given, or inferred from the first
    sample (image bytes become `Image`); returns the `StableDataset`. `stable_datasets.storage.parquet_shards` keeps
    pyarrow inside the storage layer (`write_parquet_shard` makes small HuggingFace-style shards)
  - obstore sync helpers `get_range_sync`, `head_sync`, `list_sync` on `ObStore` / `HttpFallbackStore`
- `DatasetMixer`: weighted mixing of several datasets or streams (`stable_datasets.DatasetMixer`,
  `stable_datasets.loading.mixing`, `docs/source/introduction/mixing.rst`, `examples/mixing.py`)
  - `DatasetMixer(datasets, *, weights=None, counts=None)` takes plain mappings, so Hydra `instantiate` and command-line
    overrides (`+mixer.weights.imagenet=0.7`) work with no schema; weights and counts are exclusive, positive and finite,
    names must match the datasets, uniform weights by default
  - `.loader(batch_size, *, epoch_size, batching="random" | "stratified" | "per_source", seed, rank, world_size,
    transforms, loader_kwargs, source_kwargs, device, keys, include_source)`: `random` draws per-step source counts from a
    multinomial seeded by `(seed, epoch, step)`; `stratified` gives every batch the same mix with remainders carried
    across steps, exact over an epoch; `per_source` sends whole batches from one source on a smooth weighted schedule.
    Each child's own pipeline (GPU `FAST` decode included) runs unchanged on its sub-batch and the mixer concatenates the
    finished tensors on the target device; transforms are shared or per source
  - sources: a `StableDataset` (local Lance, `ObjectSource`, `CachedSource`), a loader factory such as
    `functools.partial(pack_loader, ...)`, a `PlanLoader`, or any iterable with optional `state_dict` / `load_state_dict`
  - one `state_dict()` / `load_state_dict()` for the mixer's epoch, step, schedule and every child; `PlanLoader` children
    resume bit-exactly, also across a different `world_size` or `batch_size` (2 to 4 and 4 to 2 ranks read each row once);
    other iterables resume from their own state or by replay
  - `explain(analyze=False)` reports the plan, each source's weight, share and rows per epoch, the batching mode and the
    resume mode, and with `analyze=True` each source's own timing, bytes and cache report (`MixerExplainReport`); a `stream_shards` source reports through its
    own `explain(analyze=True)` like a `PlanLoader` does (tested over real `.tar` and Parquet shards next to a Lance
    dataset in `stable_datasets/tests/loading/test_mixer_shard_seam.py`)
- Multi-worker scaling guards (`docs/source/introduction/scaling.rst`), tested at 8 ranks x 8 workers on CPU
  (`stable_datasets/tests/test_scaling_guards.py`)
  - `/dev/shm` headroom: before its workers start, `PlanLoader` measures one batch and warns once
    (`ShmHeadroomWarning`, a `UserWarning`, local rank 0 only) when `local_ranks * workers * prefetch * batch_bytes`
    exceeds 80 % of the free `/dev/shm`, naming `workers`, `prefetch` and the `/dev/shm` size as remedies.
    `PlanLoader.shm_estimate()`, `stable_datasets.loading.estimate_shm` and `explain()` expose the figure
  - `LocalSource(files, max_open_files=...)`: an LRU of open descriptors per process (default a quarter of the soft
    `RLIMIT_NOFILE`, within 8 to 256), so any number of fragments or packs read by any number of workers keeps
    descriptors flat. The old behaviour opened every file on first use
  - `RecordIndex` and the `Records` built from it pickle as the index directory: spawned workers map the node's shared
    `MAP_SHARED` pages (`Pss` is about `Rss / N` in `/proc/<pid>/smaps_rollup`) instead of unpickling a private copy of
    every column
- `PerformanceWarning`: every fallback to a slower path warns once per reason per process, with the fix
  (`docs/source/introduction/fallbacks.rst`)
  - `stable_datasets.PerformanceWarning` (a `UserWarning`) and `stable_datasets.core.fallbacks.warn_once(key, message,
    fix=...)`, `active_fallbacks()`, `reset_fallbacks()`; fallbacks are recorded even when the warning is filtered.
    `CompileFallbackWarning` is now a `PerformanceWarning` too. **The C-helper, `nvcomp` and `jpegtran` fallbacks
    warn with `PerformanceWarning` instead of `RuntimeWarning`.**
  - covered: the `pread_many` and `jpeg_restart` C helpers, `ImagePrep` JPEG encoding and re-coding, PyAV, Triton
    (GPU views and `FAST` entries that are unavailable at selection), the Triton H.264 decoder handing a batch to the
    CPU, `nvcomp`, and `torch.compile` / `jax.jit` of trailing ops
  - `PlanLoader.explain()` ends with a `fallbacks (n)` section listing every one taken in the process
    (`LoaderExplainReport.fallbacks`); `explain(analyze=True)` reads a batch first so read and decode fallbacks show
- Zero-compile CPU paths, for clean nodes with no `gcc`, `libjpeg-turbo8-dev` or `jpegtran`
  - without the `pread_many` helper, `LocalSource` reads with a bounded `ThreadPoolExecutor` of `os.preadv` calls (the
    GIL is released inside each read) instead of one sequential loop; same bytes, tested against the C helper
  - without the `jpeg_restart` helper, `jpeg_restart.encode(rgb, quality, interval)` encodes with Pillow's prebuilt
    libjpeg (`restart_marker_blocks`), byte-identical to the C encoder (`simplejpeg` plus re-coding on an older
    Pillow); `ImagePrep` with `restart_interval > 1` uses the same path instead of requiring `jpegtran`
  - `to_restart` without the helper works with `numba` alone for baseline frames (also without `numba` it now says
    so instead of failing on a missing symbol), and `ImagePrep` falls back to a lossy Pillow re-encode, warned, for a
    frame that needs `jpegtran`/libjpeg instead of raising
- Production hardening H.3: JPEG header fast pass and the quarantine queue (`docs/source/introduction/materialize.rst`)
  - `stable_datasets.codecs.jpeg_header(data)` reads a JPEG's marker segments (size, precision, components, SOF type,
    restart interval, EXIF orientation, closing marker) without decoding. `ImagePrep` uses it: a baseline 8-bit RGB
    JPEG that fits and is already coded with the asked `restart_interval` passes through byte for byte with no decode
    or encode; one with another restart interval is re-coded losslessly (no decode); progressive, CMYK / grayscale,
    oversized, EXIF-rotated (the orientation is now applied to the pixels) and `quality=` images are decoded.
    `image_prep_stats()` / `reset_image_prep_stats()` count `passthrough` / `recode` / `decoded`
  - `on_error="raise" | "skip" | "quarantine"` and `max_corrupt_ratio` on `load_dataset(...)` builds and
    `materialize` (`ds.materialize(...)`, `load_dataset(..., materialize=...)`). `"quarantine"` writes
    `quarantine.jsonl` (key, row, column, retryable / permanent category, error, message, source, kept plain columns,
    attempts, time) into the dataset directory instead of aborting; failures are classified (HTTP 429 / 5xx, timeouts,
    connection resets and transient I/O are retryable; corrupt or truncated bytes, unreadable formats and schema errors
    are permanent). `max_corrupt_ratio` raises `CorruptRatioExceeded` once 32 items are seen and at the end of the
    stream, before the build commits. Default `"raise"` is unchanged. A build's `Image` values may now be zero-argument
    callables (fetched per item); with a keep-going policy, image bytes are checked without decoding
  - `ds.quarantine_report()` (`QuarantineReport`: totals, retryable / permanent, top error classes, sidecar path) and
    `ds.retry_quarantined(fetch=None)` (retries the retryable entries, appends the recovered rows to the row store,
    rewrites the sidecar). `stable_datasets.core.quarantine.ErrorPolicy` is reusable by streaming ingest
  - tests: `stable_datasets/tests/test_quarantine_fast_pass.py`

- End-to-end scenario tests (`stable_datasets/tests/scenarios/`): real `PlanLoader`, real Lance / `ResizedImageStorage`
  stores on `tmp_path`, spawned workers, no network, about 50 s on CPU. Multi-epoch training loops with DINO
  `MultiView` and JEPA `PatchMask`; Slurm-style preemption and restart (identical topology, elastic `world_size` /
  `batch_size` / `num_workers`, crash rollback, Lightning resume order, independent validation loader);
  `materialize(...)` workflows (cache reuse, provenance warnings, atomic writes); image, audio / 1D and text-token
  loaders across `optimize` modes, external callables and the JAX backend; `@pytest.mark.gpu` CUDA scenarios

- Elastic exact-step preemption resume on `PlanLoader` (`docs/source/introduction/resume.rst`)
  - `PlanLoader.state_dict()` / `load_state_dict(state)`: a plain JSON / pickle-safe dict (`version`, `epoch`,
    `samples_consumed`, `seed`, `world_size`, `rank`, `batch_size`, ...) that fits Lightning's
    `DataModule.state_dict()` / `load_state_dict()`. `samples_consumed` counts samples **yielded to the caller**, never the
    batches prefetched by workers or the CUDA stream. A resumed run yields the remaining batches bit-for-bit, on the dataset
    path and the planner / `FAST` path, with `workers=0` or spawned workers, CPU or `device="cuda"`, whatever
    `num_workers`, `batch_size` or `world_size` it restarts with
  - `set_epoch(e)` is idempotent on a restored mid-epoch state (`e` equal to the restored epoch keeps
    `samples_consumed`; another epoch starts from 0); once the resumed epoch finishes, the next `iter()` starts
    `epoch + 1` from 0
  - `EpochSampler` cursor: `epoch_rows` / `batch_rows` / `shard_size` / `num_batches` take a global `cursor` (consumed
    positions in the `(seed, epoch)` permutation); the rest of the permutation is dealt to the current ranks, so ranks
    cover it exactly once after a `world_size` or `batch_size` change; new `epoch_positions` / `batch_positions`
  - transform randomness is stateless per sample, keyed on `(seed, epoch, sample_pos, draw_counter, sub_index)` with
    `sample_pos` the sample's position in the epoch permutation, instead of one generator per batch: independent of
    `num_workers`, `batch_size`, `world_size` and the resume point. A vectorized counter-based SplitMix64 `CounterRng`
    (`stable_datasets.loading._rng`) is the `rng` `Op.draw` receives, so `draw` stays one vectorized NumPy call per op
    (0.5 ms to 1.4 ms per 128 to 256-sample batch of the 2x224+6x96 MultiView instead of 0.5 ms; 0.1 ms to 0.2 ms for a
    four-op chain). **This changes the augmentation stream of a given `seed`.** A custom `draw` that calls an RNG method
    `CounterRng` lacks (`permutation`, `shuffle`, scalar draws) falls back to one `Generator` per sample, about 50 times
    slower. `profiling/planner_microbench.py` reports `draw_batch` / `draw_counter` / `draw_per_gen`

- Stage 2/3 stability, usability and throughput (Hydra `qed` findings)
  - `optimize="exact" | "approx" | "off"` and `disable={"dct_downscale", "sparse_contrast_pivot", "sparse_decode",
    "fused_views"}` on `ds.loader(...)` / `PlanLoader` (`stable_datasets.loading.optimize`). `exact` (default) is
    lossless; `approx` adds reduced-size DCT decode (`dct_scale="auto"`) and the view-level contrast pivot in front of a
    sparse `PatchMask`; `off` is the reference path and `reference=True` is its alias. Explicit `dct_scale=` /
    `contrast_pivot="view"` settings are kept (also under `off`, which only turns `dct_scale="auto"` into `1/1`)
    unless the matching `disable` removes them
  - one `torch.cuda.Stream` per loader instead of one per `iter()`: reserved CUDA memory no longer grows with every
    epoch or early break; `close()` synchronizes it
  - workers exit through `os._exit(0)` after flushing (`worker_init`), so `close()` after an early break no longer
    aborts workers with `terminate called without an active exception`
  - throughput: `Planner.plan()` is 1.6x to 2.7x faster (difference-array `grid_cover_regions`, vectorized
    coalescing); a CUDA `bytes` stage builds the Site-1 decode's CPU half (`FastEntry.prepare`) in the worker and
    ships `Plan.slim()` plus offset tensors, taking the plan unpickle and canvas prepare off the main process
    (`profiling/planner_microbench.py`); `RandomResizedCrop.sampling_ratios` is vectorized
  - Site-2 main-process host work: the launch arrays of every fused view (crop boxes, canvas offsets, jitter, flips,
    patch indices) are packed into one buffer (`prepare_view_launches`, `PackedViews`) by the CPU worker, so the
    main process makes one host-to-device copy per batch instead of about 9 per view and no per-view numpy extraction
    (`StagedBatch.views`); `Normalize` and `GaussianBlur` keep their device constants instead of copying them on every
    call
  - worker-to-main handoff: a CPU worker now ships all small tensors of a staged batch (per-table-group decode offsets,
    the packed view buffer, ...) as ONE shared-memory buffer (`pack_staged` / `PackedStaged`) next to its few large
    ones. PyTorch fetches every tensor's shared-memory descriptor with its own socket round trip to a thread of the
    sending worker, about half a millisecond each in the single pin-memory thread, so a 21-tensor batch stalled the main
    process ~13 ms per batch regardless of workers or `prefetch`; now it is 2 tensors (`profiling/handoff_microbench.py`)
  - trailing ops after a Site-2 view (`ColorJitter`, `Grayscale`, `Solarize`, `GaussianBlur`, `Flip`, `Normalize`, ...)
    no longer upload their drawn arrays one `torch.as_tensor` at a time: the worker packs them into the same
    `PackedViews` buffer (`Op.device_arrays`, derived arrays such as the blur's active-sample index included), the main
    process copies it once and ops read device slices through `device_param`. A CUDA chain without a worker pack
    stages them in one copy (`stage_trailing`); whole-batch audio / series / text ops do the same per op (`apply_staged`)
  - `PlanLoader(batches=N)` with `N` past the end of an epoch stops at the epoch end instead of yielding empty batches
  - `Audio` columns run the fused Site-2 views (CPU and CUDA stream) like `Series` waveforms, with
    `<col>_sample_rate` kept when the chain stays a waveform; `FreqMask` binds to `Series` waveform columns
    without `source="wave"`
  - `_native` falls back to `<tempdir>/stable-datasets-<uid>` when `~/.cache/stable-datasets` is read-only, over
    quota or `noexec`, and warns only when compiling itself fails
  - `ColorJitter(contrast_pivot="view")` in front of a tubelet `PatchMask` raises when the `Compose` is built

- `TileStorage` (`tiles`): slides (WSI) as a grid of tiles per pyramid level (`docs/source/introduction/tile_storage.rst`,
  `examples/tiles.py`)
  - one Lance row per tile and level (`slide`, `level`, `mpp`, `row`, `col`, `y`, `x`, `height`, `width`, `tissue`) with
    a restart-coded JPEG `image` tile and a lossless PNG `mask` tile on the same grid; tiles the source stores as the
    same YCbCr JPEG are re-coded bit for bit, the rest are encoded once; tissue fraction per tile (saturation, Otsu)
  - slides from tifffile or OpenSlide (optional, clear `ImportError`), PIL images, or in-memory pyramids
  - `ds.loader(level= | mpp=, sampler=...)` is a `PlanLoader` through `RecordIndex` + `Planner` + `RestartJpeg`: a crop
    reads and decodes only the MCUs it covers; `source=["image", "mask"]` takes the `img2d.paired_spatial` path
  - `Tissue(min_fraction, background)` sampler over `SamplingIndex.tissue`
  - `CAMELYON16` builder (manual download, offline-testable)
  - `ResizedImageStorage.loader` shares the packing: `_pack.<column>.<id>.bin` and a `RecordIndex` replace the npz index;
    `ImagePrep.recode` and `materialize.ordered_map` are public

- `VolumeStorage` (`volume-chunks`): chunked 3D volumes read crop by crop (`docs/source/introduction/volume_storage.rst`)
  - `Volume` feature: variable `(D, H, W)` / `(C, D, H, W)` volumes with voxel `spacing` and `affine`; stored as
    zstd or lz4 chunks (`kind="label"` also records foreground voxel coordinates per class); `VolumePrep` resamples
    to a target spacing and casts. Readers for NumPy/torch, NIfTI (`nibabel`) and DICOM (`pydicom`) with clear
    `ImportError`s (`pip install "stable-datasets[volumes]"`)
  - `VolumeChunks` codec: exact `cover(regions)`, so a crop reads and decompresses only the chunks it touches; an
    aligned volume and mask share one chunk grid; optional `nvcomp` GPU decompression (`gpu_decode=True`) with a
    warned CPU fallback
  - `Foreground(classes, p=0.33)` sampler centres crops on recorded foreground voxels without loading volumes
  - `vol3d.chunk_crop_norm` in the unified `FAST` registry (torch CPU/CUDA, `torch.compile`) for 3D flips, one 3D
    `RandomCrop` and `Normalize`; the `vol3d` signature now accepts only that op order (a flip after a scaler, or a
    scaler before the crop, falls back to the reference path)
  - `KiTS23` builder (manual download); `examples/volumes.py`

- `VideoStorage` clip layout (M3.4): GOP-aligned H.264 (`codec="h264"`, alias `"mp4"`) and restart-JPEG frames
  (`codec="jpeg"`, alias `"restart-jpeg"`) read through the planner; `ds.loader(...)` on a video store
  - `H264` and `JpegFrames` codecs (`lead_dims = 1`); `Planner(..., windows=ClipWindows(...))` places each clip,
    lifts the transform chain's spatial regions to `(frame, y, x)` regions, and `PatchMask(tubelet_size=t)` reads only
    touched frames and MCU blocks
  - `ClipWindows(frames, stride, mode="random" | "uniform" | "strided", clips=, hop=)` replaces `clip_windows` and is a
    `SamplingIndex`, so `EpochSampler` covers every window
    (a random window's start is drawn from the sample's own `(seed, epoch, position)` stream, so `state_dict()` resume
    and `batch_size` / `world_size` changes keep every clip exact)
  - FAST: `video.h264_cpu_av`, `video.h264_gpu_triton`, `video.jpeg_cpu_canvas`, `video.jpeg_gpu_canvas`;
    shared reference `yuv420_to_rgb`
  - `Kinetics` builder (local class-folder tree)
  - breaking: `VideoStorage(format=...)` is now `VideoStorage(codec=...)` (existing video stores rebuild: the cache key
    changed); `clip_windows` is removed

- `materialize`: a lossy or task-specific copy of a dataset, made once and reused (`docs/source/introduction/materialize.rst`)
  - `codec.prepare(raw, **opts)` for every media feature (`ImagePrep`, `AudioPrep`, `SeriesPrep`, `TextPrep`,
    `VideoPrep`): frozen options validated when built, `describe()` as JSON, `check_chain` for provenance warnings
  - `load_dataset(builder, ..., materialize={...}, path=..., overwrite=...)` and `ds.materialize(path, ...)`: reuse a
    matching store; else convert from the canonical cache with no download; else stream download -> convert -> save
    in one pass. Stores are staged in `<path>.tmp`, renamed when complete, and carry `materialize.json`;
    `MaterializeWarning` on upscaling and on a second lossy encode. Plain loads stay canonical
  - `ResizedImageStorage` (`resized-images`): image columns stored as restart-coded JPEG by the same `ImagePrep`, read
    through the planner with the `FAST` decode and view paths
  - views of a dataset keep its storage layout (`select`, `filter`, `shuffle` dropped it)

- transform UX and fusion fixes
  - column inference: ops no longer need `source=`. Standing alone an op reads its modality default; attached to a
    dataset (`ds.loader`, `PlanLoader.from_dataset`, `compile_pipeline(..., features=)`) every unset op and bare
    callable is bound by `resolve_sources`: explicit `source=`, enclosing `Compose(..., source=)` or `{col: ...}`, a
    single sibling column, then the dataset schema (an ambiguous schema raises a `ValueError` listing the candidates).
    `{col: op | callable | sequence}` works inside `Compose` and as top-level `transforms=`
  - `RandomApply` around one op with its own `p` (native, `tv.RandomApply([op], p)` v1 and v2) folds into that op
    (`p = p_outer * child.p`), so it fuses into `img2d.dense_ssl` / `video.dense_clips` with no `FusionBreakWarning`;
    a multi-op `RandomApply` keeps its shared gate
  - `PatchMask(tubelet_size=t)`: spatiotemporal tubelet masking on `video.sparse_patches` (CPU, CUDA, JAX), tokens
    `(B, S, C * t * p * p)` plus `keep_idx`. `PatchMask1D`: sparse 1D patch / block masking for time series on the
    `ts1d` fused path (CPU, CUDA, JAX)
  - `Compose(..., compile_custom_ops=True)`: a trailing compiled callable runs on the main-process CUDA stream after
    the fused native stage for 1D series, waveforms, video and text, instead of moving the pipeline to CPU workers
  - hybrid codec mode: when a codec has no GPU decoder, or a CPU-only op precedes a GPU-capable `RandomResizedCrop`
    view, the CPU workers decode and run the CPU prefix and pack a pinned canvas; the CUDA stream copies it and runs
    the fused Site-2 view. The full GPU-decode path is unchanged; `explain()` reports the split

- caches are Lance datasets only: `storage_format=`, `STORAGE_FORMAT`, the Arrow IPC writer and `ArrowBackend` are
  removed (passing `storage_format=` raises a `TypeError`); `pylance` is a core dependency; in-memory datasets use
  `TableBackend`; `map` and `flatten_indices` write Lance caches. Existing Lance caches keep their paths; Arrow caches
  are rebuilt as Lance on first load
- frame stores (`stable_datasets.framestore`, extra `framestore`): lance datasets of JPEG frames converted, losslessly
  and in place, so any subset of a frame's MCUs can be read and decoded on its own
  - `python -m stable_datasets.framestore.convert` / `convert_store`: census, re-coding with a restart marker after
    every MCU (verified frame by frame), resumable in-place commits, a resource budget (`--cpu`, `--memory`,
    `--gpu-memory`; 80% of a node by default)
  - `FrameStore`: zero-copy reads (`mmap`, `pread`, `spans`, `ranges`) and a per-node shared index
  - `SharedClipLoader`: decoded clips on the GPU from nvJPEG server processes and CPU decoders at once
  - the store format is versioned in the schema metadata
- platform wheels (Linux x86_64/aarch64, macOS arm64/x86_64) with framestore's C helpers prebuilt and libjpeg-turbo
  linked in; other platforms build them from the sdist, compile them on first use, or fall back to numba
- video storage (`storage=` on every builder, `VideoStorage`, `Video(storage="mp4" | "jpeg")`): the video
  column built as a framestore store whose samples are clip windows (`set_video_decode`), with `ds.loader()` for the
  GPU fast path. MP4 (default): one H.264 file per video re-encoded for clip reads (a keyframe every 4 frames, one
  coded size, the GPU-decodable subset) and decoded on the GPU by `framestore.gpu_h264`; JPEG: restart-coded frames
- `framestore.gpu_h264`: H.264 (the stores' subset) decoded by Triton kernels, bit-exact with ffmpeg;
  `framestore.h264`, the reference decoder; MP4 stores in `SharedClipLoader` (`decoders="triton:2,cpu"`)
- storage layouts (`stable_datasets.storage`): a `Storage` class per cache layout (`RowStorage`,
  `VideoFramesStorage`, `VideoStorage`) writes a split, opens it by the layout its metadata records, and gives the
  dataset's `loader()`. `storage=` on every builder (a `Storage` or an alias: `"mp4"`, `"jpeg"`, `"frames"`) and
  the `STORAGE` class attribute pick it; `register_layout` adds a layout. The cache writers moved from
  `stable_datasets.core.cache` to their layout modules (`storage.rows.write_lance_cache`, ...). Cache keys are unchanged
- byte sources (`stable_datasets.storage.sources`): `ByteSource` reads byte ranges `(file id, offset, size)` of a list of
  files into one buffer; `LocalSource` does it with batched preads from C threads, opens its files per process (fork
  and pickle safe), and merges ranges of one file within `gap` bytes into one read (`coalesce`). `FrameStore`'s
  pread, ranges and spans reads go through it; a failed or short pread raises `OSError`
- codecs (`stable_datasets.codecs`): a `Codec` names the units of a record that decode alone and which units a
  region needs (`cover`, CSR `Units`). `RestartJpeg`: MCUs of restart-coded JPEGs, their byte ranges
  (`unit_ranges`) and a reference decode of only the MCUs under a box (`decode_region`). `Chunks`: N-D arrays as a
  grid of zstd, zlib or uncompressed chunks (`encode`, `decode_region`; extra `chunks` for zstd)
- record indexes (`storage.record_index.RecordIndex`): per-node indexes of a store's records (columns per record plus
  one ragged column), built once by the first process and memory-mapped by the rest, in /dev/shm when they fit
  (`$SDS_INDEX_DIR` overrides; `$FRAMESTORE_INDEX_DIR` still works). `FrameIndex` is one; indexes of the old format
  are rebuilt. `storage.lance_files` is the one module that knows where Lance keeps a blob column's bytes, with a
  test that fails if a Lance release moves them
- transforms (`stable_datasets.transforms`): ops draw their random parameters for a batch before any data is read
  (`Chain.draw`), so `Chain.region` gives the input box each sample needs and `Chain.apply` gives the same output
  from that box alone. Ops: `RandomResizedCrop` (LeVJEPA's ViewBuilder draw and roi_align, the parameters
  `framestore.views` fuses), `RandomCrop` (N-D), `Resize`, `Flip`, `ColorJitter`, `Normalize`
- plans (`stable_datasets.loading`): `Planner` turns a batch into arrays before any byte is read: sampling-index
  rows (`SamplingIndex`: record, box, label, weight; samplers `Uniform`, `Weighted`, `ClassBalanced`;
  `clip_windows`), the chain's drawn parameters and regions, the codec's units and byte ranges, and coalesced reads
  (`Plan`). `fetch_and_decode` is the reference execution: from a ByteSource, decoding only the fetched units. Codecs
  gain `shapes`, `header_size`, `unit_ranges` and `decode_units`
- `loading.PlanLoader`: batches (`image`, `label`, `record`) from a Planner and a ByteSource, built ahead by spawned
  worker processes; batch b is planned from a generator seeded by (seed, b), so batches do not depend on the number
  of workers and a run resumes from any batch (`start=`)
- `PlanLoader` / `ds.loader(..., device=)`: CPU-only `DataLoader` workers (spawn, `persistent_workers` by default,
  `pin_memory` for CUDA, `prefetch=` as `prefetch_factor`) feed one dedicated `torch.cuda.Stream` in the main process
  that runs the non-blocking H2D copy, Site-1 GPU decode and Site-2 fused views one batch ahead of the consumer
  (`wait_stream` + `record_stream`, so the caching allocator never reuses memory early). Workers never create a CUDA
  context (Slurm / DDP safe, no MPS). Anything that cannot run on a GPU (plain Python / PIL / numpy callables,
  `Tokenize`, a codec without a CUDA decode) runs in the workers; a worker that touches CUDA raises an error pointing
  at `workers=0`. `explain()` shows the CPU-worker / CUDA-stream split; `loader.close()` stops persistent workers
- docs: Frame stores guide; Video storage guide
- Arrow stays inside the backends: `StorageBackend.take`, `slice` and `iter_batches` return `Columns` (a dict of
  column name to the rows' Python values, with `num_rows`) instead of Arrow tables and record batches;
  `column_names`, `column` and `materialize` replace `schema` and `table` on the protocol. `StableDataset.column(name)`
  gives one column's stored values (numpy for numbers) and `StableDataset.from_dict` builds an in-memory dataset;
  `StableDataset.table` and `StableDataset(table=...)` are deprecated. Ruff's TID251 rejects `pyarrow` imports
  outside the storage layer (backends, storage, the feature types, `schema`, `_uri`, framestore's Lance writers)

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
