# Unreleased (v2, decode-only split)

This fork's v2 line keeps **storage, dataset builders, codecs, and decode-only loading** in `stable-datasets`.
Training-time transforms, fused GPU view kernels, `PlanLoader`, dataset mixing, shard streams with augmentation, and
`auto_tune` live in **[stable-pretraining](https://github.com/sami-bg/stable-SSL)** instead.

## Breaking

- Monolithic v2 paths for `transforms/`, planner-driven `PlanLoader`, and related tuning APIs are **not** shipped here;
  use `stable-pretraining` for those workflows.
- `stable_datasets/` is organized around `core/` (datasets, schema, builders, caches), `storage/` (layouts, backends,
  sources), `codecs/` (JPEG/H.264/volume decoders), and `loading/` (`decode_loader`, fetch/decode helpers). The public
  `from stable_datasets import ...` entry points that remain decode- and storage-focused are unchanged in intent.
- Caches are Lance datasets only: legacy Arrow IPC / `ArrowBackend` paths are removed.
- `stable_datasets.framestore`, its extra, and `SharedClipLoader` are removed; video is read via `VideoStorage` and
  decode loaders.
- Lossy copies use `materialize(...)`, `reencode(...)`, or decode-loader materialization—not removed builder kwargs
  from older drafts.
- `VideoStorage` defaults use a smaller `"fast"` preset (`keyint=16`, `crf=23`); rebuild older stores or pass explicit
  `keyint` / `crf` for prior encodings.

## Storage and codecs

- Explicit storage classes: `RowStorage`, `ResizedImageStorage`, `VideoStorage`, `TileStorage`, `VolumeStorage`.
- Byte sources (`ObjectSource` on `obstore`, `CachedSource`) and shard helpers for remote and cached reads.
- Codecs: CPU and optional GPU JPEG/H.264 paths, `NvdecPool` for `"compact"` H.264 on CUDA, `gpu_h264` for `"fast"`
  stores, PyAV CPU fallback when NVDEC is unavailable; volume chunk decompressors exposed on the public API.
- `VideoStorage` presets `"fast"` (slice index, GPU batched decode) and `"compact"` (smaller files, NVDEC-friendly).

## Decode-only loading

- `ds.decode_loader(...)` samples rows, fetches compressed bytes, and runs registered decoders—no in-package
  augmentation pipeline.
- Lower-level `DecodePlan`, `fetch`, and `decode_batch` for custom batching; decoders return `DecodedCanvas` (image/video)
  or column dicts (volumes).
- `loader.explain()` reports store encoding and which decoder path is active (including NVDEC vs CPU warnings).

## Datasets and materialization

- Lazy splits: first access downloads and builds the Lance cache once; later opens reuse it.
- `materialize(...)` and `reencode(...)` for task-specific lossy copies; `on_error` / corrupt-ratio controls for shard
  ingestion.
- Shared builder helpers reduce duplication across image/time-series/video datasets.

## Docs

- Guides under `docs/source/introduction/` for storage layouts, materialize, decode loading, remote/cache sources,
  shards, and scaling. Pages for mixing, auto-tune, and full training loaders point to `stable-pretraining`.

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
