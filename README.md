# stable-datasets

`stable-datasets` is a research-oriented dataset library for images, time series/audio, and video. It is built around a simple idea: dataset onboarding should be easy, storage should be explicit, and the object you load should already be usable in PyTorch-style training code.

The library ships dataset builders under `stable_datasets/images/`, `stable_datasets/timeseries/`, and `stable_datasets/video/`. Creating a dataset is instant and lazy: nothing is downloaded or built until the first access (`ds[0]`, `len(ds)`, `ds.loader(...)`, or `ds.download()`), which downloads the raw assets and writes the processed cache once. After that, repeated loads hit the processed cache directly. `loader.materialize("separate")` / `loader.materialize("in_place")` write the layout a loader's pipeline wants (see `docs/source/introduction/auto_materialize.rst`).

## What This Library Is For

This library is aimed at research workflows where you want:

- one place to keep dataset provenance, download logic, and schema definitions
- one loading interface across modalities
- cache-backed datasets that can be reopened quickly
- explicit storage choices instead of hidden format decisions
- a path to specialized layouts when one modality needs them

The central design goal is that datasets and modalities should have intelligent store-time and access-time defaults, while still leaving room for specialized layouts when workloads call for them. Video is the motivating example.

## Installation

```bash
pip install -e .
pip install -e ".[dev,docs]"
```

Processed caches are [Lance](https://lancedb.github.io/lance/) datasets. Optional extras: `torch` (DataLoader integration and torch outputs), `jax` (JAX backend), `video` (video decoding and frame caches), `fast` (fast JPEG/H.264 codecs and GPU view kernels), `chunks` (zstd-compressed N-D chunks), `slides` (whole-slide images), `volumes` (3D volume storage: zstd/lz4, NIfTI, DICOM), `remote` (S3, GCS, Azure and HTTP object stores), or `all` (`torch`, `video` and `chunks`).

By default, downloads and processed caches live under `~/.stable_datasets/`. You can override the root with:

```bash
export STABLE_DATASETS_CACHE_DIR=/data/stable_datasets
```

or pass `download_dir=` / `processed_cache_dir=` per dataset.

Caches can live on object storage. Pass a URI and the object store options:

```python
ds = CIFAR10(
    split="train",
    processed_cache_dir="s3://bucket/stable_datasets",
    storage_options={"aws_region": "us-east-1"},
)
```

The small JSON metadata files use `pyarrow.fs`: S3 and Azure options map to it, and other stores such as `gs://` use the credentials of the environment.

### Canonical and materialized datasets

`load_dataset(CIFAR10, split="train")` is always the canonical, lossless dataset. A task that wants a smaller or
filtered copy asks for it; the copy is made once (from the canonical cache when there is one, else streamed from the
download), stored on its own and reused:

```python
from stable_datasets import ResizedImageStorage, load_dataset

fast = load_dataset(CIFAR10, split="train", materialize={"max_side": 128})
fast = ds.materialize("/scratch/cifar-128", max_side=128)  # the same, from a loaded dataset
fast = CIFAR10(split="train", storage=ResizedImageStorage(max_side=128))
```

See `docs/source/introduction/materialize.rst` and `examples/materialize.py`.

### Slides as tiles

`TileStorage` stores whole-slide images as a grid of restart-coded JPEG tiles per pyramid level, with lossless mask tiles
and each tile's tissue fraction. `ds.loader(..., sampler=Tissue(0.5))` draws tiles of tissue at a chosen resolution and
decodes only the MCUs a crop covers (`CAMELYON16(split="train", storage=TileStorage(tile=512))`). See
`docs/source/introduction/tile_storage.rst` and `examples/tiles.py`.

## Examples

The `examples/` directory contains small, runnable examples:

- [examples/images.py](./examples/images.py): image classification with `CIFAR10`
- [examples/timeseries.py](./examples/timeseries.py): audio/time-series loading with `AudioMNIST`
- [examples/video.py](./examples/video.py): video loading with `SSv2`, `VideoRef`, and `set_video_decode`
- [examples/volumes.py](./examples/volumes.py): chunked 3D volumes with `VolumeStorage`, aligned masks and `Foreground` crops (offline)
- [examples/materialize.py](./examples/materialize.py): `materialize` and `ResizedImageStorage` on `CIFAR10`
- [examples/tiles.py](./examples/tiles.py): `TileStorage`, the `Tissue` sampler and paired image/mask crops on a synthetic slide

### Image example

```python
from stable_datasets.images import CIFAR10

ds = CIFAR10(split="train")
sample = ds[0]

print(sample.keys())  # dict_keys(["image", "label"])
print(type(sample["image"]))  # PIL.Image.Image
print(sample["label"])  # integer class id

ds_torch = ds.with_format("torch")
torch_sample = ds_torch[0]
print(torch_sample["image"].shape)  # C x H x W
```

### Time-series example

```python
from stable_datasets.timeseries import AudioMNIST

ds = AudioMNIST(split="train")
sample = ds[0]

print(sample.keys())  # series, label, speaker_id, ...
print(len(sample["series"]))  # channels

ds_np = ds.with_format("numpy")
np_sample = ds_np[0]
print(np_sample["series"].shape)
```

### Video example

```python
from stable_datasets import VideoDecodeConfig
from stable_datasets.video import SSv2

ds = SSv2(split="train")
sample = ds[0]

video_ref = sample["video"]
print(video_ref.path)
print(video_ref.extension)

decoded = ds.set_video_decode(
    VideoDecodeConfig(
        num_frames=16,
        sampling="uniform",
        decoder="torchcodec",
        output="torch",
        layout="TCHW",
    )
)
decoded_sample = decoded[0]
print(decoded_sample["video"].shape)
```

The important semantic point is that default video rows return a `VideoRef`, which is a storage-normalized handle. Decoding is a retrieval-time policy and not baked into the stored schema.

## Architecture

The library has four main layers:

1. `BaseDatasetBuilder`
   Each dataset defines provenance, schema, and example generation. Builders are responsible for sourcing raw data and yielding Python examples.

2. Cache writers
   The cache layer turns builder output into a processed on-disk representation. Most datasets use the generic row-per-example writers in `stable_datasets/core/cache.py`.

3. Storage backends
   Storage layouts write a processed cache and reopen it for row access. The built-in layouts are:
   - `lance-rows` (the default)
   - `resized-images`
   - `tiles`
   - `lance-video-frames`
   - `video-store`
   - `volume-chunks`

4. `StableDataset`
   The dataset object presents a uniform map-style API, handles formatting, and optionally applies read-time video decoding.

The practical flow is:

```text
Builder -> cache writer -> backend -> formatter -> StableDataset
```

### Repository shape

`stable_datasets/` has five layers (below), plus the dataset builders in `images/`, `timeseries/` and `video/`. The layers depend on one another in both directions: `core` builds and opens stores with `storage` and `codecs`, those in turn use `core`'s schema and feature types, and `loading` sits on top of all of them. Where a lower layer needs a higher one (for example `core` reaching `loading` or `transforms`), it imports it on first use, so `import stable_datasets` stays light and does not need torch. `import stable_datasets` re-exports the public names.

- `core/`
  `StableDataset` / `StableDatasetDict` (`dataset.py`), the schema and dataset metadata types (`schema.py`), the feature implementations (`features/`: `Image`, `Video`, `Array3D`, `ClassLabel`, `Value`, ...), builders (`utils.py`), cache writers and opening (`cache.py`), `materialize.py` / `reencode.py`, the lazy loader plumbing (`auto.py`, `lazy.py`, `recipe.py`), and `_native.py`, which loads the C helpers.
- `storage/`
  Storage layouts (`rows`, `resized`, `tiles`, `video`, `volume`, ...), the read-side `backends/`, and byte `sources/` (local, object stores, the node-wide `CachedSource`). The `pread_many` C helper lives in `sources/csrc/`.
- `codecs/`
  What a record's bytes mean: JPEG with restart markers, H.264, chunked arrays, the `*Prep` classes used when materializing, and the reference and GPU decoders (`gpu_jpeg`, `gpu_h264`, `video_decode`). The `jpeg_restart` and `volume_gather` C helpers live in `csrc/`.
- `transforms/`
  Composable dict-in/dict-out transforms (`ops/`) and, in `kernels/`, the fused CPU/GPU/JAX view kernels and the registry that picks them.
- `loading/`
  Samplers, plans, the `PlanLoader` engine, mixing, shard streams, `iterable.py`, `samplers.py` and auto-tuning (`tuning/`).
- `images/`, `timeseries/`, `video/`
  The dataset builders, one module per dataset.

### Features and schema

The distinction between `schema.py` and `core/features/` is deliberate:

- `core/features/` owns modality behavior
  This is where encode/decode/format logic for concrete feature types lives.
- `schema.py` owns dataset description
  This is where dataset metadata types, `Features`, versioning, and the stable import surface live.

That split matters because adding a new modality should mostly mean adding a new feature implementation, not threading special cases through unrelated files.

## Video modality

Video is the modality where storage and retrieval semantics diverge the most, so the library treats it explicitly.

### Generic video storage modes

`Video` currently supports three storage modes:

- `Video(storage="path")`
  Stages the source video into cache-owned assets and stores a structured cell describing the cached file.
- `Video(storage="bytes")`
  Stores the raw video bytes inline in the cache, again with a structured metadata cell.
- `Video(storage="frames")`
  Uses a specialized Lance frame layout for segment-oriented access.

At a practical level:

- choose `path` when you want the cache to own the video files but still preserve a normal compressed-video workflow
- choose `bytes` when you want the cache to be self-contained and not depend on separate staged files
- choose `frames` when your workload is really “sample lots of short frame windows quickly”.

For `path` and `bytes`, reading a row returns a `VideoRef`. A `VideoRef` is intentionally storage-only:

- it gives you `.path` and `.bytes`
- it carries metadata like extension and media type
- it does not own decoder construction or frame sampling

Storage decides what is cached; retrieval decides how to decode it.

So the default access pattern for `path` and `bytes` is:

```python
sample = ds[0]
ref = sample["video"]

# low-level access
video_path = ref.path
video_bytes = ref.bytes
```

From there, users either decode explicitly with their library of choice, or ask the dataset to decode at read time with `set_video_decode(...)`.

### Read-time decoding

If you want decoded tensors, use `set_video_decode(...)` with `VideoDecodeConfig`:

```python
decoded = ds.set_video_decode(VideoDecodeConfig(num_frames=16, sampling="random"))
frames = decoded[0]["video"]
```

This keeps decode policy out of the persisted schema and lets users swap decoders or supply custom decode functions without rebuilding caches.

Custom hooks are also supported:

- `decode_fn` for per-sample custom decode
- `decode_fn_batched` for worker-local batched decode inside `StableDataset.__getitems__`

### The frame-WebP Lance layout

`Video(storage="frames")` is the specialized path with a different logical dataset layout.

The writer:

- fully decodes each source video
- optionally resizes frames
- re-encodes each frame as WebP
- stores one Lance row per frame

The backend then exposes frame windows as samples, not original videos as samples. In other words:

- dataset length becomes “number of valid frame windows”
- `sample["video"]` is already a frame stack
- rows also carry `start_frame`, `frame_indices`, and related segment metadata

So `frames` mode points users toward a different access pattern:

```python
sample = ds[0]
frames = sample["video"]
start = sample["start_frame"]
indices = sample["frame_indices"]
```

`set_video_decode(...)` also works on `frames` datasets. `num_frames` sets the window length and `frame_stride` sets the step between frames in a window. The output fields (`resize`, `crop`, `dtype`, `scale`, `layout`, `output`) apply to each window.

This layout is aimed at workloads like video SSL or action recognition where repeated short-window random access is more important than preserving the original compressed video as the primary read unit. However, `Video(storage="frames")` has a larger upfront preparation cost than path or bytes, because the cache writer decodes each source video, optionally resizes frames, and re-encodes them as WebP. The payoff is much faster random access to short temporal windows at training time.


## Onboarding new datasets

To add a new dataset:

1. choose the right modality package under `stable_datasets/`
2. subclass `BaseDatasetBuilder`
3. define `VERSION` and `SOURCE`
4. implement `_info()`
5. implement `_iter_examples(...)`
6. add tests that cover metadata and at least one smoke path

The main contract is that `_info()` and `_iter_examples(...)` must agree exactly on field names and types.

See [CONTRIBUTING.md](CONTRIBUTING.md) for what a dataset pull request should include and what CI checks.

## Running tests

```bash
pytest -q -m "not large"
```

`-m "not large"` skips tests that download more than about 10 GB, as CI does. For targeted work, run the relevant subset under `stable_datasets/tests/`.
