# stable-datasets

`stable-datasets` is a research-oriented dataset library for images, time series/audio, and video. Dataset onboarding is easy, storage is explicit, and the object you load is already usable in PyTorch-style training code.

Dataset builders live under `stable_datasets/images/`, `stable_datasets/timeseries/`, and `stable_datasets/video/`. Creating a dataset is instant and lazy: nothing is downloaded or built until the first access (`ds[0]`, `len(ds)`, `ds.loader(...)`, or `ds.download()`), which downloads the raw assets and writes the processed cache once. After that, repeated loads hit the processed cache directly. `loader.materialize("separate")` / `loader.materialize("in_place")` write the layout a loader's pipeline wants (see `docs/source/introduction/auto_materialize.rst`).

## Installation

```bash
pip install -e .
pip install -e ".[dev,docs]"
```

Processed caches are [Lance](https://lancedb.github.io/lance/) datasets. Optional extras:

- `torch`: `torch`, for `ds.loader(...)`, the samplers and torch outputs. Transforms run on the CPU, and `RandomResizedCrop` and the other image view kernels also need `torchvision`, which is in `fast`.
- `fast`: `numba`, `simplejpeg` and `torchvision`, the fast JPEG/H.264 codecs and the CPU/GPU view kernels. Install it next to `torch` for image pipelines.
- `jax` (JAX backend), `video` (`av`, OpenCV, `torchcodec`: video decoding and frame caches), `chunks` (zstd N-D chunks), `slides` (whole-slide images), `volumes` (3D volumes: zstd/lz4, NIfTI, DICOM) and `remote` (S3, GCS, Azure and HTTP object stores).
- `all`: every runtime extra above (`torch`, `jax`, `video`, `fast`, `chunks`, `slides`, `volumes`, `remote`).

By default, downloads and processed caches live under `~/.stable-datasets/`. Override the root with `export STABLE_DATASETS_CACHE_DIR=/data/stable_datasets`, or pass `download_dir=` / `processed_cache_dir=` per dataset. Caches can live on object storage:

```python
ds = CIFAR10(
    split="train",
    processed_cache_dir="s3://bucket/stable_datasets",
    storage_options={"aws_region": "us-east-1"},
)
```

The small JSON metadata files use `pyarrow.fs`: S3 and Azure options map to it, and other stores such as `gs://` use the credentials of the environment.

## Quick start

```python
from stable_datasets.images import CIFAR10

ds = CIFAR10(split="train")
sample = ds[0]
print(sample.keys())  # dict_keys(["image", "label"])

ds_torch = ds.with_format("torch")
print(ds_torch[0]["image"].shape)  # C x H x W
```

`ds.loader(...)` is the training entry point: batches come from the dataset's storage through a planner that fuses decode and transforms, and `explain()` says what runs where. `transforms=` takes native ops (`stable_datasets.transforms`), `torchvision` transforms (translated to native fused ops when recognized) or any callable (it runs per sample on the column value and warns once, since it cannot be fused); `ds.with_transform(fn)` is the hook on the whole sample dict.

```python
from stable_datasets.transforms import Compose, Flip, Normalize, RandomResizedCrop

loader = ds.loader(
    256,
    transforms=Compose(RandomResizedCrop(32), Flip(), Normalize(mean=(0.49, 0.48, 0.45), std=(0.25, 0.24, 0.26))),
    shuffle=True,
    workers=4,
)
for batch in loader:  # {"image": (256, 3, 32, 32) float32, "label": (256,) int64}
    ...
print(loader.explain())  # the sampler, the decode and view stages, fallbacks and a tip
```

Runnable examples for every modality and storage layout (images, time series, video, volumes, tiles, materialization, remote and cached sources, mixing, shards, tuning) are in [`examples/`](./examples/). The guides in `docs/source/introduction/` cover the same ground in prose, and each dataset has a page under `docs/source/datasets/`.

## Canonical and materialized datasets

`load_dataset(CIFAR10, split="train")` is always the canonical, lossless dataset. A task that wants a smaller or filtered copy asks for it with `ds.materialize(...)`; the copy is made once (from the canonical cache when there is one, else streamed from the download), stored on its own and reused:

```python
from stable_datasets import ResizedImageStorage, load_dataset

ds = load_dataset(CIFAR10, split="train")
fast = ds.materialize("/scratch/cifar-128", max_side=128)
fast = ds.materialize("/scratch/cifar-128", storage=ResizedImageStorage(max_side=128))  # the same, as a layout
```

See `docs/source/introduction/materialize.rst`. Whole-slide images are stored as a grid of JPEG tiles with `TileStorage` (`docs/source/introduction/tile_storage.rst`).

## Video

Default video rows return a `VideoRef`, a storage-normalized handle with `.path`, `.bytes`, the extension and media type. Decoding is a retrieval-time policy, not part of the stored schema:

```python
from stable_datasets import VideoDecodeConfig
from stable_datasets.video import SSv2

ds = SSv2(split="train")
ref = ds[0]["video"]  # ref.path, ref.bytes

decoded = ds.set_video_decode(VideoDecodeConfig(num_frames=16, sampling="uniform", output="torch", layout="TCHW"))
frames = decoded[0]["video"]
```

`Video(storage=...)` picks what the cache holds: `"path"` (cache-owned staged files), `"bytes"` (self-contained, inline) or `"frames"` (one WebP Lance row per frame, so each sample is a short frame window with `start_frame` and `frame_indices`; slower to build, much faster for random short-window access). `decode_fn` / `decode_fn_batched` plug in custom decoders. See `docs/source/introduction/video_storage.rst`.

## Repository shape

`stable_datasets/` has five layers, plus the dataset builders in `images/`, `timeseries/` and `video/`. The layers depend on one another in both directions (`core` builds and opens stores with `storage` and `codecs`, which use `core`'s schema and feature types; `loading` sits on top). Where a lower layer needs a higher one it imports it on first use, so `import stable_datasets` stays light and does not need torch. `import stable_datasets` re-exports the public names.

- `core/`: `StableDataset` / `StableDatasetDict`, the schema and metadata types (`schema.py`), the feature implementations (`features/`: `Image`, `Video`, `Array3D`, `ClassLabel`, ...), builders (`utils.py`), cache writers and opening (`cache.py`), `materialize.py` / `reencode.py`, and the lazy loader plumbing.
- `storage/`: storage layouts (`rows`, `resized`, `tiles`, `video`, `volume`), read-side `backends/`, and byte `sources/` (local, object stores, `CachedSource`).
- `codecs/`: what a record's bytes mean: restart-marker JPEG, H.264, chunked arrays, and the reference and GPU decoders.
- `transforms/`: dict-in/dict-out transforms (`ops/`) and the fused CPU/GPU/JAX view kernels (`kernels/`).
- `loading/`: samplers, plans, the `PlanLoader` engine, mixing, shard streams and auto-tuning.

`core/features/` owns modality behavior (encode, decode, format), while `schema.py` owns dataset description. Adding a modality should mostly mean adding a feature implementation.

## Onboarding new datasets

1. choose the right modality package under `stable_datasets/`
2. subclass `BaseDatasetBuilder`
3. define `VERSION` and `SOURCE`
4. implement `_info()` and `_iter_examples(...)`, which must agree exactly on field names and types
5. add a test file that covers metadata and at least one smoke path

See [CONTRIBUTING.md](CONTRIBUTING.md) for what a dataset pull request should include and what CI checks.

## Running tests

```bash
pytest -q -m "not large"
```

`-m "not large"` skips tests that download more than about 10 GB, as CI does. For targeted work, run the relevant subset under `stable_datasets/tests/`.
