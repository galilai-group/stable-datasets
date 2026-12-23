# stable-datasets

`stable-datasets` is a research-oriented dataset library for images, time series/audio, and video. Dataset onboarding is easy, storage layouts are explicit, and each load gives you a Lance-backed `StableDataset` you can index, materialize, and decode in batches.

Dataset builders live under `stable_datasets/images/`, `stable_datasets/timeseries/`, and `stable_datasets/video/`. The first access (`ds[0]`, `len(ds)`, or `ds.download()`) downloads raw assets and writes the processed cache once. Later loads open that cache directly.

**Training pipelines** (transforms, fused GPU views, `PlanLoader`, dataset mixing, shard streams with augmentation) live in the separate [`stable-pretraining`](https://github.com/sami-bg/stable-SSL) package. This repo stays on storage, codecs, and decode-only loading.

## Installation

```bash
pip install -e .
pip install -e ".[dev,docs]"
```

Processed caches are [Lance](https://lancedb.github.io/lance/) datasets. Optional extras:

- `torch`: PyTorch tensors from `with_format("torch")` and CUDA decode paths.
- `fast`: `numba`, `simplejpeg` for fast JPEG/H.264 codecs.
- `jax`, `video`, `chunks`, `slides`, `volumes`, `remote`: modality-specific readers and object-store sources.
- `all`: every runtime extra above.

By default, downloads and processed caches live under `~/.stable-datasets/`. Override with `export STABLE_DATASETS_CACHE_DIR=/data/stable_datasets`, or pass `download_dir=` / `processed_cache_dir=` per builder.

## Quick start

```python
from stable_datasets.images import CIFAR10

ds = CIFAR10(split="train")
sample = ds[0]
print(sample.keys())  # dict_keys(["image", "label"])

ds_torch = ds.with_format("torch")
print(ds_torch[0]["image"].shape)  # C x H x W
```

## Storage layouts and materialize

Layouts describe how a task stores media in Lance:

- `RowStorage` (default rows)
- `ResizedImageStorage` (restart-coded JPEGs at a reduced size)
- `TileStorage` (whole-slide pyramids)
- `VideoStorage(codec="h264"|"jpeg", profile="baseline"|"high", short_edge_px=..., keyint=..., crf=..., fps=...)`
- `VolumeStorage` (compressed 3D chunks)

`load_dataset(...)` returns the canonical dataset. A task-specific copy is written once with `materialize`:

```python
from stable_datasets import ResizedImageStorage, load_dataset
from stable_datasets.images import CIFAR10

ds = load_dataset(CIFAR10, split="train")
fast = ds.materialize(spec={"image": {"max_side": 128}}, path="/scratch/cifar-128")
fast = ds.materialize(storage=ResizedImageStorage(max_side=128), path="/scratch/cifar-128")
```

Rewrite the current Lance store in place with `inplace=True` (optional sibling path via `into=`):

```python
fast = ds.materialize(storage=ResizedImageStorage(max_side=128), inplace=True)
```

See `docs/source/introduction/materialize.rst`.

## Decode-only batches

`ds.decode_loader(batch_size, ...)` samples rows, fetches byte ranges, and runs registered decoders. There is no augmentation pipeline in this package.

```python
from stable_datasets.loading import decode_plan, fetch, decode_batch

loader = ds.decode_loader(32, shuffle=True, device="cpu")
for batch in loader:
    print(batch["image"].shape, batch["sample_idx"].shape)
```

For manual control, build a `DecodePlan`, `fetch` bytes, and `decode_batch` (see `docs/source/introduction/decode_loading.rst`). Image and video decoders return a `DecodedCanvas`; volume decoders return column dicts.

## Video rows

Default video rows expose a `VideoRef` (path, bytes, media type). Decoding at read time uses `VideoDecodeConfig` or a `VideoStorage` layout plus `decode_loader`:

```python
from stable_datasets import VideoDecodeConfig
from stable_datasets.video import SSv2

ds = SSv2(split="train")
decoded = ds.set_video_decode(VideoDecodeConfig(num_frames=16, sampling="uniform", output="torch", layout="TCHW"))
frames = decoded[0]["video"]
```

See `docs/source/introduction/video_storage.rst`.

## Repository shape

`stable_datasets/` is four layers plus modality builders:

- `core/`: `StableDataset`, schema, features, builders, cache, `materialize`.
- `storage/`: layouts and byte `sources/`.
- `codecs/`: record formats and decoders.
- `loading/`: samplers, `DecodePlan`, `fetch`, `decode_batch`, `DecodeLoader`.

`import stable_datasets` stays light (no torch required until you use torch-backed paths).

## Examples and docs

Runnable scripts are in [`examples/`](./examples/). Guides are under `docs/source/introduction/`. Each dataset has a page under `docs/source/datasets/`.

## Tests

```bash
pytest -q -m "not large and not gpu"
```

See [CONTRIBUTING.md](CONTRIBUTING.md) for dataset pull-request requirements.
