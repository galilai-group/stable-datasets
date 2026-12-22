"""Wrap a byte source with CachedSource for node-local block caching."""

from stable_datasets.images import CIFAR10
from stable_datasets.storage.sources import CachedSource, open_source


def main() -> None:
    ds = CIFAR10(split="train")
    files = ds._backend.files if hasattr(ds._backend, "files") else []
    if not files:
        print("dataset has no file list; open your Lance store paths instead")
        return
    source = open_source(files)
    cached = CachedSource(source, "/tmp/sds-cache-demo", cache_limit="1GB")
    print("cached source files:", len(cached.files))
    loader = ds.decode_loader(8, shuffle=False)
    batch = next(iter(loader))
    print("batch sample_idx:", batch["sample_idx"].shape)


if __name__ == "__main__":
    main()
