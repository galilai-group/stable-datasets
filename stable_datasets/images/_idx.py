"""Shared reader for the gzipped IDX files used by MNIST and its look-alikes.

An IDX file starts with ``0, 0, <dtype code>, <ndim>`` followed by ``ndim`` big-endian uint32 dimensions, then the
raw array. MNIST-style datasets ship one file of images ``(N, rows, cols)`` and one of labels ``(N,)`` per split.
"""

from __future__ import annotations

import gzip
import struct

import numpy as np

from stable_datasets.core.splits import Split, SplitGenerator
from stable_datasets.core.utils import bulk_download


_DTYPES = {0x08: ">u1", 0x09: ">i1", 0x0B: ">i2", 0x0C: ">i4", 0x0D: ">f4", 0x0E: ">f8"}

IDX_SPLITS = [Split.TRAIN, Split.TEST]


def read_idx(path) -> np.ndarray:
    """Read a gzipped IDX file, checking that the header matches the payload size."""
    with gzip.open(path, "rb") as stream:
        data = stream.read()
    if len(data) < 4:
        raise ValueError(f"Truncated IDX header in {path!s}")
    if data[:2] != b"\x00\x00" or data[2] not in _DTYPES:
        raise ValueError(f"{path!s} is not an IDX file: bad magic number {data[:4].hex()}")
    ndim = data[3]
    header_size = 4 + 4 * ndim
    if len(data) < header_size:
        raise ValueError(f"Truncated IDX header in {path!s}")
    dims = struct.unpack(f">{ndim}I", data[4:header_size])
    dtype = np.dtype(_DTYPES[data[2]])
    if len(data) - header_size != dtype.itemsize * int(np.prod(dims, dtype=np.int64)):
        raise ValueError(f"IDX payload length in {path!s} does not match its header")
    return np.frombuffer(data, dtype=dtype, offset=header_size).reshape(dims)


def read_idx_pair(images_path, labels_path, *, image_shape=(28, 28), num_classes=10):
    """Read and cross-check an images file ``(N, rows, cols)`` and a labels file ``(N,)``."""
    images, labels = read_idx(images_path), read_idx(labels_path)
    if images.dtype != np.uint8 or images.ndim != 3 or images.shape[1:] != tuple(image_shape):
        raise ValueError(
            f"Expected IDX uint8 images with dimensions (N, {image_shape[0]}, {image_shape[1]}), "
            f"got {images.dtype} {images.shape}"
        )
    if labels.dtype != np.uint8 or labels.ndim != 1:
        raise ValueError(f"Expected IDX uint8 labels of shape (N,), got {labels.dtype} {labels.shape}")
    if len(images) != len(labels) or len(images) == 0:
        raise ValueError(f"IDX image and label counts must match and be nonzero, got {len(images)} and {len(labels)}")
    if labels.max() >= num_classes:
        raise ValueError(f"IDX labels must be digits in [0, {num_classes - 1}]")
    return images, labels


def iter_idx_examples(images_path, labels_path, **kwargs):
    images, labels = read_idx_pair(images_path, labels_path, **kwargs)
    for idx, (image, label) in enumerate(zip(images, labels)):
        yield idx, {"image": image, "label": int(label)}


def idx_split_generators(builder) -> list[SplitGenerator]:
    """``train`` and ``test`` splits from ``SOURCE["assets"]`` keyed ``{split}_images`` / ``{split}_labels``."""
    assets = builder._source()["assets"]
    paths = dict(zip(assets, bulk_download(list(assets.values()), dest_folder=builder._raw_download_dir)))
    return [
        SplitGenerator(
            name=split,
            gen_kwargs={
                "images_path": paths[f"{split}_images"],
                "labels_path": paths[f"{split}_labels"],
                "split": split,
            },
        )
        for split in IDX_SPLITS
    ]
