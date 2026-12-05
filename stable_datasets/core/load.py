"""``load_dataset``: a builder (the class or its name) called with the loader's keywords."""

from __future__ import annotations

from .utils import BaseDatasetBuilder


def load_dataset(builder: type[BaseDatasetBuilder] | str, *args, **kwargs):
    """``load_dataset(CIFAR10, split="train")`` is ``CIFAR10(split="train")``; the name may be a string
    (``load_dataset("CIFAR10", ...)``, case-insensitive). Keywords are the builder's: ``split``, ``storage``,
    ``processed_cache_dir``, and for a lossy task copy ``materialize={...}``, ``path=``, ``overwrite=``
    (see :mod:`stable_datasets.core.materialize`). Without ``materialize`` the result is the canonical, lossless dataset."""
    if isinstance(builder, str):
        builder = _find(builder)
    return builder(*args, **kwargs)


def _find(name: str) -> type[BaseDatasetBuilder]:
    from .. import images, timeseries, video

    wanted = name.lower()
    for package in (images, timeseries, video):
        for attr in dir(package):
            value = getattr(package, attr)
            if attr.lower() == wanted and isinstance(value, type) and issubclass(value, BaseDatasetBuilder):
                return value
    raise ValueError(f"no dataset builder named {name!r}")
