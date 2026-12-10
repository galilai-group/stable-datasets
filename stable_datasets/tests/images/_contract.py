"""Shared checks and fake-archive helpers for the image dataset tests.

Every ``test_<dataset>.py`` that downloads a real dataset states only what is specific to it (split sizes, image
shape, class count) and leaves the rest of the contract to :func:`assert_image_classification`.

Offline tests build a tiny archive with the layout of the real release (:func:`image_bytes`, :func:`write_zip`,
:func:`write_tar`), serve it through :func:`patch_download`, and check the generic cache contract once through
:func:`assert_cache_reopens_offline`. What stays in each file is what is unique to the builder: its layout, parsing and
labels.
"""

from __future__ import annotations

import io
import tarfile
import zipfile
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from stable_datasets import StableDataset, StableDatasetDict
from stable_datasets.core import utils


def assert_pil_image(image, *, shape=None, channels=None, mode=None, size=None):
    """Check ``image`` is an 8-bit PIL image. ``shape`` is the exact numpy shape, ``channels`` the number of
    colour channels of an (H, W, C) image, ``mode`` the PIL mode and ``size`` the PIL (width, height)."""
    assert isinstance(image, Image.Image), f"Expected a PIL image, got {type(image)}."
    pixels = np.asarray(image)
    assert pixels.dtype == np.uint8, f"Expected uint8 pixels, got {pixels.dtype}."
    if shape is not None:
        assert pixels.shape == tuple(shape), f"Expected image shape {tuple(shape)}, got {pixels.shape}."
    if channels is not None:
        assert pixels.ndim == 3 and pixels.shape[2] == channels, f"Expected {channels} channels, got {pixels.shape}."
    if mode is not None:
        assert image.mode == mode, f"Expected mode {mode}, got {image.mode}."
    if size is not None:
        assert image.size == tuple(size), f"Expected image size {tuple(size)}, got {image.size}."


def assert_class_label(label, num_classes):
    assert isinstance(label, int | np.integer), f"Label should be an integer, got {type(label)}."
    assert 0 <= label < num_classes, f"Label should be in [0, {num_classes}), got {label}."


def assert_image_classification(
    cls,
    splits,
    *,
    num_classes=None,
    shape=None,
    channels=None,
    mode=None,
    size=None,
    keys=("image", "label"),
    class_names=None,
    min_distinct_labels=None,
    all_classes=False,
    extra=None,
    load_kwargs=None,
):
    """Download ``cls`` and check each split in ``splits`` (``{name: expected_size}``; a size of ``None`` only
    requires the split to be non-empty), then validate the first sample of the first split.

    ``all_classes`` checks every class index appears in the first split.
    ``extra(first_split_dataset, first_sample)`` runs the dataset-specific checks that remain.
    """
    load_kwargs = load_kwargs or {}
    datasets = {name: cls(split=name, **load_kwargs) for name in splits}
    for name, expected in splits.items():
        if expected is None:
            assert len(datasets[name]) > 0, f"Expected a non-empty {name} split."
        else:
            assert len(datasets[name]) == expected, f"Expected {expected} {name} samples, got {len(datasets[name])}."
        assert set(datasets[name][0]) == set(keys), f"{name}: expected keys {set(keys)}, got {set(datasets[name][0])}."

    dataset = datasets[next(iter(splits))]
    sample = dataset[0]
    assert_pil_image(sample["image"], shape=shape, channels=channels, mode=mode, size=size)
    if num_classes is not None:
        assert_class_label(sample["label"], num_classes)
    if class_names is not None:
        assert dataset.info.features["label"].names == list(class_names)
    if min_distinct_labels is not None:
        step = max(len(dataset) // 10, 1)
        distinct = {dataset[i]["label"] for i in range(0, len(dataset), step)}
        assert len(distinct) >= min_distinct_labels, f"Expected {min_distinct_labels}+ classes, got {distinct}."
    if all_classes:
        assert set(dataset.column("label")) == set(range(num_classes)), "Expected every class to appear."
    if extra is not None:
        extra(dataset, sample)


def assert_dsprites_factors(dataset, sample):
    """The six dSprites factor indices and values, shared by every dSprites variant."""
    classes, values = sample["label"], sample["label_values"]
    assert len(classes) == 6 and len(values) == 6
    assert [sample[name] for name in ("color", "shape", "scale", "orientation", "posX", "posY")] == classes
    assert [0 <= c < n for c, n in zip(classes, (1, 3, 6, 40, 32, 32))] == [True] * 6
    assert sample["colorValue"] == 1.0
    assert sample["shapeValue"] in (1.0, 2.0, 3.0)
    assert 0.5 <= sample["scaleValue"] <= 1
    assert 0 <= sample["orientationValue"] <= 2 * np.pi
    assert 0 <= sample["posXValue"] <= 1 and 0 <= sample["posYValue"] <= 1


def image_bytes(mode="RGB", size=(8, 8), fmt="JPEG", *, color=None, seed=None, **save_kwargs):
    """Encode a small image. ``seed`` fills it with random pixels (distinct files), else it is one ``color``."""
    if seed is None:
        image = Image.new(mode, size, color=color if color is not None else 0)
    else:
        channels = len(Image.new(mode, (1, 1)).getbands())
        shape = (size[1], size[0]) if channels == 1 else (size[1], size[0], channels)
        image = Image.fromarray(np.random.default_rng(seed).integers(0, 256, size=shape, dtype=np.uint8), mode=mode)
    buffer = io.BytesIO()
    image.save(buffer, format=fmt, **save_kwargs)
    return buffer.getvalue()


def write_zip(path, entries):
    """Write a ZIP from ``{name: bytes}`` or ``[(name | ZipInfo, bytes)]``; a ``None`` payload is an empty entry."""
    items = entries.items() if isinstance(entries, dict) else entries
    with zipfile.ZipFile(path, "w") as archive:
        for name, data in items:
            if isinstance(name, str):
                member = zipfile.ZipInfo(name)
                # ZipInfo normalizes backslashes on Windows; keep the hostile spelling in the archive.
                member.filename = member.orig_filename = name
            else:
                member = name
            archive.writestr(member, b"" if data is None else data)
    return Path(path)


def write_tar(path, entries, mode="w"):
    """Write a tar (to a path or an open binary file) from ``{name: bytes}`` or ``[(name, bytes, tarinfo type)]``; a
    ``None`` payload is a folder."""
    items = [(n, d, None) for n, d in entries.items()] if isinstance(entries, dict) else list(entries)
    archive_ctx = tarfile.open(fileobj=path, mode=mode) if hasattr(path, "write") else tarfile.open(path, mode)
    with archive_ctx as archive:
        for name, data, kind in items:
            info = tarfile.TarInfo(name)
            info.type = kind or (tarfile.DIRTYPE if data is None else tarfile.REGTYPE)
            if info.type == tarfile.REGTYPE:
                info.size = len(data)
                archive.addfile(info, io.BytesIO(data))
            else:
                if info.type in (tarfile.SYMTYPE, tarfile.LNKTYPE):
                    info.linkname = "target"
                archive.addfile(info)
    return path if hasattr(path, "write") else Path(path)


def reverse_zip(source, target):
    """Copy a ZIP with its members in the opposite order, to check that output does not follow archive order."""
    with zipfile.ZipFile(source) as src, zipfile.ZipFile(target, "w") as dst:
        for member in reversed(src.infolist()):
            dst.writestr(member, src.read(member))
    return Path(target)


def offline_kwargs(tmp_path):
    return {"download_dir": tmp_path / "downloads", "processed_cache_dir": tmp_path / "processed"}


def patch_download(monkeypatch, files, *, target="stable_datasets.core.utils.bulk_download"):
    """Serve local ``files`` (one path, repeated for every requested asset, or one path per asset) instead of
    downloading. Returns the list of every requested ``DownloadInfo`` so a test can check the asset spec."""
    requested = []

    def fake_bulk_download(infos, dest_folder, *args, **kwargs):
        infos = list(infos)
        requested.extend(infos)
        return list(files) if isinstance(files, list | tuple) else [files] * len(infos)

    monkeypatch.setattr(target, fake_bulk_download)
    return requested


def forbid_download(monkeypatch, *extra):
    """Fail on any download or HTTP request; ``extra`` are ``(object, attribute)`` pairs or dotted paths to forbid too."""

    def forbidden(*args, **kwargs):
        pytest.fail("a warm cache must not download or reopen raw assets")

    monkeypatch.setattr(utils, "bulk_download", forbidden)
    monkeypatch.setattr(utils, "download", forbidden)
    monkeypatch.setattr(utils.requests.sessions.Session, "request", forbidden)
    for target in extra:
        args = target if isinstance(target, tuple) else (target,)
        monkeypatch.setattr(*args, forbidden)


def build_all(datasets):
    """A builder returns an unbuilt split lazily: build it now, so a bad archive fails here and not on first access."""
    if isinstance(datasets, StableDataset):
        return datasets.download()
    return StableDatasetDict({name: ds.download() for name, ds in datasets.items()})


def cache_snapshot(directory):
    return {p: (p.stat().st_mtime_ns, p.stat().st_size) for p in Path(directory).rglob("*") if p.is_file()}


def assert_cache_reopens_offline(cls, kwargs, monkeypatch, *, splits=("train",), forbid=(), unknown="validation"):
    """After a first build, every split reopens from the processed cache without touching the network or the raw
    archive, byte-for-byte unchanged, and an unknown split gets the base class error."""
    before = cache_snapshot(kwargs["processed_cache_dir"])
    assert before, "the first build wrote no cache"
    forbid_download(monkeypatch, *forbid)
    everything = cls(**kwargs)
    assert isinstance(everything, StableDatasetDict) and set(everything) == set(splits)
    for split in splits:
        reopened = cls(split=split, **kwargs)
        assert isinstance(reopened, StableDataset)
        assert list(reopened.with_format("raw")) == list(everything[split].with_format("raw"))
    with pytest.raises(ValueError, match="not found"):
        cls(split=unknown, **kwargs)
    assert cache_snapshot(kwargs["processed_cache_dir"]) == before


def assert_unbuilt(tmp_path):
    """Invalid input must fail before a processed cache is published."""
    assert not list((tmp_path / "processed").rglob("_metadata.json"))


def builder_instance(cls, **kwargs):
    """A builder without downloading or caching anything, to call its parsing methods directly."""
    builder = object.__new__(cls)
    cls.__init__(builder, **kwargs)
    return builder
