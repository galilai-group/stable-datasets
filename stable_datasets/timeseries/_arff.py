"""Shared reader for single-file ARFF classification datasets from the timeseriesclassification.com archive."""

from __future__ import annotations

import io
import zipfile

import numpy as np
from scipy.io import arff

from stable_datasets.core.schema import (
    ClassLabel,
    DatasetInfo,
    DatasetSource,
    DownloadInfo,
    Features,
    Sequence,
    Value,
)

from ._zip_utils import find_zip_member


def label_name(value) -> str:
    """The text of an ARFF nominal value, which scipy returns as bytes."""
    if isinstance(value, bytes):
        return value.decode("utf-8")
    if hasattr(value, "item"):
        value = value.item()
    return str(value)


def arff_source(name: str, citation: str) -> DatasetSource:
    """Source of ``name``, whose ``{name}.zip`` holds ``{name}_TRAIN.arff`` and ``{name}_TEST.arff``."""
    url = f"http://www.timeseriesclassification.com/Downloads/{name}.zip"
    return DatasetSource(
        homepage=f"http://www.timeseriesclassification.com/description.php?Dataset={name}",
        assets={"train": DownloadInfo(url=url), "test": DownloadInfo(url=url)},
        citation=citation,
    )


def arff_info(builder, description: str, label: ClassLabel) -> DatasetInfo:
    return DatasetInfo(
        description=description,
        features=Features({"series": Sequence(Sequence(Value("float32"))), "label": label}),
        supervised_keys=("series", "label"),
        homepage=builder.SOURCE["homepage"],
        citation=builder.SOURCE["citation"],
    )


def iter_arff_examples(data_path, name: str, split: str):
    """Yield ``(idx, {"series": (steps, 1), "label": class id})`` from ``{name}_{SPLIT}.arff`` in the archive."""
    with zipfile.ZipFile(data_path) as archive:
        member = find_zip_member(archive, f"{name}_{split.upper()}.arff")
        text = io.StringIO(archive.read(member).decode("utf-8", errors="replace"))
    records, meta = arff.loadarff(text)

    names = meta.names()
    columns = np.asarray([records[n] for n in names], dtype=object)
    series = columns[:-1].T.astype("float32")
    labels = columns[-1]

    declared = [label_name(v) for v in meta[names[-1]][1]] or sorted({label_name(v) for v in labels})
    label_to_id = {n: idx for idx, n in enumerate(declared)}

    for idx, (x, y) in enumerate(zip(series, labels)):
        yield idx, {"series": x[:, None], "label": label_to_id[label_name(y)]}
