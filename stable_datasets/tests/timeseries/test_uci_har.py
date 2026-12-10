import hashlib
import io
import zipfile

import numpy as np
import pyarrow as pa
import pytest

from stable_datasets.tests.timeseries._contract import assert_cache_reopens_offline, offline_kwargs, patch_download
from stable_datasets.timeseries import UCIHAR


def test_uci_har_official_archive(tmp_path):
    downloads = tmp_path / "downloads"
    data = UCIHAR(download_dir=downloads, processed_cache_dir=tmp_path / "cache")
    assert set(data) == {"train", "test"}
    paths = list(downloads.glob("UCI_HAR.*.zip"))
    assert len(paths) == 1
    path = paths[0]
    assert hashlib.sha256(path.read_bytes()).hexdigest() == UCIHAR.SOURCE["assets"]["train"].checksum.split(":")[1]

    expected_counts = {"train": [1226, 1073, 986, 1286, 1374, 1407], "test": [496, 471, 420, 491, 532, 537]}
    subject_sets = {}
    with zipfile.ZipFile(path) as outer:
        with zipfile.ZipFile(io.BytesIO(outer.read("UCI HAR Dataset.zip"))) as archive:
            for split, size in [("train", 7352), ("test", 2947)]:
                dataset = data[split]
                assert len(dataset) == size
                assert set(dataset[0]) == {"series", "label", "subject_id"}
                assert dataset.features.to_arrow_schema().field("series").type == pa.list_(pa.list_(pa.float32()))
                assert dataset.features.to_arrow_schema().field("subject_id").type == pa.int32()
                series = dataset.column("series")
                assert {len(row) for row in series} == {128}
                assert {len(step) for row in series for step in row} == {9}
                labels = dataset.column("label")
                subjects = dataset.column("subject_id")
                np.testing.assert_array_equal(np.bincount(labels, minlength=6), expected_counts[split])

                prefix = f"UCI HAR Dataset/{split}/"
                with archive.open(f"{prefix}y_{split}.txt") as stream:
                    np.testing.assert_array_equal(labels, np.loadtxt(stream, dtype=np.int64) - 1)
                with archive.open(f"{prefix}subject_{split}.txt") as stream:
                    np.testing.assert_array_equal(subjects, np.loadtxt(stream, dtype=np.int32))
                for channel, name in enumerate(UCIHAR.CHANNEL_NAMES):
                    with archive.open(f"{prefix}Inertial Signals/{name}_{split}.txt") as stream:
                        source = np.loadtxt(stream, dtype=np.float32)
                    assert source.shape == (size, 128)
                    for index in (0, size - 1):
                        actual = np.asarray(dataset[index]["series"], dtype=np.float32)
                        np.testing.assert_array_equal(actual[:, channel], source[index])
                subject_sets[split] = set(subjects)

    assert len(subject_sets["train"]) == 21
    assert len(subject_sets["test"]) == 9
    assert subject_sets["train"].isdisjoint(subject_sets["test"])
    assert subject_sets["train"] | subject_sets["test"] == set(range(1, 31))


def _archive(tmp_path, replacement=None):
    members = {}
    for split, labels, subjects in [("train", [1, 6], [1, 3]), ("test", [2], [2])]:
        prefix = f"UCI HAR Dataset/{split}/"
        members[f"{prefix}y_{split}.txt"] = "\n".join(map(str, labels))
        members[f"{prefix}subject_{split}.txt"] = "\n".join(map(str, subjects))
        for channel, name in enumerate(UCIHAR.CHANNEL_NAMES):
            rows = [np.arange(128) + channel * 10000 + row * 1000 for row in range(len(labels))]
            members[f"{prefix}Inertial Signals/{name}_{split}.txt"] = "\n".join(
                " ".join(map(str, row)) for row in rows
            )
    if replacement:
        members.update(replacement)
    inner = io.BytesIO()
    with zipfile.ZipFile(inner, "w") as z:
        for name, content in members.items():
            z.writestr(name, content)
    path = tmp_path / "uci_har.zip"
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("UCI HAR Dataset.zip", inner.getvalue())
    return path


def _builder():
    builder = object.__new__(UCIHAR)
    builder.__init__()
    return builder


def test_uci_har_splits_values_and_cache(tmp_path, monkeypatch):
    requested = patch_download(monkeypatch, _archive(tmp_path))
    kwargs = offline_kwargs(tmp_path)
    data = UCIHAR(**kwargs)
    assert len(requested) == 1, "the two splits share one download"
    assert [len(data[split]) for split in ("train", "test")] == [2, 1]
    values = np.asarray(data["train"][0]["series"])
    assert values.shape == (128, 9)
    np.testing.assert_array_equal(values[:, 0], np.arange(128))
    np.testing.assert_array_equal(values[:, 8], np.arange(128) + 80000)
    assert [row["label"] for row in data["train"]] == [0, 5] and data["test"][0]["label"] == 1
    assert {row["subject_id"] for row in data["train"]} == {1, 3} and {row["subject_id"] for row in data["test"]} == {
        2
    }
    assert_cache_reopens_offline(UCIHAR, kwargs, monkeypatch, splits=("train", "test"))


@pytest.mark.parametrize(
    "member, content, message",
    [
        ("y_train.txt", "0\n6", "labels"),
        ("y_train.txt", "1.5\n6", "invalid literal"),
        ("subject_train.txt", "1", "subject"),
        ("subject_train.txt", "1\n31", "subject"),
        ("Inertial Signals/body_acc_x_train.txt", "1 2\n3 4", "shape"),
        ("Inertial Signals/body_acc_x_train.txt", " ".join(["1"] * 128), "shape"),
        ("Inertial Signals/body_acc_x_train.txt", "\n".join([" ".join(["nan"] * 128)] * 2), "finite"),
    ],
)
def test_uci_har_rejects_invalid_data(tmp_path, member, content, message):
    archive = _archive(tmp_path, {f"UCI HAR Dataset/train/{member}": content})
    with pytest.raises(ValueError, match=message):
        list(_builder()._iter_examples(archive, "train"))
