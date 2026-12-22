import io
import zipfile
from collections import Counter

from PIL import Image

from stable_datasets.core.schema import ClassLabel
from stable_datasets.core.schema import Image as ImageFeature
from stable_datasets.images import TrashNet


LABEL_NAMES = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]
SPLIT_COUNTS = {
    "train": [287, 354, 286, 403, 347, 91],
    "validation": [46, 65, 56, 83, 61, 17],
    "test": [70, 82, 68, 108, 74, 29],
}


def _builder():
    builder = object.__new__(TrashNet)
    builder.__init__()
    return builder


def test_trashnet_metadata():
    builder = _builder()
    assert str(TrashNet.VERSION) == "1.0.0"
    assert set(TrashNet.SOURCE["assets"]) == set(SPLIT_COUNTS)
    assert builder.info.supervised_keys == ("image", "label")
    assert set(builder.info.features) == {"image", "label"}
    assert isinstance(builder.info.features["image"], ImageFeature)
    assert isinstance(builder.info.features["label"], ClassLabel)
    assert builder.info.features["label"].names == LABEL_NAMES
    assert builder.info.homepage == TrashNet.SOURCE["homepage"]
    assert builder.info.citation.startswith("@misc{")


def test_trashnet_real_archive_and_dataset(tmp_path):
    # A fresh directory forces a real source download, even with a populated user cache.
    download_dir = tmp_path / "downloads"
    builder = _builder()
    builder._raw_download_dir = download_dir
    generators = {sg.name: sg.gen_kwargs for sg in builder._split_generators()}
    assert set(generators) == set(SPLIT_COUNTS)
    archive_path = generators["train"]["data_path"]
    with zipfile.ZipFile(archive_path) as archive:
        assert archive.testzip() is None
        image_paths = {
            name
            for name in archive.namelist()
            if name.startswith("dataset-resized/")
            and name.endswith(".jpg")
            and not name.split("/")[-1].startswith("._")
        }
        assert Counter(name.split("/")[-2] for name in image_paths) == dict(
            zip(LABEL_NAMES, [403, 501, 410, 594, 482, 137])
        )
        assert any(name.startswith("__MACOSX/") for name in archive.namelist())
    keys_by_split = {}
    for split, expected_counts in SPLIT_COUNTS.items():
        keys = []
        labels = Counter()
        for key, sample in builder._generate_examples(**generators[split]):
            assert isinstance(key, str)
            assert key in image_paths
            assert set(sample) == {"image", "label"}
            assert isinstance(sample["image"], bytes)
            assert isinstance(sample["label"], int)
            assert 0 <= sample["label"] < len(LABEL_NAMES)
            assert LABEL_NAMES[sample["label"]] == key.split("/")[-2]
            with Image.open(io.BytesIO(sample["image"])) as image:
                image.verify()
            keys.append(key)
            labels[sample["label"]] += 1
        assert len(keys) == len(set(keys)) == sum(expected_counts)
        assert labels == dict(enumerate(expected_counts))
        manifest = generators[split]["manifest"]
        expected_files = [line.split()[0] for line in manifest.read_text(encoding="utf-8").splitlines()]
        assert [key.split("/")[-1] for key in keys] == expected_files
        assert all(set(keys).isdisjoint(other) for other in keys_by_split.values())
        keys_by_split[split] = set(keys)
    assert set.union(*keys_by_split.values()) == image_paths

    # Exercise the public builder, Arrow preparation and decoding, not just the generator.
    datasets = TrashNet(download_dir=download_dir, processed_cache_dir=tmp_path / "processed")
    assert set(datasets) == set(SPLIT_COUNTS)
    for split, expected_counts in SPLIT_COUNTS.items():
        dataset = datasets[split]
        assert len(dataset) == sum(expected_counts)
        labels = Counter()
        for sample in dataset:
            assert set(sample) == {"image", "label"}
            assert isinstance(sample["image"], Image.Image)
            assert sample["image"].mode == "RGB"
            assert sample["image"].size == (512, 384)
            sample["image"].load()
            assert isinstance(sample["label"], int)
            assert 0 <= sample["label"] < len(LABEL_NAMES)
            labels[sample["label"]] += 1
        assert labels == dict(enumerate(expected_counts))
