from PIL import Image

from stable_datasets.images import EuroSAT
from stable_datasets.tests.images._contract import (
    assert_image_classification,
    builder_instance,
    image_bytes,
    write_zip,
)


def _builder():
    return builder_instance(EuroSAT)


def test_eurosat_iter_examples_matches_info(tmp_path):
    """Smoke-test _iter_examples on a tiny synthetic archive mirroring the real layout."""
    builder = _builder()
    names = builder.info.features["label"].names

    entries = {f"2750/{name}/{name}_1.jpg": image_bytes("RGB", (64, 64), color=(10, 20, 30)) for name in names[:3]}
    entries["2750/README.txt"] = b"not an image"
    entries["2750/UnknownClass/UnknownClass_1.jpg"] = b"ignored"
    zip_path = write_zip(tmp_path / "EuroSAT.zip", entries)

    examples = list(builder._iter_examples(data_path=zip_path, split="train"))

    assert len(examples) == 3
    for key, example in examples:
        assert set(example.keys()) == set(builder.info.features.keys())
        assert isinstance(example["image"], Image.Image)
        assert example["image"].mode == "RGB"
        assert isinstance(example["label"], int)
        assert names[example["label"]] == key.split("/")[-2]


def test_eurosat_dataset():
    # EuroSAT ships as one archive with no official split; the builder exposes it as a single "train" split.
    assert_image_classification(
        EuroSAT, {"train": 27000}, num_classes=10, channels=3, all_classes=True, class_names=EuroSAT._labels()
    )
