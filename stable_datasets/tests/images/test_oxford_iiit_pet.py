from PIL import Image

from stable_datasets.core.splits import Split
from stable_datasets.images import OxfordIIITPet
from stable_datasets.tests.images._contract import (
    assert_image_classification,
    builder_instance,
    image_bytes,
    write_tar,
)


def _builder():
    return builder_instance(OxfordIIITPet)


def test_oxford_iiit_pet_class_ids_and_splits():
    builder = _builder()
    assert builder._candidate_splits() == [Split.TRAIN, Split.TEST]
    # Index i must be official class id i + 1 (annotations/list.txt).
    names = builder.info.features["label"].names
    assert len(names) == 37
    assert (names[0], names[3], names[26], names[36]) == ("Abyssinian", "basset_hound", "Ragdoll", "yorkshire_terrier")


def test_oxford_iiit_pet_iter_examples_matches_info(tmp_path):
    """Smoke-test _iter_examples on tiny synthetic archives mirroring the real layout."""
    builder = _builder()
    names = builder.info.features["label"].names

    images_path = write_tar(
        tmp_path / "images.tar.gz",
        {
            **{
                f"images/{image_id}.jpg": image_bytes("RGB", (32, 24), color=(10, 20, 30))
                for image_id in ["Abyssinian_1", "basset_hound_2", "yorkshire_terrier_3"]
            },
            "images/broken_4.jpg": b"not a jpeg",
        },
        "w:gz",
    )
    annotations_path = write_tar(
        tmp_path / "annotations.tar.gz",
        {
            "annotations/trainval.txt": b"#comment\nAbyssinian_1 1 1 1\nbasset_hound_2 4 2 3\n",
            "annotations/test.txt": b"yorkshire_terrier_3 37 2 25\n",
        },
        "w:gz",
    )

    path_map = {"images": images_path, "annotations": annotations_path}
    train = list(builder._iter_examples(path_map=path_map, split="trainval"))
    test = list(builder._iter_examples(path_map=path_map, split="test"))

    assert [key for key, _ in train] == ["Abyssinian_1", "basset_hound_2"]
    assert [key for key, _ in test] == ["yorkshire_terrier_3"]
    for key, example in train + test:
        assert set(example.keys()) == set(builder.info.features.keys())
        assert isinstance(example["image"], Image.Image)
        assert example["image"].mode == "RGB"
        assert isinstance(example["label"], int)
        assert names[example["label"]] == key.rsplit("_", 1)[0]


def test_oxford_iiit_pet_dataset():
    assert_image_classification(OxfordIIITPet, {"train": 3680, "test": 3669}, num_classes=37, channels=3)
