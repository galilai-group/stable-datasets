from stable_datasets.images import FacePointing
from stable_datasets.tests.images._contract import assert_image_classification


def test_face_pointing_dataset():
    def person_and_angles(dataset, sample):
        assert 1 <= sample["person_id"] <= 15
        assert len(sample["angles"]) == 2, "angles are (vertical, horizontal)"
        step = max(len(dataset) // 10, 1)
        assert len({dataset[i]["person_id"] for i in range(0, len(dataset), step)}) >= 2

    assert_image_classification(
        FacePointing,
        {"train": None},
        keys=["image", "person_id", "angles"],
        channels=3,
        extra=person_and_angles,
    )
