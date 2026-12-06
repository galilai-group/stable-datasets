from stable_datasets.images import TinyImagenetC
from stable_datasets.tests.images._contract import assert_image_classification


EXPECTED_SIZE = 15 * 5 * 10000  # 15 corruptions x 5 levels x 10k validation images


def test_tiny_imagenet_c_dataset():
    def corruption_metadata(dataset, sample):
        assert isinstance(sample["corruption_name"], str)
        assert 1 <= sample["corruption_level"] <= 5
        assert len(TinyImagenetC(split=None)["test"]) == EXPECTED_SIZE

    assert_image_classification(
        TinyImagenetC,
        {"test": EXPECTED_SIZE},
        keys=["image", "label", "corruption_name", "corruption_level"],
        shape=(64, 64, 3),
        extra=corruption_metadata,
    )
