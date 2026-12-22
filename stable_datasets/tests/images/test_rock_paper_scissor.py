from stable_datasets.images import RockPaperScissor
from stable_datasets.tests.images._contract import assert_image_classification


def test_rock_paper_scissor_dataset():
    assert_image_classification(
        RockPaperScissor,
        {"train": None, "test": None},
        num_classes=3,
        channels=3,
        min_distinct_labels=2,
    )
