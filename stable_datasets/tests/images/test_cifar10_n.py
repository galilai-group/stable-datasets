from stable_datasets.images import CIFAR10N
from stable_datasets.tests.images._contract import assert_image_classification


ANNOTATION_FIELDS = ["aggre_label", "worse_label", "random_label1", "random_label2", "random_label3"]


def test_cifar10n_dataset():
    def annotations(dataset, sample):
        for field in ANNOTATION_FIELDS:
            assert 0 <= sample[field] < 10, f"{field} should be in [0, 10), got {sample[field]}."
        test_sample = CIFAR10N(split="test")[0]
        assert all(test_sample[field] is None for field in ANNOTATION_FIELDS), "The test split has no annotations."

    assert_image_classification(
        CIFAR10N,
        {"train": 50000, "test": 10000},
        keys=["image", "label", *ANNOTATION_FIELDS],
        num_classes=10,
        shape=(32, 32, 3),
        extra=annotations,
    )
