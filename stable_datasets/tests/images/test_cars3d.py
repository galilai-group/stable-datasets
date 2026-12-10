from stable_datasets.images import Cars3D
from stable_datasets.tests.images._contract import assert_image_classification


def test_cars3d_dataset():
    def factor_labels(dataset, sample):
        car_type, elevation, azimuth = sample["car_type"], sample["elevation"], sample["azimuth"]
        assert 0 <= car_type < 183
        assert 0 <= elevation < 4
        assert 0 <= azimuth < 24
        assert sample["label"] == [car_type, elevation, azimuth]

    assert_image_classification(
        Cars3D,
        {"train": 183 * 24 * 4},
        keys=["image", "car_type", "elevation", "azimuth", "label"],
        shape=(128, 128, 3),
        extra=factor_labels,
    )
