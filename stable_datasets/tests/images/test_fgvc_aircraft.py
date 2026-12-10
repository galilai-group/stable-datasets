from stable_datasets.images import FGVCAircraft
from stable_datasets.tests.images._contract import assert_image_classification


def test_fgvc_aircraft_dataset():
    assert_image_classification(
        FGVCAircraft,
        {"train": 3334, "validation": 3333, "test": 3333},
        num_classes=100,
        channels=3,
        load_kwargs={"config_name": "variant"},
    )
