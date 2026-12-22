from stable_datasets.images.kits23 import KiTS23


def test_kits23_is_registered():
    assert str(KiTS23.VERSION) == "1.0.0"
    assert KiTS23.SOURCE.homepage.startswith("https://")
