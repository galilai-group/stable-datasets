from stable_datasets.video.kinetics import Kinetics


def test_kinetics_is_registered():
    assert str(Kinetics.VERSION) == "1.0.0"
    assert Kinetics.SOURCE.homepage.startswith("https://")
