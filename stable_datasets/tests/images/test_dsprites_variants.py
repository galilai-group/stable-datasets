"""Offline checks on the dSprites family: rebuilds must be bit-identical and every variant must be self-contained."""

import numpy as np
import pytest

from stable_datasets.images import DSprites, DSpritesColor, DSpritesNoise, DSpritesScream
from stable_datasets.images._dsprites import scream_background
from stable_datasets.tests.images._contract import builder_instance


@pytest.fixture(scope="module")
def tiny_npz(tmp_path_factory):
    rng = np.random.default_rng(0)
    path = tmp_path_factory.mktemp("dsprites") / "dsprites.npz"
    np.savez(
        path,
        imgs=(rng.random((4, 64, 64)) > 0.8).astype(np.uint8),
        latents_classes=rng.integers(0, 3, (4, 6)),
        latents_values=rng.random((4, 6)),
    )
    return path


def _examples(cls, path):
    builder = builder_instance(cls)
    return [example for _, example in builder._iter_examples(path, "train")]


@pytest.mark.parametrize("cls", [DSprites, DSpritesColor, DSpritesNoise, DSpritesScream])
def test_examples_match_the_declared_features_and_are_reproducible(cls, tiny_npz):
    builder = builder_instance(cls)
    first, second = _examples(cls, tiny_npz), _examples(cls, tiny_npz)
    assert list(first[0]) == list(builder.info.features)
    for a, b in zip(first, second):
        assert np.array_equal(np.asarray(a["image"]), np.asarray(b["image"])), "rendering must not be random"
        assert {k: v for k, v in a.items() if k != "image"} == {k: v for k, v in b.items() if k != "image"}


def test_variants_render_what_their_description_says(tiny_npz):
    plain, color, noise, scream = (
        _examples(c, tiny_npz)[0] for c in (DSprites, DSpritesColor, DSpritesNoise, DSpritesScream)
    )
    assert np.asarray(plain["image"]).shape == (64, 64)
    assert set(np.unique(np.asarray(plain["image"]))) <= {0, 255}
    assert all(np.asarray(v["image"]).shape == (64, 64, 3) for v in (color, noise, scream))
    assert len(color["colorRGB"]) == 3 and "colorRGB" not in plain


def test_scream_background_ships_inside_the_package():
    assert scream_background().shape == (274, 350, 3)
