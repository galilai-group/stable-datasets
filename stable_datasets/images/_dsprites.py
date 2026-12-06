"""Shared implementation of the dSprites family (plain, colour, noise and scream backgrounds).

All four variants read the same ``.npz`` and expose the same six ground-truth factors. They differ only in how
the binary sprite mask is rendered into an image, which each variant defines in :meth:`DSpritesBase._render`.
Rendering randomness is seeded from the example index, so a rebuilt cache is bit-identical.
"""

from __future__ import annotations

import functools
from importlib import resources

import numpy as np
from PIL import Image as PILImage

from stable_datasets.core.schema import DatasetInfo, DatasetSource, DownloadInfo, Features, Sequence, Value, Version
from stable_datasets.core.schema import Image as ImageFeature
from stable_datasets.core.utils import BaseDatasetBuilder


DSPRITES_URL = (
    "https://github.com/google-deepmind/dsprites-dataset/raw/refs/heads/master/"
    "dsprites_ndarray_co1sh3sc6or40x32y32_64x64.npz"
)

HIGGINS_2017 = """@inproceedings{higgins2017beta,
    title={beta-vae: Learning basic visual concepts with a constrained variational framework},
    author={Higgins, Irina and Matthey, Loic and Pal, Arka and Burgess, Christopher and Glorot, Xavier and Botvinick, Matthew and Mohamed, Shakir and Lerchner, Alexander},
    booktitle={International conference on learning representations},
    year={2017}
}"""

LOCATELLO_2019 = """@inproceedings{locatello2019challenging,
    title={Challenging Common Assumptions in the Unsupervised Learning of Disentangled Representations},
    author={Locatello, Francesco and Bauer, Stefan and Lucic, Mario and Raetsch, Gunnar and Gelly, Sylvain and Sch{\\"o}lkopf, Bernhard and Bachem, Olivier},
    booktitle={International Conference on Machine Learning},
    pages={4114--4124},
    year={2019}
}"""

_FACTORS = ("color", "shape", "scale", "orientation", "posX", "posY")


def dsprites_source(citation: str) -> DatasetSource:
    return DatasetSource(
        homepage="https://github.com/deepmind/dsprites-dataset",
        assets={"train": DownloadInfo(url=DSPRITES_URL)},
        citation=citation,
    )


@functools.cache
def scream_background() -> np.ndarray:
    """The 350x274 RGB "The Scream" painting, as float32 in [0, 1], shipped inside the package."""
    with resources.files("stable_datasets.images").joinpath("_scream.png").open("rb") as f:
        img = PILImage.open(f).convert("RGB").resize((350, 274))
    return np.asarray(img, dtype=np.float32) / 255.0


class DSpritesBase(BaseDatasetBuilder):
    """dSprites: 2D shapes generated from six independent ground-truth latent factors (color, shape, scale,
    rotation, x and y position)."""

    VERSION = Version("1.0.0")
    SOURCE = dsprites_source(HIGGINS_2017)

    IMAGE_DESCRIPTION = "Images are 64x64 binary black-and-white."
    # Extra per-example features ``_render`` returns next to the image, as {name: feature}.
    RENDER_FEATURES: dict = {}

    def _render(self, mask: np.ndarray, rng: np.random.Generator) -> tuple[PILImage.Image, dict]:
        """Render the uint8 0/1 sprite ``mask`` to an image, plus any ``RENDER_FEATURES`` values."""
        return PILImage.fromarray(mask * 255, mode="L"), {}

    def _info(self):
        features = {
            "image": ImageFeature(),
            "index": Value("int32"),
            "label": Sequence(Value("int32")),  # the six factor indices
            "label_values": Sequence(Value("float32")),  # the six factor values
        }
        features.update({name: Value("int32") for name in _FACTORS})
        features["colorValue"] = Value("float64")
        features.update(self.RENDER_FEATURES)
        features.update({f"{name}Value": Value("float64") for name in _FACTORS[1:]})
        return DatasetInfo(
            description=(
                "dSprites: procedurally generated 2D shapes with known ground-truth factors, commonly used for "
                "disentangled representation learning. Factors: color (1), shape (3), scale (6), orientation (40), "
                f"position X (32), position Y (32). {self.IMAGE_DESCRIPTION}"
            ),
            features=Features(features),
            supervised_keys=("image", "label"),
            homepage=self.SOURCE["homepage"],
            citation=self.SOURCE["citation"],
        )

    def _iter_examples(self, data_path, split):
        data = np.load(data_path, allow_pickle=True)
        images = data["imgs"]  # (737280, 64, 64) uint8 in {0, 1}
        latents_classes = data["latents_classes"]  # (737280, 6) int64
        latents_values = data["latents_values"]  # (737280, 6) float64

        for idx in range(len(images)):
            image, extras = self._render(images[idx], np.random.default_rng(idx))
            classes = latents_classes[idx].tolist()
            values = latents_values[idx].tolist()
            example = {"image": image, "index": idx, "label": classes, "label_values": values}
            example.update(zip(_FACTORS, classes))
            example["colorValue"] = values[0]
            example.update(extras)
            example.update({f"{name}Value": v for name, v in zip(_FACTORS[1:], values[1:])})
            yield idx, example
