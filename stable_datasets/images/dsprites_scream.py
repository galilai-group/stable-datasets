import os

import numpy as np
from PIL import Image as PILImage

from stable_datasets.core.schema import DatasetInfo, DatasetSource, DownloadInfo, Features, Sequence, Value, Version
from stable_datasets.core.schema import Image as ImageFeature
from stable_datasets.core.utils import BaseDatasetBuilder


_THIS_DIR = os.path.dirname(os.path.abspath(__file__))

_PROJECT_ROOT = os.path.abspath(os.path.join(_THIS_DIR, "..", ".."))

scream_path = os.path.join(_PROJECT_ROOT, "docs", "source", "datasets", "imgs", "scream.png")


class DSpritesScream(BaseDatasetBuilder):
    """DSprites
    dSprites is a dataset of 2D shapes procedurally generated from 6 ground truth independent latent factors. These factors are color, shape, scale, rotation, x and y positions of a sprite."""

    VERSION = Version("1.0.0")

    SOURCE = DatasetSource(
        homepage="https://github.com/deepmind/dsprites-dataset",
        assets={
            "train": DownloadInfo(
                url="https://github.com/google-deepmind/dsprites-dataset/raw/refs/heads/master/dsprites_ndarray_co1sh3sc6or40x32y32_64x64.npz"
            ),
        },
        citation="""@inproceedings{higgins2017beta,
                    title={beta-vae: Learning basic visual concepts with a constrained variational framework},
                    author={Higgins, Irina and Matthey, Loic and Pal, Arka and Burgess, Christopher and Glorot, Xavier and Botvinick, Matthew and Mohamed, Shakir and Lerchner, Alexander},
                    booktitle={International conference on learning representations},
                    year={2017}""",
    )

    def _info(self):
        return DatasetInfo(
            description=""""dSprites dataset: procedurally generated 2D shapes dataset with known ground-truth factors, "
                "commonly used for disentangled representation learning. "
                "Factors: color (1), shape (3), scale (6), orientation (40), position X (32), position Y (32). "
                "Images are 64x64 binary black-and-white.""",
            features=Features(
                {
                    "image": ImageFeature(),  # (64, 64), grayscale
                    "index": Value("int32"),  # index of the image
                    "label": Sequence(Value("int32")),  # 6 factor indices (classes)
                    "label_values": Sequence(Value("float32")),  # 6 factor continuous values
                    "color": Value("int32"),  # color index (always 0)
                    "shape": Value("int32"),  # shape index (0-2)
                    "scale": Value("int32"),  # scale index (0-5)
                    "orientation": Value("int32"),  # orientation index (0-39)
                    "posX": Value("int32"),  # posX index (0-31)
                    "posY": Value("int32"),  # posY index (0-31)
                    "colorValue": Value("float64"),  # color value (always 1.0)
                    "shapeValue": Value("float64"),  # shape value (1.0, 2.0, 3.0)
                    "scaleValue": Value("float64"),  # scale value (0.5, 1)
                    "orientationValue": Value("float64"),  # orientation value (0, 2pi)
                    "posXValue": Value("float64"),  # posX value (0, 1)
                    "posYValue": Value("float64"),  # posY value (0, 1)
                }
            ),
            supervised_keys=("image", "label"),
            homepage=self.SOURCE["homepage"],
            citation=self.SOURCE["citation"],
        )

    def _generate_examples(self, data_path, split):
        # Load dSprites data
        data = np.load(data_path, allow_pickle=True)
        images = data["imgs"]  # shape: (737280, 64, 64), uint8
        latents_classes = data["latents_classes"]  # shape: (737280, 6), int64
        latents_values = data["latents_values"]  # shape: (737280, 6), float64

        # Load Scream image once
        scream_img = PILImage.open(scream_path).convert("RGB")
        scream_img = scream_img.resize((350, 274))
        scream = np.array(scream_img).astype(np.float32) / 255.0  # (H, W, 3)

        # Iterate over images
        for idx in range(len(images)):
            img = images[idx].astype(np.float32)  # (64, 64), float32

            # Random scream patch
            x_crop = np.random.randint(0, scream.shape[0] - 64)
            y_crop = np.random.randint(0, scream.shape[1] - 64)
            background_patch = scream[x_crop : x_crop + 64, y_crop : y_crop + 64]  # (64, 64, 3)

            # Create mask
            mask = img == 1
            mask = mask[..., None]  # (64, 64, 1)

            # Invert object region
            output_img = np.copy(background_patch)
            output_img[mask.squeeze()] = 1.0 - background_patch[mask.squeeze()]

            # Convert to RGB PIL
            img_pil = PILImage.fromarray((output_img * 255).astype(np.uint8), mode="RGB")

            # Labels
            factors_classes = latents_classes[idx].tolist()
            factors_values = latents_values[idx].tolist()

            yield (
                idx,
                {
                    "image": img_pil,
                    "index": idx,
                    "label": factors_classes,
                    "label_values": factors_values,
                    "color": factors_classes[0],
                    "shape": factors_classes[1],
                    "scale": factors_classes[2],
                    "orientation": factors_classes[3],
                    "posX": factors_classes[4],
                    "posY": factors_classes[5],
                    "colorValue": factors_values[0],
                    "shapeValue": factors_values[1],
                    "scaleValue": factors_values[2],
                    "orientationValue": factors_values[3],
                    "posXValue": factors_values[4],
                    "posYValue": factors_values[5],
                },
            )
