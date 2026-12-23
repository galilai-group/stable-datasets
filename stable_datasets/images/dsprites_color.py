import numpy as np
from PIL import Image as PILImage

from stable_datasets.core.schema import DatasetInfo, DatasetSource, DownloadInfo, Features, Sequence, Value, Version
from stable_datasets.core.schema import Image as ImageFeature
from stable_datasets.core.utils import BaseDatasetBuilder


class DSpritesColor(BaseDatasetBuilder):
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
        citation="""@inproceedings{locatello2019challenging,
                    title={Challenging Common Assumptions in the Unsupervised Learning of Disentangled Representations},
                    author={Locatello, Francesco and Bauer, Stefan and Lucic, Mario and Raetsch, Gunnar and Gelly, Sylvain and Sch{\"o}lkopf, Bernhard and Bachem, Olivier},
                    booktitle={International Conference on Machine Learning},
                    pages={4114--4124},
                    year={2019}
                    }""",
    )

    def _info(self):
        return DatasetInfo(
            description=""""dSprites dataset: procedurally generated 2D shapes dataset with known ground-truth factors, "
                "commonly used for disentangled representation learning. "
                "Factors: color (1), shape (3), scale (6), orientation (40), position X (32), position Y (32). "
                "Images are 64x64x3 where the object is RGB and background is black""",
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
                    "colorRGB": Sequence(Value("float32")),  # color RGB values (0.5, 1.0)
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
        # Load npz
        data = np.load(data_path, allow_pickle=True)
        images = data["imgs"]  # shape: (737280, 64, 64), uint8
        latents_classes = data["latents_classes"]  # shape: (737280, 6), int64
        latents_values = data["latents_values"]  # shape: (737280, 6), float64

        # Iterate over images
        for idx in range(len(images)):
            img = images[idx]  # (64, 64), uint8
            img = img.astype(np.float32) / 1.0
            color_rgb = np.random.uniform(0.5, 1.0, size=(3,))
            img_rgb = (img[..., None] * color_rgb) * 255
            img_pil = PILImage.fromarray(img_rgb.astype(np.uint8), mode="RGB")

            factors_classes = latents_classes[
                idx
            ].tolist()  # [color_idx, shape_idx, scale_idx, orientation_idx, posX_idx, posY_idx]
            factors_values = latents_values[idx].tolist()

            yield (
                idx,
                {
                    "image": img_pil,
                    "index": idx,
                    "label": factors_classes,
                    "label_values": factors_values,
                    "color": factors_classes[0],  # always 0
                    "shape": factors_classes[1],
                    "scale": factors_classes[2],
                    "orientation": factors_classes[3],
                    "posX": factors_classes[4],
                    "posY": factors_classes[5],
                    "colorValue": factors_values[0],  # always 1.0
                    "colorRGB": color_rgb.tolist(),  # [R, G, B], ∈ [0.5,1.0]
                    "shapeValue": factors_values[1],
                    "scaleValue": factors_values[2],
                    "orientationValue": factors_values[3],
                    "posXValue": factors_values[4],
                    "posYValue": factors_values[5],
                },
            )
