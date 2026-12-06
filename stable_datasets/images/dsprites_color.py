import numpy as np
from PIL import Image as PILImage

from stable_datasets.core.schema import Sequence, Value

from ._dsprites import LOCATELLO_2019, DSpritesBase, dsprites_source


class DSpritesColor(DSpritesBase):
    """dSprites with a uniformly random RGB colour per sprite on a black background."""

    SOURCE = dsprites_source(LOCATELLO_2019)
    IMAGE_DESCRIPTION = "Images are 64x64x3 where the object is RGB and background is black."
    RENDER_FEATURES = {"colorRGB": Sequence(Value("float32"))}  # per-channel colour in [0.5, 1.0]

    def _render(self, mask, rng):
        color_rgb = rng.uniform(0.5, 1.0, size=3)
        image = mask.astype(np.float32)[..., None] * color_rgb * 255
        return PILImage.fromarray(image.astype(np.uint8), mode="RGB"), {"colorRGB": color_rgb.tolist()}
