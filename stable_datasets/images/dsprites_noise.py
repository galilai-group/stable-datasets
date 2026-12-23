import numpy as np
from PIL import Image as PILImage

from ._dsprites import LOCATELLO_2019, DSpritesBase, dsprites_source


class DSpritesNoise(DSpritesBase):
    """dSprites with white sprites on a uniform-noise background."""

    SOURCE = dsprites_source(LOCATELLO_2019)
    IMAGE_DESCRIPTION = "Images are 64x64x3. The object is white and the background is noise."

    def _render(self, mask, rng):
        noise = rng.uniform(0, 1, size=(64, 64, 3))
        image = np.minimum(mask.astype(np.float32)[..., None] + noise, 1.0) * 255
        return PILImage.fromarray(image.astype(np.uint8), mode="RGB"), {}
