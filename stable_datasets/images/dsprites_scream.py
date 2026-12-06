from PIL import Image as PILImage

from ._dsprites import DSpritesBase, scream_background


class DSpritesScream(DSpritesBase):
    """dSprites with sprites that invert a random 64x64 patch of "The Scream"."""

    IMAGE_DESCRIPTION = "Images are 64x64x3: the sprite inverts a random patch of The Scream painting."

    def _render(self, mask, rng):
        scream = scream_background()
        x = rng.integers(0, scream.shape[0] - 64)
        y = rng.integers(0, scream.shape[1] - 64)
        image = scream[x : x + 64, y : y + 64].copy()
        sprite = mask == 1
        image[sprite] = 1.0 - image[sprite]
        return PILImage.fromarray((image * 255).astype("uint8"), mode="RGB"), {}
