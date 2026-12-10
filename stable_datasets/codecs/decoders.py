"""``decode_resized``: one JPEG (or PNG) frame to a fixed-size RGB array on the CPU."""

import numpy as np


def _np(f):
    if isinstance(f, np.ndarray):
        return f
    if isinstance(f, (bytes, bytearray, memoryview)):
        return np.frombuffer(f, np.uint8)
    return f.numpy()


def decode_resized(jpeg, height, width):
    """One frame (bytes or uint8 array) -> uint8 (height, width, 3): libjpeg-turbo decode (torchvision; PIL for what
    it cannot read, e.g. CMYK or PNG) and antialiased bilinear resize."""
    import io

    import torch
    import torch.nn.functional as F
    from torchvision.io import ImageReadMode, decode_image

    try:
        x = decode_image(torch.frombuffer(bytearray(_np(jpeg)), dtype=torch.uint8), mode=ImageReadMode.RGB)
    except RuntimeError:
        from PIL import Image

        x = torch.from_numpy(np.array(Image.open(io.BytesIO(bytes(_np(jpeg)))).convert("RGB"))).permute(2, 0, 1)
    if tuple(x.shape[1:]) != (height, width):
        x = F.interpolate(
            x[None].contiguous(memory_format=torch.channels_last),
            size=(height, width),
            mode="bilinear",
            antialias=True,
            align_corners=False,
        )[0]
    return x.permute(1, 2, 0).numpy()
