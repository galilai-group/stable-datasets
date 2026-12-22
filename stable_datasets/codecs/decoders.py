"""``decode_resized``: one JPEG (or PNG) frame to a fixed-size RGB array on the CPU."""

import numpy as np


def _np(f):
    if isinstance(f, np.ndarray):
        return f
    if isinstance(f, (bytes, bytearray, memoryview)):
        return np.frombuffer(f, np.uint8)
    return f.numpy()


def decode_resized(jpeg, height, width):
    """One frame (bytes or uint8 array) -> uint8 (height, width, 3): PIL decode and antialiased bilinear resize."""
    import io

    import torch
    import torch.nn.functional as F
    from PIL import Image

    image = Image.open(io.BytesIO(bytes(_np(jpeg)))).convert("RGB")
    x = torch.from_numpy(np.asarray(image)).permute(2, 0, 1)
    if tuple(x.shape[1:]) != (height, width):
        x = F.interpolate(
            x[None].contiguous(memory_format=torch.channels_last),
            size=(height, width),
            mode="bilinear",
            antialias=True,
            align_corners=False,
        )[0]
    return x.permute(1, 2, 0).numpy()
