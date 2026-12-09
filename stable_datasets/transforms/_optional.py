"""Optional third-party imports that the CPU view kernels need, with an install hint when they are missing."""

from __future__ import annotations


def require_roi_align():
    """``torchvision.ops.roi_align``, the resampler behind ``RandomResizedCrop`` and the dense / sparse view kernels.

    ``torchvision`` ships with the ``fast`` extra, not with ``torch``, so a plain ``pip install stable-datasets[torch]``
    raises a ``ModuleNotFoundError`` here without this hint."""
    try:
        from torchvision.ops import roi_align as op
    except ModuleNotFoundError as exc:
        if (exc.name or "").split(".")[0] != "torchvision":
            raise
        raise ImportError(
            "resampling crops on the CPU (RandomResizedCrop and the other view kernels) needs torchvision: "
            "pip install 'stable-datasets[fast]'"
        ) from exc
    return op
