"""Prep: what a task asks of a codec's stored value, one ``prepare(raw, **opts)`` per codec.

    ImagePrep.prepare(png_bytes, max_side=256)                 # restart-coded JPEG bytes, longest side <= 256
    AudioPrep.prepare({"array": wav, "sample_rate": 44100}, sample_rate=16000, mono=True)
    SeriesPrep.prepare(x, window=256, stride=128, lowpass=40, fs=250)
    TextPrep.prepare("hello world", tokenizer=tok)             # 1D token ids (stored by Tokens)

A prep is a frozen dataclass of the options (validated when it is built, so a bad option fails before any download or
write) with ``__call__(raw)`` for one value, ``output_feature(feature)`` for the feature that stores the result, and
``describe()`` for the JSON that ``materialize.json`` records. :mod:`stable_datasets.core.materialize` maps preps over
the columns of a dataset; nothing here knows about datasets, storage layouts or Arrow.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from typing import Any, ClassVar


@dataclass(frozen=True)
class Prep:
    """Base of the per-codec preps. A subclass names the feature it prepares and implements ``__call__``."""

    feature: ClassVar[str]
    # How materialize turns a stored value into the ``raw`` a prep reads ("raw": as stored; "numpy": decoded; "volume":
    # a volume with its spacing and affine).
    stored_format: ClassVar[str] = "numpy"

    @classmethod
    def build(cls, **opts) -> Prep:
        valid = [f.name for f in fields(cls)]
        unknown = sorted(set(opts) - set(valid))
        if unknown:
            raise ValueError(f"unknown {cls.feature} option(s) {unknown}; valid options: {valid}")
        return cls(**opts)

    @classmethod
    def prepare(cls, raw, **opts):
        """``raw`` prepared by the options: ``cls.build(**opts)(raw)``."""
        return cls.build(**opts)(raw)

    def __call__(self, raw):
        raise NotImplementedError

    def output_feature(self, feature):
        """The feature that stores the prepared values of a column of ``feature``."""
        return feature

    def describe(self) -> dict[str, Any]:
        """The options as JSON-able values, with the kind of feature they prepare."""
        out: dict[str, Any] = {"kind": self.feature}
        for k, v in asdict(self).items():
            out[k] = list(v) if isinstance(v, tuple) else v
        return out

    def check_chain(self, previous: dict[str, Any]) -> list[str]:
        """Warnings for preparing a column that ``previous`` (a ``describe()``) already prepared."""
        return []


def prep_classes() -> dict[str, type[Prep]]:
    """The preps by the name of the feature class each prepares."""
    from .audio import AudioPrep
    from .image import ImagePrep
    from .series import SeriesPrep
    from .text import TextPrep
    from .video import VideoPrep
    from .volume import VolumePrep

    return {c.feature: c for c in (ImagePrep, AudioPrep, SeriesPrep, TextPrep, VideoPrep, VolumePrep)}


def prep_class(feature) -> type[Prep] | None:
    """The prep class of a feature (``Image()``, ``Audio()``, ...), or None for a feature with nothing to prepare."""
    return prep_classes().get(type(feature).__name__)
