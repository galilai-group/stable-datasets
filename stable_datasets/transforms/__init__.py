"""Composable, dict-in/dict-out transforms that draw random parameters before disk decode.

Built from 7 small primitives:

- ``Op`` (``draw``, ``regions``, ``apply``), ``Regions`` (multi-box CSR N-D boxes),
- ``Compose`` (aliased as ``Chain``), ``MultiView``, ``RandomApply``, ``RandomChoice``,
- ``PatchMask`` (sparse patch decoding via ``token_footprints``), ``FittedOp`` (``ZScoreScaler``,
  ``PercentileScaler``), plus ``Opaque`` (silences ``FusionBreakWarning``).

Keys compile once at loader setup into integer slots via ``compile_pipeline()`` so the hot loop performs
zero Python dict lookups. Static ``explain()`` reports decode pushdown, fusion sites, and fusion breaks.
"""

from .combinators import Chain, Compose, MultiView, RandomApply, RandomChoice
from .compiler import CompiledPipeline, compile_pipeline
from .explain import BranchExplain, ExplainReport, FusionBreak, FusionBreakWarning, OpExplain, explain
from .ops import (
    MEAN,
    STD,
    CenterCrop,
    ColorJitter,
    FittedOp,
    Flip,
    GaussianBlur,
    Grayscale,
    Normalize,
    Op,
    Opaque,
    PatchMask,
    PercentileScaler,
    RandomCrop,
    RandomResizedCrop,
    Resize,
    Solarize,
    ZScoreScaler,
)
from .regions import Regions, cover_regions, token_footprints


__all__ = [
    "MEAN",
    "STD",
    "BranchExplain",
    "CenterCrop",
    "Chain",
    "ColorJitter",
    "CompiledPipeline",
    "Compose",
    "ExplainReport",
    "FittedOp",
    "Flip",
    "FusionBreak",
    "FusionBreakWarning",
    "GaussianBlur",
    "Grayscale",
    "MultiView",
    "Normalize",
    "Op",
    "OpExplain",
    "Opaque",
    "PatchMask",
    "PercentileScaler",
    "RandomApply",
    "RandomChoice",
    "RandomCrop",
    "RandomResizedCrop",
    "Regions",
    "Resize",
    "Solarize",
    "ZScoreScaler",
    "compile_pipeline",
    "cover_regions",
    "explain",
    "token_footprints",
]
