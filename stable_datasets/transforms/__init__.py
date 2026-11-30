"""Composable, dict-in/dict-out transforms that draw random parameters before disk decode.

Built from 7 small primitives:

- ``Op`` (``draw``, ``regions``, ``apply``), ``Regions`` (multi-box CSR N-D boxes),
- ``Compose`` (aliased as ``Chain``), ``MultiView``, ``RandomApply``, ``RandomChoice``,
- ``PatchMask`` (sparse patch decoding via ``token_footprints``), ``FittedOp`` (``ZScoreScaler``,
  ``PercentileScaler``).

Plain callables work directly in pipelines. Recognized external ops (``torchvision.transforms[.v2]``,
``torchaudio.transforms``) are lowered into native fusable ops by a zero-import translator registry
(``register_translator``); any other callable runs as-is and emits a ``FusionBreakWarning`` (silence with
``warn_fusion_breaks=False``). ``Compose(..., compile_custom_ops=True)`` opts those callables into
``torch.compile`` / ``jax.jit`` with an eager fallback.

Keys compile once at loader setup into integer slots via ``compile_pipeline()`` so the hot loop performs
zero Python dict lookups. Static ``explain()`` reports decode pushdown, fusion sites, and fusion breaks.
"""

from .combinators import Chain, Compose, MultiView, RandomApply, RandomChoice
from .compiler import CompiledPipeline, compile_pipeline
from .explain import (
    BranchExplain,
    CompileFallbackWarning,
    ExplainReport,
    FusionBreak,
    FusionBreakWarning,
    OpExplain,
    explain,
)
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
    PatchMask,
    PercentileScaler,
    RandomCrop,
    RandomResizedCrop,
    Resize,
    Solarize,
    ZScoreScaler,
)
from .regions import Regions, cover_regions, token_footprints
from .translate import decline, register_translator, unregister_translator


__all__ = [
    "MEAN",
    "STD",
    "BranchExplain",
    "CenterCrop",
    "Chain",
    "ColorJitter",
    "CompileFallbackWarning",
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
    "decline",
    "explain",
    "register_translator",
    "token_footprints",
    "unregister_translator",
]
