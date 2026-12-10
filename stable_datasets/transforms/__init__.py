"""Composable, dict-in/dict-out transforms that draw random parameters before disk decode.

Built from small primitives:

- ``Op`` (``draw``, ``regions``, ``apply``), ``Regions`` (multi-box CSR N-D boxes),
- ``Compose``, ``MultiView``, ``RandomApply``, ``RandomChoice`` (all share the ``Node`` base: ``children()`` / ``walk()``),
- ``PatchMask`` (sparse patch decoding via ``token_footprints``), ``FittedOp`` (``ZScoreScaler``,
  ``PercentileScaler``), ``UniformTemporalSubsample`` (evenly spaced clip frames; a video loader decodes only those).

Image augmentations beyond the fused crop / flip / color / blur kernels (``RandomRotation``, ``RandomAffine``,
``RandomPerspective``, ``RandomErasing``, ``RandomInvert``, ``RandomPosterize``, ``RandomEqualize``,
``RandomAutocontrast``, ``RandomAdjustSharpness``, ``RandomChannelPermutation``, ``GaussianNoise(time_axis=None)`` and
``RandAugment``) are single ops that run batched on CPU and CUDA tensors and natively on ``jax.numpy`` arrays, each
matching its ``torchvision.transforms.v2`` counterpart.

Modalities: 2D images, video, 3D volumes, audio (``audio``), 1D time series (``timeseries``) and text / pre-tokenized
token streams (``text``).

Plain callables work directly in pipelines. Recognized external ops (``torchvision.transforms[.v2]``,
``torchaudio.transforms``, any ``UniformTemporalSubsample``) are lowered into native fusable ops by a zero-import translator registry
(``register_translator``); any other callable runs as-is and emits a ``FusionBreakWarning`` (silence with
``warn_fusion_breaks=False``). ``Compose(..., compile_custom_ops=True)`` opts those callables into
``torch.compile`` / ``jax.jit`` with an eager fallback.

Dictionaries follow the stable-pretraining conventions, so a batch feeds its forward functions and callbacks as is:

- keys are ``image`` and ``label`` (``video``, ``series``, ... for other modalities) and the row index ``sample_idx``
  (planner loaders emit it; for a dataset loader add the column with
  ``ds.add_column("sample_idx", list(range(len(ds))))``);
- ``source=`` / ``target=`` take a key, a dotted path into nested dicts and lists (``"views.0.image"``) or a list of keys;
- ``MultiView`` returns ``{"views": [view, ...]}`` or ``{name: view, ...}`` and nothing else. Each view is a complete
  sample: its branch outputs plus every input key no branch consumes (``label``, ``sample_idx``, metadata;
  ``keep_unused=False`` drops them), so ``views[i]["label"]`` works;
- ``PatchMask`` writes the kept patch indices under ``mask_visible`` (``mask_target=``; ``None`` writes nothing), the name
  its MAE masking uses. With ``target == source`` the tokens replace the source and only the kept patches are decoded;
  with a separate ``target`` the source stays whole next to them and is decoded in full, once.

Keys compile once at loader setup into integer slots via ``compile_pipeline()`` so the hot loop performs
zero Python dict lookups. Static ``explain()`` reports decode pushdown, fusion sites, and fusion breaks.
"""

from .audio import FreqMask, LogMelSpectrogram, PolarityInvert, RandomGain, TimeMask
from .compiler import CompiledPipeline, compile_pipeline
from .compose import Compose
from .explain import (
    BranchExplain,
    CompileFallbackWarning,
    ExplainReport,
    FusionBreak,
    FusionBreakWarning,
    OpExplain,
    explain,
)
from .multiview import MultiView
from .node import Node, walk
from .ops import (
    RGB,
    CenterCrop,
    ColorJitter,
    FittedOp,
    Flip,
    GaussianBlur,
    Grayscale,
    Normalize,
    Op,
    PatchMask,
    PatchMask1D,
    PatchMask2D,
    PatchMask3D,
    PercentileScaler,
    RandAugment,
    RandomAdjustSharpness,
    RandomAffine,
    RandomAutocontrast,
    RandomChannelPermutation,
    RandomCrop,
    RandomEqualize,
    RandomErasing,
    RandomInvert,
    RandomPerspective,
    RandomPosterize,
    RandomResizedCrop,
    RandomRotation,
    Resize,
    Solarize,
    ToImage,
    UniformTemporalSubsample,
    ZScoreScaler,
    uniform_temporal_indices,
)
from .ops.photometric import MEAN, STD
from .random import RandomApply, RandomChoice
from .regions import Regions, token_footprints
from .sources import feature_modality, resolve_sources
from .text import PackSequences, SpanMask, Tokenize, TokenMask, TokenWindow, causal_doc_mask
from .timeseries import (
    ChannelMask,
    GaussianNoise,
    InstanceNorm1D,
    NanFill,
    Pad1D,
    RandomCrop1D,
    RandomScale,
)
from .translate import decline, register_translator, unregister_translator


__all__ = [
    "MEAN",
    "STD",
    "BranchExplain",
    "CenterCrop",
    "ChannelMask",
    "ColorJitter",
    "CompileFallbackWarning",
    "CompiledPipeline",
    "Compose",
    "ExplainReport",
    "FittedOp",
    "Flip",
    "FreqMask",
    "FusionBreak",
    "FusionBreakWarning",
    "GaussianBlur",
    "GaussianNoise",
    "Grayscale",
    "InstanceNorm1D",
    "LogMelSpectrogram",
    "MultiView",
    "NanFill",
    "Node",
    "Normalize",
    "Op",
    "OpExplain",
    "PackSequences",
    "Pad1D",
    "PatchMask",
    "PatchMask1D",
    "PatchMask2D",
    "PatchMask3D",
    "PercentileScaler",
    "PolarityInvert",
    "RGB",
    "RandAugment",
    "RandomAdjustSharpness",
    "RandomAffine",
    "RandomApply",
    "RandomAutocontrast",
    "RandomChannelPermutation",
    "RandomChoice",
    "RandomCrop",
    "RandomCrop1D",
    "RandomEqualize",
    "RandomErasing",
    "RandomGain",
    "RandomInvert",
    "RandomPerspective",
    "RandomPosterize",
    "RandomResizedCrop",
    "RandomRotation",
    "RandomScale",
    "Regions",
    "Resize",
    "Solarize",
    "SpanMask",
    "TimeMask",
    "ToImage",
    "TokenMask",
    "TokenWindow",
    "Tokenize",
    "UniformTemporalSubsample",
    "ZScoreScaler",
    "causal_doc_mask",
    "compile_pipeline",
    "decline",
    "explain",
    "feature_modality",
    "register_translator",
    "resolve_sources",
    "token_footprints",
    "uniform_temporal_indices",
    "unregister_translator",
    "walk",
]
