"""Auto-tuning: the storage layout a pipeline wants, and what it costs (``auto_tune``, ``derive``, ``detect_storage``).

    from stable_datasets.loading.tuning import auto_tune
    report = auto_tune(pipeline, storage="auto", shapes=(256, 256, 256))      # a TuningReport; print(report)
    ds = Builder(split="train", storage=report.storage)

See ``docs/source/introduction/auto_tune.rst``.
"""

from .derive import Derived, PipelineFacts, brief, derive, inspect_pipeline, layout_key
from .profiles import PROFILES, StorageProfile, detect_storage, resolve_profile
from .simulator import Score, SizeModel, Workload, candidates, score_planner, simulate
from .tune import TuningReport, auto_tune


__all__ = [
    "PROFILES",
    "Derived",
    "PipelineFacts",
    "Score",
    "SizeModel",
    "StorageProfile",
    "TuningReport",
    "Workload",
    "auto_tune",
    "brief",
    "candidates",
    "derive",
    "detect_storage",
    "inspect_pipeline",
    "layout_key",
    "resolve_profile",
    "score_planner",
    "simulate",
]
