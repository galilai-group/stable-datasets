"""Imports without optional dependencies."""

import subprocess
import sys
import typing
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[2]
NO_TORCH = """
import sys

class _Block:
    def find_spec(self, name, path=None, target=None):
        if name == "torch" or name.startswith("torch."):
            raise ImportError(f"blocked {name}")

sys.meta_path.insert(0, _Block())
"""


def test_import_and_iterate_without_torch():
    code = (
        NO_TORCH
        + """
import stable_datasets.core.utils
from stable_datasets import Features, StableDataset, Value

assert "pd" not in vars(stable_datasets.core.utils)
features = Features({"x": Value("int32")})
ds = StableDataset.from_dict({"x": [1, 2, 3]}, features)
assert [row["x"] for row in ds] == [1, 2, 3]
assert "torch" not in sys.modules
"""
    )
    subprocess.run([sys.executable, "-c", code], check=True, cwd=ROOT)


@pytest.mark.parametrize(
    "module",
    [
        "stable_datasets",
        "stable_datasets.core",
        "stable_datasets.storage",
        "stable_datasets.codecs",
        "stable_datasets.transforms",
        "stable_datasets.loading",
        "stable_datasets.codecs.gpu_jpeg",
        "stable_datasets.codecs.gpu_h264",
        "stable_datasets.codecs.video_decode",
        "stable_datasets.transforms.kernels",
        "stable_datasets.transforms.kernels.views",
        "stable_datasets.storage.backends",
        "stable_datasets.storage.sources",
        "stable_datasets.loading.tuning",
    ],
)
def test_each_subpackage_imports_first_in_a_fresh_interpreter(module):
    subprocess.run([sys.executable, "-c", f"import {module}"], check=True, cwd=ROOT)


def test_star_import_works_without_torch():
    code = (
        NO_TORCH
        + """
namespace = {}
exec("from stable_datasets import *", namespace)
assert "StableDataset" in namespace and "auto_tune" in namespace and "write_lance" in namespace
assert "DatasetMixer" not in namespace and "stream_shards" not in namespace
assert "PlanLoader" not in namespace and "MixedLoader" not in namespace
for name in ("transforms", "ClipWindows", "FusionBreakWarning", "ShmHeadroomWarning", "CompileFallbackWarning"):
    assert name in namespace, name
for name in ("Storage", "RowStorage", "ResizedImageStorage", "TileStorage", "VolumeStorage", "VideoStorage"):
    assert name in namespace, name
assert "torch" not in sys.modules
"""
    )
    subprocess.run([sys.executable, "-c", code], check=True, cwd=ROOT)


def test_star_import_and_dir_list_the_lazy_names_with_torch():
    pytest.importorskip("torch")
    import stable_datasets
    from stable_datasets import loading, storage

    namespace = {}
    exec("from stable_datasets import *", namespace)
    lazy = {
        "DatasetMixer",
        "stream_shards",
        "auto_tune",
        "write_lance",
        "PlanLoader",
        "MixedLoader",
        "ClipWindows",
        "FusionBreakWarning",
        "ShmHeadroomWarning",
        "CompileFallbackWarning",
        "transforms",
    }
    assert lazy <= set(namespace) and lazy <= set(dir(stable_datasets))
    assert set(stable_datasets.__all__) <= set(namespace) | {"__builtins__"}
    assert namespace["PlanLoader"] is loading.PlanLoader and namespace["MixedLoader"] is loading.MixedLoader
    assert namespace["transforms"].FusionBreakWarning is namespace["FusionBreakWarning"]
    assert set(loading.__all__) <= set(dir(loading)) and set(storage.__all__) <= set(dir(storage))


def test_the_two_most_used_calls_are_annotated():
    from stable_datasets import StableDataset, StableDatasetDict
    from stable_datasets.core.utils import BaseDatasetBuilder

    assert StableDataset.loader.__annotations__["return"] == "PlanLoader"
    assert BaseDatasetBuilder.__new__.__annotations__["return"] == StableDataset | StableDatasetDict
    overloads = getattr(typing, "get_overloads", None)
    if overloads is not None:  # Python 3.11+
        returns = {
            o.__annotations__["split"]: o.__annotations__["return"] for o in overloads(BaseDatasetBuilder.__new__)
        }
        assert returns == {str: StableDataset, None: StableDatasetDict}
