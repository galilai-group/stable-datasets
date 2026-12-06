"""Imports without optional dependencies."""

import subprocess
import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[2]


def test_import_and_iterate_without_torch():
    code = """
import sys

class _Block:
    def find_spec(self, name, path=None, target=None):
        if name == "torch" or name.startswith("torch."):
            raise ImportError(f"blocked {name}")

sys.meta_path.insert(0, _Block())

import stable_datasets.core.utils
from stable_datasets import Features, StableDataset, Value

assert "pd" not in vars(stable_datasets.core.utils)
features = Features({"x": Value("int32")})
ds = StableDataset.from_dict({"x": [1, 2, 3]}, features)
assert [row["x"] for row in ds] == [1, 2, 3]
assert "torch" not in sys.modules
"""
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
    code = """
import sys

class _Block:
    def find_spec(self, name, path=None, target=None):
        if name == "torch" or name.startswith("torch."):
            raise ImportError(f"blocked {name}")

sys.meta_path.insert(0, _Block())

namespace = {}
exec("from stable_datasets import *", namespace)
assert "StableDataset" in namespace and "auto_tune" in namespace and "write_lance" in namespace
assert "DatasetMixer" not in namespace and "stream_shards" not in namespace
"""
    subprocess.run([sys.executable, "-c", code], check=True, cwd=ROOT)


def test_star_import_exports_every_name_with_torch():
    pytest.importorskip("torch")
    namespace = {}
    exec("from stable_datasets import *", namespace)
    assert {"DatasetMixer", "stream_shards", "auto_tune", "write_lance"} <= set(namespace)


def test_lazy_names_are_listed_by_dir():
    import stable_datasets
    from stable_datasets import loading, storage

    assert {"auto_tune", "stream_shards", "write_lance", "DatasetMixer"} <= set(dir(stable_datasets))
    assert set(loading.__all__) <= set(dir(loading))
    assert set(storage.__all__) <= set(dir(storage))
