"""Tests for the package metadata and for imports without optional dependencies."""

import subprocess
import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def pyproject():
    tomllib = pytest.importorskip("tomllib")
    return tomllib.loads((ROOT / "pyproject.toml").read_text())


def _names(requirements):
    return {req.split("[")[0].split(">")[0].split("=")[0].split("<")[0].strip() for req in requirements}


def test_runtime_dependencies(pyproject):
    deps = pyproject["project"]["dependencies"]
    names = _names(deps)
    assert "scipy" in names
    assert "torch" not in names
    assert "pre-commit" not in names
    assert any(dep.startswith("pyarrow>=") for dep in deps)
    assert any(dep.startswith("numpy>=") for dep in deps)


def test_optional_dependencies(pyproject):
    extras = pyproject["project"]["optional-dependencies"]
    assert "pylance" in _names(pyproject["project"]["dependencies"])  # every cache is Lance
    assert "lance" not in extras
    assert "torch" in _names(extras["torch"])
    assert {"opencv-python-headless", "torchcodec"} <= _names(extras["video"])
    assert extras["all"] == ["stable-datasets[torch,video,chunks]"]
    assert "stable-datasets[all]" in extras["dev"]


def test_tool_config(pyproject):
    assert "pythonpath" not in pyproject["tool"]["pytest"]["ini_options"]
    assert pyproject["tool"]["ruff"]["lint"]["isort"]["known-first-party"] == ["stable_datasets"]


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
assert [row["x"] for row in ds.as_iterable()] == [1, 2, 3]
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


@pytest.mark.parametrize("old", ["fast", "backends", "sources", "tuning", "features", "samplers", "iterable", "utils"])
def test_the_old_top_level_modules_are_gone(old):
    pkg = ROOT / "stable_datasets"
    assert not (pkg / old).exists() and not (pkg / f"{old}.py").exists()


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
