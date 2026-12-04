"""Fast offline validation of every active dataset builder's v2 schema and contract."""

import importlib
import inspect
import pathlib

import pytest

from stable_datasets import images, timeseries, video
from stable_datasets.core.schema import DatasetInfo, Features, FeatureType, Sequence, Value, Version
from stable_datasets.core.utils import BaseDatasetBuilder


_PACKAGES = (images, timeseries, video)


def _iter_exported_builders():
    seen = set()
    for pkg in _PACKAGES:
        for name in pkg.__all__:
            cls = getattr(pkg, name)
            if cls not in seen:
                seen.add(cls)
                yield f"{pkg.__name__.rsplit('.', 1)[-1]}.{name}", cls


_EXPORTED_BUILDERS = list(_iter_exported_builders())


@pytest.mark.parametrize("label,builder_cls", _EXPORTED_BUILDERS, ids=[label for label, _ in _EXPORTED_BUILDERS])
def test_builder_declares_valid_v2_schema(label, builder_cls):
    assert issubclass(builder_cls, BaseDatasetBuilder), f"{label} must subclass BaseDatasetBuilder"
    assert isinstance(builder_cls.VERSION, Version), f"{label}.VERSION must be a Version"
    assert "_generate_examples" not in builder_cls.__dict__, f"{label} still defines legacy _generate_examples"

    builder = object.__new__(builder_cls)
    builder_cls.__init__(builder)

    source = builder._source()
    builder_cls._validate_source(source)

    info = builder.info
    assert isinstance(info, DatasetInfo)
    assert isinstance(info.features, Features)
    assert len(info.features) > 0
    for feat_name, feat in info.features.items():
        assert isinstance(feat, FeatureType), f"{label}.{feat_name} is not a FeatureType"
        # No builder should store segmentation masks as raw Sequence(Value("binary")).
        if isinstance(feat, Sequence) and isinstance(feat.feature, Value):
            assert feat.feature.dtype != "binary", f"{label}.{feat_name} uses raw Sequence(Value('binary'))"

    schema = info.features.to_arrow_schema()
    assert schema.names == list(info.features.keys())
    assert isinstance(info.features.fingerprint_data(), str) and info.features.fingerprint_data()


def test_no_legacy_load_modules_remain():
    for pkg in _PACKAGES:
        pkg_dir = pathlib.Path(pkg.__file__).parent
        for path in sorted(pkg_dir.glob("*.py")):
            if path.name.startswith("_"):
                continue
            mod = importlib.import_module(f"{pkg.__name__}.{path.stem}")
            assert not hasattr(mod, "load"), f"Legacy load() function remains in {mod.__name__}"
            builders = [
                obj
                for _, obj in inspect.getmembers(mod, inspect.isclass)
                if issubclass(obj, BaseDatasetBuilder) and obj is not BaseDatasetBuilder
            ]
            assert builders, f"{mod.__name__} defines no BaseDatasetBuilder subclass"
