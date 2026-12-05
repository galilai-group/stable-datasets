"""``pin_ahead``: page-locking a CUDA loader's batches on several threads instead of one."""

from __future__ import annotations

import threading
import time

import numpy as np
import pytest
import torch

import stable_datasets.transforms as T
from stable_datasets.core.schema import Features, Series, Value
from stable_datasets.loading import engine
from stable_datasets.loading.stages import PIN_AHEAD_MIN_BYTES, pin_ahead
from stable_datasets.tests.loading.test_cuda_stages import _image_ds, fake_cuda  # noqa: F401
from stable_datasets.tests.loading.test_plan_loader_unified import _make_lance_dataset


class _Item:
    seen: set[str] = set()

    def __init__(self, i, delay=0.0):
        self.i, self.delay = i, delay

    def pin_memory(self):
        time.sleep(self.delay)
        _Item.seen.add(threading.current_thread().name)
        return self


def test_batches_come_out_in_order_and_are_pinned_on_several_threads():
    _Item.seen = set()
    items = [_Item(i, delay=0.02) for i in range(12)]
    out = list(pin_ahead(iter(items), "cpu", threads=3))
    assert [x.i for x in out] == list(range(12))
    assert len(_Item.seen) == 3 and all(n.startswith("sds-pin") for n in _Item.seen)


def test_the_copies_overlap():
    items = [_Item(i, delay=0.05) for i in range(9)]
    t0 = time.perf_counter()
    list(pin_ahead(iter(items), "cpu", threads=3))
    assert time.perf_counter() - t0 < 9 * 0.05 * 0.6


def test_an_empty_source_and_a_short_one():
    assert list(pin_ahead(iter([]), "cpu")) == []
    assert [x.i for x in pin_ahead(iter([_Item(0)]), "cpu", threads=3)] == [0]


def test_a_failure_while_pinning_is_raised_to_the_consumer():
    class Bad(_Item):
        def pin_memory(self):
            raise RuntimeError("no memory")

    with pytest.raises(RuntimeError, match="no memory"):
        list(pin_ahead(iter([_Item(0), Bad(1), _Item(2)]), "cpu", threads=2))


def test_closing_the_stream_stops_its_threads():
    stream = pin_ahead(iter([_Item(i) for i in range(50)]), "cpu", threads=2)
    next(stream)
    stream.close()
    assert not [t for t in threading.enumerate() if t.name.startswith("sds-pin")]


def test_a_bare_cuda_device_is_resolved_to_the_current_device(monkeypatch):
    chosen = []
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 3)
    monkeypatch.setattr(torch.cuda, "set_device", lambda device: chosen.append(device))
    assert [x.i for x in pin_ahead(iter([_Item(i) for i in range(4)]), "cuda", threads=2)] == [0, 1, 2, 3]
    assert chosen and set(chosen) == {torch.device("cuda", 3)}
    chosen.clear()
    assert len(list(pin_ahead(iter([_Item(0)]), torch.device("cuda", 1), threads=1))) == 1
    assert set(chosen) == {torch.device("cuda", 1)}


@pytest.fixture
def cuda_pinning(monkeypatch):
    """A CPU host that looks CUDA-capable for the pinning decision; ``pin_ahead`` calls are recorded."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    calls = []
    real = engine.pin_ahead

    def spy(source, device, **kw):
        calls.append(device)
        return real(source, "cpu", **kw)

    monkeypatch.setattr(engine, "pin_ahead", spy)
    return calls


def _wide_ds(tmp_path, n=8, steps=4200, channels=8, dtype="float32"):
    features = Features({"series": Series(dtype=dtype), "label": Value("int64")})
    rng = np.random.default_rng(0)
    rows = [{"series": rng.standard_normal((steps, channels)).astype(dtype), "label": i % 3} for i in range(n)]
    return _make_lance_dataset(tmp_path, features, rows)


def _eeg_tf(window=4096, mask=False):
    return T.Compose(
        T.RandomCrop1D(window),
        T.NanFill(0.0),
        T.InstanceNorm1D(),
        *([T.PatchMask1D(16, keep_ratio=0.25, mask_target="keep_idx")] if mask else []),
        warn_fusion_breaks=False,
    )


def _series_loader(ds, tf, batch, **kw):
    return ds.loader(batch, transforms=tf, device="cuda", workers=0, columns=["series", "label"], **kw)


@pytest.fixture(autouse=True)
def _index_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("SDS_INDEX_DIR", str(tmp_path / "index"))


def test_images_use_the_data_loaders_pin_thread(tmp_path, cuda_pinning):
    ds = _image_ds(tmp_path, n=8, size=24)
    loader = ds.loader(4, transforms=T.Compose(T.Flip(p=0.5)), device="cuda", workers=0, warn_fusion_breaks=False)
    assert loader.pin_memory and not loader._pin_ahead() and loader._shipped_batch_bytes() == 0
    assert loader._build_data_loader().pin_memory is True
    assert cuda_pinning == []


def test_a_masked_eeg_batch_under_16_mb_uses_the_data_loaders_pin_thread(tmp_path, cuda_pinning):
    loader = _series_loader(_wide_ds(tmp_path), _eeg_tf(mask=True), 256)
    assert loader._shipped_batch_bytes() == 256 * 1024 * 8 * 4 < PIN_AHEAD_MIN_BYTES, "kept patches only"
    assert loader.pin_memory and not loader._pin_ahead()
    assert loader._build_data_loader().pin_memory is True


@pytest.mark.usefixtures("fake_cuda")
def test_a_dense_eeg_batch_of_16_mb_or_more_uses_pin_ahead_and_not_the_data_loader(
    tmp_path, cuda_pinning, monkeypatch
):
    from stable_datasets.storage import series_pack

    monkeypatch.setattr(torch.Tensor, "pin_memory", lambda self, *a, **k: self)  # no page-locked pool on this host
    real = series_pack.handoff_empty
    monkeypatch.setattr(
        series_pack, "handoff_empty", lambda shape, dtype, *, pin=False, share=True: real(shape, dtype)
    )
    ds = _wide_ds(tmp_path)
    loader = _series_loader(ds, _eeg_tf(), 256)
    assert loader._shipped_batch_bytes() == 256 * 4096 * 8 * 4 == 2 * PIN_AHEAD_MIN_BYTES
    assert loader._pin_ahead()
    assert loader._build_data_loader().pin_memory is False
    list(zip(range(1), loader))  # the stream pins through pin_ahead
    loader.close()
    assert len(cuda_pinning) == 1 and cuda_pinning[0].type == "cuda"


@pytest.mark.parametrize("batch, mask, ahead", [(128, False, True), (127, False, False), (512, True, True)])
def test_the_threshold_is_16_mb_of_shipped_bytes(tmp_path, cuda_pinning, batch, mask, ahead):
    loader = _series_loader(_wide_ds(tmp_path), _eeg_tf(mask=mask), batch)
    assert (loader._shipped_batch_bytes() >= PIN_AHEAD_MIN_BYTES) is ahead
    assert loader._pin_ahead() is ahead
    assert loader._build_data_loader().pin_memory is (not ahead)


def test_without_pin_memory_nothing_pins(tmp_path, cuda_pinning):
    loader = _series_loader(_wide_ds(tmp_path), _eeg_tf(), 256, pin_memory=False)
    assert not loader._pin_ahead() and loader._build_data_loader().pin_memory is False
