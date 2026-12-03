"""``pin_ahead``: page-locking a CUDA loader's batches on several threads instead of one."""

from __future__ import annotations

import threading
import time

import pytest

import stable_datasets.transforms as T
from stable_datasets.loading.stages import pin_ahead
from stable_datasets.tests.loading.test_cuda_stages import _image_ds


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


def test_a_cuda_loader_pins_through_pin_ahead_not_the_data_loader(tmp_path):
    ds = _image_ds(tmp_path, n=8, size=24)
    loader = ds.loader(4, transforms=T.Compose(T.Flip(p=0.5)), device="cuda", workers=0, warn_fusion_breaks=False)
    assert loader.pin_memory and loader._build_data_loader().pin_memory is False
