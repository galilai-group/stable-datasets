"""CPU-worker + main-process CUDA-stream architecture of ``PlanLoader``.

Most tests run on a CPU-only machine: ``fake_cuda`` makes the loader believe a CUDA device exists, routes the CUDA
``FAST`` entries to the same kernels on CPU tensors, and replaces the CUDA stream runtime with a recording fake. That
exercises the real stage split, ``StagedBatch`` IPC through spawned DataLoader workers, persistent workers and the
prefetcher's ordering. The tests at the bottom need a real GPU and are skipped without one.
"""

from __future__ import annotations

import contextlib
import dataclasses
import functools
import multiprocessing
import time

import numpy as np
import pytest
import torch

import stable_datasets.transforms as T
from stable_datasets.codecs import RestartJpeg
from stable_datasets.core.schema import Features, Image, Value
from stable_datasets.loading import EpochSampler, PlanLoader, Planner, Records, engine, stages
from stable_datasets.loading._batches import make_control, write_control
from stable_datasets.loading.stages import (
    StagedBatch,
    check_worker_stage_cpu,
    pin_ahead,
    prefetch_cuda,
    split_cpu_prefix,
    unpack_staged,
)
from stable_datasets.storage.sources import LocalSource
from stable_datasets.tests.loading.test_plan_loader_unified import _make_lance_dataset
from stable_datasets.transforms.kernels import registry


needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")


# --------------------------------------------------------------------------------------------------------------
# Fakes
# --------------------------------------------------------------------------------------------------------------
class FakeStream:
    def __init__(self, name, log):
        self.name, self.log = name, log

    def wait_stream(self, other):
        self.log.append(f"wait {self.name}<-{other.name}")

    def synchronize(self):
        self.log.append(f"sync {self.name}")


class FakeEvent:
    def __init__(self, log):
        self.log = log

    def record(self, stream):
        self.log.append(f"record {stream.name}")

    def query(self):
        return True


class FakeCuda:
    """Recording stand-in for the ``torch.cuda`` surface ``prefetch_cuda`` uses."""

    def __init__(self):
        self.log: list[str] = []
        self.default = FakeStream("default", self.log)
        self.loader = FakeStream("loader", self.log)
        self.active = "default"
        self.streams_created = 0

    def Stream(self, device):  # noqa: N802
        self.streams_created += 1
        return self.loader

    def Event(self):  # noqa: N802
        return FakeEvent(self.log)

    @contextlib.contextmanager
    def stream(self, stream):
        prev, self.active = self.active, stream.name
        try:
            yield
        finally:
            self.active = prev

    def current_stream(self, device):
        return self.default


class FakeTensor:
    is_cuda = True

    def __init__(self, name, log):
        self.name, self.log = name, log

    def record_stream(self, stream):
        self.log.append(f"record_stream {self.name} on {stream.name}")


@pytest.fixture
def fake_cuda(monkeypatch):
    """Make a CPU-only machine behave like it has one CUDA device (CUDA FAST entries run on CPU tensors)."""
    registry.ensure_builtin_fast_paths()
    for key, entry in list(registry.FAST.items()):
        stage, _, _, device = key
        if device != "cuda" or stage not in ("decode", "view"):
            continue
        fn = entry.fn
        if stage == "decode":
            fn = functools.partial(_decode_on_cpu, entry.fn)
        monkeypatch.setitem(registry.FAST, key, dataclasses.replace(entry, fn=fn, available=None))
    runtime = FakeCuda()
    monkeypatch.setattr(engine, "cuda_available", lambda: True)
    monkeypatch.setattr(engine, "to_device", lambda obj, device: obj)
    monkeypatch.setattr(engine, "prefetch_cuda", functools.partial(prefetch_cuda, runtime=runtime))
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "device", lambda device: contextlib.nullcontext())
    monkeypatch.setattr(torch.cuda, "set_device", lambda device: None)
    return runtime


def _decode_on_cpu(fn, *args, **kwargs):
    kwargs["device"] = "cpu"
    return fn(*args, **kwargs)


# --------------------------------------------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------------------------------------------
def _image_ds(tmp_path, n=25, size=48):
    rng = np.random.default_rng(10)
    features = Features({"image": Image(encode_format="PNG"), "label": Value("int64"), "id": Value("int64")})
    rows = [
        {"image": rng.integers(0, 256, (size, size, 3), dtype=np.uint8), "label": i % 3, "id": i} for i in range(n)
    ]
    return _make_lance_dataset(tmp_path, features, rows)


def _fused_tf():
    return T.Compose(
        T.RandomResizedCrop(24, scale=(0.3, 1.0)),
        T.Flip(p=0.5),
        T.ColorJitter(0.2, 0.2, 0.2, p=0.8),
        T.Normalize(),
    )


def _invert(x):
    return 255 - x


def _prefixed_tf():
    return T.Compose(_invert, T.RandomResizedCrop(24, scale=(0.3, 1.0)), T.Flip(p=0.5), T.Normalize())


def _same(a, b, atol=1e-6):
    assert a.keys() == b.keys()
    for k in a:
        if isinstance(a[k], torch.Tensor):
            assert a[k].dtype == b[k].dtype, k
            assert torch.allclose(a[k].float(), b[k].float(), atol=atol), k
        else:
            assert a[k] == b[k], k


def _active_children():
    return [p for p in multiprocessing.active_children() if p.is_alive()]


def _stop(data_loader):
    iterator = getattr(data_loader, "_iterator", None)
    if iterator is not None:
        iterator._shutdown_workers()


def _wait_no_children(timeout=15.0):
    deadline = time.time() + timeout
    while _active_children() and time.time() < deadline:
        time.sleep(0.1)
    return _active_children()


# --------------------------------------------------------------------------------------------------------------
# Stage split planning (pure)
# --------------------------------------------------------------------------------------------------------------
def test_split_cpu_prefix_runs_up_to_the_last_cpu_only_op():
    tf = T.Compose(T.RandomResizedCrop(16), _invert, T.Flip(), T.Normalize())
    prefix, suffix = split_cpu_prefix(tf)
    assert [type(op).__name__ for op in prefix] == ["RandomResizedCrop", "_UnmarkedCallable"]
    assert [type(op).__name__ for op in suffix] == ["Flip", "Normalize"]


def test_split_without_cpu_only_ops_is_all_gpu_and_trailing_cpu_op_is_all_worker():
    prefix, suffix = split_cpu_prefix(_fused_tf())
    assert prefix == () and len(suffix) == 4
    prefix, suffix = split_cpu_prefix(T.Compose(T.RandomResizedCrop(16), T.Normalize(), _invert))
    assert len(prefix) == 3 and suffix == ()


def test_compile_custom_ops_opts_a_callable_into_the_gpu_stage():
    prefix, suffix = split_cpu_prefix(T.Compose(T.RandomResizedCrop(16), _invert, compile_custom_ops=True))
    assert prefix == () and len(suffix) == 2


def test_tokenize_is_cpu_only():
    tok = T.Tokenize(lambda s: [1, 2, 3], source="text")
    assert tok.cpu_only
    prefix, suffix = split_cpu_prefix(T.Compose(tok, T.TokenWindow(8, mode="start", source="text")))
    assert len(prefix) == 1 and len(suffix) == 1


def test_split_of_a_multiview_with_a_cpu_callable_keeps_the_whole_tree_on_workers():
    mv = T.MultiView({"a": T.Compose(_invert, T.Normalize()), "b": T.Compose(T.Normalize())})
    prefix, suffix = split_cpu_prefix(mv)
    assert prefix == (mv,) and suffix == ()


class _CudaOnly(T.Op):
    requires_cuda = True

    def apply(self, x, params, i, origin=None, *, key=None, interpolation=None):
        return x


def test_cuda_requiring_op_before_a_cpu_only_op_is_rejected_with_workers_only(tmp_path, fake_cuda):
    ds = _image_ds(tmp_path, n=8)
    tf = T.Compose(_CudaOnly(), _invert, T.Normalize())
    with pytest.raises(ValueError, match="workers=0"):
        ds.loader(4, transforms=tf, device="cuda", workers=2, warn_fusion_breaks=False)
    loader = ds.loader(4, transforms=tf, device="cuda", workers=0, warn_fusion_breaks=False)
    assert loader.cuda


# --------------------------------------------------------------------------------------------------------------
# Construction, device wiring, options
# --------------------------------------------------------------------------------------------------------------
def test_device_validation(tmp_path):
    ds = _image_ds(tmp_path, n=8)
    with pytest.raises(ValueError, match="device must be"):
        ds.loader(4, device="mps")
    with pytest.raises(ValueError, match="persistent_workers"):
        ds.loader(4, persistent_workers=True, workers=0)
    if not torch.cuda.is_available():
        for device in ("cuda", torch.device("cuda")):
            loader = ds.loader(4, device=device)  # explain() works anywhere; iterating needs a GPU
            assert "CUDA stage" in str(loader.explain())
            with pytest.raises(RuntimeError, match="CUDA is not available"):
                next(iter(loader))


def test_cuda_device_rejects_the_jax_backend(tmp_path):
    pytest.importorskip("jax")  # without jax, backend="jax" fails earlier with ImportError
    ds = _image_ds(tmp_path, n=8)
    with pytest.raises(ValueError, match="jax"):
        ds.loader(4, device="cuda", backend="jax")


def test_cpu_defaults(tmp_path):
    ds = _image_ds(tmp_path, n=8)
    one = ds.loader(4, workers=0)
    two = ds.loader(4, workers=2)
    assert (one.device, one.pin_memory, one.persistent_workers) == ("cpu", False, False)
    assert (two.pin_memory, two.persistent_workers) == (False, True)
    assert ds.loader(4, workers=2, persistent_workers=False).persistent_workers is False


@pytest.mark.parametrize("spelling", ["cuda", "cuda:0", "CUDA:1"])
def test_cuda_defaults_and_device_spellings(tmp_path, fake_cuda, spelling):
    ds = _image_ds(tmp_path, n=8)
    loader = ds.loader(4, transforms=_fused_tf(), device=spelling, workers=2)
    assert loader.cuda and loader.pin_memory and loader.persistent_workers
    assert loader.device == spelling.lower()
    assert ds.loader(4, device=torch.device("cuda", 0)).device == "cuda:0"
    assert ds.loader(4, device="cuda", pin_memory=False).pin_memory is False


def test_data_loader_is_cpu_with_spawn_persistent_pinned_options(tmp_path, fake_cuda):
    ds = _image_ds(tmp_path, n=8)
    loader = ds.loader(4, transforms=_fused_tf(), device="cuda", workers=2, prefetch=3)
    dl = loader._build_data_loader()
    assert dl.num_workers == 2 and dl.persistent_workers and dl.prefetch_factor == 3 and not dl.pin_memory
    assert dl.multiprocessing_context.get_start_method() == "spawn"
    assert dl.dataset.stage == "cuda"


def test_explain_shows_cpu_worker_and_cuda_stream_split(tmp_path, fake_cuda):
    ds = _image_ds(tmp_path, n=8)
    fused = str(ds.loader(4, transforms=_fused_tf(), device="cuda", workers=2).explain())
    assert "CPU stage in 2 DataLoader worker(s)" in fused and "CUDA stage on a dedicated stream" in fused
    assert "persistent" in fused and "pin_memory" in fused
    assert "cuda stream: h2d (non-blocking, pinned) -> view stage FAST[img2d.dense_ssl.gpu]" in fused
    assert "cpu workers: sample rows -> read rows (storage) -> format columns -> stack view stage inputs" in fused

    split = ds.loader(4, transforms=_prefixed_tf(), device="cuda", workers=2, warn_fusion_breaks=False).explain()
    assert any("cpu-only op" in s and "_invert" in s for s in split.worker_stages)
    assert split.main_stages[-1].startswith("view stage FAST[")

    ref = ds.loader(4, transforms=_fused_tf(), device="cuda", reference=True).explain()
    assert ref.main_stages == ("h2d (non-blocking, pinned)",) and ref.stage_note

    cpu = str(ds.loader(4, transforms=_fused_tf(), workers=0).explain())
    assert "all stages on CPU in the main process" in cpu and "CUDA stage" not in cpu


def test_explain_analyze_runs_staged_dataset_pipeline_in_process(tmp_path, fake_cuda):
    ds = _image_ds(tmp_path, n=8)
    loader = ds.loader(4, transforms=_fused_tf(), device="cuda", warn_fusion_breaks=False)
    report = loader.explain(analyze=True, batches=2)
    assert report.analyze is not None and report.analyze.samples == 8


# --------------------------------------------------------------------------------------------------------------
# Stage execution parity (workers produce StagedBatch, the stream finishes it)
# --------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("workers", [0, 2])
@pytest.mark.parametrize("tf_name", ["fused", "prefixed"])
def test_staged_loader_matches_cpu_reference(tmp_path, fake_cuda, workers, tf_name):
    ds = _image_ds(tmp_path)
    tf = _fused_tf() if tf_name == "fused" else _prefixed_tf()
    staged = list(
        ds.loader(
            4,
            transforms=tf,
            shuffle=True,
            seed=99,
            device="cuda",
            workers=workers,
            pin_memory=False,
            warn_fusion_breaks=False,
        )
    )
    ref = list(ds.loader(4, transforms=tf, shuffle=True, seed=99, reference=True, warn_fusion_breaks=False))
    assert len(staged) == len(ref) == 7
    for a, b in zip(staged, ref):
        _same(a, b, atol=1e-5)


def test_cpu_only_pipeline_runs_entirely_in_workers_and_stream_only_copies(tmp_path, fake_cuda):
    ds = _image_ds(tmp_path, n=12)
    tf = T.Compose(T.RandomResizedCrop(24), T.Normalize(), _invert)
    loader = ds.loader(
        4, transforms=tf, shuffle=True, seed=3, device="cuda", workers=0, pin_memory=False, warn_fusion_breaks=False
    )
    assert loader._dataset_spec.cuda is None
    assert loader.explain().main_stages == ("h2d (non-blocking)",)
    ref = list(ds.loader(4, transforms=tf, shuffle=True, seed=3, warn_fusion_breaks=False))
    for a, b in zip(loader, ref):
        _same(a, b)


def test_non_uniform_batches_fall_back_to_cpu_suffix_in_workers(tmp_path, fake_cuda):
    rng = np.random.default_rng(0)
    features = Features({"image": Image(encode_format="PNG"), "id": Value("int64")})
    rows = [{"image": rng.integers(0, 256, (40 + 4 * (i % 3), 48, 3), dtype=np.uint8), "id": i} for i in range(8)]
    ds = _make_lance_dataset(tmp_path, features, rows)
    tf = T.Compose(T.RandomResizedCrop(16), T.Flip(p=0.5), T.Normalize())
    got = list(ds.loader(4, transforms=tf, shuffle=True, seed=5, device="cuda", pin_memory=False))
    ref = list(ds.loader(4, transforms=tf, shuffle=True, seed=5, reference=True))
    for a, b in zip(got, ref):
        _same(a, b, atol=1e-5)


def test_custom_callable_prefix_runs_in_worker_with_suffix_on_stream(tmp_path, fake_cuda):
    ds = _image_ds(tmp_path, n=8)
    loader = ds.loader(4, transforms=_prefixed_tf(), device="cuda", warn_fusion_breaks=False)
    cs = loader._dataset_spec.cuda
    assert cs is not None and len(cs.prefix.ops) == 1 and len(cs.suffix.ops) == 3
    spec = loader._dataset_spec
    ctrl = make_control(0, 0, 1, shared=False)
    from stable_datasets.loading._batches import DatasetPlanBatches

    (staged,) = list(DatasetPlanBatches(spec, ctrl, "cuda"))
    assert staged.kind == "view"
    assert staged.src["image"].device.type == "cpu" and staged.src["image"].shape[0] == 4
    raw, _ = engine._read_dataset_samples(spec, 0)
    assert torch.equal(staged.src["image"], torch.stack([255 - s["image"] for s in raw]))


def test_passthrough_columns_and_ragged_extras_reach_the_stream(tmp_path, fake_cuda):
    ds = _image_ds(tmp_path)
    got = list(ds.loader(5, transforms=_fused_tf(), device="cuda", workers=2, pin_memory=False))
    ref = list(ds.loader(5, transforms=_fused_tf()))
    for a, b in zip(got, ref):
        assert torch.equal(a["id"], b["id"]) and torch.equal(a["label"], b["label"])


# --------------------------------------------------------------------------------------------------------------
# Multi-epoch determinism, persistent workers, early exit
# --------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("reference", [False, True])
def test_multi_epoch_parity_workers_0_vs_2_persistent(tmp_path, reference):
    ds = _image_ds(tmp_path)
    kw = {"transforms": _fused_tf(), "shuffle": True, "seed": 7, "reference": reference}
    w0 = ds.loader(4, workers=0, **kw)
    w2 = ds.loader(4, workers=2, persistent_workers=True, **kw)
    assert isinstance(w2.sampler, EpochSampler)
    pids = None
    firsts = {}
    try:
        for epoch in (0, 1, 2, 0):
            w0.set_epoch(epoch)
            w2.set_epoch(epoch)
            a, b = list(w0), list(w2)
            assert len(a) == len(b) == 7
            for x, y in zip(a, b):
                _same(x, y, atol=0)
            if epoch in firsts:
                _same(firsts[epoch], b[0], atol=0)
            firsts[epoch] = b[0]
            now = sorted(p.pid for p in w2._data_loader._iterator._workers)
            assert pids is None or now == pids
            pids = now
        assert not torch.equal(firsts[0]["id"], firsts[1]["id"])
    finally:
        w2.close()
    assert _wait_no_children() == []


def test_persistent_workers_follow_set_epoch_start_and_batches(tmp_path):
    ds = _image_ds(tmp_path)
    loader = ds.loader(4, shuffle=True, seed=1, workers=2)
    ref = ds.loader(4, shuffle=True, seed=1, workers=0)
    try:
        list(loader)
        loader.set_epoch(3)
        ref.set_epoch(3)
        loader.start = 2
        ref.start = 2
        for a, b in zip(loader, ref):
            assert torch.equal(a["id"], b["id"])
        assert len(list(loader)) == 5
    finally:
        loader.close()


@pytest.mark.parametrize("persistent", [True, False])
def test_early_break_then_full_epoch_and_clean_shutdown(tmp_path, persistent):
    ds = _image_ds(tmp_path)
    kw = {"transforms": _fused_tf(), "shuffle": True, "seed": 4}
    base = list(ds.loader(4, workers=0, **kw))
    loader = ds.loader(4, workers=2, persistent_workers=persistent, **kw)
    try:
        for epoch in range(2):
            for i, batch in enumerate(loader):
                assert torch.equal(batch["id"], base[i]["id"])
                if i == 1:
                    break
        full = list(loader)
        assert len(full) == 7 and all(torch.equal(a["id"], b["id"]) for a, b in zip(full, base))
    finally:
        loader.close()
    assert _wait_no_children() == []


def test_close_is_idempotent_and_context_manager_stops_workers(tmp_path):
    ds = _image_ds(tmp_path, n=12)
    with ds.loader(4, workers=2) as loader:
        next(iter(loader))
        assert len(_active_children()) == 2
    assert _wait_no_children() == []
    loader.close()


def test_staged_early_break_and_epochs_through_spawned_workers(tmp_path, fake_cuda):
    ds = _image_ds(tmp_path)
    kw = {"transforms": _prefixed_tf(), "shuffle": True, "seed": 4, "device": "cuda", "pin_memory": False}
    ref = ds.loader(4, workers=0, warn_fusion_breaks=False, **kw)
    loader = ds.loader(4, workers=2, warn_fusion_breaks=False, **kw)
    try:
        for epoch in (0, 1, 0):
            ref.set_epoch(epoch)
            loader.set_epoch(epoch)
            for i, batch in enumerate(loader):
                if i == 2:
                    break
        ref.set_epoch(2)
        loader.set_epoch(2)
        for a, b in zip(list(loader), list(ref)):
            _same(a, b, atol=0)
    finally:
        loader.close()
    assert _wait_no_children() == []
    assert fake_cuda.log[-1] == "sync loader"


# --------------------------------------------------------------------------------------------------------------
# Prefetcher ordering (mocked streams)
# --------------------------------------------------------------------------------------------------------------
def test_prefetch_runs_one_batch_ahead_and_syncs_and_records_streams():
    rt = FakeCuda()
    trail: list[str] = []

    def finish(staged):
        rt.log.append(f"finish {staged.index} on {rt.active}")
        return {"x": FakeTensor(f"b{staged.index}", rt.log), "meta": staged.index}

    source = iter([StagedBatch("ready", index=i) for i in range(3)])
    for out in prefetch_cuda(source, finish, "cuda:0", runtime=rt):
        trail.append(f"consume {out['meta']}")
        rt.log.append(trail[-1])

    assert rt.log == [
        "finish 0 on loader", "record loader",
        "wait default<-loader", "record_stream b0 on default",
        "finish 1 on loader", "record loader",
        "consume 0",
        "wait default<-loader", "record_stream b1 on default",
        "finish 2 on loader", "record loader",
        "consume 1",
        "wait default<-loader", "record_stream b2 on default",
        "consume 2",
        "sync loader",
    ]  # fmt: skip


def test_prefetch_empty_source_and_early_break_still_synchronize():
    rt = FakeCuda()
    assert list(prefetch_cuda(iter(()), lambda s: s, "cuda", runtime=rt)) == []
    assert rt.log[-1] == "sync loader"
    rt.log.clear()
    gen = prefetch_cuda(
        iter([StagedBatch("ready", index=i) for i in range(5)]), lambda s: {"i": s.index}, "cuda", runtime=rt
    )
    assert next(gen) == {"i": 0}
    gen.close()
    assert rt.log[-1] == "sync loader"


def test_prefetch_keeps_host_buffers_until_events_complete():
    rt = FakeCuda()
    pending = {"done": False}

    class SlowEvent(FakeEvent):
        def query(self):
            return pending["done"]

    rt.Event = lambda: SlowEvent(rt.log)  # type: ignore[method-assign]
    first = StagedBatch("ready", index=0, batch={"x": torch.zeros(1)})
    import weakref

    ref = weakref.ref(first.batch["x"])
    source = iter([first, StagedBatch("ready", index=1)])
    del first
    gen = prefetch_cuda(source, lambda s: {"i": s.index}, "cuda", runtime=rt)
    next(gen)
    assert ref() is not None
    pending["done"] = True
    next(gen)
    gen.close()


# --------------------------------------------------------------------------------------------------------------
# CUDA-in-worker guard
# --------------------------------------------------------------------------------------------------------------
class _Info:
    id, num_workers = 0, 2


def test_worker_guard_raises_pointing_at_workers_0_when_cuda_is_initialized(monkeypatch):
    staged = StagedBatch("ready", batch={"x": torch.zeros(1)})
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: False)  # a GPU host's earlier tests may have set it
    check_worker_stage_cpu(staged, stage="t")  # main process: allowed
    monkeypatch.setattr(torch.utils.data, "get_worker_info", lambda: _Info())
    check_worker_stage_cpu(staged, stage="t")  # CPU-only worker: fine
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    with pytest.raises(RuntimeError, match="workers=0") as err:
        check_worker_stage_cpu(staged, stage="fetch")
    assert "CPU-only" in str(err.value) and "fetch" in str(err.value)


def test_worker_guard_does_not_fire_with_workers_0(tmp_path, fake_cuda, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    ds = _image_ds(tmp_path, n=8)
    batches = list(ds.loader(4, transforms=_fused_tf(), device="cuda", workers=0, pin_memory=False))
    assert len(batches) == 2


def test_staged_batch_pin_hook_handles_nested_tensors_and_passthrough():
    staged = StagedBatch("view", src={"image": torch.zeros(2, 3, 4, 4)}, extras={"tag": ["a"], "id": torch.arange(2)})
    if torch.cuda.is_available():
        assert staged.pin_memory().src["image"].is_pinned()
    else:
        with pytest.raises(RuntimeError):
            staged.pin_memory()
    assert stages.map_tensors({"a": [torch.ones(1)], "b": "s"}, lambda t: t * 2)["a"][0].item() == 2


# --------------------------------------------------------------------------------------------------------------
# Codec-plan mode
# --------------------------------------------------------------------------------------------------------------
def _jpeg_planner(tmp_path, n=18, size=64, reference_sampler=True):
    pytest.importorskip("numba")
    from stable_datasets.codecs import jpeg_restart as fcodec
    from stable_datasets.tests.codecs.test_gpu_jpeg import frames, restart_coded

    imgs = frames(n=n, h=size, w=size, seed=11)
    coded = restart_coded(imgs, quality=90, subsampling=2)
    path = tmp_path / "jpegs.bin"
    blobs = [j.tobytes() for j, _ in coded]
    pos = np.cumsum([0] + [len(b) for b in blobs[:-1]], dtype=np.int64)
    path.write_bytes(b"".join(blobs))
    buf = np.concatenate([j for j, _ in coded])
    off = np.concatenate(([0], np.cumsum([len(b) for b in blobs], dtype=np.int64)))
    info = fcodec.probe(buf, off)
    seg, seg_off, ok = fcodec.segment_lengths(buf, off, info)
    assert ok.all()
    meta = {k: info[k] for k in ("h", "w", "mcu_h", "mcu_w")}
    meta["sos_end"] = info["sos_end"] - off[:-1]
    records = Records([str(path)], np.zeros(n, np.int64), pos, meta, seg, seg_off, {})
    return records, LocalSource(records.files)


def _jpeg_planner_with(tmp_path, tf, n=18):
    records, source = _jpeg_planner(tmp_path, n=n)
    sampler = EpochSampler(n, shuffle=True, seed=55)
    return Planner(RestartJpeg(), records, tf, sampler=sampler), source


def test_codec_loader_without_cuda_decode_runs_decode_in_workers_and_views_on_stream(tmp_path, fake_cuda, monkeypatch):
    tf = T.Compose(T.RandomResizedCrop(32, scale=(0.25, 0.75)), T.Flip(p=0.5), T.Normalize())
    planner, source = _jpeg_planner_with(tmp_path, tf)
    for key in [k for k in registry.FAST if k[0] == "decode" and k[3] == "cuda"]:
        monkeypatch.delitem(registry.FAST, key)
    loader = PlanLoader(planner, source, batch_size=4, seed=55, device="cuda", workers=2, pin_memory=False)
    assert loader.codec_stage == "hybrid"
    report = loader.explain()
    assert "no CUDA decode stage matches" in str(report)
    ref = list(PlanLoader(planner, source, batch_size=4, seed=55))
    got = list(loader)
    loader.close()
    assert len(got) == len(ref) == 5
    for a, b in zip(got, ref):
        assert torch.equal(a["record"], b["record"]) and a["batch"] == b["batch"]
        assert torch.equal(a["image"], b["image"])


@pytest.mark.parametrize("workers", [0, 2])
def test_codec_loader_bytes_stage_ships_compressed_buffers_and_matches_cpu(tmp_path, fake_cuda, workers):
    tf = T.Compose(T.RandomResizedCrop(32, scale=(0.25, 0.75)), T.Flip(p=0.5), T.Normalize())
    planner, source = _jpeg_planner_with(tmp_path, tf)
    loader = PlanLoader(planner, source, batch_size=4, seed=55, device="cuda", workers=workers, pin_memory=False)
    assert loader.codec_stage == "bytes" and loader.exec_device == "cuda"
    text = str(loader.explain())
    assert "pack into contiguous uint8 tensor" in text and "decode stage FAST[jpeg_restart.gpu" in text

    dl = loader._build_data_loader()
    write_control(loader._ctrl, 0, 0, 2)
    staged = [unpack_staged(s) for s in dl]
    _stop(dl)
    assert [s.kind for s in staged] == ["codec", "codec"]
    assert staged[0].buf.dtype == torch.uint8 and staged[0].buf.is_contiguous()
    assert staged[0].piece_start.dtype == torch.int64 and len(staged[0].plan) == 4

    cpu = list(PlanLoader(planner, source, batch_size=4, seed=55, workers=0))
    got = list(loader)
    loader.close()
    assert len(got) == len(cpu) == 5
    for a, b in zip(got, cpu):
        assert torch.equal(a["record"], b["record"]) and a["batch"] == b["batch"]
        assert torch.allclose(a["image"], b["image"], atol=1e-5)


def test_codec_loader_with_cpu_only_chain_runs_everything_in_workers(tmp_path, fake_cuda):
    tf = T.Compose(T.RandomResizedCrop(32, scale=(0.25, 0.75)), T.Normalize(), _invert)
    planner, source = _jpeg_planner_with(tmp_path, tf)
    loader = PlanLoader(planner, source, batch_size=4, seed=55, device="cuda", warn_fusion_breaks=False)
    assert loader.codec_stage == "ready"
    assert "CPU-only op" in str(loader.explain())


def test_codec_multi_epoch_parity_workers_0_vs_2_persistent(tmp_path, fake_cuda):
    tf = T.Compose(T.RandomResizedCrop(32, scale=(0.25, 0.75)), T.Flip(p=0.5), T.Normalize())
    planner, source = _jpeg_planner_with(tmp_path, tf)
    w0 = PlanLoader(planner, source, batch_size=4, seed=55, device="cuda", workers=0, pin_memory=False)
    w2 = PlanLoader(planner, source, batch_size=4, seed=55, device="cuda", workers=2, pin_memory=False)
    try:
        for epoch in (0, 1, 0):
            w0.set_epoch(epoch)
            w2.set_epoch(epoch)
            a, b = list(w0), list(w2)
            for x, y in zip(a, b):
                assert torch.equal(x["record"], y["record"]) and torch.equal(x["image"], y["image"])
        for i, _ in enumerate(w2):
            if i == 1:
                break
        assert len(list(w2)) == 5
    finally:
        w2.close()
    assert _wait_no_children() == []


# --------------------------------------------------------------------------------------------------------------
# JAX / CPU non-regression
# --------------------------------------------------------------------------------------------------------------
def test_jax_backend_is_unchanged_with_workers_and_epochs(tmp_path):
    jax = pytest.importorskip("jax")
    ds = _image_ds(tmp_path, n=16)
    tf = _fused_tf()
    kw = {"transforms": tf, "shuffle": True, "seed": 3, "backend": "jax"}
    w0 = ds.loader(4, workers=0, **kw)
    w2 = ds.loader(4, workers=2, **kw)
    try:
        for epoch in (0, 1):
            w0.set_epoch(epoch)
            w2.set_epoch(epoch)
            for a, b in zip(w0, w2):
                assert isinstance(a["image"], jax.Array) and isinstance(b["image"], jax.Array)
                assert np.array_equal(np.asarray(a["image"]), np.asarray(b["image"]))
        torch_batch = next(iter(ds.loader(4, transforms=tf, shuffle=True, seed=3)))
        w0.set_epoch(0)
        jb = next(iter(w0))
        assert np.allclose(np.asarray(jb["image"]).transpose(0, 3, 1, 2), torch_batch["image"].numpy(), atol=1e-2)
    finally:
        w2.close()
    assert w2.explain().main_stages == () and w2.device == "cpu"


def test_cpu_loader_runs_without_cuda_stage_and_without_stream_machinery(tmp_path, monkeypatch):
    def boom(*a, **k):
        raise AssertionError("CPU loaders must not build a CUDA stream")

    monkeypatch.setattr(engine, "prefetch_cuda", boom)
    ds = _image_ds(tmp_path, n=8)
    assert len(list(ds.loader(4, transforms=_fused_tf(), workers=0))) == 2


# --------------------------------------------------------------------------------------------------------------
# Real CUDA (run on a GPU host, e.g. Hydra ``qed``)
# --------------------------------------------------------------------------------------------------------------
@needs_cuda
@pytest.mark.gpu
@pytest.mark.parametrize("workers", [0, 2])
@pytest.mark.parametrize("tf_name", ["fused", "prefixed"])
def test_cuda_dataset_loader_matches_cpu_reference(tmp_path, workers, tf_name):
    ds = _image_ds(tmp_path)
    tf = _fused_tf() if tf_name == "fused" else _prefixed_tf()
    loader = ds.loader(
        4, transforms=tf, shuffle=True, seed=99, device="cuda", workers=workers, warn_fusion_breaks=False
    )
    assert loader.pin_memory
    ref = list(ds.loader(4, transforms=tf, shuffle=True, seed=99, reference=True, warn_fusion_breaks=False))
    got = list(loader)
    loader.close()
    assert len(got) == len(ref) == 7
    for a, b in zip(got, ref):
        assert a["image"].is_cuda and a["label"].is_cuda
        assert torch.allclose(a["image"].cpu(), b["image"], atol=2.0 / 255)
        assert torch.equal(a["id"].cpu(), b["id"])


@needs_cuda
@pytest.mark.gpu
def test_cuda_workers_ship_pinned_tensors_and_never_initialize_cuda(tmp_path):
    ds = _image_ds(tmp_path, n=12)
    loader = ds.loader(4, transforms=_fused_tf(), device="cuda", workers=2)
    dl = loader._build_data_loader()
    assert not dl.pin_memory
    write_control(loader._ctrl, 0, 0, 3)
    for staged in pin_ahead(iter(dl), "cuda"):
        assert staged.kind == "view" and staged.src["image"].is_pinned()
        assert not staged.src["image"].is_cuda
    _stop(dl)


@needs_cuda
@pytest.mark.gpu
def test_cuda_stream_prefetch_keeps_default_stream_and_memory_safe_under_compute(tmp_path):
    ds = _image_ds(tmp_path, n=40)
    tf = _fused_tf()
    ref = list(ds.loader(4, transforms=tf, shuffle=True, seed=1, reference=True))
    default = torch.cuda.current_stream()
    seen = []
    for batch in ds.loader(4, transforms=tf, shuffle=True, seed=1, device="cuda", workers=2):
        assert torch.cuda.current_stream() == default
        torch.cuda._sleep(2_000_000)
        x = batch["image"] * 2
        seen.append(x)
    torch.cuda.synchronize()
    assert len(seen) == len(ref)
    for x, b in zip(seen, ref):
        assert torch.allclose(x.cpu() / 2, b["image"], atol=2.0 / 255)


@needs_cuda
@pytest.mark.gpu
def test_cuda_codec_loader_site1_gpu_decode_and_site2_match_cpu_reference(tmp_path):
    from stable_datasets.transforms.kernels.registry import cuda_triton_available

    if not cuda_triton_available():
        pytest.skip("needs Triton")
    tf = T.Compose(T.RandomResizedCrop(32, scale=(0.25, 0.75)), T.Flip(p=0.5), T.Normalize())
    planner, source = _jpeg_planner_with(tmp_path, tf)
    loader = PlanLoader(planner, source, batch_size=4, seed=55, device="cuda", workers=2)
    assert loader.codec_stage == "bytes"
    ref = list(PlanLoader(planner, source, batch_size=4, seed=55, reference=True))
    got = list(loader)
    loader.close()
    assert len(got) == len(ref) == 5
    for a, b in zip(got, ref):
        assert a["image"].is_cuda and a["record"].is_cuda
        assert torch.equal(a["record"].cpu(), b["record"])
        assert torch.allclose(a["image"].cpu(), b["image"], atol=0.1)


@needs_cuda
@pytest.mark.gpu
def test_cuda_custom_callable_escape_hatch_feeds_the_cuda_stage(tmp_path):
    ds = _image_ds(tmp_path)
    tf = _prefixed_tf()
    loader = ds.loader(4, transforms=tf, shuffle=True, seed=2, device="cuda", workers=2, warn_fusion_breaks=False)
    assert loader._dataset_spec.cuda is not None and len(loader._dataset_spec.cuda.prefix.ops) == 1
    ref = list(ds.loader(4, transforms=tf, shuffle=True, seed=2, reference=True, warn_fusion_breaks=False))
    for a, b in zip(loader, ref):
        assert torch.allclose(a["image"].cpu(), b["image"], atol=2.0 / 255)
    loader.close()


def test_prefetch_on_done_runs_after_the_last_batch_but_not_on_early_exit_or_errors():
    calls = []
    batches = lambda: iter([StagedBatch("ready", index=i) for i in range(2)])  # noqa: E731

    out = list(
        prefetch_cuda(batches(), lambda s: s.index, "cuda", runtime=FakeCuda(), on_done=lambda: calls.append(1))
    )
    assert out == [0, 1] and calls == [1]

    gen = prefetch_cuda(batches(), lambda s: s.index, "cuda", runtime=FakeCuda(), on_done=lambda: calls.append(2))
    next(gen)
    gen.close()
    assert calls == [1]

    def boom(s):
        raise RuntimeError("decode failed")

    with pytest.raises(RuntimeError, match="decode failed"):
        list(prefetch_cuda(batches(), boom, "cuda", runtime=FakeCuda(), on_done=lambda: calls.append(3)))
    assert calls == [1]


def test_on_done_error_surfaces_after_the_final_batch_was_yielded():
    def fail():
        raise ValueError("deferred")

    gen = prefetch_cuda(
        iter([StagedBatch("ready", index=0)]), lambda s: s.index, "cuda", runtime=FakeCuda(), on_done=fail
    )
    assert next(gen) == 0
    with pytest.raises(ValueError, match="deferred"):
        next(gen)
