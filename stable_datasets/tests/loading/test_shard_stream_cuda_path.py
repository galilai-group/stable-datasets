"""``stream_shards(device="cuda")`` keeps its decode and its transforms off the training thread.

Raw shards hold images of every size. A batch of unequal images cannot be stacked into one tensor, so the CUDA stage used
to give up on the fused view and ran every transform per sample on the CPU, in the consumer thread (~40 samples/s, with
the GPU idle and ``decode_threads`` unable to help). The batch is now padded into one ``DecodedCanvas`` that the FAST view
kernels read directly, the CPU half of the stage runs in the prefetch thread, and ``decode_threads`` is on by default.

The routing and threading tests run on a CPU-only box under ``fake_cuda`` (the CUDA FAST kernels run on CPU tensors);
the ``gpu`` tests run the real thing.
"""

from __future__ import annotations

import io
import tarfile
import threading
import time
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
from PIL import Image as PILImage

import stable_datasets.transforms as T
from stable_datasets import stream_shards
from stable_datasets.codecs.gpu_jpeg import DecodedCanvas
from stable_datasets.core.fallbacks import PerformanceWarning, reset_fallbacks
from stable_datasets.loading import engine, shards
from stable_datasets.tests._shards import labels, make_tar_shards
from stable_datasets.tests.loading.test_cuda_stages import fake_cuda  # noqa: F401


FIELDS = {"image": "png", "label": "cls"}
N_SHARDS, PER = 3, 8
TOTAL = N_SHARDS * PER
OUT = 12


def _png(i: int, h: int, w: int, mode: str = "RGB") -> bytes:
    rng = np.random.default_rng(i)
    shape = (h, w, 3) if mode == "RGB" else (h, w)
    buf = io.BytesIO()
    PILImage.fromarray(rng.integers(0, 256, shape, dtype=np.uint8), mode).save(buf, "PNG")
    return buf.getvalue()


def _hw(i: int) -> tuple[int, int]:
    return 20 + (i * 7) % 24, 22 + (i * 5) % 26


def _ragged_tar_dir(root, *, gray=()):
    """Shards whose image ``i`` is ``_hw(i)`` pixels (the ids in ``gray`` are one-channel)."""
    root.mkdir(parents=True, exist_ok=True)
    for s in range(N_SHARDS):
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w") as tf:
            for i in range(s * PER, (s + 1) * PER):
                for ext, data in (("png", _png(i, *_hw(i), "L" if i in gray else "RGB")), ("cls", str(i).encode())):
                    info = tarfile.TarInfo(f"{i:06d}.{ext}")
                    info.size = len(data)
                    tf.addfile(info, io.BytesIO(data))
        (root / f"train-{s:03d}.tar").write_bytes(buf.getvalue())
    return root


def _ragged_parquet_dir(root):
    root.mkdir(parents=True, exist_ok=True)
    for s in range(N_SHARDS):
        ids = list(range(s * PER, (s + 1) * PER))
        image = pa.array(
            [{"bytes": _png(i, *_hw(i)), "path": None} for i in ids],
            type=pa.struct([("bytes", pa.binary()), ("path", pa.string())]),
        )
        pq.write_table(
            pa.table({"image": image, "label": pa.array(ids, pa.int64())}),
            root / f"train-{s:03d}.parquet",
            row_group_size=4,
        )
    return root


@pytest.fixture
def ragged_tar(tmp_path):
    return _ragged_tar_dir(tmp_path / "ragged_tar")


@pytest.fixture
def ragged_parquet(tmp_path):
    return _ragged_parquet_dir(tmp_path / "ragged_parquet")


def _tf():
    return T.Compose(T.RandomResizedCrop(OUT, scale=(0.4, 1.0)), T.Flip(p=0.5), T.Normalize())


def _stream(path, **kw):
    kw.setdefault("batch", 4)
    kw.setdefault("transforms", _tf())
    kw.setdefault("seed", 5)
    if str(path).endswith(("ragged_tar", "mixed_tar")):
        kw.setdefault("fields", FIELDS)
    return stream_shards(str(path), kw.pop("batch"), **kw)


@pytest.fixture
def staged_kinds(monkeypatch):
    """The ``(kind, source tensors)`` of every batch the CUDA stage staged."""
    seen: list[tuple[str, Any]] = []
    real = engine._stage_dataset_samples

    def spy(*args, **kwargs):
        staged = real(*args, **kwargs)
        seen.append((staged.kind, staged.src))
        return staged

    monkeypatch.setattr(engine, "_stage_dataset_samples", spy)
    return seen


# ---- routing: unequal images take the fused GPU path -----------------------------------------------------------------


@pytest.mark.parametrize("fmt", ["tar", "parquet"])
def test_unequal_images_run_their_views_on_the_cuda_stage(fmt, ragged_tar, ragged_parquet, fake_cuda, staged_kinds):  # noqa: F811
    path = ragged_tar if fmt == "tar" else ragged_parquet
    cpu = list(_stream(path, device="cpu"))
    gpu_stream = _stream(path, device="cuda")
    assert gpu_stream._cuda
    gpu = list(gpu_stream)
    assert [k for k, _ in staged_kinds] == ["view"] * len(gpu), "every batch's views must run in the fused kernels"
    assert labels(gpu) == labels(cpu) == list(range(TOTAL))
    for g, c in zip(gpu, cpu):
        assert g["image"].shape == c["image"].shape == (4, 3, OUT, OUT)
        torch.testing.assert_close(g["image"], c["image"], atol=1e-4, rtol=0)  # the per-sample CPU result


def test_the_staged_batch_carries_a_padded_canvas(ragged_tar, fake_cuda, staged_kinds):  # noqa: F811
    list(_stream(ragged_tar, device="cuda", shuffle=False))
    assert len(staged_kinds) == TOTAL // 4
    for first, (kind, src) in enumerate(staged_kinds):
        canvas = src["image"]
        assert kind == "view" and isinstance(canvas, DecodedCanvas), (
            "unequal images must reach the kernels as a canvas"
        )
        sizes = [_hw(i) for i in range(first * 4, first * 4 + 4)]
        assert [tuple(hw) for hw in canvas.full_shapes.tolist()] == sizes or canvas.canvas.shape[0] == 4
        assert canvas.canvas.shape[1] >= max(h for h, _ in sizes) and canvas.canvas.shape[2] >= max(
            w for _, w in sizes
        )


def test_equal_images_still_stack_without_a_canvas(tmp_path, fake_cuda, staged_kinds):  # noqa: F811
    make_tar_shards(tmp_path / "uniform", 2, 8)
    list(stream_shards(str(tmp_path / "uniform"), 4, fields=FIELDS, transforms=_tf(), device="cuda", seed=1))
    assert [k for k, _ in staged_kinds] == ["view"] * 4
    assert all(isinstance(src["image"], torch.Tensor) for _, src in staged_kinds)


def test_images_that_cannot_be_padded_fall_back_per_sample_and_say_so(tmp_path, fake_cuda, staged_kinds):  # noqa: F811
    reset_fallbacks()
    path = _ragged_tar_dir(tmp_path / "mixed_tar", gray={3, 4})
    tf = T.Compose(T.RandomResizedCrop(OUT, scale=(0.4, 1.0)), T.Flip(p=0.5))
    cpu = list(_stream(path, device="cpu", transforms=tf))
    with pytest.warns(PerformanceWarning, match="per sample on the CPU") as caught:
        gpu = list(_stream(path, device="cuda", transforms=tf))
    assert len([w for w in caught if "per sample on the CPU" in str(w.message)]) == 1, "the warning is deduplicated"
    assert staged_kinds[0][0] == "ready", "the batch holding the one-channel images cannot be fused"
    assert labels(gpu) == labels(cpu) == list(range(TOTAL))
    assert all(torch.allclose(g["image"], c["image"], atol=1e-4) for g, c in zip(gpu, cpu))


# ---- threads: decode and staging are off the consumer thread ---------------------------------------------------------


def test_decode_threads_default_is_on_for_cuda_and_off_for_cpu(ragged_tar, fake_cuda):  # noqa: F811
    assert _stream(ragged_tar, device="cpu").decode_threads == 0
    assert _stream(ragged_tar, device="cuda").decode_threads >= 1
    assert _stream(ragged_tar, device="cuda", decode_threads=0).decode_threads == 0
    assert _stream(ragged_tar, device="cuda", decode_threads=3).decode_threads == 3
    assert _stream(ragged_tar, device="cpu", decode_threads=2).decode_threads == 2
    with pytest.raises(ValueError, match="decode_threads"):
        _stream(ragged_tar, decode_threads=-1)


def _slow_decode(stream, delay=0.02):
    """Make every sample's decode take ``delay`` s (a sleep releases the GIL, as a real decode does)."""
    real = stream._decode
    state = {"live": 0, "peak": 0}
    lock = threading.Lock()

    def slow(raw, policy):
        with lock:
            state["live"] += 1
            state["peak"] = max(state["peak"], state["live"])
        time.sleep(delay)
        try:
            return real(raw, policy)
        finally:
            with lock:
                state["live"] -= 1

    stream._decode = slow
    return state


@pytest.mark.parametrize("threads", [2, 4])
def test_decode_threads_really_decode_samples_in_parallel(ragged_tar, threads):
    serial = _stream(ragged_tar, device="cpu", decode_threads=0, prefetch=0, transforms=None)
    state0 = _slow_decode(serial)
    t0 = time.perf_counter()
    a = list(serial)
    serial_s = time.perf_counter() - t0

    pooled = _stream(ragged_tar, device="cpu", decode_threads=threads, prefetch=0, transforms=None)
    state = _slow_decode(pooled)
    t0 = time.perf_counter()
    b = list(pooled)
    pooled_s = time.perf_counter() - t0

    assert state0["peak"] == 1
    assert state["peak"] >= 2, "a decode pool that never runs two decodes at once is not parallel"
    assert pooled_s < 0.75 * serial_s, (serial_s, pooled_s)
    assert labels(a) == labels(b) == list(range(TOTAL)), "threads must not change the order"


def test_cuda_staging_runs_in_the_prefetch_thread_not_the_consumer(ragged_tar, fake_cuda, monkeypatch):  # noqa: F811
    names = []
    real = shards.stage_samples_batch

    def spy(*args, **kwargs):
        names.append(threading.current_thread().name)
        return real(*args, **kwargs)

    monkeypatch.setattr(shards, "stage_samples_batch", spy)
    list(_stream(ragged_tar, device="cuda", prefetch=2))
    assert names and all(n != threading.main_thread().name for n in names), names
    names.clear()
    list(_stream(ragged_tar, device="cuda", prefetch=0))
    assert names and all(n == threading.main_thread().name for n in names), "prefetch=0 stays single-threaded"


# ---- invariants ------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("threads", [0, 3])
@pytest.mark.parametrize("shuffle", [False, "windowed"])
def test_ragged_cuda_resume_is_bit_identical(ragged_tar, fake_cuda, threads, shuffle):  # noqa: F811
    kw = {"device": "cuda", "decode_threads": threads, "shuffle": shuffle, "seed": 9}
    whole = list(_stream(ragged_tar, **kw))
    head = _stream(ragged_tar, **kw)
    it = iter(head)
    seen = [next(it) for _ in range(2)]
    state = head.state_dict()
    it.close()
    assert state["samples_consumed"] == 8
    tail = _stream(ragged_tar, **kw)
    tail.load_state_dict(state)
    resumed = seen + list(tail)
    assert len(resumed) == len(whole)
    for r, w in zip(resumed, whole):
        assert torch.equal(r["label"], w["label"]) and torch.equal(r["image"], w["image"])


def test_ragged_cuda_epoch_order_is_the_windowed_order_of_the_cpu_stream(ragged_tar, fake_cuda):  # noqa: F811
    kw = {"shuffle": "windowed", "seed": 4, "decode_threads": 2}
    assert labels(_stream(ragged_tar, device="cuda", **kw)) == labels(_stream(ragged_tar, device="cpu", **kw))


def test_ragged_cuda_streams_explain(ragged_tar, fake_cuda):  # noqa: F811
    s = _stream(ragged_tar, device="cuda")
    list(s)
    text = str(s.explain(analyze=True))
    assert "CUDA" in text.upper()


def test_ragged_cuda_streams_mix(ragged_tar, ragged_parquet, fake_cuda):  # noqa: F811
    from stable_datasets import DatasetMixer

    mixer = DatasetMixer(
        {"tar": _stream(ragged_tar, device="cuda"), "pq": _stream(ragged_parquet, device="cuda")},
        counts={"tar": TOTAL, "pq": TOTAL},
    )
    loader = mixer.loader(
        4, keys=("image", "label"), batching="stratified", loader_kwargs={"warn_fusion_breaks": False}
    )
    seen = labels(list(loader))
    assert sorted(seen) == sorted(list(range(TOTAL)) * 2)


def test_a_plan_loader_over_unequal_images_takes_the_same_canvas_path(tmp_path, fake_cuda, staged_kinds):  # noqa: F811
    from stable_datasets.core.schema import Features, Image, Value
    from stable_datasets.loading import PlanLoader
    from stable_datasets.tests.loading.test_plan_loader_unified import _make_lance_dataset

    rng = np.random.default_rng(1)
    features = Features({"image": Image(encode_format="PNG"), "label": Value("int64")})
    rows = [
        {"image": rng.integers(0, 256, (*_hw(i), 3), dtype=np.uint8), "label": i} for i in range(16)
    ]  # fmt: skip
    ds = _make_lance_dataset(tmp_path / "lance", features, rows)
    kw = {"transforms": _tf(), "seed": 3, "workers": 0, "warn_fusion_breaks": False}
    cpu = list(PlanLoader.from_dataset(ds, 4, device="cpu", **kw))
    gpu = list(PlanLoader.from_dataset(ds, 4, device="cuda", **kw))
    assert [k for k, _ in staged_kinds] == ["view"] * 4
    assert labels(gpu) == labels(cpu)
    assert all(torch.allclose(g["image"], c["image"], atol=1e-4) for g, c in zip(gpu, cpu))


# ---- a real GPU ------------------------------------------------------------------------------------------------------


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")
@pytest.mark.parametrize("fmt", ["tar", "parquet"])
def test_real_cuda_unequal_images_run_on_the_gpu(fmt, ragged_tar, ragged_parquet, staged_kinds):
    path = ragged_tar if fmt == "tar" else ragged_parquet
    cuda = list(_stream(path, device="cuda"))
    assert all(b["image"].is_cuda and b["image"].shape == (4, 3, OUT, OUT) for b in cuda)
    assert labels([{"label": b["label"].cpu()} for b in cuda]) == list(range(TOTAL))
    assert [k for k, _ in staged_kinds] == ["view"] * len(cuda)
    cpu = list(_stream(path, device="cpu"))
    for g, c in zip(cuda, cpu):
        assert torch.allclose(g["image"].cpu(), c["image"], atol=0.05)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")
def test_real_cuda_ragged_resume_is_bit_identical(ragged_tar):
    kw = {"device": "cuda", "shuffle": "windowed", "seed": 2}
    whole = list(_stream(ragged_tar, **kw))
    head = _stream(ragged_tar, **kw)
    it = iter(head)
    seen = [next(it) for _ in range(2)]
    state = head.state_dict()
    it.close()
    tail = _stream(ragged_tar, **kw)
    tail.load_state_dict(state)
    resumed = seen + list(tail)
    assert len(resumed) == len(whole)
    for r, w in zip(resumed, whole):
        assert torch.equal(r["label"], w["label"]) and torch.equal(r["image"], w["image"])
