"""``compile_custom_ops=True`` and fused native stages on the CUDA stream for every modality, not just images.

A trailing compiled callable stays in the main-process CUDA stage after the fused native ``FAST`` stage for 1D series,
waveforms, video and text; the CPU workers only read, window and stack. ``fake_cuda`` (see ``test_cuda_stages``) runs
the CUDA entries on CPU tensors; the tests at the bottom need a real GPU.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

import stable_datasets.transforms as T
from stable_datasets.core.schema import Audio, Features, Sequence, Series, Tokens, Value, Video
from stable_datasets.loading._batches import DatasetPlanBatches, make_control
from stable_datasets.storage import VideoFramesStorage
from stable_datasets.tests.loading.test_cuda_stages import _same, fake_cuda, needs_cuda  # noqa: F401
from stable_datasets.tests.loading.test_plan_loader_unified import _make_lance_dataset
from stable_datasets.tests.transforms.test_compile_custom_ops import _FakeCompiler


use_fake_cuda = pytest.mark.usefixtures("fake_cuda")


@pytest.fixture
def fake_compile(monkeypatch):
    fake = _FakeCompiler()
    monkeypatch.setattr(torch, "compile", fake)
    return fake


def _shift(x):
    return x + 1.0


def _eeg_ds(tmp_path, n=12, channels=4):
    rng = np.random.default_rng(3)
    features = Features({"series": Sequence(Sequence(Value("float32"))), "label": Value("int64")})
    rows = []
    for i in range(n):
        x = rng.standard_normal((200 + 16 * i, channels)).astype(np.float32)
        x[5:9, 1] = np.nan
        rows.append({"series": x.tolist(), "label": i % 3})
    return _make_lance_dataset(tmp_path, features, rows)


def _wave_ds(tmp_path, n=12):
    rng = np.random.default_rng(4)
    features = Features({"wave": Series(dtype="float32"), "label": Value("int64")})
    rows = [{"wave": rng.standard_normal(3000 + 50 * i).astype(np.float32), "label": i} for i in range(n)]
    return _make_lance_dataset(tmp_path, features, rows)


def _token_ds(tmp_path, n=12):
    rng = np.random.default_rng(5)
    features = Features({"tokens": Tokens(dtype="uint16", vocab_size=100, pad_token_id=0), "label": Value("int64")})
    rows = [{"tokens": rng.integers(1, 100, 200 + 8 * i).astype(np.uint16), "label": i} for i in range(n)]
    return _make_lance_dataset(tmp_path, features, rows)


def _first_staged(loader):
    spec = loader._dataset_spec
    (staged,) = list(DatasetPlanBatches(spec, make_control(0, 0, 1, shared=False), "cuda"))
    return staged


def _eeg_tf(**kw):
    return T.Compose(
        T.RandomCrop1D(128),
        T.NanFill(strategy="ffill"),
        T.InstanceNorm1D(),
        T.PatchMask1D(16, keep_ratio=0.5, mask_target="keep_idx"),
        _shift,
        warn_fusion_breaks=False,
        **kw,
    )


@use_fake_cuda
def test_trailing_compiled_callable_on_1d_series_runs_on_the_cuda_stream(tmp_path, fake_compile):
    ds = _eeg_ds(tmp_path)
    tf = _eeg_tf(compile_custom_ops=True)
    loader = ds.loader(4, transforms=tf, device="cuda", workers=0, pin_memory=False, columns=["series", "label"])
    cs = loader._dataset_spec.cuda
    assert cs is not None, "the fused ts1d stage plus a compiled trailing callable must split onto the stream"
    assert [type(op).__name__ for op in cs.prefix.ops] == ["RandomCrop1D"]
    assert [type(op).__name__ for op in cs.suffix.ops] == [
        "NanFill",
        "InstanceNorm1D",
        "PatchMask1D",
        "_UnmarkedCallable",
    ]
    assert cs.view_plan.branches[0].signature == ("ts1d.window_norm_aug",)
    assert cs.view_plan.branches[0].trailing_indices == (3,)

    staged = _first_staged(loader)
    assert staged.kind == "view" and staged.src["series"].shape == (4, 128, 4)

    ref = list(ds.loader(4, transforms=_eeg_tf(), reference=True, columns=["series", "label"]))
    got = list(loader)
    assert len(got) == len(ref) == 3
    for a, b in zip(got, ref):
        assert a["series"].shape == (4, 4, 64) and a["keep_idx"].shape == (4, 4)
        _same(a, b, atol=1e-5)
    assert fake_compile.calls > 0

    report = loader.explain()
    assert report.main_stages[-1].startswith("site-2 view FAST[ts1d.window_norm_aug")
    assert "trailing" in report.main_stages[-1]


@use_fake_cuda
def test_non_compiled_callable_keeps_the_whole_series_pipeline_off_the_stream_after_it(tmp_path):
    ds = _eeg_ds(tmp_path)
    tf = _eeg_tf()
    loader = ds.loader(4, transforms=tf, device="cuda", workers=0, pin_memory=False, columns=["series", "label"])
    cs = loader._dataset_spec.cuda
    assert cs is None
    assert loader.explain().main_stages == ("h2d (non-blocking)",)


def _wave_tf(**kw):
    return T.Compose(
        T.RandomCrop1D(2048),
        T.LogMelSpectrogram(sample_rate=16000, n_fft=256, hop_length=128, n_mels=16),
        T.TimeMask(8, p=1.0),
        _shift,
        warn_fusion_breaks=False,
        **kw,
    )


@use_fake_cuda
def test_trailing_compiled_callable_on_waveform_mel_runs_on_the_cuda_stream(tmp_path, fake_compile):
    ds = _wave_ds(tmp_path)
    loader = ds.loader(4, transforms=_wave_tf(compile_custom_ops=True), device="cuda", workers=0, pin_memory=False)
    cs = loader._dataset_spec.cuda
    assert cs is not None and cs.view_plan.branches[0].signature == ("audio.waveform_to_mel",)
    assert [type(op).__name__ for op in cs.prefix.ops] == ["RandomCrop1D"]
    staged = _first_staged(loader)
    assert staged.kind == "view" and staged.src["wave"].shape == (4, 2048)

    ref = list(ds.loader(4, transforms=_wave_tf(), reference=True))
    got = list(loader)
    assert len(got) == len(ref) == 3
    for a, b in zip(got, ref):
        _same(a, b, atol=1e-4)
    assert fake_compile.calls > 0


def _audio_ds(tmp_path, n=12):
    rng = np.random.default_rng(4)
    features = Features({"audio": Audio(sample_rate=16000), "label": Value("int64")})
    rows = [
        {"audio": {"array": rng.standard_normal(3000 + 50 * i).astype(np.float32), "sample_rate": 16000}, "label": i}
        for i in range(n)
    ]
    return _make_lance_dataset(tmp_path, features, rows)


def _spec_tf():
    return T.Compose(
        T.RandomCrop1D(2048),
        T.LogMelSpectrogram(sample_rate=16000, n_fft=256, hop_length=128, n_mels=16),
        T.TimeMask(8, p=1.0),
        T.FreqMask(4, p=1.0),
        warn_fusion_breaks=False,
    )


def _gain_tf():
    return T.Compose(T.RandomCrop1D(2048), T.RandomGain((-3.0, 3.0)), T.PolarityInvert(0.5), warn_fusion_breaks=False)


@use_fake_cuda
@pytest.mark.parametrize("tf_factory", [_spec_tf, _gain_tf], ids=["log-mel", "waveform"])
def test_audio_column_runs_site2_on_the_cuda_stream_and_matches_reference(tmp_path, tf_factory):
    ds = _audio_ds(tmp_path)
    loader = ds.loader(4, transforms=tf_factory(), device="cuda", workers=0, pin_memory=False, seed=3)
    cs = loader._dataset_spec.cuda
    assert cs is not None and cs.view_plan.branches[0].signature[0].startswith("audio.")
    assert [type(op).__name__ for op in cs.prefix.ops] == ["RandomCrop1D"]
    staged = _first_staged(loader)
    assert staged.kind == "view" and staged.src["audio"].shape == (4, 2048)
    assert ("audio_sample_rate" in staged.src) == (tf_factory is _gain_tf)
    assert loader.explain().main_stages[-1].startswith("site-2 view FAST[audio.")

    ref = list(ds.loader(4, transforms=tf_factory(), reference=True, seed=3))
    got = list(loader)
    assert len(got) == len(ref) == 3
    for a, b in zip(got, ref):
        assert a.keys() == b.keys()
        _same(a, b, atol=1e-4)


@pytest.mark.parametrize("tf_factory", [_spec_tf, _gain_tf], ids=["log-mel", "waveform"])
def test_audio_column_cpu_loader_uses_the_fused_batch_path_and_matches_reference(tmp_path, tf_factory):
    ds = _audio_ds(tmp_path)
    got = list(ds.loader(4, transforms=tf_factory(), workers=0, seed=3))
    ref = list(ds.loader(4, transforms=tf_factory(), reference=True, seed=3))
    assert len(got) == len(ref) == 3
    for a, b in zip(got, ref):
        assert a.keys() == b.keys()
        _same(a, b, atol=1e-5)


@use_fake_cuda
def test_ragged_audio_without_a_crop_falls_back_to_the_cpu_workers(tmp_path):
    ds = _audio_ds(tmp_path)
    tf = T.Compose(T.RandomGain((-3.0, 3.0)), warn_fusion_breaks=False)
    loader = ds.loader(4, transforms=tf, device="cuda", workers=0, pin_memory=False, seed=3)
    assert _first_staged(loader).kind == "ready"
    ref = list(ds.loader(4, transforms=tf, reference=True, seed=3))
    for a, b in zip(list(loader), ref):
        _same(a, b, atol=1e-5)


def test_freq_mask_binds_to_series_waveform_columns_without_an_explicit_source(tmp_path):
    ds = _wave_ds(tmp_path)
    got = list(ds.loader(4, transforms=_spec_tf(), workers=0, seed=3))
    ref = list(ds.loader(4, transforms=_spec_tf(), reference=True, seed=3))
    assert got[0]["wave"].shape == (4, 16, 17)
    for a, b in zip(got, ref):
        _same(a, b, atol=1e-5)


def _text_tf(**kw):
    return T.Compose(
        T.TokenWindow(64),
        T.TokenMask(mask_token_id=99, mask_ratio=0.25, vocab_size=100, mask_target="mask"),
        _shift_ids,
        warn_fusion_breaks=False,
        **kw,
    )


def _shift_ids(x):
    return x + 0


@use_fake_cuda
def test_trailing_compiled_callable_on_text_tokens_runs_on_the_cuda_stream(tmp_path, fake_compile):
    ds = _token_ds(tmp_path)
    loader = ds.loader(4, transforms=_text_tf(compile_custom_ops=True), device="cuda", workers=0, pin_memory=False)
    cs = loader._dataset_spec.cuda
    assert cs is not None and cs.view_plan.branches[0].signature == ("text.tokens_window_mask",)
    assert staged_kind(loader) == "view"
    ref = list(ds.loader(4, transforms=_text_tf(), reference=True))
    got = list(loader)
    assert len(got) == len(ref) == 3
    for a, b in zip(got, ref):
        assert a.keys() == b.keys()
        assert torch.equal(a["tokens"], b["tokens"])


def staged_kind(loader):
    return _first_staged(loader).kind


def _video_ds(tmp_path, n=6, frames=8, size=32):
    cv2 = pytest.importorskip("cv2")
    vid_dir = tmp_path / "videos"
    vid_dir.mkdir()
    paths = []
    for v in range(n):
        path = vid_dir / f"v{v}.avi"
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (size, size))
        assert writer.isOpened()
        for f in range(frames):
            writer.write(np.full((size, size, 3), (v * 40 + f * 9) % 256, dtype=np.uint8))
        writer.release()
        paths.append(str(path))
    features = Features({"video": Video(storage="frames", allowed_extensions=(".avi",)), "label": Value("int64")})
    rows = [{"video": p, "label": i} for i, p in enumerate(paths)]
    return _make_lance_dataset(tmp_path, features, rows, storage=VideoFramesStorage())


def _video_tf(**kw):
    return T.Compose(
        T.RandomResizedCrop(16, scale=(0.5, 1.0)),
        T.Flip(p=0.5),
        T.Normalize(),
        T.PatchMask(8, keep_ratio=0.5, tubelet_size=2, mask_target="keep_idx"),
        _shift,
        warn_fusion_breaks=False,
        **kw,
    )


@use_fake_cuda
def test_trailing_compiled_callable_on_video_tubelets_runs_on_the_cuda_stream(tmp_path, fake_compile):
    ds = _video_ds(tmp_path)
    kw = {"frames": 4, "stride": 1, "shuffle": True, "seed": 2}
    loader = ds.loader(
        3, transforms=_video_tf(compile_custom_ops=True), device="cuda", workers=0, pin_memory=False, **kw
    )
    cs = loader._dataset_spec.cuda
    assert cs is not None and cs.prefix is None
    assert cs.view_plan.branches[0].signature == ("video.sparse_patches", "image")
    assert cs.view_plan.branches[0].trailing_indices == (4,)
    ref = list(ds.loader(3, transforms=_video_tf(), reference=True, **kw))
    got = list(loader)
    assert len(got) == len(ref) > 1
    for a, b in zip(got, ref):
        assert a["video"].shape == (3, 4, 2 * 3 * 8 * 8) and a["keep_idx"].shape == (3, 4)
        torch.testing.assert_close(a["video"], b["video"], atol=1e-4, rtol=1e-4)
        assert torch.equal(a["keep_idx"], b["keep_idx"])
    assert fake_compile.calls > 0


def _real_cuda_matches_reference(ds, tf_factory, *, atol, loader_kw=None, columns=None, workers=2):
    kw = {"columns": columns} if columns else {}
    kw.update(loader_kw or {})
    loader = ds.loader(4, transforms=tf_factory(compile_custom_ops=True), device="cuda", workers=workers, **kw)
    cs = loader._dataset_spec.cuda
    assert cs is not None and cs.view_plan.branches[0].trailing_indices
    ref = list(ds.loader(4, transforms=tf_factory(), reference=True, **kw))
    got = list(loader)
    loader.close()
    assert len(got) == len(ref) > 1
    for a, b in zip(got, ref):
        for k, v in a.items():
            if isinstance(v, torch.Tensor):
                assert v.is_cuda, k
        a = {k: (v.cpu() if isinstance(v, torch.Tensor) else v) for k, v in a.items()}
        _same(a, b, atol=atol)


@needs_cuda
@pytest.mark.gpu
def test_cuda_trailing_compiled_callable_1d_series(tmp_path):
    ds = _eeg_ds(tmp_path)
    _real_cuda_matches_reference(ds, _eeg_tf, atol=1e-4, columns=["series", "label"])


@needs_cuda
@pytest.mark.gpu
def test_cuda_trailing_compiled_callable_waveform_mel(tmp_path):
    _real_cuda_matches_reference(_wave_ds(tmp_path), _wave_tf, atol=1e-3)


@needs_cuda
@pytest.mark.gpu
def test_cuda_trailing_compiled_callable_video_tubelets(tmp_path):
    ds = _video_ds(tmp_path)
    _real_cuda_matches_reference(
        ds, _video_tf, atol=1e-3, loader_kw={"frames": 4, "stride": 1, "shuffle": True, "seed": 2}
    )


@needs_cuda
@pytest.mark.gpu
def test_cuda_trailing_compiled_callable_text_tokens(tmp_path):
    ds = _token_ds(tmp_path)
    loader = ds.loader(4, transforms=_text_tf(compile_custom_ops=True), device="cuda", workers=2)
    ref = list(ds.loader(4, transforms=_text_tf(), reference=True))
    got = list(loader)
    loader.close()
    assert len(got) == len(ref) > 1
    for a, b in zip(got, ref):
        assert a["tokens"].is_cuda and torch.equal(a["tokens"].cpu(), b["tokens"])
