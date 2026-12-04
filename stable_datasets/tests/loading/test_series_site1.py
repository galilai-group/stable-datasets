"""Site-1 byte-range reads of a ``Series`` column in a dataset loader (``RandomCrop1D`` windows, ``PatchMask1D`` patches).

The loader must give the batches of the reference run (whole rows through Lance, ops one by one) while reading about
the window's share of the column's bytes, from the first batch to the last, in the main process and in workers, on the
CPU and on the CUDA stream (``fake_cuda``), and across a preemption resume.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

import stable_datasets.transforms as T
from stable_datasets.loading._batches import DatasetPlanBatches, make_control
from stable_datasets.schema import Features, Series, Value
from stable_datasets.tests.loading.test_cuda_stages import _same, fake_cuda  # noqa: F401
from stable_datasets.tests.loading.test_plan_loader_unified import _make_lance_dataset


N, STEPS, CHANNELS, WINDOW = 24, 256, 4, 64


@pytest.fixture(autouse=True)
def _index_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("SDS_INDEX_DIR", str(tmp_path / "index"))


def _eeg_ds(tmp_path, lengths=None):
    rng = np.random.default_rng(7)
    features = Features({"series": Series(dtype="float32"), "label": Value("int64")})
    rows = []
    for i in range(N):
        t = STEPS if lengths is None else lengths[i]
        x = rng.standard_normal((t, CHANNELS)).astype(np.float32) * 2 + 1
        if i % 4 == 1:
            x[min(70, t - 5) : min(80, t), 1] = np.nan
        rows.append({"series": x, "label": i % 3})
    return _make_lance_dataset(tmp_path, features, rows)


def _dense():
    return T.Compose(
        T.RandomCrop1D(WINDOW),
        T.NanFill(0.0),
        T.InstanceNorm1D(),
        T.GaussianNoise(0.05, p=0.5),
        T.RandomScale((0.8, 1.2), p=0.5, per_channel=True),
        warn_fusion_breaks=False,
    )


def _masked(norm=True):
    return T.Compose(
        T.RandomCrop1D(WINDOW),
        T.NanFill(0.0),
        *([T.InstanceNorm1D()] if norm else []),
        T.GaussianNoise(0.05, p=0.5),
        T.RandomScale((0.8, 1.2), p=0.5, per_channel=True),
        T.PatchMask1D(16, keep_ratio=0.25, mask_target="keep_idx"),
        warn_fusion_breaks=False,
    )


def _loader(ds, tf, **kw):
    kw.setdefault("shuffle", True)
    kw.setdefault("seed", 3)
    kw.setdefault("workers", 0)
    kw.setdefault("columns", ["series", "label"])
    return ds.loader(4, transforms=tf, **kw)


def _assert_close(got, want, atol=2e-5):
    assert len(got) == len(want)
    for a, b in zip(got, want):
        assert a.keys() == b.keys()
        for k in a:
            if a[k].is_floating_point():
                torch.testing.assert_close(a[k], b[k], atol=atol, rtol=atol, equal_nan=True)
            else:
                assert torch.equal(a[k], b[k]), k


@pytest.mark.parametrize("make_tf", [_dense, _masked, lambda: _masked(norm=False)], ids=["dense", "masked", "sparse"])
def test_batches_equal_the_reference_run(tmp_path, make_tf):
    ds = _eeg_ds(tmp_path)
    fast = _loader(ds, make_tf())
    assert fast._dataset_spec.series is not None
    ref = _loader(ds, make_tf(), reference=True)
    assert ref._dataset_spec.series is None
    got, want = list(fast), list(ref)
    assert len(got) == N // 4
    _assert_close(got, want)
    assert got[0]["label"].dtype == torch.int64


def test_dense_window_reads_the_windows_share_of_the_bytes(tmp_path):
    ds = _eeg_ds(tmp_path)
    report = _loader(ds, _dense(), columns=["series"]).explain(analyze=True, batches=3)
    a = report.analyze
    assert a.byte_ratio == pytest.approx(WINDOW / STEPS)
    assert a.read_calls == 3 * 4
    assert "read series ranges (pread)" in report.worker_stages


def test_sparse_patches_read_only_the_kept_patches(tmp_path):
    ds = _eeg_ds(tmp_path)
    a = _loader(ds, _masked(norm=False), columns=["series"]).explain(analyze=True, batches=3).analyze
    assert a.byte_ratio == pytest.approx(0.25 * WINDOW / STEPS)
    dense = _loader(ds, _masked(norm=True), columns=["series"]).explain(analyze=True, batches=3).analyze
    assert dense.byte_ratio == pytest.approx(WINDOW / STEPS)


def test_other_columns_are_read_from_lance_and_the_series_is_not(tmp_path, monkeypatch):
    ds = _eeg_ds(tmp_path)
    loader = _loader(ds, _dense())
    seen = []
    backend = type(ds._backend)
    original = backend.take

    def spy(self, indices, columns=None):
        seen.append(None if columns is None else tuple(columns))
        return original(self, indices, columns)

    monkeypatch.setattr(backend, "take", spy)
    list(loader)
    assert seen and set(seen) == {("label",)}
    seen.clear()
    list(_loader(ds, _dense(), columns=["series"]))
    assert seen == []


def test_rows_shorter_than_the_window_are_padded_like_the_reference(tmp_path):
    ds = _eeg_ds(tmp_path, lengths=[30 + 11 * (i % 9) for i in range(N)])
    tf = T.Compose(T.RandomCrop1D(WINDOW, pad_value=0.5), T.InstanceNorm1D(), warn_fusion_breaks=False)
    fast = _loader(ds, tf)
    assert fast._dataset_spec.series is not None
    _assert_close(list(fast), list(_loader(ds, tf, reference=True)))


def test_a_crop_only_chain_returns_the_windows(tmp_path):
    ds = _eeg_ds(tmp_path)
    tf = T.Compose(T.RandomCrop1D(WINDOW), warn_fusion_breaks=False)
    fast = _loader(ds, tf)
    assert fast._dataset_spec.series is not None and fast._dataset_spec.series.stage is None
    _assert_close(list(fast), list(_loader(ds, tf, reference=True)))


@pytest.mark.parametrize(
    "tf",
    [
        T.Compose(T.NanFill(0.0), T.RandomCrop1D(WINDOW), warn_fusion_breaks=False),
        T.Compose(T.RandomCrop1D(WINDOW), lambda s: s, warn_fusion_breaks=False),
        T.InstanceNorm1D(),
    ],
    ids=["op-before-crop", "callable-after", "no-crop"],
)
def test_other_chains_keep_reading_rows(tmp_path, tf):
    ds = _eeg_ds(tmp_path)
    loader = _loader(ds, tf)
    assert loader._dataset_spec.series is None


def test_workers_give_the_same_batches_as_the_main_process(tmp_path):
    ds = _eeg_ds(tmp_path)
    want = list(_loader(ds, _masked()))
    got = list(_loader(ds, _masked(), workers=2))
    for a, b in zip(got, want):
        assert a.keys() == b.keys()
        for k in a:
            assert torch.equal(a[k], b[k]), k


def test_resume_continues_the_epoch_exactly(tmp_path):
    ds = _eeg_ds(tmp_path)
    full = list(_loader(ds, _masked()))
    first = _loader(ds, _masked())
    it = iter(first)
    head = [next(it) for _ in range(2)]
    state = first.state_dict()
    it.close()
    second = _loader(ds, _masked())
    second.load_state_dict(state)
    tail = list(second)
    assert len(head) + len(tail) == len(full)
    for a, b in zip(head + tail, full):
        assert a.keys() == b.keys()
        for k in a:
            assert torch.equal(a[k], b[k]), k


def test_an_epoch_draws_different_windows_than_the_last(tmp_path):
    ds = _eeg_ds(tmp_path)
    loader = _loader(ds, _dense())
    a = next(iter(loader))["series"]
    loader.set_epoch(1)
    b = next(iter(loader))["series"]
    assert not torch.equal(a, b)


@pytest.mark.usefixtures("fake_cuda")
@pytest.mark.parametrize("make_tf", [_dense, _masked], ids=["dense", "masked"])
def test_the_cuda_stage_receives_the_window_and_matches_the_reference(tmp_path, make_tf):
    ds = _eeg_ds(tmp_path)
    loader = _loader(ds, make_tf(), device="cuda", pin_memory=False)
    spec = loader._dataset_spec
    assert spec.series is not None and spec.cuda is not None
    assert [type(op).__name__ for op in spec.cuda.suffix.ops][0] == "NanFill"
    (staged,) = [next(iter(DatasetPlanBatches(spec, make_control(0, 0, 1, shared=False), "cuda")))]
    assert staged.kind == "view" and staged.src["series"].shape == (4, WINDOW, CHANNELS)
    got = list(loader)
    want = list(_loader(ds, make_tf(), reference=True))
    assert len(got) == len(want)
    for a, b in zip(got, want):
        _same(a, b, atol=2e-5)


def _unified(norm=False, **kw):
    return T.Compose(
        T.RandomCrop1D(WINDOW),
        T.NanFill(0.0),
        *([T.InstanceNorm1D()] if norm else []),
        T.GaussianNoise(0.05, p=0.5),
        T.RandomScale((0.8, 1.2), p=0.5, per_channel=True),
        T.PatchMask(patch_size=(16,), keep_ratio=0.25, mask_target="keep_idx", **kw),
        warn_fusion_breaks=False,
    )


@pytest.mark.parametrize("norm", [False, True], ids=["sparse", "dense-norm"])
def test_unified_patch_mask_equals_patch_mask_1d_bit_for_bit(tmp_path, norm):
    ds = _eeg_ds(tmp_path)
    alias = list(_loader(ds, _masked(norm=norm)))
    unified = _loader(ds, _unified(norm=norm))
    assert unified._dataset_spec.series is not None and unified._dataset_spec.series.stage is not None
    got = list(unified)
    assert len(got) == len(alias)
    for a, b in zip(got, alias):
        assert a.keys() == b.keys()
        for k in a:
            assert (
                torch.equal(a[k], b[k])
                if not a[k].is_floating_point()
                else torch.equal(torch.nan_to_num(a[k]), torch.nan_to_num(b[k]))
            ), k
    _assert_close(got, list(_loader(ds, _unified(norm=norm), reference=True)))


def test_unified_patch_mask_is_fused_and_reads_only_the_kept_patches(tmp_path):
    ds = _eeg_ds(tmp_path)
    report = _loader(ds, _unified(), columns=["series"]).explain(analyze=True, batches=3)
    tr = report.transform_report
    assert "view_1d_fused" in {o.role for br in tr.branches for o in br.ops}
    assert tr.sparse_patches
    assert report.analyze.byte_ratio == pytest.approx(0.25 * WINDOW / STEPS)
    alias = _loader(ds, _masked(norm=False), columns=["series"]).explain(analyze=True, batches=3)
    assert report.analyze.byte_ratio == alias.analyze.byte_ratio
    assert [o.role for o in tr.branches[0].ops] == [o.role for o in alias.transform_report.branches[0].ops]
    assert tr.branches[0].decode_site == alias.transform_report.branches[0].decode_site


def test_unified_patch_mask_hits_the_fused_ts1d_kernel():
    from stable_datasets.fast import timeseries as fts
    from stable_datasets.transforms.signatures import match_ops_signature

    for pm in (T.PatchMask(patch_size=(16,), keep_ratio=0.25), T.PatchMask1D(16, keep_ratio=0.25)):
        assert match_ops_signature([T.NanFill(0.0), pm]) == ("ts1d", ("ts1d.window_norm_aug",))
        assert fts._fold_stage(pm) == 3
    assert fts._fold_stage(T.PatchMask(patch_size=(4, 4), keep_ratio=0.25)) is None


def test_a_read_only_dataset_directory_falls_back_to_lance_rows_with_a_warning(tmp_path):
    import os
    import warnings

    from stable_datasets.fallbacks import PerformanceWarning

    ds = _eeg_ds(tmp_path)
    cache = ds._cache_dir
    modes = {}
    for root, dirs, _ in os.walk(cache):
        for d in [root, *(os.path.join(root, x) for x in dirs)]:
            modes[d] = os.stat(d).st_mode
    try:
        for d in modes:
            os.chmod(d, 0o555)
        if os.access(cache, os.W_OK):
            pytest.skip("the directory stays writable for this user (root)")
        with pytest.warns(PerformanceWarning, match="read through Lance rows"):
            loader = _loader(ds, _masked())
        assert loader._dataset_spec.series is None
        assert not list(Path(cache).glob("_series.*"))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            _assert_close(list(loader), list(_loader(ds, _masked(), reference=True)))
    finally:
        for d, m in modes.items():
            os.chmod(d, m)
