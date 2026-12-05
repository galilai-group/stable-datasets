"""Fixtures for the scenario tests: session-scoped synthetic Lance datasets and a loader factory that cleans up."""

from __future__ import annotations

import time
import warnings

import pytest

import stable_datasets.transforms as T
from stable_datasets.tests.scenarios import _support as S


@pytest.fixture(autouse=True)
def one_intra_op_thread():
    """Run the test process with one torch intra-op thread, as a spawned DataLoader worker does.

    The scenarios compare in-process batches (``workers=0``) with worker batches bit for bit, and a float reduction
    or matmul is not bitwise reproducible across intra-op thread counts, so a multi-core host would otherwise see
    the in-process pass differ from the single-threaded worker (``audio-mel``).
    """
    torch = pytest.importorskip("torch")
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(threads)


@pytest.fixture(scope="session")
def image_ds(tmp_path_factory):
    """50 PNG images of 32x32 (not a multiple of the batch sizes used, so epochs end on a ragged batch)."""
    return S.image_dataset(tmp_path_factory.mktemp("scenario_images"), n=50, size=32)


@pytest.fixture(scope="session")
def small_image_ds(tmp_path_factory):
    """192 tiny PNG images: enough rows for several elastic restarts with batch sizes up to 64."""
    return S.image_dataset(tmp_path_factory.mktemp("scenario_small_images"), n=192, size=16, seed=1)


@pytest.fixture(scope="session")
def audio_ds(tmp_path_factory):
    return S.audio_dataset(tmp_path_factory.mktemp("scenario_audio"))


@pytest.fixture(scope="session")
def wave_ds(tmp_path_factory):
    return S.wave_dataset(tmp_path_factory.mktemp("scenario_wave"))


@pytest.fixture(scope="session")
def eeg_ds(tmp_path_factory):
    return S.eeg_dataset(tmp_path_factory.mktemp("scenario_eeg"))


@pytest.fixture(scope="session")
def token_ds(tmp_path_factory):
    return S.token_dataset(tmp_path_factory.mktemp("scenario_tokens"))


@pytest.fixture(scope="session")
def jpeg_store_ds(tmp_path_factory):
    """24 pictures of 96x96 in a ``ResizedImageStorage`` store (planner / codec path with the FAST JPEG decode)."""
    pytest.importorskip("numba")
    return S.resized_jpeg_dataset(tmp_path_factory.mktemp("scenario_jpeg_store"), n=24, size=(96, 96))


@pytest.fixture
def make_loader():
    """``make_loader(ds, batch_size, **kw)``: ``ds.loader`` with fusion-break warnings off that is closed at teardown.

    Fails the test if a spawned worker is still running once every loader it made is closed.
    """
    made = []

    def make(ds, batch_size, **kw):
        kw.setdefault("warn_fusion_breaks", False)
        loader = ds.loader(batch_size, **kw)
        made.append(loader)
        return loader

    yield make
    for loader in made:
        loader.close()
    deadline = time.monotonic() + 10
    while S.live_children() and time.monotonic() < deadline:
        time.sleep(0.05)
    S.assert_no_children()


@pytest.fixture
def no_fusion_breaks():
    """Turn a ``FusionBreakWarning`` into an error: the transforms under test must stay fully fused."""
    with warnings.catch_warnings():
        warnings.simplefilter("error", T.FusionBreakWarning)
        yield
