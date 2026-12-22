"""Bare ``device=\"cuda\"`` must resolve to an indexed device before ``torch.cuda.set_device`` (PyTorch 2.15+)."""

from unittest.mock import MagicMock

import torch

from stable_datasets.codecs.nvdec import CudaBackend, NvdecPool, _indexed_cuda_device, get_pool


def test_indexed_cuda_device_for_bare_cuda(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 2)
    assert _indexed_cuda_device("cuda") == "cuda:2"
    assert _indexed_cuda_device("cuda:1") == "cuda:1"


def test_cuda_backend_init_thread_resolves_bare_cuda(monkeypatch):
    set_device = MagicMock()
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 1)
    monkeypatch.setattr(torch.cuda, "set_device", set_device)
    stream_devices = []
    monkeypatch.setattr(
        torch.cuda,
        "Stream",
        lambda *, device: stream_devices.append(device) or MagicMock(name="stream"),
    )

    backend = CudaBackend()
    backend.init_thread("cuda")
    set_device.assert_called_once()
    dev = set_device.call_args[0][0]
    assert isinstance(dev, torch.device)
    assert dev.type == "cuda" and dev.index == 1

    backend.new_stream("cuda")
    assert len(stream_devices) == 1
    assert stream_devices[0].type == "cuda" and stream_devices[0].index == 1


def test_nvdec_pool_and_get_pool_normalize_bare_cuda(monkeypatch):
    from stable_datasets.codecs import nvdec

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    pool = NvdecPool("cuda", backend=object())
    assert pool.device == "cuda:0"
    nvdec.close_pools()
    a = get_pool("cuda")
    b = get_pool("cuda:0")
    assert a is b
    nvdec.close_pools()
