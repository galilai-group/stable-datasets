"""The fused Triton image kernels (``GaussianNoise``, the colour ops of ``RandAugment``) and the row-gather
``RandomChannelPermutation`` against the torch ops they replace.

The kernels run on the CPU through Triton's interpreter (which reads ``TRITON_INTERPRET`` when Triton is imported, so in a
fresh process) and, where there is a GPU, on real CUDA tensors:

    pytest stable_datasets/tests/kernels/test_image_triton.py        (add -m gpu on a GPU node to run only the CUDA checks)
"""

import os
import subprocess
import sys

import pytest
import torch

from stable_datasets.transforms.kernels import image_triton


pytest.importorskip("triton")
pytest.importorskip("torchvision")


def test_the_kernels_agree_with_torch_in_the_triton_interpreter():
    code = "from stable_datasets.tests.kernels import _image_triton_checks as c; c.run_all('cpu')"
    p = subprocess.run(
        [sys.executable, "-c", code],
        env={**os.environ, "TRITON_INTERPRET": "1"},
        capture_output=True,
        text=True,
    )
    assert p.returncode == 0, p.stdout + p.stderr


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_the_kernels_agree_with_torch_on_cuda():
    from stable_datasets.tests.kernels import _image_triton_checks as checks

    checks.run_all("cuda")


def test_the_kernels_take_only_what_triton_runs(monkeypatch):
    monkeypatch.delenv("TRITON_INTERPRET", raising=False)
    assert not image_triton.usable(torch.zeros(2, 3))
    monkeypatch.setenv("TRITON_INTERPRET", "1")
    assert image_triton.usable(torch.zeros(2, 3)) and image_triton.usable(torch.zeros(2, 3, dtype=torch.uint8))
    assert not image_triton.usable(torch.zeros(2, 3, dtype=torch.float16))
    assert image_triton.usable(torch.zeros(2, 3, dtype=torch.bfloat16), ("bfloat16",))
