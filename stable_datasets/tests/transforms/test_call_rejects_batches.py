"""``__call__`` takes one sample: a collated batch dict raises instead of sharing one random draw across the rows."""

from __future__ import annotations

import numpy as np
import pytest
import torch

import stable_datasets.transforms as T


def _flip_pipeline(source):
    return T.Compose(T.Flip(p=0.5, source=source))


BATCHES = {
    "image": {"image": torch.rand(4, 3, 8, 8), "label": torch.arange(4)},
    "grayscale-image": {"image": torch.rand(4, 8, 8), "sample_idx": torch.arange(4)},
    "video": {"video": torch.rand(4, 5, 3, 8, 8), "label": torch.arange(4)},
    "volume": {"image": torch.rand(4, 1, 6, 6, 6), "label": torch.arange(4)},
    "series": {"series": torch.rand(4, 2, 32), "label": torch.arange(4)},
    "numpy": {"image": np.random.rand(4, 3, 8, 8), "label": np.arange(4)},
}


@pytest.mark.parametrize("name", BATCHES)
def test_a_collated_batch_is_rejected_with_a_pointer_to_apply_batch(name):
    batch = BATCHES[name]
    source = next(k for k in batch if k not in ("label", "sample_idx"))
    with pytest.raises(ValueError, match=r"apply_batch"):
        _flip_pipeline(source)(batch)
    with pytest.raises(ValueError, match=r"takes one sample"):
        T.Flip(p=0.5, source=source)(batch)


@pytest.mark.parametrize("name", [n for n in BATCHES if n != "numpy"])
def test_apply_batch_takes_the_same_batch(name):
    batch = BATCHES[name]
    source = next(k for k in batch if k not in ("label", "sample_idx"))
    out = _flip_pipeline(source).apply_batch(batch, rng=np.random.default_rng(0))
    assert tuple(out[source].shape) == tuple(batch[source].shape)


def test_single_samples_pass_whatever_their_rank():
    rng = np.random.default_rng(0)
    cases = [
        ("image", torch.rand(3, 8, 8), torch.tensor(2)),
        ("video", torch.rand(4, 3, 8, 8), torch.tensor(1)),
        ("image", torch.rand(1, 6, 6, 6), 3),
        ("series", torch.rand(4, 32), np.int64(0)),
        ("image", torch.rand(8, 8), torch.tensor(1)),
    ]
    for source, x, label in cases:
        out = _flip_pipeline(source)({source: x, "label": label, "sample_idx": 5}, rng=rng)
        assert out[source].shape == x.shape


def test_a_batch_of_one_row_is_one_draw_and_passes():
    out = _flip_pipeline("image")({"image": torch.rand(1, 3, 8, 8), "label": torch.tensor([2])})
    assert out["image"].shape == (1, 3, 8, 8)


def test_a_one_dimensional_source_beside_a_per_element_label_is_a_sample():
    tokens = torch.arange(6)
    out = T.Compose(T.Flip(p=0.0, source="tokens", axis=-1))({"tokens": tokens, "label": torch.arange(6)})
    assert torch.equal(out["tokens"], tokens)


def test_a_loader_style_mixed_dict_with_non_row_keys_is_untouched():
    sample = {"image": torch.rand(3, 8, 8), "id": torch.arange(3), "meta": {"a": 1}}
    assert _flip_pipeline("image")(sample)["image"].shape == (3, 8, 8)
