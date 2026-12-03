"""``PatchMask`` is one primitive for 1D, 2D, video (tubelets) and 3D data; ``PatchMask1D`` / ``2D`` / ``3D`` are thin
dimension aliases (subclasses that only pin ``dims``), with no implementation of their own."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest
import torch

import stable_datasets.transforms as T
from stable_datasets.loading._rng import CounterRng, SampleRngs, draw_params
from stable_datasets.transforms import PatchMask, PatchMask1D, PatchMask2D, PatchMask3D, Regions
from stable_datasets.transforms.ops import patch as patch_module


ALIASES = (PatchMask1D, PatchMask2D, PatchMask3D)


def _draw(op, shapes, seed=0):
    return op.draw(np.random.default_rng(seed), np.asarray(shapes, np.int64))


def _gather_nd(x: np.ndarray, patch: tuple[int, ...], idx: np.ndarray) -> np.ndarray:
    """Reference patchify of ``x`` ``(C, *spatial)``: kept patches as ``(S, C * prod(patch))`` in ``(c, *patch)`` order."""
    d = len(patch)
    grid = tuple(s // p for s, p in zip(x.shape[1:], patch))
    out = []
    for flat in idx:
        coord = np.unravel_index(int(flat), grid)
        sl = tuple(slice(c * p, (c + 1) * p) for c, p in zip(coord, patch))
        out.append(x[(slice(None), *sl)].reshape(-1))
    assert d == len(grid)
    return np.stack(out)


# -- one primitive, three thin aliases ---------------------------------------------------------------------------------


def test_aliases_are_thin_subclasses_without_their_own_implementation():
    for alias in ALIASES:
        assert issubclass(alias, PatchMask)
        own = {k for k in vars(alias) if not k.startswith("__")}
        assert own <= {"alias_dims", "is_recognized"}, (
            f"{alias.__name__} must only pin the dimension, it defines {own}"
        )
    assert (PatchMask1D.alias_dims, PatchMask2D.alias_dims, PatchMask3D.alias_dims) == (1, 2, 3)
    assert patch_module.PatchMask1D is PatchMask1D is T.timeseries.PatchMask1D
    assert PatchMask.alias_dims is None


def test_dimensions_modalities_and_default_sources():
    assert (PatchMask1D(16).ndim, PatchMask2D(16).ndim, PatchMask3D(8).ndim) == (1, 2, 3)
    assert PatchMask(16).ndim == 2, "a bare PatchMask is the 2D mask it always was"
    assert PatchMask((4, 8, 8)).ndim == 3 and PatchMask((16,)).ndim == 1
    assert PatchMask(16, dims=1).ndim == 1 and PatchMask(8, dims=3).ndim == 3
    assert PatchMask1D(16).modalities == ("series",) and PatchMask1D(16).default_source == "series"
    assert PatchMask2D(16).modalities == ("image", "video") and PatchMask2D(16).default_source == "image"
    assert PatchMask3D(8).modalities == ("volume",) and PatchMask3D(8).default_source == "image"
    assert PatchMask1D(16).sources == ("series",)
    assert PatchMask3D(8, source="volume").sources == ("volume",)


def test_aliases_keep_their_constructor_arguments():
    op = PatchMask1D(16, keep_ratio=0.5, block_size=2, flatten=False, time_axis=-1, mask_target="idx")
    assert (op.patch_size, op.keep_ratio, op.block_size, op.flatten, op.time_axis) == (16, 0.5, 2, False, -1)
    assert PatchMask1D(patch_size=8, num_keep=4).num_keep == 4
    assert PatchMask2D(8, keep_ratio=0.5, tubelet_size=2).is_tubelet
    assert PatchMask3D((4, 8, 8), keep_ratio=0.5, block_size=(1, 2, 2)).block_size == (1, 2, 2)
    assert type(dataclasses.replace(PatchMask3D(8), source="v")) is PatchMask3D
    assert type(PatchMask1D(16).bind_source("series")) is PatchMask1D


def test_an_alias_rejects_another_dimension_and_bad_arguments():
    with pytest.raises(ValueError, match="1D"):
        PatchMask1D(16, dims=2)
    with pytest.raises(ValueError, match="3 positive sizes"):
        PatchMask3D((4, 4))
    with pytest.raises(ValueError, match="tubelet_size needs 2D"):
        PatchMask3D(8, tubelet_size=2)
    with pytest.raises(ValueError, match="block_size"):
        PatchMask3D(8, block_size=(2, 2))
    with pytest.raises(ValueError, match="multiple of block_size"):
        PatchMask1D(16, num_keep=3, block_size=2)
    with pytest.raises(ValueError, match="either keep_ratio or num_keep"):
        PatchMask3D(8, keep_ratio=None)
    with pytest.raises(ValueError, match="1D, 2D or 3D"):
        PatchMask(8, dims=4)


def test_signatures_distinguish_dimensions_and_match_the_old_1d_and_2d_ones():
    assert PatchMask1D(16, 0.5, block_size=2).signature() == ("PatchMask1D", 16, 0.5, None, 2, True)
    assert PatchMask(16, 0.25).signature() == ("PatchMask", (16, 16), 0.25, None, True, None)
    assert PatchMask2D(16, 0.25).signature() == PatchMask(16, 0.25).signature()
    assert PatchMask3D(8).signature() == ("PatchMask3D", (8, 8, 8), 0.25, None, None, True)
    assert PatchMask(16, dims=1).signature() == PatchMask1D(16).signature()
    assert PatchMask3D(8).signature() != PatchMask3D(8, block_size=2).signature()


# -- the same op on every modality -------------------------------------------------------------------------------------


def test_1d_series_windows_both_layouts():
    x = torch.arange(64 * 3, dtype=torch.float32).view(64, 3)
    for cls in (PatchMask1D, PatchMask):
        op = cls(8, num_keep=3, mask_target="idx", **({} if cls is PatchMask1D else {"dims": 1}))
        p = _draw(op, [[64]])
        got = op.apply(x, p, 0)
        idx = p["patch_idx"][0]
        want = x.view(8, 8, 3)[idx].permute(0, 2, 1).reshape(3, -1)
        assert tuple(got.shape) == (3, 24) and torch.equal(got, want)
        assert idx.tolist() == sorted(set(idx.tolist()))
    ct = PatchMask1D(8, num_keep=3, time_axis=-1)
    p = _draw(ct, [[64]])
    assert torch.equal(ct.apply(x.T.contiguous(), p, 0), PatchMask1D(8, num_keep=3).apply(x, p, 0))
    out = PatchMask1D(8, num_keep=3, flatten=False).apply(x, p, 0)
    assert tuple(out.shape) == (3, 3, 8)


def test_2d_images_and_the_alias_equal_the_base_class():
    x = torch.arange(2 * 16 * 24, dtype=torch.float32).view(2, 16, 24)
    base, alias = PatchMask(4, num_keep=5), PatchMask2D(4, num_keep=5)
    p = _draw(base, [[16, 24]], seed=3)
    assert tuple(_draw(alias, [[16, 24]], seed=3)["patch_idx"].shape) == (1, 5)
    np.testing.assert_array_equal(_draw(alias, [[16, 24]], seed=3)["patch_idx"], p["patch_idx"])
    got = base.apply(x, p, 0)
    np.testing.assert_array_equal(got.numpy(), _gather_nd(x.numpy(), (4, 4), p["patch_idx"][0]))
    assert torch.equal(alias.apply(x, p, 0), got)
    assert tuple(PatchMask2D(4, num_keep=5, flatten=False).apply(x, p, 0).shape) == (5, 2, 4, 4)


def test_video_tubelets():
    clip = torch.arange(4 * 3 * 8 * 8, dtype=torch.float32).view(4, 3, 8, 8)
    for cls in (PatchMask, PatchMask2D):
        op = cls(4, num_keep=6, tubelet_size=2)
        p = _draw(op, [[8, 8]], seed=5)
        out = op.apply(clip, p, 0)
        assert tuple(out.shape) == (6, 3 * 2 * 4 * 4)
        idx = p["patch_idx"][0]
        gt, gh, gw = 2, 2, 2
        t0, rem = divmod(int(idx[0]), gh * gw)
        r, c = divmod(rem, gw)
        want = clip[t0 * 2 : t0 * 2 + 2, :, r * 4 : r * 4 + 4, c * 4 : c * 4 + 4].permute(1, 0, 2, 3).reshape(-1)
        assert torch.equal(out[0], want) and gt * gh * gw == 8


def test_3d_volumes_single_and_batched_apply_agree_with_numpy():
    vol = np.arange(2 * 8 * 12 * 16, dtype=np.float32).reshape(2, 8, 12, 16)
    op = PatchMask3D((4, 4, 8), num_keep=7)
    shapes = np.tile([8, 12, 16], (3, 1))
    p = _draw(op, shapes, seed=2)
    assert p["patch_idx"].shape == (3, 7)
    assert (np.diff(p["patch_idx"], axis=1) > 0).all()
    xs = torch.stack([torch.from_numpy(vol + 1000 * i) for i in range(3)])
    batched = op.apply_batch_tensor(xs, p)
    assert tuple(batched.shape) == (3, 7, 2 * 4 * 4 * 8)
    for i in range(3):
        want = _gather_nd(vol + 1000 * i, (4, 4, 8), p["patch_idx"][i])
        np.testing.assert_array_equal(op.apply(xs[i], p, i).numpy(), want)
        np.testing.assert_array_equal(batched[i].numpy(), want)
    unflat = PatchMask3D((4, 4, 8), num_keep=7, flatten=False)
    assert tuple(unflat.apply_batch_tensor(xs, p).shape) == (3, 7, 2, 4, 4, 8)
    np.testing.assert_array_equal(unflat.apply_batch_tensor(xs, p).flatten(2).numpy(), batched.numpy())


def test_3d_patches_must_tile_the_volume():
    with pytest.raises(ValueError, match="divisible by patch_size"):
        _draw(PatchMask3D(8), [[16, 16, 20]])
    with pytest.raises(ValueError, match="3 spatial axes"):
        _draw(PatchMask3D(8), [[16, 16]])
    with pytest.raises(ValueError, match="exceeds total patches"):
        _draw(PatchMask3D(8, num_keep=9), [[8, 8, 8]])


def test_mask_target_writes_the_kept_indices_for_every_dimension():
    for op, shape in (
        (PatchMask1D(8, num_keep=2), [[32]]),
        (PatchMask2D(4, num_keep=2), [[8, 8]]),
        (PatchMask3D(4, num_keep=2), [[8, 8, 8]]),
    ):
        op = dataclasses.replace(op, mask_target="idx")
        p = _draw(op, shape)
        assert op.extra_targets == ("idx",)
        got = op.extra_outputs_batch(p, torch.zeros(1, 4))[0]
        assert got.dtype == torch.int64 and got.tolist() == p["patch_idx"].tolist()


# -- block masking (I-JEPA style contiguous masks) --------------------------------------------------------------------


def test_block_masking_keeps_whole_aligned_blocks_in_every_dimension():
    cases = (
        (PatchMask1D(4, num_keep=6, block_size=3), [[48]], (3,)),
        (PatchMask2D(4, keep_ratio=0.25, block_size=2), [[16, 24]], (2, 2)),
        (PatchMask3D(4, keep_ratio=0.25, block_size=(1, 2, 2)), [[8, 16, 16]], (1, 2, 2)),
        (PatchMask3D(4, num_keep=16, block_size=2), [[16, 16, 16]], (2, 2, 2)),
    )
    for op, shape, block in cases:
        p = _draw(op, shape, seed=11)
        idx = p["patch_idx"][0]
        grid = np.asarray(shape[0]) // np.asarray(op._patch_shape())
        assert len(idx) % int(np.prod(block)) == 0 and idx.tolist() == sorted(set(idx.tolist()))
        coords = np.stack(np.unravel_index(idx, tuple(grid)), 1)
        blocks = {}
        for c in coords:
            blocks.setdefault(tuple(c // block), set()).add(tuple(c % block))
        assert all(len(v) == int(np.prod(block)) for v in blocks.values()), "every kept block is complete"
        assert len(blocks) == len(idx) // int(np.prod(block))


def test_block_masking_validates_the_grid_and_counts():
    with pytest.raises(ValueError, match="not divisible by block_size"):
        _draw(PatchMask3D(4, block_size=3), [[16, 16, 16]])
    with pytest.raises(ValueError, match="block_size is not supported together with tubelet_size"):
        PatchMask2D(4, tubelet_size=2, block_size=2)


def test_block_one_is_plain_random_masking():
    a = _draw(PatchMask3D(4, num_keep=9), [[8, 12, 8]], seed=4)["patch_idx"]
    b = _draw(PatchMask3D(4, num_keep=9, block_size=1), [[8, 12, 8]], seed=4)["patch_idx"]
    np.testing.assert_array_equal(a, b)


# -- regions: the footprint every codec reads --------------------------------------------------------------------------


def test_regions_are_the_kept_patch_boxes_in_every_dimension():
    for op, shape in (
        (PatchMask1D(8, num_keep=3), [[40]]),
        (PatchMask2D(4, num_keep=3), [[12, 16]]),
        (PatchMask3D(4, num_keep=3), [[8, 12, 16]]),
    ):
        shapes = np.asarray(shape * 2, np.int64)
        p = _draw(op, shapes)
        r = op.regions(p, Regions.full(shapes), shapes)
        patch = np.asarray(op._patch_shape())
        assert r.kind == "sparse_patches" and r.ndim == op.ndim and r.num_boxes == 6
        assert (r.counts() == 3).all()
        assert ((r.boxes[:, op.ndim :] - r.boxes[:, : op.ndim]) == patch).all()
        grid = shapes[0] // patch
        lo = np.stack(np.unravel_index(p["patch_idx"][0], tuple(grid)), 1) * patch
        np.testing.assert_array_equal(r.of(0)[:, : op.ndim], lo)


def test_3d_regions_flow_back_through_flip_and_crop():
    crop = T.RandomCrop((8, 8, 8), source="v")
    flip = T.Flip(p=1.0, axis=-1, source="v")
    pm = T.PatchMask3D(4, num_keep=2, source="v")
    tf = T.Compose(crop, flip, pm)
    shapes = np.asarray([[20, 20, 20]] * 2, np.int64)
    params = draw_params(np.random.default_rng(3), tf.draw, shapes)
    params[0]["_in"] = shapes
    r = tf.regions(params, shapes=shapes)
    start = params[0]["start"]
    assert r.kind == "sparse_patches" and r.num_boxes == 4
    for i in range(2):
        kept = pm.regions(params[2], Regions.full(np.full((2, 3), 8)), np.full((2, 3), 8)).of(i)
        mirrored = kept.copy()
        mirrored[:, 2], mirrored[:, 5] = 8 - kept[:, 5], 8 - kept[:, 2]
        np.testing.assert_array_equal(r.of(i), mirrored + np.tile(start[i], 2))


# -- deterministic draws -----------------------------------------------------------------------------------------------


def test_counter_rng_draws_are_independent_of_batch_composition():
    op = PatchMask3D(4, keep_ratio=0.3, block_size=(1, 2, 2))
    shapes = np.tile([8, 16, 16], (4, 1))
    whole = draw_params(SampleRngs(7, 0, np.arange(4)), op.draw, shapes)["patch_idx"]
    tail = draw_params(SampleRngs(7, 0, np.arange(2, 4)), op.draw, shapes[:2])["patch_idx"]
    np.testing.assert_array_equal(whole[2:], tail)
    assert not np.array_equal(whole[0], whole[1])
    again = op.draw(CounterRng(7, 0, np.arange(4)), shapes)["patch_idx"]
    np.testing.assert_array_equal(again, op.draw(CounterRng(7, 0, np.arange(4)), shapes)["patch_idx"])
