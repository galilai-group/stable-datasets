"""``derive``: the storage layout a pipeline wants, as a pure function of the pipeline and the storage profile."""

import pytest

import stable_datasets.transforms as T
from stable_datasets.loading.tuning import StorageProfile, derive, inspect_pipeline, layout_key
from stable_datasets.storage import ResizedImageStorage, TileStorage, VideoStorage, VolumeStorage


def crop3d(n=128, **kw):
    return T.Compose(T.RandomCrop((n, n, n), **kw), T.Normalize(mean=0.0, std=1.0))


def test_random_crop_128_is_chunk_64_on_nvme():
    got = derive(crop3d(128), storage="nvme", shapes=(256, 256, 256))
    assert got.storage == VolumeStorage(chunk=64)
    assert got.layout == "volume-chunks" and got.settings["chunk"] == 64
    assert "chunk" in got.reasons


def test_remote_storage_picks_larger_chunks_never_beyond_the_crop_and_per_axis():
    chunk = {k: derive(crop3d(128), storage=k, shapes=(256, 256, 256)).storage.chunk for k in ("nvme", "nfs", "s3")}
    assert chunk["nvme"] < chunk["nfs"] <= chunk["s3"]
    assert chunk["s3"] > chunk["nvme"]
    assert all(c % 16 == 0 for c in chunk.values())
    for k in ("nvme", "nfs", "s3"):
        assert derive(crop3d(64), storage=k, shapes=(256, 256, 256)).storage.chunk <= 64
        assert derive(crop3d(32), storage=k, shapes=(256, 256, 256)).storage.chunk <= 32
    pipe = T.Compose(T.RandomCrop((32, 128, 128)))
    assert derive(pipe, storage="nvme", shapes=(64, 256, 256)).storage.chunk == (16, 64, 64)


def test_a_custom_profile_is_used_as_given_and_derive_is_deterministic():
    slow = StorageProfile("tape", bandwidth=1e8, latency=0.5)
    got = derive(crop3d(128), storage=slow, shapes=(256, 256, 256))
    assert got.profile is slow and got.storage.chunk >= 128
    again = derive(crop3d(128), storage="s3", shapes=(256, 256, 256))
    same = derive(crop3d(128), storage="s3", shapes=(256, 256, 256))
    assert again.storage == same.storage and again.cache_key == same.cache_key and str(again) == str(same)


def test_facts_come_from_the_backward_regions():
    facts = inspect_pipeline(crop3d(96), "volume", shapes=(192, 192, 192))
    assert facts.modality == "volume" and facts.ndim == 3
    assert facts.region == (96, 96, 96) and facts.crops == ((96, 96, 96),)
    assert facts.arrays == 1
    two = inspect_pipeline(crop3d(96, source=["image", "mask"]), "volume", shapes=(192, 192, 192))
    assert two.arrays == 2


@pytest.mark.parametrize("mpp, level", [(0.25, 0), (0.45, 1), (30.0, 5)])
def test_tile_level_follows_mpp(mpp, level):
    got = derive(T.Compose(T.RandomCrop(224)), storage="nvme", shapes=(20000, 20000), mpp=mpp)
    assert got.layout == "tiles" and got.storage.levels == (level,)
    assert "mpp" in got.reasons["levels"]


def test_tile_level_uses_the_slides_own_base_mpp():
    got = derive(T.Compose(T.RandomCrop(224)), storage="nvme", shapes=(20000, 20000), mpp=1.0, slide_mpp=0.5)
    assert got.storage.levels == (1,)


def test_tile_size_grows_with_the_crop_and_the_storage_distance():
    def tile(crop, storage):
        return derive(T.Compose(T.RandomCrop(crop)), storage=storage, shapes=(20000, 20000), mpp=0.5).storage.tile

    assert tile(224, "nvme") == 256 and tile(224, "nfs") >= 256 and tile(224, "s3") > tile(224, "nvme")
    assert tile(512, "nvme") >= tile(224, "nvme")
    assert tile(512, "s3") <= 2048


@pytest.mark.parametrize("frames, stride, keyint", [(16, 1, 4), (16, 8, 8), (4, 1, 1)])
def test_keyint_follows_the_clip(frames, stride, keyint):
    pipe = T.Compose(T.Resize(112))
    got = derive(pipe, storage="nvme", shapes=(240, 320), frames=frames, stride=stride)
    assert got.layout == "video-store" and got.storage.keyint == keyint and got.storage.codec == "h264"


def test_keyint_is_longer_on_remote_storage_and_capped():
    pipe = T.Compose(T.Resize(112))
    ints = [
        derive(pipe, storage=k, shapes=(240, 320), frames=16, stride=4).storage.keyint for k in ("nvme", "nfs", "s3")
    ]
    assert ints == sorted(ints) and ints[0] < ints[-1] and max(ints) <= 64
    far = derive(pipe, storage="s3", shapes=(240, 320), frames=64, stride=32).storage.keyint
    assert far == 64


def test_short_edge_follows_the_resize_target_and_a_patch_mask_makes_frames_jpegs():
    got = derive(T.Compose(T.Resize(112)), storage="nvme", shapes=(240, 320), frames=16)
    assert got.storage.short_edge == 112
    none = derive(T.Compose(T.RandomCrop(112)), storage="nvme", shapes=(240, 320), frames=16)
    assert none.storage.short_edge is None
    pipe = T.Compose(T.Resize((112, 112)), T.PatchMask(patch_size=16, keep_ratio=0.25))
    got = derive(pipe, storage="nvme", shapes=(240, 320), frames=16)
    assert isinstance(got.storage, VideoStorage) and got.storage.codec == "jpeg"


def test_image_side_follows_the_pipeline_target():
    got = derive(T.Compose(T.RandomResizedCrop(224)), storage="nvme", shapes=(375, 500))
    assert isinstance(got.storage, ResizedImageStorage)
    assert got.storage.max_side == 320 and got.storage.restart_interval == 1
    assert derive(T.Compose(T.Resize((100, 100))), storage="nvme", shapes=(375, 500)).storage.max_side == 112
    assert derive(T.Compose(T.Resize((256, 256))), storage="s3", shapes=(375, 500)).storage.max_side == 256
    # a shorter-edge Resize keeps the aspect ratio: 375x500 at a 100px short edge is 100x133
    assert derive(T.Compose(T.Resize(100)), storage="nvme", shapes=(375, 500)).storage.max_side == 144
    assert derive(T.Compose(T.Resize(256)), storage="s3", shapes=(375, 500)).storage.max_side == 352
    assert derive(T.Compose(T.RandomCrop(64)), storage="nvme", shapes=(375, 500)).storage.max_side is None


def test_multiview_stores_for_its_largest_branch():
    pipe = T.MultiView([T.RandomResizedCrop(224, scale=(0.4, 1.0)), T.RandomResizedCrop(96, scale=(0.05, 0.4))])
    got = derive(pipe, storage="nvme", shapes=(375, 500))
    assert got.storage.max_side >= 224


def test_layout_key_separates_settings_and_layouts():
    keys = {
        layout_key(VolumeStorage(chunk=64)),
        layout_key(VolumeStorage(chunk=128)),
        layout_key(VolumeStorage(chunk=64, compression="lz4")),
        layout_key(TileStorage(tile=256)),
        layout_key(TileStorage(tile=512)),
        layout_key(VideoStorage(keyint=8)),
        layout_key(ResizedImageStorage(max_side=256)),
    }
    assert len(keys) == 7
    assert layout_key(VolumeStorage(chunk=64)) == layout_key(VolumeStorage(chunk=64))
    assert all(len(k) == 12 for k in keys)
