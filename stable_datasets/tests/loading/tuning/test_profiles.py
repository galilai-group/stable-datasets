"""``detect_storage`` (URL schemes, a mocked mount table, overrides) and the default ``StorageProfile`` numbers."""

import pytest

from stable_datasets.loading.plan import COALESCE_GAP
from stable_datasets.loading.tuning import PROFILES, StorageProfile, detect_storage, resolve_profile


MOUNTS = """\
rootfs / ext4 rw,relatime 0 0
/dev/nvme0n1p2 /scratch ext4 rw,noatime 0 0
10.0.0.5:/export/home /home nfs4 rw,relatime 0 0
10.0.0.5:/export/data /mnt/shared nfs rw 0 0
10.1.0.2@o2ib:/scratch /lustre/scratch lustre rw,flock 0 0
gpfs0 /gpfs/proj gpfs rw 0 0
mon1:6789:/ /mnt/ceph ceph rw 0 0
//srv/share /mnt/smb cifs rw 0 0
user@host:/data /mnt/ssh fuse.sshfs rw 0 0
s3fs /mnt/bucket fuse.s3fs rw 0 0
/dev/nvme1n1 /mnt/shared/local-scratch ext4 rw 0 0
tmpfs /dev/shm tmpfs rw 0 0
"""


@pytest.fixture(autouse=True)
def _no_override(monkeypatch):
    monkeypatch.delenv("SDS_STORAGE", raising=False)


@pytest.mark.parametrize(
    "url",
    [
        "s3://bucket/key",
        "s3a://b/k",
        "gs://b/k",
        "gcs://b/k",
        "az://c/b",
        "abfss://c@a/b",
        "http://h/x",
        "https://h/x",
        "hf://d/x",
    ],
)
def test_object_store_urls_are_s3(url):
    assert detect_storage(url) == "s3"


def test_unknown_scheme_is_an_error():
    with pytest.raises(ValueError, match="cannot tell"):
        detect_storage("ftp://host/x")


@pytest.mark.parametrize(
    "path, expected",
    [
        ("/home/me/cache", "nfs"),
        ("/mnt/shared/imagenet", "nfs"),
        ("/lustre/scratch/me", "nfs"),
        ("/gpfs/proj/ds", "nfs"),
        ("/mnt/ceph/ds", "nfs"),
        ("/mnt/smb/ds", "nfs"),
        ("/mnt/ssh/ds", "nfs"),
        ("/mnt/bucket/ds", "s3"),
        ("/scratch/me", "nvme"),
        ("/tmp/x", "nvme"),
        ("/dev/shm/x", "nvme"),
        ("/mnt/shared/local-scratch/x", "nvme"),
        ("file:///lustre/scratch/me", "nfs"),
    ],
)
def test_mount_table_decides_local_paths(path, expected):
    assert detect_storage(path, mounts=MOUNTS) == expected


def test_longest_mount_prefix_wins_and_siblings_do_not_match():
    assert detect_storage("/mnt/shared-other/x", mounts=MOUNTS) == "nvme"
    assert detect_storage("/mnt/shared", mounts=MOUNTS) == "nfs"


def test_missing_mount_table_is_nvme(monkeypatch):
    monkeypatch.setattr("stable_datasets.loading.tuning.profiles.MOUNTS", "/nonexistent/mounts")
    assert detect_storage("/anywhere") == "nvme"


def test_environment_override_applies_to_paths_not_urls(monkeypatch):
    monkeypatch.setenv("SDS_STORAGE", "nfs")
    assert detect_storage("/scratch/me", mounts=MOUNTS) == "nfs"
    assert detect_storage("s3://b/k") == "s3"
    monkeypatch.setenv("SDS_STORAGE", "tape")
    with pytest.raises(ValueError, match="SDS_STORAGE"):
        detect_storage("/scratch/me", mounts=MOUNTS)


def test_resolve_profile_overrides_detection(tmp_path):
    assert resolve_profile("nvme", path="s3://b/k") is PROFILES["nvme"]
    assert resolve_profile("NFS") is PROFILES["nfs"]
    assert resolve_profile("s3", path=tmp_path) is PROFILES["s3"]
    assert resolve_profile("auto", path="gs://b/k") is PROFILES["s3"]
    custom = StorageProfile("mine", bandwidth=1e9, latency=1e-3)
    assert resolve_profile(custom) is custom
    with pytest.raises(ValueError):
        resolve_profile("floppy")
    with pytest.raises(TypeError):
        resolve_profile(3)


def test_auto_without_a_path_looks_at_the_cache_directory(monkeypatch):
    seen = []
    monkeypatch.setattr("stable_datasets.loading.tuning.profiles.detect_storage", lambda p: seen.append(p) or "nfs")
    assert resolve_profile("auto").name == "nfs" and len(seen) == 1


def test_default_profiles_are_ordered_by_distance():
    nvme, nfs, s3 = (PROFILES[k] for k in ("nvme", "nfs", "s3"))
    assert nvme.bandwidth > nfs.bandwidth > s3.bandwidth
    assert nvme.latency < nfs.latency < s3.latency
    assert nvme.unit_scale == 1.0 and 1.0 < nfs.unit_scale < s3.unit_scale
    assert not nvme.network and nfs.network and s3.network
    assert nvme.break_even_bytes < nfs.break_even_bytes < s3.break_even_bytes


def test_profile_seconds_and_replace():
    p = StorageProfile("p", bandwidth=1e9, latency=1e-3, decode_cost=2e-6)
    assert p.seconds(nbytes=1e9, reads=10, work=1e6) == pytest.approx(1.0 + 0.01 + 2.0)
    assert p.replace(latency=0.5).latency == 0.5 and p.latency == 1e-3
    assert "p" in p.describe()
    with pytest.raises(ValueError):
        StorageProfile("bad", bandwidth=0, latency=0)


def test_local_profiles_model_the_planners_default_gap():
    """The simulator plans with the profile's gap: a gap of 0 would model one read per restart segment of a crop."""
    assert StorageProfile("p", bandwidth=1e9, latency=0).coalesce_gap == COALESCE_GAP
    assert PROFILES["nvme"].coalesce_gap == COALESCE_GAP
    assert "coalesce gap 16 B" in PROFILES["nvme"].describe()
    assert "coalesce gap 1024 KiB" in PROFILES["s3"].describe()
