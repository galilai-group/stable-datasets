"""storage/resources.py: how many CPUs a job takes of a node."""

import pytest

from stable_datasets.storage import resources


@pytest.mark.parametrize("usable", [1, 2, 3, 8, 64])
@pytest.mark.parametrize("want", [0.1, 0.8, 1.0, 1, 6, 512])
def test_job_cpus_keep_two_free(monkeypatch, usable, want):
    monkeypatch.setattr(resources, "usable_cpus", lambda: usable)
    n = resources.job_cpus(want)
    assert 1 <= n <= max(1, usable - resources.SPARE_CPUS)
    assert n <= max(1, int(want * usable if isinstance(want, float) and want <= 1 else want))
