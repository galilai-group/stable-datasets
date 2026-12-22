"""storage/resources.py: how many CPUs a job takes of a node."""

import pytest

from stable_datasets.storage import resources


@pytest.mark.parametrize(("usable", "want"), [(1, 0.1), (2, 1.0), (3, 6), (8, 0.8), (64, 512), (64, 1)])
def test_job_cpus_keep_two_free(monkeypatch, usable, want):
    monkeypatch.setattr(resources, "usable_cpus", lambda: usable)
    n = resources.job_cpus(want)
    assert 1 <= n <= max(1, usable - resources.SPARE_CPUS)
    assert n <= max(1, int(want * usable if isinstance(want, float) and want <= 1 else want))
