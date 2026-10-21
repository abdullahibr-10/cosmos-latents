import os

from cosmos_latents import train


def test_affinity_stays_within_the_job(monkeypatch):
    calls = []
    monkeypatch.setattr(os, "sched_getaffinity", lambda pid: {0, 1, 2, 3})
    monkeypatch.setattr(train, "_set_affinity", lambda pid, cpus: calls.append(set(cpus)))
    train.set_affinity_within_job(0, [2, 3, 8, 9])  # partly in the job: keep that part
    train.set_affinity_within_job(0, [8, 9])  # outside the job, the case that fails in NVIDIA's call
    assert calls == [{2, 3}, {0, 1, 2, 3}]
