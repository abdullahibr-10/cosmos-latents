import os

from cosmos_latents import train


def test_affinity_stays_within_the_job(monkeypatch):
    calls = []
    monkeypatch.setattr(os, "sched_getaffinity", lambda pid: {0, 1, 2, 3})
    monkeypatch.setattr(train, "_set_affinity", lambda pid, cpus: calls.append(set(cpus)))
    train.set_affinity_within_job(0, [2, 3, 8, 9])  # partly in the job: keep that part
    train.set_affinity_within_job(0, [8, 9])  # outside the job, the case that fails in NVIDIA's call
    assert calls == [{2, 3}, {0, 1, 2, 3}]


class Clips(list):
    mode = "train"


def test_resumed_data_order_matches_an_uninterrupted_run():
    from torch.utils.data import BatchSampler, DistributedSampler

    data, batch = Clips(range(50)), 4  # 25 clips per GPU: 6 batches per pass, 1 clip dropped
    sampler = DistributedSampler(data, num_replicas=2, rank=1, shuffle=True, seed=0)
    passes = [list(BatchSampler(sampler, batch, drop_last=True)) for _ in range(3)]
    uninterrupted = [b for p in passes for b in p]
    assert passes[0] == passes[1]  # never reshuffled: every pass, and every restart, has the same order
    for done in (0, 4, 6, 9):  # in the first pass, at its end, in the second pass
        original = train.continue_data_order(done, batch)
        try:
            resumed = [b for _ in range(2) for b in BatchSampler(sampler, batch, drop_last=True)]
        finally:
            DistributedSampler.__iter__ = original
        assert resumed == uninterrupted[done : done + len(resumed)], done
