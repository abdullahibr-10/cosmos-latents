"""NVIDIA's training script, for Slurm jobs that hold only some of a node's CPUs and may resume a run.

NVIDIA's distributed setup (cosmos_predict2/_src/imaginaire/utils/distributed.py) binds each process to the CPUs next
to its GPU with os.sched_setaffinity. When the job holds none of these CPUs, the call fails with "OSError: [Errno 22]
Invalid argument". Here the binding keeps the CPUs of the job that are next to the GPU, or all CPUs of the job when
there are none.

NVIDIA's trainer (cosmos_predict2/_src/imaginaire/trainer.py) restarts its data iterator when it resumes from a
checkpoint, and the DistributedSampler of the Bridge recipe (seed 0, never given another epoch) yields the same order
every time, so a resumed run would train on the first clips of that order again. With CL_RESUME_BATCHES and
CL_BATCH_SIZE set (jobs/bridge_train.sbatch sets them when it resumes), the first pass over the training data starts
where an uninterrupted run would be, so a run split over several jobs sees the clips of an uninterrupted run.

Before the training starts, cosmos_latents.straighten is imported, which registers our experiments (the Bridge recipe
with the curvature loss, `experiment=ac_bridge_2b_straighten`) with Hydra's ConfigStore next to NVIDIA's. They exist
only through this module, so `--dryrun` goes through it as well.

Everything else is NVIDIA's training, unchanged (the main function that scripts/train.py of NVIDIA's repository
calls). jobs/bridge_train.sbatch starts it from NVIDIA's repository:
    python -m torch.distributed.run --standalone --nproc_per_node=4 -m cosmos_latents.train --config=... -- ...
"""

import os

_set_affinity = os.sched_setaffinity


def set_affinity_within_job(pid, cpus):
    """os.sched_setaffinity, limited to the CPUs that the process may use (the CPUs of the Slurm job)."""
    allowed = os.sched_getaffinity(pid)
    chosen = set(cpus) & allowed
    if not chosen:
        rank = os.environ.get("RANK", "?")
        print(f"rank {rank}: no CPU next to its GPU belongs to the job, so it uses all {len(allowed)} CPUs of the job")
    _set_affinity(pid, chosen or allowed)


def continue_data_order(batches, batch_size):
    """Make the first pass of the training sampler start after `batches` batches of `batch_size` clips per GPU.

    An uninterrupted run that has used `batches` batches is at batch `batches` modulo the batches of one pass (the
    loader drops the last, incomplete batch of a pass), in the same order, so the first pass here starts there. Later
    passes are unchanged. Only the sampler of the training data (dataset.mode "train") is changed.
    """
    from torch.utils.data import DistributedSampler

    original = DistributedSampler.__iter__
    left = {"batches": batches}

    def resumed_iter(self):
        indices = list(original(self))
        if left["batches"] and getattr(self.dataset, "mode", None) == "train":
            per_pass = len(indices) // batch_size
            start = left["batches"] % per_pass * batch_size if per_pass else 0
            left["batches"] = 0
            rank = os.environ.get("RANK", "?")
            print(f"rank {rank}: the training data continues at clip {start} of {len(indices)} of this GPU's order")
            indices = indices[start:]
        return iter(indices)

    DistributedSampler.__iter__ = resumed_iter
    return original


def main():
    os.sched_setaffinity = set_affinity_within_job
    batches = int(os.environ.get("CL_RESUME_BATCHES", "0"))
    if batches:
        continue_data_order(batches, int(os.environ["CL_BATCH_SIZE"]))
    from cosmos_oss.scripts.train import main as train

    import cosmos_latents.straighten  # noqa: F401  registers our experiments before the config is composed

    train()


if __name__ == "__main__":
    main()
