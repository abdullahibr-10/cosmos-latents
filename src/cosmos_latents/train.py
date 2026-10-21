"""NVIDIA's training script, for Slurm jobs that hold only some of a node's CPUs.

NVIDIA's distributed setup (cosmos_predict2/_src/imaginaire/utils/distributed.py) binds each process to the CPUs next
to its GPU with os.sched_setaffinity. When the job holds none of these CPUs, the call fails with "OSError: [Errno 22]
Invalid argument". Here the binding keeps the CPUs of the job that are next to the GPU, or all CPUs of the job when
there are none, and then NVIDIA's training runs unchanged (the main function that scripts/train.py of NVIDIA's
repository calls). jobs/bridge_train.sbatch starts it from NVIDIA's repository:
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


def main():
    os.sched_setaffinity = set_affinity_within_job
    from cosmos_oss.scripts.train import main as train

    train()


if __name__ == "__main__":
    main()
