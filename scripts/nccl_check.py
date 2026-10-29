"""All-reduce over every GPU of a job, started by torchrun on each node as the training is (jobs/jupiter_probe.sbatch).

Checks that the ranks find each other, that NCCL adds correctly across GPUs and nodes, and how fast: each rank adds
1 GiB of float32, and every rank prints its time per all-reduce and the bus bandwidth (2 (n - 1) / n x bytes / time,
the number NVIDIA's nccl-tests report). Exits with an error if a sum is wrong.
"""

import os
import socket
import time

import torch
import torch.distributed as dist


def main():
    dist.init_process_group("nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    local = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local)
    x = torch.full((256 * 2**20,), float(rank + 1), device="cuda")  # 1 GiB
    dist.all_reduce(x)
    torch.cuda.synchronize()
    correct = bool(torch.all(x == world * (world + 1) / 2))
    repeats = 10
    dist.barrier()
    t = time.time()
    for _ in range(repeats):
        dist.all_reduce(x)
    torch.cuda.synchronize()
    seconds = (time.time() - t) / repeats
    bandwidth = 2 * (world - 1) / world * x.numel() * x.element_size() / seconds / 1e9
    print(
        f"rank {rank} of {world} on {socket.gethostname()}, GPU {local} ({torch.cuda.get_device_name()}): sum "
        f"{'correct' if correct else 'WRONG'}, {seconds * 1e3:.1f} ms per all-reduce of 1 GiB, "
        f"bus bandwidth {bandwidth:.0f} GB/s",
        flush=True,
    )
    if rank == 0:
        print(f"torch {torch.__version__}, NCCL {'.'.join(map(str, torch.cuda.nccl.version()))}", flush=True)
    dist.barrier()
    dist.destroy_process_group()
    if not correct:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
