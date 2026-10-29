#!/bin/bash
#SBATCH --job-name=cl-probe
#SBATCH --partition=booster
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=288
#SBATCH --gres=gpu:4
#SBATCH --mem=0
#SBATCH --time=00:20:00
# JUPITER: checks of everything the training and evaluation jobs rely on, before the first of them; a few minutes on
# two test nodes:
#   bash jobs/submit.sh --reservation=develbooster jobs/jupiter_probe.sbatch
# 1. The batch step: the modules, the GPUs and CPUs it sees, each GPU used alone (the evaluation runs one process per
#    GPU), the environment (versions, a bfloat16 matmul, torch.compile), Bridge, and NVIDIA's checkpoints found offline.
# 2. One srun task per node, as the training starts them: what it sees once CUDA_VISIBLE_DEVICES lists all GPUs.
# 3. torchrun on every node, as the training starts it, and an all-reduce over all GPUs (scripts/nccl_check.py).
# The log ends with "probe passed" when every check passed.
set -euo pipefail
unset SLURM_EXPORT_ENV
export CL_SYSTEM=jupiter  # also where the node names give no hint
echo "$SLURM_JOB_NAME $SLURM_JOB_ID: $SLURM_NNODES node(s) $SLURM_JOB_NODELIST"
source "$SLURM_SUBMIT_DIR/setup/activate.sh"
[ "$CL_SYSTEM" = jupiter ] || { echo "this job is for JUPITER" >&2; exit 1; }
gpus="${SLURM_GPUS_ON_NODE:-$(nvidia-smi -L | wc -l)}"
sees='echo "$(hostname) $0: CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}, SLURM_GPUS_ON_NODE=${SLURM_GPUS_ON_NODE:-unset},"\
  "$(nvidia-smi -L | wc -l) GPUs listed, CPUs $(taskset -cp $$ | sed "s/.*: //") ($(nproc)),"\
  "torch sees $(python -c "import torch; print(torch.cuda.device_count())") GPUs"'

echo "== 1. batch step"
echo "modules: $CL_MODULES_LOADED"
bash -c "$sees" "batch step"
nvidia-smi topo -m || true
df -h /tmp /dev/shm | sed 's/^/  /'
for ((g = 0; g < gpus; g++)); do
  CUDA_VISIBLE_DEVICES=$g python -c "import torch; torch.ones(1).cuda(); print('GPU $g alone:', torch.cuda.get_device_properties(0))"
done
python - <<'EOF'
import sys
import decord, flash_attn, natten, torch, transformer_engine

print("python", sys.version.split()[0], "torch", torch.__version__, "CUDA", torch.version.cuda,
      "cuDNN", torch.backends.cudnn.version(), "NCCL", ".".join(map(str, torch.cuda.nccl.version())))
print("transformer_engine", transformer_engine.__version__, "flash_attn", flash_attn.__version__,
      "natten", natten.__version__, "decord", decord.__version__)
x = torch.randn(4096, 4096, device="cuda", dtype=torch.bfloat16)
assert torch.isfinite(x @ x).all()
f = torch.compile(lambda a: torch.sin(a) * 2)
assert torch.allclose(f(x.float()), torch.sin(x.float()) * 2)
print("bfloat16 matmul and torch.compile: ok")
import ctypes

ctypes.CDLL("libcudart.so")  # NVIDIA's distributed setup opens it by this name
print("libcudart.so: found")
EOF
echo "Bridge: $(ls "$DATA_DIR/bridge/annotation/train" | wc -l) training episodes in $(readlink -f "$DATA_DIR/bridge")"
python - <<'EOF'
from cosmos_oss.checkpoints_predict2 import register_checkpoints
import cosmos_predict2._src.imaginaire.utils.checkpoint_db as db

register_checkpoints()
for uuid in ["308eb96c-c4c0-4a06-9cc1-103a43beff28", "38c6c645-7d41-4560-8eeb-6f4ddc0e6574",
             "685afcaa-4de2-42fe-b7b9-69f7a2dee4d8", "7219c6c7-f878-4137-bbdb-76842ea85e70"]:
    c = db._CHECKPOINTS[uuid]
    print("offline:", c.full_name, "->", c.hf.download(), flush=True)
EOF
if timeout 10 curl -sS -o /dev/null https://huggingface.co 2>/dev/null; then echo "internet: yes"; else echo "internet: no"; fi

echo "== 2. one srun task per node, CUDA_VISIBLE_DEVICES listing all GPUs"
export CUDA_VISIBLE_DEVICES="$(seq -s, 0 $((gpus - 1)))"
srun --nodes="$SLURM_NNODES" --ntasks-per-node=1 --cpus-per-task="$SLURM_CPUS_PER_TASK" --kill-on-bad-exit=1 \
  bash -c 'source "$SLURM_SUBMIT_DIR/setup/activate.sh" && bash -c "$1" "srun task $SLURM_PROCID"' task "$sees"

echo "== 3. torchrun on every node, all-reduce over $((SLURM_NNODES * gpus)) GPUs"
MASTER_ADDR="$(scontrol show hostnames "$SLURM_JOB_NODELIST" | sed -n 1p)"
export MASTER_ADDR MASTER_PORT="$((20000 + SLURM_JOB_ID % 10000))" NCCL_IB_TIMEOUT="${NCCL_IB_TIMEOUT:-20}"
srun --nodes="$SLURM_NNODES" --ntasks-per-node=1 --cpus-per-task="$SLURM_CPUS_PER_TASK" --kill-on-bad-exit=1 \
  bash -c 'source "$SLURM_SUBMIT_DIR/setup/activate.sh" && python -m torch.distributed.run --nnodes="$SLURM_NNODES" \
    --nproc_per_node="$1" --rdzv_backend=c10d --rdzv_endpoint="$MASTER_ADDR:$MASTER_PORT" --rdzv_id="$SLURM_JOB_ID" \
    "$PROJECT_DIR/scripts/nccl_check.py"' task "$gpus"
echo "probe passed"
