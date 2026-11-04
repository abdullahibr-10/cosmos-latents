#!/bin/bash
#SBATCH --job-name=cl-planhead
#SBATCH --partition=booster
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=288
#SBATCH --gres=gpu:4
#SBATCH --mem=0
#SBATCH --time=01:30:00
# JUPITER: the post hoc planning readout (loss C of cosmos_latents.planhead) on frozen VAE latents, one node.
# 1. scripts/exp1_encoder.py encodes N_CLIPS (2000) real Bridge training clips (up to 49 frames, 13 latent frames,
#    the clip latent only) into $RESULTS_DIR/bridge/planhead/real, one shard per GPU; clips already there are
#    skipped, so the job can be resubmitted.
# 2. scripts/plan_head.py trains the head on them (the clips of the evaluation folders are left out), and evaluates
#    it, next to the raw latent and the end effector, on the held-out real clips and on the real and the generated
#    clips of the released model ($RESULTS_DIR/exp3) and of every checkpoint in $RESULTS_DIR/bridge/angles (made by
#    jobs/jupiter_angles.sbatch), on one GPU, into $RESULTS_DIR/bridge/planhead/$TAG (results.md, results.json,
#    head.pt). EXTRA passes settings to plan_head.py (--actions world, --lambda-dist 0, --dim, --epochs).
#   bash jobs/submit.sh --reservation=develbooster --time=00:30:00 jobs/jupiter_planhead.sbatch N_CLIPS=40 TAG=smoke "EXTRA=--epochs 3"
#   bash jobs/submit.sh jobs/jupiter_planhead.sbatch
#   bash jobs/submit.sh jobs/jupiter_planhead.sbatch TAG=world "EXTRA=--actions world"
set -euo pipefail
unset SLURM_EXPORT_ENV
export CL_SYSTEM=jupiter  # also where the node names give no hint
for kv in "$@"; do export "$kv"; done
n="${N_CLIPS:-2000}"  # before activate.sh: config.sh gives N_CLIPS the default of the Exp 1 to 3 jobs, 100
echo "$SLURM_JOB_NAME $SLURM_JOB_ID on $(hostname)"
source "$SLURM_SUBMIT_DIR/setup/activate.sh"
[ "$CL_SYSTEM" = jupiter ] || { echo "this job is for JUPITER" >&2; exit 1; }
refresh_dates
start_monitor
trap stop_monitor EXIT
base="$RESULTS_DIR/bridge/planhead"
real="$base/real"
tag="${TAG:-vae}"
gpus="${SLURM_GPUS_ON_NODE:-$(nvidia-smi -L | wc -l)}"
logs="$LOG_DIR/$SLURM_JOB_NAME-$SLURM_JOB_ID"
mkdir -p "$logs" "$base"

# The CPUs of this job next to GPU $1 (NVML, as NVIDIA's training binds its processes), or nothing if unknown.
cpus_near() {
  python - "$1" <<'EOF' 2>/dev/null || true
import os, sys

import pynvml

pynvml.nvmlInit()
words = pynvml.nvmlDeviceGetCpuAffinity(pynvml.nvmlDeviceGetHandleByIndex(int(sys.argv[1])), (os.cpu_count() + 63) // 64)
cpus = {64 * i + b for i, w in enumerate(words) for b in range(64) if w >> b & 1} & os.sched_getaffinity(0)
print(",".join(map(str, sorted(cpus))))
EOF
}

# Runs "$@" on GPU $1, next to its CPUs.
on_gpu() {
  local g="$1" cpus
  shift
  cpus="$(cpus_near "$g")"
  if [ -n "$cpus" ]; then
    CUDA_VISIBLE_DEVICES="$g" taskset -c "$cpus" "$@"
  else
    CUDA_VISIBLE_DEVICES="$g" "$@"
  fi
}

# 1. The real clips, one shard per GPU.
echo "$(date +%T) encoding $n clips into $real on $gpus GPUs, logs in $logs"
pids=()
for ((g = 0; g < gpus; g++)); do
  on_gpu "$g" python "$PROJECT_DIR/scripts/exp1_encoder.py" --model robot/action-cond --out "$real" --n "$n" \
    --no-frames --shard "$g/$gpus" >"$logs/encode-$g.log" 2>&1 &
  pids+=($!)
done
failed=0
for ((g = 0; g < gpus; g++)); do
  if ! wait "${pids[$g]}"; then
    echo "shard $g FAILED, end of $logs/encode-$g.log:"
    tail -15 "$logs/encode-$g.log"
    failed=1
  fi
done
[ "$failed" = 0 ] || exit 1
echo "$(date +%T) $(ls "$real"/*.npz | wc -l) clips in $real"

# 2. The readout, evaluated on the released model's Exp 3 outputs and on every checkpoint's angles run.
evals=()
if [ -d "$RESULTS_DIR/exp3" ]; then evals+=("released=$RESULTS_DIR/exp3"); fi
for d in "$RESULTS_DIR"/bridge/angles/*/; do
  [ -d "$d" ] && [ -n "$(ls "$d"*.npz 2>/dev/null)" ] && evals+=("$(basename "$d")=${d%/}")
done
echo "$(date +%T) training the readout ($tag), ${#evals[@]} evaluation folder(s)"
on_gpu 0 python "$PROJECT_DIR/scripts/plan_head.py" --train "$real" --eval "${evals[@]}" --out "$base/$tag" ${EXTRA:-} \
  2>&1 | tee "$logs/plan_head-$tag.log"
echo "planhead done: $base/$tag/results.md"
