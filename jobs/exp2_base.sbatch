#!/bin/bash -l
#SBATCH --job-name=cl-exp2_base
#SBATCH --partition=sgpu_short
#SBATCH --gpus=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=08:00:00
# Exp 2: base denoiser output, ~5 min per clip at 704x1280. Split over jobs with --shard.
#   for k in 0 1 2 3; do bash jobs/submit.sh jobs/exp2_base.sbatch "EXTRA=--shard $k/4"; done
set -euo pipefail
unset SLURM_EXPORT_ENV
for kv in "$@"; do export "$kv"; done
echo "$SLURM_JOB_NAME $SLURM_JOB_ID on $(hostname)"
source "$SLURM_SUBMIT_DIR/setup/activate.sh"
trap 'stop_monitor; rm -rf "${LOCAL_STAGE:-/nonexistent}"' EXIT
start_monitor
python "$PROJECT_DIR/scripts/exp_denoiser.py" --model 2B/post-trained --out "$RESULTS_DIR/exp2" \
  --n "$N_CLIPS" --num-steps "$NUM_STEPS" ${EXTRA:-}
