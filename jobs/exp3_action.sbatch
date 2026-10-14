#!/bin/bash -l
#SBATCH --job-name=cl-exp3_action
#SBATCH --partition=sgpu_short
#SBATCH --gpus=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=08:00:00
# Exp 3: action-conditioned denoiser output.
#   bash jobs/submit.sh jobs/exp3_action.sbatch [N_CLIPS=100]
set -euo pipefail
unset SLURM_EXPORT_ENV
for kv in "$@"; do export "$kv"; done
echo "$SLURM_JOB_NAME $SLURM_JOB_ID on $(hostname)"
source "$SLURM_SUBMIT_DIR/setup/activate.sh"
trap 'stop_monitor; rm -rf "${LOCAL_STAGE:-/nonexistent}"' EXIT
start_monitor
python "$PROJECT_DIR/scripts/exp_denoiser.py" --model robot/action-cond --out "$RESULTS_DIR/exp3" \
  --n "$N_CLIPS" --num-steps "$NUM_STEPS" ${EXTRA:-}
