#!/bin/bash -l
#SBATCH --job-name=cl-exp1_encoder
#SBATCH --partition=sgpu_short
#SBATCH --gpus=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=02:00:00
# Exp 1: VAE encoder output for the real Bridge clips (minutes).
#   bash jobs/submit.sh jobs/exp1_encoder.sbatch [N_CLIPS=100]
set -euo pipefail
unset SLURM_EXPORT_ENV
for kv in "$@"; do export "$kv"; done
echo "$SLURM_JOB_NAME $SLURM_JOB_ID on $(hostname)"
source "$SLURM_SUBMIT_DIR/setup/activate.sh"
trap 'stop_monitor; rm -rf "${LOCAL_STAGE:-/nonexistent}"' EXIT
start_monitor
python "$PROJECT_DIR/scripts/exp1_encoder.py" --out "$RESULTS_DIR/exp1" --n "$N_CLIPS" ${EXTRA:-}
