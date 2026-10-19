#!/bin/bash -l
#SBATCH --job-name=cl-pca_paths
#SBATCH --partition=sgpu_short
#SBATCH --gpus=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=03:00:00
# Latent paths for the PCA comparison: 3 Bridge clips and 3 PointMaze episodes (about 75 min).
#   bash jobs/submit.sh jobs/pca_paths.sbatch
set -euo pipefail
unset SLURM_EXPORT_ENV
for kv in "$@"; do export "$kv"; done
echo "$SLURM_JOB_NAME $SLURM_JOB_ID on $(hostname)"
source "$SLURM_SUBMIT_DIR/setup/activate.sh"
trap 'stop_monitor; rm -rf "${LOCAL_STAGE:-/nonexistent}"' EXIT
start_monitor
for stage in select base action; do
  python "$PROJECT_DIR/scripts/pca_paths.py" "$stage" --out "$RESULTS_DIR/pca" ${EXTRA:-}
done
