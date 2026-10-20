#!/bin/bash -l
#SBATCH --job-name=cl-wall_stages
#SBATCH --partition=sgpu_short
#SBATCH --gpus=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=03:00:00
# The Wall trajectories (3 drawn, 4 from the dataset) through DINOv2 and the three Cosmos stages, then the figures in
# $RESULTS_DIR/wall/stages (about an hour). Outputs that exist are kept, so the job can be resubmitted.
#   bash jobs/submit.sh jobs/wall_stages.sbatch
set -euo pipefail
unset SLURM_EXPORT_ENV
for kv in "$@"; do export "$kv"; done
echo "$SLURM_JOB_NAME $SLURM_JOB_ID on $(hostname)"
source "$SLURM_SUBMIT_DIR/setup/activate.sh"
trap 'stop_monitor; rm -rf "${LOCAL_STAGE:-/nonexistent}"' EXIT
start_monitor
out="$RESULTS_DIR/wall/stages"
python "$PROJECT_DIR/scripts/wall_pca.py" --stages "$out" --samples-only
for stage in base action; do
  python "$PROJECT_DIR/scripts/pca_paths.py" "$stage" --out "$out" ${EXTRA:-}
done
python "$PROJECT_DIR/scripts/wall_pca.py" --stages "$out" --device cuda
