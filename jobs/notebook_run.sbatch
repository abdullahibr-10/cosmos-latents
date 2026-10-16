#!/bin/bash -l
#SBATCH --job-name=cl-notebook-run
#SBATCH --partition=sgpu_short
#SBATCH --gpus=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=03:00:00
# Runs notebooks/pipeline.ipynb from top to bottom without a browser and saves it with all outputs to
# $RESULTS_DIR/notebook/pipeline.ipynb. Needs no open connection.
#   bash jobs/submit.sh jobs/notebook_run.sbatch [VIDEOS_PER_DATASET=1]
set -euo pipefail
unset SLURM_EXPORT_ENV
for kv in "$@"; do export "$kv"; done
echo "$SLURM_JOB_NAME $SLURM_JOB_ID on $(hostname)"
source "$SLURM_SUBMIT_DIR/setup/activate.sh"
trap 'stop_monitor; rm -rf "${LOCAL_STAGE:-/nonexistent}"' EXIT
start_monitor
mkdir -p "$RESULTS_DIR/notebook"
jupyter nbconvert --to notebook --execute "$PROJECT_DIR/notebooks/pipeline.ipynb" \
  --ExecutePreprocessor.timeout=-1 --output-dir "$RESULTS_DIR/notebook" --output pipeline.ipynb
echo "notebook with outputs: $RESULTS_DIR/notebook/pipeline.ipynb"
