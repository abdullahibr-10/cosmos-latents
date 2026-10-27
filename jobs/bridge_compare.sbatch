#!/bin/bash -l
#SBATCH --job-name=cl-bridge-compare
#SBATCH --partition=sgpu_devel
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:30:00
# Compares evaluated runs with NVIDIA's released model again (scripts/bridge_metrics.py --compare), without new
# rollouts or scores, for example after a change to the comparison. RUNS: folders in $RESULTS_DIR/bridge/baseline.
# REF: the run to compare with (default released; released_train for runs on training episodes).
#   bash jobs/submit.sh jobs/bridge_compare.sbatch "RUNS=2b_bridge_chain_004000 2b_bridge_chain_008000"
set -euo pipefail
unset SLURM_EXPORT_ENV
for kv in "$@"; do export "$kv"; done
echo "$SLURM_JOB_NAME $SLURM_JOB_ID on $(hostname)"
source "$SLURM_SUBMIT_DIR/setup/activate.sh"
trap 'stop_monitor; rm -rf "${LOCAL_STAGE:-/nonexistent}"' EXIT
base="$RESULTS_DIR/bridge/baseline"
for run in ${RUNS:?give RUNS=...}; do
  python "$PROJECT_DIR/scripts/bridge_metrics.py" --compare "$base/${REF:-released}" "$base/$run"
done
