#!/bin/bash -l
#SBATCH --job-name=cl-bridge-eval
#SBATCH --partition=sgpu_short
#SBATCH --gpus=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=08:00:00
# Bridge baseline: one checkpoint rolled over N fixed test episodes (scripts/bridge_eval.py), then scored
# (scripts/bridge_metrics.py), into $RESULTS_DIR/bridge/baseline/$RUN. NVIDIA's robot/action-cond by default.
# Fetch the SDXL VAE and the I3D network once before, on a login node:
#   source setup/activate.sh && python $PROJECT_DIR/scripts/bridge_metrics.py --download
#   bash jobs/submit.sh jobs/bridge_eval.sbatch RUN=dryrun N=5                    # check on 5 episodes
#   bash jobs/submit.sh jobs/bridge_eval.sbatch "SEEDS=0 1 2"                      # released, 100 episodes
#   bash jobs/submit.sh jobs/bridge_eval.sbatch RUN=ours_016000 CHECKPOINT=/path/to/model_ema_bf16.pt "SEEDS=0 1 2"
set -euo pipefail
unset SLURM_EXPORT_ENV
for kv in "$@"; do export "$kv"; done
echo "$SLURM_JOB_NAME $SLURM_JOB_ID on $(hostname)"
source "$SLURM_SUBMIT_DIR/setup/activate.sh"
trap 'stop_monitor; rm -rf "${LOCAL_STAGE:-/nonexistent}"' EXIT
start_monitor
base="$RESULTS_DIR/bridge/baseline"
n="${N:-100}"
for seed in ${SEEDS:-0}; do
  python "$PROJECT_DIR/scripts/bridge_eval.py" --out "$base/${RUN:-released}" --checkpoint "${CHECKPOINT:-released}" \
    --episodes "$base/test_episodes_$n.csv" --n "$n" --seed "$seed" ${EXTRA:-}
done
python "$PROJECT_DIR/scripts/bridge_metrics.py" "$base/${RUN:-released}"
