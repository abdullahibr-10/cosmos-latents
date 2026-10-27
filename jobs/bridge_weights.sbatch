#!/bin/bash -l
#SBATCH --job-name=cl-bridge-weights
#SBATCH --partition=sgpu_devel
#SBATCH --gpus=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=01:00:00
# Bridge baseline: how far training moved the weights from the recipe's start checkpoint, for NVIDIA's released
# robot/action-cond and our training runs (scripts/bridge_weights.py), into $RESULTS_DIR/bridge/baseline/weights.md.
# RUNS: runs of jobs/bridge_train.sbatch, each NAME (step ITER, default 16000) or NAME:STEP, whose checkpoint
# jobs/bridge_eval.sbatch has converted already (model_ema_bf16.pt).
#   bash jobs/submit.sh jobs/bridge_weights.sbatch "RUNS=2b_bridge_accum2:4000 2b_bridge_accum2 2b_bridge_chain"
set -euo pipefail
unset SLURM_EXPORT_ENV
for kv in "$@"; do export "$kv"; done
echo "$SLURM_JOB_NAME $SLURM_JOB_ID on $(hostname)"
source "$SLURM_SUBMIT_DIR/setup/activate.sh"
trap 'stop_monitor; rm -rf "${LOCAL_STAGE:-/nonexistent}"' EXIT
start_monitor
runs="$IMAGINAIRE_OUTPUT_ROOT/cosmos_predict2_action_conditioned/cosmos_predict_v2p5"
models=(released=released)
for entry in ${RUNS:?give RUNS=...}; do
  name="${entry%%:*}"
  step="${ITER:-16000}"
  if [ "$entry" != "$name" ]; then step="${entry#*:}"; fi
  pt="$runs/$name/checkpoints/$(printf iter_%09d "$((10#$step))")/model_ema_bf16.pt"
  [ -f "$pt" ] || { echo "no $pt: evaluate that step first (jobs/bridge_eval.sbatch converts it)" >&2; exit 1; }
  models+=("${name}_$(printf %06d "$((10#$step))")=$pt")
done
python "$PROJECT_DIR/scripts/bridge_weights.py" --out "$RESULTS_DIR/bridge/baseline/weights.md" "${models[@]}"
