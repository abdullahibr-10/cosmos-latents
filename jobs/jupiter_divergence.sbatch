#!/bin/bash
#SBATCH --job-name=cl-diverge
#SBATCH --partition=booster
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=288
#SBATCH --gres=gpu:4
#SBATCH --mem=0
#SBATCH --time=01:00:00
# JUPITER: how far our checkpoints are from the released model in the units of the kl term (scripts/model_divergence.py),
# on one GPU, into $RESULTS_DIR/bridge/divergence.md (and .json). MODELS lists them: released, or NAME@ITER of a
# training run whose EMA weights jobs/jupiter_eval.sbatch or jobs/jupiter_angles.sbatch converted already
# (<checkpoint>/model_ema_bf16.pt). The released model is the reference. N_CLIPS clips (default 32, read before
# activate.sh), DRAWS noise levels per clip (4), BLOCK (8).
#   bash jobs/submit.sh jobs/jupiter_divergence.sbatch "MODELS=released 2b_bridge_256_jupiter@20000 2b_bridge_256_alpha02@20000 2b_bridge_256_alpha03@16000 2b_bridge_256_alpha03@20000"
set -euo pipefail
unset SLURM_EXPORT_ENV
export CL_SYSTEM=jupiter  # also where the node names give no hint
for kv in "$@"; do export "$kv"; done
n="${N_CLIPS:-32}"  # before activate.sh: config.sh gives N_CLIPS the default of the Exp 1 to 3 jobs, 100
echo "$SLURM_JOB_NAME $SLURM_JOB_ID on $(hostname)"
source "$SLURM_SUBMIT_DIR/setup/activate.sh"
[ "$CL_SYSTEM" = jupiter ] || { echo "this job is for JUPITER" >&2; exit 1; }
[ -n "${MODELS:-}" ] || { echo 'set MODELS, for example "MODELS=released 2b_bridge_256_jupiter@20000"' >&2; exit 1; }
refresh_dates
start_monitor
trap stop_monitor EXIT
logs="$LOG_DIR/$SLURM_JOB_NAME-$SLURM_JOB_ID"
mkdir -p "$logs" "$RESULTS_DIR/bridge"

specs=()
for m in $MODELS; do
  if [ "$m" = released ]; then
    specs+=("released=released")
  elif [[ "$m" == *@* ]]; then
    name="${m%@*}" iter="${m#*@}"
    [[ "$iter" =~ ^(iter_)?[0-9]+$ ]] || { echo "$m: give the step, NAME@20000" >&2; exit 1; }
    iter="$((10#${iter#iter_}))"
    dir="$IMAGINAIRE_OUTPUT_ROOT/cosmos_predict2_action_conditioned/cosmos_predict_v2p5/$name/checkpoints/$(printf iter_%09d "$iter")"
    [ -f "$dir/model_ema_bf16.pt" ] || { echo "$m: no $dir/model_ema_bf16.pt (jobs/jupiter_eval.sbatch converts it)" >&2; exit 1; }
    specs+=("${name}_$(printf %06d "$iter")=$dir/model_ema_bf16.pt")
  else
    echo "$m: released or NAME@ITER" >&2
    exit 1
  fi
done
echo "models: ${specs[*]}"
export CUDA_VISIBLE_DEVICES=0
python "$PROJECT_DIR/scripts/model_divergence.py" --models "${specs[@]}" --n "$n" --draws "${DRAWS:-4}" \
  --block "${BLOCK:-8}" --out "$RESULTS_DIR/bridge/divergence.md" 2>&1 | tee "$logs/divergence.log"
echo "divergence done"
