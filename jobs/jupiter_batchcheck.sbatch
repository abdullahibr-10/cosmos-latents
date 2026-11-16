#!/bin/bash
#SBATCH --job-name=cl-batchcheck
#SBATCH --partition=booster
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=288
#SBATCH --gres=gpu:4
#SBATCH --mem=0
#SBATCH --time=00:30:00
# JUPITER: the checks of the batched imagination (scripts/plan_batch_check.py) on one GPU, minutes: the batched
# sampler against NVIDIA's on one clip (the same latents, the readout costs), the seconds per sequence at every
# batch size and sampling-step count, and the PSNR under the real actions at fewer steps. Into
# $RESULTS_DIR/bridge/plan_batch_check.md. HEAD (default $RESULTS_DIR/bridge/planhead/vae), STEPS ("35 10"),
# BATCHES ("8 16"), CHECKPOINT (a model_ema_bf16.pt instead of the released model).
#   bash jobs/submit.sh --reservation=develbooster jobs/jupiter_batchcheck.sbatch
set -euo pipefail
unset SLURM_EXPORT_ENV
export CL_SYSTEM=jupiter  # also where the node names give no hint
for kv in "$@"; do export "$kv"; done
echo "$SLURM_JOB_NAME $SLURM_JOB_ID on $(hostname)"
source "$SLURM_SUBMIT_DIR/setup/activate.sh"
[ "$CL_SYSTEM" = jupiter ] || { echo "this job is for JUPITER" >&2; exit 1; }
refresh_dates
start_monitor
trap stop_monitor EXIT
head="${HEAD:-$RESULTS_DIR/bridge/planhead/vae}"
[ -f "$head/head.pt" ] || { echo "no head in $head (jobs/jupiter_planhead.sbatch trains it)" >&2; exit 1; }
weights=()
[ -z "${CHECKPOINT:-}" ] || weights=(--checkpoint "$CHECKPOINT")
logs="$LOG_DIR/$SLURM_JOB_NAME-$SLURM_JOB_ID"
mkdir -p "$logs" "$RESULTS_DIR/bridge"
export CUDA_VISIBLE_DEVICES=0
# shellcheck disable=SC2086  # lists of numbers
python "$PROJECT_DIR/scripts/plan_batch_check.py" --head "$head" "${weights[@]}" --steps ${STEPS:-35 10} \
  --batches ${BATCHES:-8 16} --out "$RESULTS_DIR/bridge/plan_batch_check.md" 2>&1 | tee "$logs/check.log"
echo "batch check done"
