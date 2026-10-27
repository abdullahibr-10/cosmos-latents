#!/bin/bash -l
#SBATCH --job-name=cl-bridge-eval
#SBATCH --partition=sgpu_short
#SBATCH --gpus=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=08:00:00
# Bridge baseline: one checkpoint rolled over N fixed test episodes (scripts/bridge_eval.py), then scored
# (scripts/bridge_metrics.py), into $RESULTS_DIR/bridge/baseline/$RUN, and compared with NVIDIA's released model when
# that has been scored. NVIDIA's robot/action-cond by default; TRAIN_RUN and ITER (default: the newest) pick a
# checkpoint of jobs/bridge_train.sbatch, whose EMA weights are converted to a .pt file first (once). RUN then
# defaults to <TRAIN_RUN>_<ITER>. SPLIT=train (or val) takes 100 episodes of that split instead of the test episodes
# (their list: $RESULTS_DIR/bridge/baseline/<SPLIT>_episodes_<N>.csv); RUN then ends in _<SPLIT>, and the comparison is
# with released_<SPLIT>, NVIDIA's model on the same episodes.
# Fetch the SDXL VAE and the I3D network once before, on a login node:
#   source setup/activate.sh && python $PROJECT_DIR/scripts/bridge_metrics.py --download
#   bash jobs/submit.sh jobs/bridge_eval.sbatch RUN=dryrun N=5                    # check on 5 episodes
#   bash jobs/submit.sh jobs/bridge_eval.sbatch "SEEDS=0 1 2"                      # released, 100 episodes
#   bash jobs/submit.sh jobs/bridge_eval.sbatch TRAIN_RUN=2b_bridge_action_conditioned ITER=16000 "SEEDS=0 1 2"
#   bash jobs/submit.sh jobs/bridge_eval.sbatch SPLIT=train                         # released, 100 training episodes
set -euo pipefail
unset SLURM_EXPORT_ENV
for kv in "$@"; do export "$kv"; done
echo "$SLURM_JOB_NAME $SLURM_JOB_ID on $(hostname)"
source "$SLURM_SUBMIT_DIR/setup/activate.sh"
trap 'stop_monitor; rm -rf "${LOCAL_STAGE:-/nonexistent}"' EXIT
start_monitor
base="$RESULTS_DIR/bridge/baseline"
n="${N:-100}"
split="${SPLIT:-test}"
sfx=""
if [ "$split" != test ]; then sfx="_$split"; fi
ckpt="${CHECKPOINT:-released}"
run="${RUN:-released$sfx}"
if [ -n "${TRAIN_RUN:-}" ]; then
  dir="$IMAGINAIRE_OUTPUT_ROOT/cosmos_predict2_action_conditioned/cosmos_predict_v2p5/$TRAIN_RUN/checkpoints"
  iter="${ITER:-$(cat "$dir/latest_checkpoint.txt")}"  # 16000 or iter_000016000
  iter="$((10#${iter#iter_}))"
  ckpt="$dir/$(printf iter_%09d "$iter")"
  run="${RUN:-${TRAIN_RUN}_$(printf %06d "$iter")$sfx}"
  if [ ! -f "$ckpt/model_ema_bf16.pt" ]; then  # distributed format: its EMA weights as one .pt file, once
    python scripts/convert_distcp_to_pt.py "$ckpt/model" "$ckpt"  # NVIDIA's converter, run in its repository
    rm -f "$ckpt/model.pt" "$ckpt/model_ema_fp32.pt"  # only the bfloat16 EMA weights are used
  fi
  ckpt="$ckpt/model_ema_bf16.pt"
fi
for seed in ${SEEDS:-0}; do
  python "$PROJECT_DIR/scripts/bridge_eval.py" --out "$base/$run" --checkpoint "$ckpt" --split "$split" \
    --episodes "$base/${split}_episodes_$n.csv" --n "$n" --seed "$seed" ${EXTRA:-}
done
python "$PROJECT_DIR/scripts/bridge_metrics.py" "$base/$run"
ref="released$sfx"
if [ "$run" != "$ref" ] && [ -f "$base/$ref/metrics_episodes.csv" ]; then
  python "$PROJECT_DIR/scripts/bridge_metrics.py" --compare "$base/$ref" "$base/$run"
fi
