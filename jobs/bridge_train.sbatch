#!/bin/bash -l
#SBATCH --job-name=cl-bridge-train
#SBATCH --partition=sgpu_medium
#SBATCH --nodes=1
#SBATCH --gpus=4
#SBATCH --cpus-per-task=32
#SBATCH --mem=256G
#SBATCH --time=1-00:00:00
# Bridge baseline, step 2: NVIDIA's Bridge post-training recipe (experiment
# ac_reason_embeddings_rectified_flow_2b_256_320, cosmos_predict2/experiments/base/action.py) on the GPUs of one node,
# for ITERS optimizer steps (default 16000, the step of the released model), with a checkpoint every SAVE steps
# (default 2000, as the recipe). Checkpoints go to
# $IMAGINAIRE_OUTPUT_ROOT/cosmos_predict2_action_conditioned/cosmos_predict_v2p5/$NAME/checkpoints.
# Before training, the job writes the batch arithmetic and the differences between the resolved config and NVIDIA's
# released Bridge run to $RESULTS_DIR/bridge/baseline/training/$NAME.md, and fetches the start checkpoint
# (setup/03_download.sh does this on a login node). Another submission with the same NAME continues from the newest
# checkpoint, with the training data where the run stopped, so a run can be split over several shorter jobs with the
# same GPUs and ACCUM; the optimizer state of older checkpoints is deleted. ACCUM accumulates gradients over ACCUM
# batches per step; SAMPLE_EVERY changes how often the recipe draws sample videos (every 500 steps).
#   bash jobs/submit.sh --partition=sgpu_devel --time=01:00:00 jobs/bridge_train.sbatch NAME=smoke ITERS=200 SAVE=100 SAMPLE_EVERY=100
#   bash jobs/submit.sh jobs/bridge_train.sbatch
#   bash jobs/submit.sh --dependency=singleton jobs/bridge_train.sbatch     # starts when the job before it ends
set -euo pipefail
unset SLURM_EXPORT_ENV
for kv in "$@"; do export "$kv"; done
echo "$SLURM_JOB_NAME $SLURM_JOB_ID on $(hostname)"
source "$SLURM_SUBMIT_DIR/setup/activate.sh"
tmp="$(mktemp -d)"
cleanup() {
  stop_monitor
  [ -z "${PRUNE_PID:-}" ] || { pkill -P "$PRUNE_PID"; kill "$PRUNE_PID"; } 2>/dev/null || true  # loop and its sleep
  rm -rf "${LOCAL_STAGE:-/nonexistent}" "$tmp"
}
trap cleanup EXIT
start_monitor

name="${NAME:-2b_bridge_action_conditioned}"
gpus="${SLURM_GPUS_ON_NODE:-$(nvidia-smi -L | wc -l)}"
config=cosmos_predict2/_src/predict2/action/configs/action_conditioned/config.py
args=(experiment=ac_reason_embeddings_rectified_flow_2b_256_320 "~dataloader_train.dataloaders" job.name="$name"
  job.wandb_mode=offline trainer.max_iter="${ITERS:-16000}" checkpoint.save_iter="${SAVE:-2000}"
  trainer.grad_accum_iter="${ACCUM:-1}")
if [ -n "${SAMPLE_EVERY:-}" ]; then
  args+=(trainer.callbacks.every_n_sample_reg.every_n="$SAMPLE_EVERY"
    trainer.callbacks.every_n_sample_ema.every_n="$SAMPLE_EVERY")
fi

# The recipe reads Bridge from datasets/bridge in NVIDIA's repository.
mkdir -p datasets
if [ ! -d datasets/bridge ] || [ -L datasets/bridge ]; then ln -sfn "$DATA_DIR/bridge" datasets/bridge; fi
[ -d datasets/bridge/annotation/train ] || { echo "no Bridge data in $DATA_DIR/bridge" >&2; exit 1; }
echo "Bridge: $(find datasets/bridge/annotation/train -name '*.json' | wc -l) training episodes"

# The config that NVIDIA's trainer resolves (--dryrun writes it to config.yaml under its output folder).
dryrun() {
  local out="$tmp/$1"
  shift
  IMAGINAIRE_OUTPUT_ROOT="$out" python -m scripts.train --dryrun --config="$config" -- "$@" >"$out.log" 2>&1 \
    || { tail -20 "$out.log" >&2; return 1; }
  find "$out" -name config.yaml
}
ours="$(dryrun ours "${args[@]}" ${EXTRA:-})"
rel="${ours#"$tmp/ours/"}"  # <project>/<group>/<name>/config.yaml
ckdir="$IMAGINAIRE_OUTPUT_ROOT/${rel%/config.yaml}/checkpoints"
last="$(cat "$ckdir/latest_checkpoint.txt" 2>/dev/null || true)"
if [ -n "$last" ] && [ "$((10#${last#iter_}))" -ge "${ITERS:-16000}" ]; then
  echo "$name has reached $last already"
  exit 0
fi
echo "$name: ${last:-no checkpoint yet}, training to step ${ITERS:-16000} on $gpus GPUs, checkpoints in $ckdir"
if [ -n "$last" ]; then  # resume: the training data continues where the newest checkpoint stopped (cosmos_latents.train)
  read_batch="import sys, yaml; print(int(float(yaml.safe_load(open(sys.argv[1]))['dataloader_train']['batch_size'])))"
  batch="$(python -c "$read_batch" "$ours")"
  export CL_RESUME_BATCHES="$((10#${last#iter_} * ${ACCUM:-1}))" CL_BATCH_SIZE="$batch"
  echo "resuming after $CL_RESUME_BATCHES batches of $batch clips per GPU (same GPUs and ACCUM as before)"
fi
released=cosmos_predict2p5_2B_reason_embeddings_action_conditioned_rectified_flow_bridge_13frame_256x320
theirs="$(dryrun released experiment="$released" "~dataloader_train.dataloaders")" \
  || { echo "the config of NVIDIA's released run did not resolve" >&2; theirs=""; }
python "$PROJECT_DIR/scripts/bridge_train_check.py" "$ours" ${theirs:+--released "$theirs"} --gpus "$gpus" \
  --out "$RESULTS_DIR/bridge/baseline/training/$name.md" --overrides "$tmp/overrides"
mapfile -t fixes <"$tmp/overrides"  # empty unless the start checkpoint needs another load path
args+=("${fixes[@]}")

# Only the newest checkpoint is resumed from, so the optimizer state of the older ones is deleted.
prune() {
  local newest d step
  newest="$(cat "$ckdir/latest_checkpoint.txt" 2>/dev/null)" || return 0
  for d in "$ckdir"/iter_*/optim; do
    [ -d "$d" ] || continue
    step="${d%/optim}"
    step="${step##*/iter_}"
    if [ "$((10#$step))" -lt "$((10#${newest#iter_}))" ]; then rm -rf "$d"; fi
  done
}
prune
(while sleep 600; do prune; done) &
PRUNE_PID=$!

# The recipe compiles the VAE encoder with torch.compile at step 5; this needs Triton to build kernels on the node.
python -c "import torch; print('torch.compile:', torch.compile(lambda x: x + 1)(torch.zeros(2, device='cuda')).tolist())"

# torch.distributed.run is torchrun; started like this it runs from the node-local copy of the environment.
# cosmos_latents.train is NVIDIA's training script with CPU binding that stays within the job's CPUs.
python -m torch.distributed.run --standalone --nproc_per_node="$gpus" -m cosmos_latents.train --config="$config" -- \
  "${args[@]}" ${EXTRA:-}
prune
du -sh "$ckdir"/iter_* 2>/dev/null || true
lfs quota -h -u "$USER" "$WS" 2>/dev/null || true
