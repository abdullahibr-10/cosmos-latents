#!/bin/bash
#SBATCH --job-name=cl-train
#SBATCH --partition=booster
#SBATCH --nodes=8
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=288
#SBATCH --gres=gpu:4
#SBATCH --mem=0
#SBATCH --time=12:00:00
# JUPITER: NVIDIA's Bridge post-training recipe (experiment ac_reason_embeddings_rectified_flow_2b_256_320,
# cosmos_predict2/experiments/base/action.py) on whole booster nodes of 4 GH200 GPUs, the same job as
# jobs/bridge_train.sbatch on Marvin. ITERS optimizer steps (default 16000, the step of the released model), BATCH clips
# per GPU and batch (default 8, the recipe's), ACCUM batches per step (default 1), a checkpoint every SAVE steps
# (default 2000, as the recipe) into $IMAGINAIRE_OUTPUT_ROOT/cosmos_predict2_action_conditioned/cosmos_predict_v2p5/$NAME/checkpoints.
# Before training, the job writes the batch arithmetic and the settings that differ from NVIDIA's released run to
# $RESULTS_DIR/bridge/baseline/training/$NAME.md, and finds the start checkpoint (setup/jupiter_03_download.sh fetched
# it). Another submission with the same NAME continues from the newest checkpoint, with the training data where the run
# stopped (same nodes, BATCH and ACCUM). Training stops STOP_BEFORE seconds (default 600) before the time limit of the
# job, so that the job ends normally; the steps after the newest checkpoint are then lost. The optimizer state of older
# checkpoints is deleted, and with KEEP_EVERY=K every older checkpoint whose step is not a multiple of K is deleted
# entirely. SAMPLE_EVERY changes how often the recipe draws sample videos (every 500 steps); EXTRA adds overrides.
# EXPERIMENT selects another experiment: ac_bridge_2b_straighten is the recipe plus the curvature loss on the denoiser's
# one-step prediction of the clean latent, or with model.config.straighten_on=hidden on the tokens leaving block
# model.config.straighten_block (src/cosmos_latents/straighten.py); its weight model.config.straighten_lambda (0.01 by
# default), or model.config.straighten_alpha for the convex form (1 - alpha) main + alpha curv of the weight ablation,
# and these keys are given through EXTRA; both dryruns go through cosmos_latents.train, which registers it.
# START=released starts from NVIDIA's released action-conditioned weights instead of the recipe's start checkpoint
# (fine-tuning; the EMA starts there too), or START=<file.pt> from any consolidated checkpoint; the job prints the
# resolved file, and $START_PT holds it for EXTRA (the teacher of the kl term: model.config.straighten_teacher=$START_PT).
# Every node starts one torchrun through srun with all its CPUs and its four GPUs (a task sees only one GPU unless
# CUDA_VISIBLE_DEVICES lists them, JSC's GPU documentation); the nodes meet at the first node (c10d rendezvous). Each
# node holds one FSDP shard group (model.config.fsdp_shard_size = 4 instead of the recipe's 8, which assumes 8-GPU
# nodes), so model weights are gathered within a node and only gradients cross nodes.
#   bash jobs/submit.sh --reservation=develbooster --nodes=2 --time=01:00:00 jobs/jupiter_train.sbatch NAME=smoke ITERS=100 SAVE=50 SAMPLE_EVERY=50
#   bash jobs/submit.sh jobs/jupiter_train.sbatch NAME=2b_bridge_64_jupiter BATCH=2   # 8 nodes x 4 GPUs x 2 = 64 clips per step
#   bash jobs/submit.sh jobs/jupiter_train.sbatch NAME=2b_bridge_256_jupiter          # 8 nodes x 4 GPUs x 8 = 256 clips per step
#   bash jobs/submit.sh jobs/jupiter_train.sbatch NAME=2b_bridge_256_straightA EXPERIMENT=ac_bridge_2b_straighten ITERS=20000 EXTRA="model.config.straighten_lambda=0.01"
#   bash jobs/submit.sh jobs/jupiter_train.sbatch NAME=2b_bridge_256_straightB EXPERIMENT=ac_bridge_2b_straighten ITERS=20000 EXTRA="model.config.straighten_on=hidden model.config.straighten_block=8 model.config.straighten_lambda=0.01"
#   bash jobs/submit.sh jobs/jupiter_train.sbatch NAME=2b_bridge_256_alpha02 EXPERIMENT=ac_bridge_2b_straighten ITERS=20000 EXTRA="model.config.straighten_alpha=0.2"
#   bash jobs/submit.sh jobs/jupiter_train.sbatch NAME=2b_kl_A03 START=released ITERS=8000 EXPERIMENT=ac_bridge_2b_straighten EXTRA="model.config.straighten_alpha=0.3 model.config.straighten_kl=1.0 model.config.straighten_teacher=\$START_PT"
set -euo pipefail
unset SLURM_EXPORT_ENV
export CL_SYSTEM=jupiter  # also where the node names give no hint
for kv in "$@"; do export "$kv"; done
nodes="$SLURM_NNODES"
echo "$SLURM_JOB_NAME $SLURM_JOB_ID on $(hostname), $nodes node(s) $SLURM_JOB_NODELIST"
source "$SLURM_SUBMIT_DIR/setup/activate.sh"
[ "$CL_SYSTEM" = jupiter ] || { echo "this job is for JUPITER; on Marvin: jobs/bridge_train.sbatch" >&2; exit 1; }
refresh_dates
# Files that prepare the run, in scratch, where every node can read them.
mkdir -p "$WS/tmp"
tmp="$(mktemp -d -p "$WS/tmp" "train-$SLURM_JOB_ID-XXXX")"
cleanup() {
  stop_monitor
  [ -z "${PRUNE_PID:-}" ] || { pkill -P "$PRUNE_PID"; kill "$PRUNE_PID"; } 2>/dev/null || true  # loop and its sleep
  rm -rf "$tmp"
}
trap cleanup EXIT
start_monitor

name="${NAME:-2b_bridge_jupiter}"
per_node="${SLURM_GPUS_ON_NODE:-$(nvidia-smi -L | wc -l)}"
gpus="$((per_node * nodes))"
config=cosmos_predict2/_src/predict2/action/configs/action_conditioned/config.py
experiment="${EXPERIMENT:-ac_reason_embeddings_rectified_flow_2b_256_320}"
args=(experiment="$experiment" "~dataloader_train.dataloaders" job.name="$name"
  job.wandb_mode=offline trainer.max_iter="${ITERS:-16000}" checkpoint.save_iter="${SAVE:-2000}"
  trainer.grad_accum_iter="${ACCUM:-1}" model.config.fsdp_shard_size="$per_node")
if [ -n "${BATCH:-}" ]; then args+=(dataloader_train.batch_size="$BATCH"); fi
if [ -n "${START:-}" ]; then  # a consolidated .pt as the start checkpoint (cosmos_oss.scripts.train loads it before FSDP)
  if [ "$START" = released ]; then
    # the registry logs and the hf tool report before the path is printed, so only the last line is the path
    START_PT="$(python -c "import cosmos_predict2.config; from cosmos_predict2._src.imaginaire.utils.checkpoint_db import download_checkpoint; print(download_checkpoint('38c6c645-7d41-4560-8eeb-6f4ddc0e6574'))" | tail -n 1)"
  else
    START_PT="$(readlink -m "$START")"
  fi
  [ -f "$START_PT" ] && [[ "$START_PT" == *.pt ]] || { echo "START=$START: $START_PT is not a .pt file" >&2; exit 1; }
  export START_PT
  echo "start weights: $START_PT"
  args+=(checkpoint.load_path="$START_PT")
  EXTRA="${EXTRA:-}"
  EXTRA="${EXTRA//'$START_PT'/$START_PT}"  # a literal $START_PT in EXTRA stands for the file
  [ -z "${EXTRA:-}" ] || echo "overrides: $EXTRA"
fi
if [ -n "${SAMPLE_EVERY:-}" ]; then
  args+=(trainer.callbacks.every_n_sample_reg.every_n="$SAMPLE_EVERY"
    trainer.callbacks.every_n_sample_ema.every_n="$SAMPLE_EVERY")
fi

# The recipe reads Bridge from datasets/bridge in NVIDIA's repository: a link in our copy of it.
mkdir -p datasets
if [ ! -d datasets/bridge ] || [ -L datasets/bridge ]; then ln -sfn "$DATA_DIR/bridge" datasets/bridge; fi
[ -d datasets/bridge/annotation/train ] || { echo "no Bridge data in $DATA_DIR/bridge" >&2; exit 1; }
echo "Bridge: $(ls datasets/bridge/annotation/train | wc -l) training episodes in $(readlink -f datasets/bridge)"

# The config that NVIDIA's trainer resolves (--dryrun writes it to config.yaml under its output folder), through
# cosmos_latents.train, which registers our experiments and otherwise runs NVIDIA's script.
dryrun() {
  local out="$tmp/$1"
  shift
  IMAGINAIRE_OUTPUT_ROOT="$out" python -m cosmos_latents.train --dryrun --config="$config" -- "$@" >"$out.log" 2>&1 \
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
  echo "resuming after $CL_RESUME_BATCHES batches of $batch clips per GPU (same nodes, GPUs, BATCH and ACCUM as before)"
fi
released=cosmos_predict2p5_2B_reason_embeddings_action_conditioned_rectified_flow_bridge_13frame_256x320
theirs="$(dryrun released experiment="$released" "~dataloader_train.dataloaders")" \
  || { echo "the config of NVIDIA's released run did not resolve" >&2; theirs=""; }
python "$PROJECT_DIR/scripts/bridge_train_check.py" "$ours" ${theirs:+--released "$theirs"} --gpus "$gpus" \
  --out "$RESULTS_DIR/bridge/baseline/training/$name.md" --overrides "$tmp/overrides"
mapfile -t fixes <"$tmp/overrides"  # empty unless the start checkpoint needs another load path
args+=("${fixes[@]}")

# Only the newest checkpoint is resumed from, so the optimizer state of the older ones is deleted. With KEEP_EVERY=K,
# an older checkpoint whose step is not a multiple of K is deleted entirely.
prune() {
  local newest d step
  newest="$(cat "$ckdir/latest_checkpoint.txt" 2>/dev/null)" || return 0
  newest="$((10#${newest#iter_}))"
  for d in "$ckdir"/iter_*; do
    step="${d##*/iter_}"
    case "$step" in '' | *[!0-9]*) continue ;; esac
    [ -d "$d" ] || continue
    step="$((10#$step))"
    [ "$step" -lt "$newest" ] || continue
    if [ "${KEEP_EVERY:-0}" -gt 0 ] && [ "$((step % KEEP_EVERY))" -ne 0 ]; then rm -rf "$d"; else rm -rf "$d/optim"; fi
  done
}
prune || true
(while sleep 600; do prune || true; done) 2>/dev/null &  # without "Terminated" in the log when it is ended
PRUNE_PID=$!

# The recipe compiles the VAE encoder with torch.compile at step 5; this needs Triton to build kernels on the node.
python -c "import torch; print('torch.compile:', torch.compile(lambda x: x + 1)(torch.zeros(2, device='cuda')).tolist())"

# Training stops STOP_BEFORE seconds before the time limit: timeout ends srun, which ends the tasks at once (NVIDIA's
# trainer saves nothing when it is stopped either), then SIGKILL after 2 minutes. The end of the job:
# SLURM_JOB_END_TIME (seconds since 1970), else EndTime of scontrol.
stop=()
budget=""
end="${SLURM_JOB_END_TIME:-}"
if ! [[ "$end" =~ ^[1-9][0-9]*$ ]]; then
  end="$(scontrol show job "$SLURM_JOB_ID" 2>/dev/null | grep -o 'EndTime=[0-9][^ ]*' | cut -d= -f2)" || true
  [ -z "$end" ] || end="$(date -d "$end" +%s 2>/dev/null)" || end=""
fi
if [ -n "$end" ]; then
  budget="$((end - $(date +%s) - ${STOP_BEFORE:-600}))"
  if [ "$budget" -lt 60 ]; then budget=60; fi
  stop=(timeout --kill-after=120 "$budget")
  echo "training stops after at most $budget seconds, ${STOP_BEFORE:-600} seconds before the time limit"
else
  echo "warning: the time limit of the job is unknown, so the training does not stop before it" >&2
fi

# One task per node starts torchrun (arguments: config, GPUs per node, then the overrides); torch.distributed.run is
# torchrun, and cosmos_latents.train is NVIDIA's training script with CPU binding that stays within the task's CPUs. The
# nodes start together (nothing is copied first, unlike on Marvin), so a node that has not joined after 10 minutes
# (join_timeout, read_timeout) ends the job instead of keeping the others waiting.
MASTER_ADDR="$(scontrol show hostnames "$SLURM_JOB_NODELIST" | sed -n 1p)"
export MASTER_ADDR MASTER_PORT="${MASTER_PORT:-$((20000 + SLURM_JOB_ID % 10000))}" NCCL_DEBUG="${NCCL_DEBUG:-WARN}"
export NCCL_IB_TIMEOUT="${NCCL_IB_TIMEOUT:-20}"  # the group's setting
export CL_GPU_LIST="$(seq -s, 0 $((per_node - 1)))"
export CUDA_VISIBLE_DEVICES="$CL_GPU_LIST"
echo "rendezvous at $MASTER_ADDR:$MASTER_PORT, CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES on every node"
node_task='set -eo pipefail
  trap "exit 143" TERM
  source "$SLURM_SUBMIT_DIR/setup/activate.sh"
  export CUDA_VISIBLE_DEVICES="$CL_GPU_LIST"
  seen="$(python -c "import torch; print(torch.cuda.device_count())")"
  [ "$seen" = "$2" ] || { echo "$(hostname): torch sees $seen GPUs, $2 expected" >&2; exit 1; }
  echo "node $SLURM_NODEID $(hostname): $seen GPUs, $(nproc) CPUs"
  config="$1" per_node="$2"
  shift 2
  python -m torch.distributed.run --nnodes="$SLURM_NNODES" --nproc_per_node="$per_node" --rdzv_backend=c10d \
    --rdzv_endpoint="$MASTER_ADDR:$MASTER_PORT" --rdzv_id="$SLURM_JOB_ID" \
    --rdzv_conf=join_timeout=600,read_timeout=600 \
    -m cosmos_latents.train --config="$config" -- "$@" &
  pid=$!
  trap "kill -TERM $pid 2>/dev/null; wait $pid || true; exit 143" TERM
  wait "$pid"'
t0="$SECONDS"
rc=0
"${stop[@]}" srun --nodes="$nodes" --ntasks-per-node=1 --cpus-per-task="$SLURM_CPUS_PER_TASK" --kill-on-bad-exit=1 \
  bash -c "$node_task" node_task "$config" "$per_node" "${args[@]}" ${EXTRA:-} || rc=$?
if [ "$rc" -ne 0 ] && [ -n "$budget" ] && [ "$((SECONDS - t0))" -ge "$budget" ]; then
  echo "stopped before the time limit; newest checkpoint $(cat "$ckdir/latest_checkpoint.txt" 2>/dev/null || echo none)," \
    "where the next job with NAME=$name continues"
  rc=0
fi
prune || true
du -sh "$ckdir"/iter_* 2>/dev/null || true
exit "$rc"
