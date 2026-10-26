#!/bin/bash -l
#SBATCH --job-name=cl-bridge-train
#SBATCH --partition=sgpu_medium
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=32
#SBATCH --mem=256G
#SBATCH --time=1-00:00:00
# Bridge baseline, step 2: NVIDIA's Bridge post-training recipe (experiment
# ac_reason_embeddings_rectified_flow_2b_256_320, cosmos_predict2/experiments/base/action.py) on the GPUs of one node,
# or of several nodes with --nodes=N, for ITERS optimizer steps (default 16000, the step of the released model), with a
# checkpoint every SAVE steps (default 2000, as the recipe). Checkpoints go to
# $IMAGINAIRE_OUTPUT_ROOT/cosmos_predict2_action_conditioned/cosmos_predict_v2p5/$NAME/checkpoints.
# Before training, the job writes the batch arithmetic and the differences between the resolved config and NVIDIA's
# released Bridge run to $RESULTS_DIR/bridge/baseline/training/$NAME.md, and fetches the start checkpoint
# (setup/03_download.sh does this on a login node). Another submission with the same NAME continues from the newest
# checkpoint, with the training data where the run stopped, so a run can be split over several shorter jobs with the
# same nodes, GPUs and ACCUM. Training stops STOP_BEFORE seconds (default 600) before the time limit of the job, so
# that the job ends normally; the steps after the newest checkpoint are then lost. The optimizer state of older
# checkpoints is deleted, and with KEEP_EVERY=K every older checkpoint whose step is not a multiple of K is deleted
# entirely. ACCUM accumulates gradients over ACCUM batches per step; SAMPLE_EVERY changes how often the recipe draws
# sample videos (every 500 steps).
# On several nodes, every node copies the environment to its own disk and starts one torchrun; the nodes meet at the
# first node (c10d rendezvous). Each node holds one FSDP shard group (model.config.fsdp_shard_size = GPUs per node, where
# the recipe's 8 assumes nodes of 8 GPUs), so model weights are gathered within a node and only gradients cross nodes.
#   bash jobs/submit.sh --partition=sgpu_devel --time=01:00:00 jobs/bridge_train.sbatch NAME=smoke ITERS=200 SAVE=100 SAMPLE_EVERY=100
#   bash jobs/submit.sh jobs/bridge_train.sbatch
#   bash jobs/submit.sh --dependency=singleton jobs/bridge_train.sbatch     # starts when the job before it ends
#   bash jobs/submit.sh --nodes=4 jobs/bridge_train.sbatch NAME=big ACCUM=8 ITERS=2000 SAVE=250 KEEP_EVERY=2000
set -euo pipefail
unset SLURM_EXPORT_ENV
for kv in "$@"; do export "$kv"; done
nodes="${SLURM_NNODES:-1}"
echo "$SLURM_JOB_NAME $SLURM_JOB_ID on $(hostname), $nodes node(s) ${SLURM_JOB_NODELIST:-}"
# On several nodes every node copies the environment itself (below), and this node prepares the run from Lustre.
export CL_NODE_STAGE="${STAGE_LOCAL:-1}"
if [ "$nodes" -gt 1 ]; then export STAGE_LOCAL=0; fi
source "$SLURM_SUBMIT_DIR/setup/activate.sh"
# Files that prepare the run. On several nodes they are on Lustre, where every node can read them.
if [ "$nodes" -gt 1 ]; then
  mkdir -p "$IMAGINAIRE_OUTPUT_ROOT"
  tmp="$(mktemp -d -p "$IMAGINAIRE_OUTPUT_ROOT")"
else
  tmp="$(mktemp -d)"
fi
node_stage="/tmp/${USER}_${SLURM_JOB_ID}"  # the copy of setup/activate.sh (LOCAL_STAGE) on each node
cleanup() {
  stop_monitor
  [ -z "${PRUNE_PID:-}" ] || { pkill -P "$PRUNE_PID"; kill "$PRUNE_PID"; } 2>/dev/null || true  # loop and its sleep
  # A stopped srun ends the node tasks with SIGKILL, before they can delete their copies, so delete them here.
  if [ -n "${NODE_TASKS:-}" ]; then
    timeout 300 srun --overlap --nodes="$nodes" --ntasks-per-node=1 rm -rf "$node_stage" || true
  fi
  rm -rf "${LOCAL_STAGE:-/nonexistent}" "$tmp"
}
trap cleanup EXIT
start_monitor

name="${NAME:-2b_bridge_action_conditioned}"
per_node="${SLURM_GPUS_ON_NODE:-$(nvidia-smi -L | wc -l)}"
gpus="$((per_node * nodes))"
config=cosmos_predict2/_src/predict2/action/configs/action_conditioned/config.py
args=(experiment=ac_reason_embeddings_rectified_flow_2b_256_320 "~dataloader_train.dataloaders" job.name="$name"
  job.wandb_mode=offline trainer.max_iter="${ITERS:-16000}" checkpoint.save_iter="${SAVE:-2000}"
  trainer.grad_accum_iter="${ACCUM:-1}")
if [ -n "${SAMPLE_EVERY:-}" ]; then
  args+=(trainer.callbacks.every_n_sample_reg.every_n="$SAMPLE_EVERY"
    trainer.callbacks.every_n_sample_ema.every_n="$SAMPLE_EVERY")
fi
if [ "$nodes" -gt 1 ]; then args+=(model.config.fsdp_shard_size="$per_node"); fi

# The recipe reads Bridge from datasets/bridge in NVIDIA's repository: a link in this node's copy, or on several nodes
# in the copy on Lustre, which every node copies with the link.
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
  echo "resuming after $CL_RESUME_BATCHES batches of $batch clips per GPU (same nodes, GPUs and ACCUM as before)"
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
(while sleep 600; do prune || true; done) &
PRUNE_PID=$!

# The recipe compiles the VAE encoder with torch.compile at step 5; this needs Triton to build kernels on the node.
python -c "import torch; print('torch.compile:', torch.compile(lambda x: x + 1)(torch.zeros(2, device='cuda')).tolist())"

# Training stops STOP_BEFORE seconds before the time limit (timeout sends SIGTERM, then SIGKILL after 2 minutes). The
# end of the job: SLURM_JOB_END_TIME (seconds since 1970), else EndTime of scontrol.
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

# torch.distributed.run is torchrun; started like this it runs from the node-local copy of the environment.
# cosmos_latents.train is NVIDIA's training script with CPU binding that stays within the job's CPUs.
t0="$SECONDS"
rc=0
if [ "$nodes" -eq 1 ]; then
  "${stop[@]}" python -m torch.distributed.run --standalone --nproc_per_node="$gpus" -m cosmos_latents.train \
    --config="$config" -- "${args[@]}" ${EXTRA:-} || rc=$?
else
  MASTER_ADDR="$(scontrol show hostnames "$SLURM_JOB_NODELIST" | sed -n 1p)"
  export MASTER_ADDR MASTER_PORT="${MASTER_PORT:-$((20000 + SLURM_JOB_ID % 10000))}" NCCL_DEBUG="${NCCL_DEBUG:-WARN}"
  echo "rendezvous at $MASTER_ADDR:$MASTER_PORT"
  # One task per node: copy the environment to the node's disk, start torchrun (arguments: config, GPUs per node, then
  # the overrides). The node's copy is deleted at the end, also when the task gets SIGTERM (it goes on to torchrun).
  # The nodes finish their copies at different times, so torchrun waits up to 30 minutes for the first node, both to
  # connect (read_timeout) and for all nodes to join (join_timeout).
  node_task='set -eo pipefail
    remove_stage() { rm -rf "${LOCAL_STAGE:-/nonexistent}"; }
    trap remove_stage EXIT
    trap "exit 143" TERM
    export STAGE_LOCAL="$CL_NODE_STAGE"
    source "$SLURM_SUBMIT_DIR/setup/activate.sh"
    [ -d datasets/bridge/annotation/train ] || { echo "no Bridge data in $(pwd)/datasets/bridge on $(hostname)" >&2; exit 1; }
    echo "node $SLURM_NODEID $(hostname): $(ls datasets/bridge/annotation/train | wc -l) training episodes in $(pwd)"
    config="$1" per_node="$2"
    shift 2
    python -m torch.distributed.run --nnodes="$SLURM_NNODES" --nproc_per_node="$per_node" --rdzv_backend=c10d \
      --rdzv_endpoint="$MASTER_ADDR:$MASTER_PORT" --rdzv_id="$SLURM_JOB_ID" \
      --rdzv_conf=join_timeout=1800,read_timeout=1800 \
      -m cosmos_latents.train --config="$config" -- "$@" &
    pid=$!
    trap "kill -TERM $pid 2>/dev/null; wait $pid || true; exit 143" TERM
    wait "$pid"'
  NODE_TASKS=1
  "${stop[@]}" srun --nodes="$nodes" --ntasks-per-node=1 --cpus-per-task="$SLURM_CPUS_PER_TASK" \
    --gpus-per-node="$per_node" --kill-on-bad-exit=1 \
    bash -c "$node_task" node_task "$config" "$per_node" "${args[@]}" ${EXTRA:-} || rc=$?
fi
if [ "$rc" -ne 0 ] && [ -n "$budget" ] && [ "$((SECONDS - t0))" -ge "$budget" ]; then
  echo "stopped before the time limit; newest checkpoint $(cat "$ckdir/latest_checkpoint.txt" 2>/dev/null || echo none)," \
    "where the next job with NAME=$name continues"
  rc=0
fi
prune || true
du -sh "$ckdir"/iter_* 2>/dev/null || true
lfs quota -h -u "$USER" "$WS" 2>/dev/null || true
exit "$rc"
