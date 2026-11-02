#!/bin/bash
#SBATCH --job-name=cl-angles
#SBATCH --partition=booster
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=288
#SBATCH --gres=gpu:4
#SBATCH --mem=0
#SBATCH --time=06:00:00
# JUPITER: turn angles of the generated latents of our checkpoints, Exp 3 (scripts/exp_denoiser.py with --checkpoint:
# frame 0 + the real actions of N_CLIPS Bridge training clips, NUM_STEPS sampling steps, guidance 0) run for each
# checkpoint on one GPU, four at a time on one node, into $RESULTS_DIR/bridge/angles/<RUN>. Then
# scripts/straighten_angles.py writes the table $RESULTS_DIR/bridge/angles/table.md, with the released model's Exp 3
# outputs ($RESULTS_DIR/exp3, made by jobs/exp3_action.sbatch) as the first row when they exist.
# ANGLES lists the checkpoints, separated by spaces: NAME@ITER of jobs/jupiter_train.sbatch (RUN NAME_<ITER, 6
# digits>; the EMA weights are the model_ema_bf16.pt that jobs/jupiter_eval.sbatch converted into the checkpoint
# folder, converted here when they are not there yet), or released (NVIDIA's robot/action-cond, into $RESULTS_DIR/exp3).
#   bash jobs/submit.sh --reservation=develbooster --time=01:00:00 jobs/jupiter_angles.sbatch N_CLIPS=3 "ANGLES=smoke_straightA@100"
#   bash jobs/submit.sh jobs/jupiter_angles.sbatch "ANGLES=released 2b_bridge_256_jupiter@20000 2b_bridge_256_straightA@20000"
set -euo pipefail
unset SLURM_EXPORT_ENV
export CL_SYSTEM=jupiter  # also where the node names give no hint
for kv in "$@"; do export "$kv"; done
echo "$SLURM_JOB_NAME $SLURM_JOB_ID on $(hostname)"
source "$SLURM_SUBMIT_DIR/setup/activate.sh"
[ "$CL_SYSTEM" = jupiter ] || { echo "this job is for JUPITER" >&2; exit 1; }
[ -n "${ANGLES:-}" ] || { echo 'set ANGLES, for example "ANGLES=2b_bridge_256_straightA@20000"' >&2; exit 1; }
refresh_dates
start_monitor
trap stop_monitor EXIT
base="$RESULTS_DIR/bridge/angles"
n="${N_CLIPS:-100}"
steps="${NUM_STEPS:-35}"
gpus="${SLURM_GPUS_ON_NODE:-$(nvidia-smi -L | wc -l)}"
logs="$LOG_DIR/$SLURM_JOB_NAME-$SLURM_JOB_ID"
mkdir -p "$logs" "$base"

# The EMA weights of a training checkpoint (its model/ folder, $1) as $2/model_ema_bf16.pt, as jobs/jupiter_eval.sbatch
# converts them (NVIDIA's converter, run in its repository), once; the file appears only when complete.
convert() {
  local src="$1" out="$2" log="$logs/convert-$3.log" part
  [ ! -f "$out/model_ema_bf16.pt" ] || return 0
  mkdir -p "$out"
  echo "$src" >"$out/SOURCE"
  part="$(mktemp -d -p "$out" ".convert-$SLURM_JOB_ID-XXXX")"
  echo "converting $src into $out"
  python scripts/convert_distcp_to_pt.py "$src" "$part" >"$log" 2>&1 || { tail -20 "$log" >&2; rm -rf "$part"; return 1; }
  mv -f "$part/model_ema_bf16.pt" "$out/model_ema_bf16.pt"
  rm -rf "$part"
}

# ANGLES as lines "run checkpoint-folder" ("released -" for NVIDIA's model). Nothing is written until every entry has
# been checked.
items=()
for e in $ANGLES; do
  if [ "$e" = released ]; then
    items+=("released -")
    continue
  fi
  name="${e%%@*}" iter="${e#*@}"
  [[ "$e" == *@* && "$name" =~ ^[A-Za-z0-9._-]+$ && "$iter" =~ ^(iter_)?[0-9]+$ ]] \
    || { echo "$e: give NAME@ITER (for example 2b_bridge_256_straightA@20000) or released" >&2; exit 1; }
  iter="$((10#${iter#iter_}))"
  dir="$IMAGINAIRE_OUTPUT_ROOT/cosmos_predict2_action_conditioned/cosmos_predict_v2p5/$name/checkpoints/$(printf iter_%09d "$iter")"
  [ -d "$dir/model" ] || { echo "$e: no checkpoint $dir" >&2; exit 1; }
  items+=("${name}_$(printf %06d "$iter") $(readlink -m "$dir")")
done
for c in "${items[@]}"; do
  read -r run dir <<<"$c"
  [ "$dir" = - ] || convert "$dir/model" "$dir" "$run"
done

# The CPUs of this job next to GPU $1 (NVML, as NVIDIA's training binds its processes), or nothing if unknown.
cpus_near() {
  python - "$1" <<'EOF' 2>/dev/null || true
import os, sys

import pynvml

pynvml.nvmlInit()
words = pynvml.nvmlDeviceGetCpuAffinity(pynvml.nvmlDeviceGetHandleByIndex(int(sys.argv[1])), (os.cpu_count() + 63) // 64)
cpus = {64 * i + b for i, w in enumerate(words) for b in range(64) if w >> b & 1} & os.sched_getaffinity(0)
print(",".join(map(str, sorted(cpus))))
EOF
}

# Runs "$@" on GPU $1, next to its CPUs.
on_gpu() {
  local g="$1" cpus
  shift
  cpus="$(cpus_near "$g")"
  if [ -n "$cpus" ]; then
    CUDA_VISIBLE_DEVICES="$g" taskset -c "$cpus" "$@"
  else
    CUDA_VISIBLE_DEVICES="$g" "$@"
  fi
}

# One checkpoint per GPU at a time, item i on GPU i mod $gpus.
echo "${#items[@]} checkpoint(s), $n clips, $steps steps, on $gpus GPUs, logs in $logs"
failed="$logs/failed"
: >"$failed"
pids=()
for ((g = 0; g < gpus && g < ${#items[@]}; g++)); do
  (
    for ((i = g; i < ${#items[@]}; i += gpus)); do
      read -r run dir <<<"${items[$i]}"
      log="$logs/$run.log"
      if [ "$dir" = - ]; then
        weights=() out="$RESULTS_DIR/exp3"
      else
        weights=(--checkpoint "$dir/model_ema_bf16.pt") out="$base/$run"
      fi
      echo "$(date +%T) GPU $g: $run (${weights[1]:-released}) into $out"
      if on_gpu "$g" python "$PROJECT_DIR/scripts/exp_denoiser.py" --model robot/action-cond "${weights[@]}" \
        --out "$out" --n "$n" --num-steps "$steps" ${EXTRA:-} >"$log" 2>&1; then
        echo "$(date +%T) GPU $g: $run done"
      else
        echo "$(date +%T) GPU $g: $run FAILED, end of $log:"
        tail -15 "$log"
        echo "$run" >>"$failed"
      fi
    done
  ) &
  pids+=($!)
done
wait "${pids[@]}"  # these only: the monitor runs in the background as well
if [ -s "$failed" ]; then
  echo "failed:"
  cat "$failed"
  exit 1
fi

# The table: the released model's Exp 3 outputs first, when they exist, then every run of this job and every other
# run already in $base, each once.
rows=()
if [ -d "$RESULTS_DIR/exp3" ]; then rows+=("released=$RESULTS_DIR/exp3"); fi
for d in "$base"/*/; do
  [ -d "$d" ] && [ -n "$(ls "$d"*.npz 2>/dev/null)" ] && rows+=("$(basename "$d")=${d%/}")
done
python "$PROJECT_DIR/scripts/straighten_angles.py" "${rows[@]}" --out "$base/table.md"
echo "all angles done"
