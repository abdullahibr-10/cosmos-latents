#!/bin/bash
#SBATCH --job-name=cl-td
#SBATCH --partition=booster
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=288
#SBATCH --gres=gpu:4
#SBATCH --mem=0
#SBATCH --time=04:00:00
# JUPITER: the temporal-distance cost on each model's block features, one model per GPU, four at a time on one node:
# scripts/td_features.py embeds N_CLIPS (default 2000) real training clips (the clips of
# $RESULTS_DIR/bridge/planhead/real), then scripts/td_head.py trains the head, into
# $RESULTS_DIR/bridge/${TD_NAME:-td}/<RUN> (features/, head.pt, results.md). PLANS as in jobs/jupiter_planhidden.sbatch.
# Clips already embedded are skipped. EXTRA further options of td_head.py. FEATURES_FROM the TD_NAME of an earlier
# run whose features to use (no embedding then, the head only, minutes), for example the data-size ablation:
#   bash jobs/submit.sh --time=01:00:00 jobs/jupiter_td.sbatch TD_NAME=td_n100 FEATURES_FROM=td "EXTRA=--n-train 100" "PLANS=..."
#   bash jobs/submit.sh jobs/jupiter_td.sbatch "PLANS=2b_bridge_256_jupiter@20000 2b_bridge_256_straightB@20000 kl_control@8000 kl_B_05@8000"
set -euo pipefail
unset SLURM_EXPORT_ENV
export CL_SYSTEM=jupiter  # also where the node names give no hint
for kv in "$@"; do export "$kv"; done
n="${N_CLIPS:-2000}"  # before activate.sh: config.sh gives N_CLIPS the default of the Exp 1 to 3 jobs, 100
echo "$SLURM_JOB_NAME $SLURM_JOB_ID on $(hostname)"
source "$SLURM_SUBMIT_DIR/setup/activate.sh"
[ "$CL_SYSTEM" = jupiter ] || { echo "this job is for JUPITER" >&2; exit 1; }
[ -n "${PLANS:-}" ] || { echo 'set PLANS' >&2; exit 1; }
refresh_dates
start_monitor
trap stop_monitor EXIT
base="$RESULTS_DIR/bridge/${TD_NAME:-td}"
from="${FEATURES_FROM:+$RESULTS_DIR/bridge/$FEATURES_FROM}"
[ "${from:-$base}" != "$base" ] || from=""
clips="$RESULTS_DIR/bridge/planhead/real"
[ -d "$clips" ] || { echo "no clips in $clips" >&2; exit 1; }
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

# PLANS as lines "run checkpoint-folder" ("released -" for NVIDIA's model). Nothing runs until every entry is checked.
items=()
for e in $PLANS; do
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
if [ -n "$from" ]; then
  for c in "${items[@]}"; do
    read -r run dir <<<"$c"
    [ -d "$from/$run/features" ] || { echo "$run: no features in $from/$run/features" >&2; exit 1; }
  done
else
  for c in "${items[@]}"; do
    read -r run dir <<<"$c"
    [ "$dir" = - ] || convert "$dir/model" "$dir" "$run"
  done
fi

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

echo "${#items[@]} model(s), ${from:+features of $from, }$n clips, on $gpus GPUs, into $base, logs in $logs"
failed="$logs/failed"
: >"$failed"
pids=()
for ((g = 0; g < gpus && g < ${#items[@]}; g++)); do
  (
    for ((i = g; i < ${#items[@]}; i += gpus)); do
      read -r run dir <<<"${items[$i]}"
      log="$logs/$run.log"
      if [ "$dir" = - ]; then weights=(); else weights=(--checkpoint "$dir/model_ema_bf16.pt"); fi
      echo "$(date +%T) GPU $g: $run"
      features="${from:-$base}/$run/features"
      if { [ -n "$from" ] || on_gpu "$g" python "$PROJECT_DIR/scripts/td_features.py" --clips "$clips" "${weights[@]}" \
        --out "$features" --n "$n" >"$log" 2>&1; } \
        && on_gpu "$g" python "$PROJECT_DIR/scripts/td_head.py" --features "$features" --out "$base/$run" \
          ${EXTRA:-} >>"$log" 2>&1; then
        echo "$(date +%T) GPU $g: $run done"
        cat "$base/$run/results.md"
      else
        echo "$(date +%T) GPU $g: $run FAILED, end of $log:"
        tail -15 "$log"
        echo "$run" >>"$failed"
      fi
    done
  ) &
  pids+=($!)
done
wait "${pids[@]}"
if [ -s "$failed" ]; then
  echo "failed:"
  cat "$failed"
  exit 1
fi
echo "all done"
