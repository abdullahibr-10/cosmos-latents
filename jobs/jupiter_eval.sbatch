#!/bin/bash
#SBATCH --job-name=cl-eval
#SBATCH --partition=booster
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=288
#SBATCH --gres=gpu:4
#SBATCH --mem=0
#SBATCH --time=12:00:00
# JUPITER: Bridge evaluations as jobs/bridge_eval.sbatch runs them on Marvin, four at a time on one node (a node is
# charged whole): each evaluation rolls one checkpoint with one seed over N fixed test episodes (scripts/bridge_eval.py,
# default N=100) on one GPU, into $RESULTS_DIR/bridge/baseline/<RUN>/seed<K>. Each seed runs alone over all episodes,
# as on Marvin, so its rollouts do not depend on how the evaluations are spread over GPUs. Then every RUN is scored
# (scripts/bridge_metrics.py) and compared with NVIDIA's released model when that has been scored.
# EVALS lists the evaluations, separated by spaces; K is a seed or a list of seeds (0,1,2):
#   released:K          NVIDIA's robot/action-cond                                  RUN released
#   NAME@ITER:K         step ITER of our run NAME of jobs/jupiter_train.sbatch     RUN NAME_<ITER, 6 digits>
#   RUN=PATH:K          a checkpoint outside our folders, only read: a .pt file of EMA weights, or a training
#                       checkpoint folder (iter_... or its model/): its model_ema_bf16.pt if it has one, else its EMA
#                       weights converted once into $WS/checkpoints/RUN/model_ema_bf16.pt
# SPLIT=train (or val) takes N episodes of that split instead; RUN then ends in _<SPLIT>, and with N other than 100 in
# _n<N>, so that tests stay apart from the runs (their scores take every episode in the folder). The episode list is
# $RESULTS_DIR/bridge/baseline/<SPLIT>_episodes_<N>.csv, drawn once if it does not exist (the same as on Marvin when
# the data is the same; its md5 is printed for comparing).
#   bash jobs/submit.sh --reservation=develbooster --time=01:00:00 jobs/jupiter_eval.sbatch N=5 "EVALS=released:0 smoke@100:0"
#   bash jobs/submit.sh jobs/jupiter_eval.sbatch "EVALS=released:0,1,2 2b_bridge_64_jupiter@16000:0"
set -euo pipefail
unset SLURM_EXPORT_ENV
export CL_SYSTEM=jupiter  # also where the node names give no hint
for kv in "$@"; do export "$kv"; done
echo "$SLURM_JOB_NAME $SLURM_JOB_ID on $(hostname)"
source "$SLURM_SUBMIT_DIR/setup/activate.sh"
[ "$CL_SYSTEM" = jupiter ] || { echo "this job is for JUPITER; on Marvin: jobs/bridge_eval.sbatch" >&2; exit 1; }
[ -n "${EVALS:-}" ] || { echo 'set EVALS, for example "EVALS=released:0,1,2"' >&2; exit 1; }
refresh_dates
start_monitor
trap stop_monitor EXIT
base="$RESULTS_DIR/bridge/baseline"
n="${N:-100}"
split="${SPLIT:-test}"
sfx=""
if [ "$split" != test ]; then sfx="_$split"; fi
if [ "$n" != 100 ]; then sfx="${sfx}_n$n"; fi
gpus="${SLURM_GPUS_ON_NODE:-$(nvidia-smi -L | wc -l)}"
logs="$LOG_DIR/$SLURM_JOB_NAME-$SLURM_JOB_ID"
mkdir -p "$logs" "$base"

# The EMA weights of a training checkpoint (its model/ folder, $1) as $2/model_ema_bf16.pt, with NVIDIA's converter (run
# in its repository), once. The file appears only when complete, also if two jobs convert the same checkpoint. $2/SOURCE
# names the folder it came from.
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

# A file that ties a folder to one checkpoint ($1: the file, $2: the checkpoint): another checkpoint under the same name
# is refused, as its rollouts would look done or be scored together with the first one's.
declare -A ties=()  # the same, within this job
same_as_before() {
  local was
  was="${ties[$1]:-$(cat "$1" 2>/dev/null || true)}"
  [ -z "$was" ] || [ "$was" = "$2" ] || { echo "$1 names $was, not $2: give this checkpoint another name" >&2; return 1; }
  ties[$1]="$2"
}

# EVALS as lines "run checkpoint seed", each run and seed once. Nothing is written until every entry has been checked.
items=() conversions=() claims=()
declare -A listed=()
for e in $EVALS; do
  seeds="${e##*:}" spec="${e%:*}"
  [[ "$e" == *:* && "$seeds" =~ ^[0-9]+(,[0-9]+)*$ ]] || { echo "$e: no seed (released:0 or released:0,1,2)" >&2; exit 1; }
  name="${spec%%[=@]*}"
  [[ "$name" =~ ^[A-Za-z0-9._-]+$ ]] || { echo "$e: a name may only have letters, digits and ._-" >&2; exit 1; }
  if [ "$spec" = released ]; then
    run="released$sfx" ckpt=released
  elif [[ "$spec" == *=* ]]; then
    src="${spec#*=}"
    if [ -f "$src" ]; then
      ckpt="$(readlink -m "$src")"
    elif [ -f "$src/model_ema_bf16.pt" ]; then  # a checkpoint folder that has been converted already
      ckpt="$(readlink -m "$src/model_ema_bf16.pt")"
    elif [ -d "$src" ]; then
      if [ -d "$src/model" ]; then src="$src/model"; fi
      [ -f "$src/.metadata" ] || { echo "$e: $src is neither a .pt file nor a training checkpoint" >&2; exit 1; }
      src="$(readlink -m "$src")" ckpt="$(readlink -m "$WS/checkpoints/$name")/model_ema_bf16.pt"
      same_as_before "$WS/checkpoints/$name/SOURCE" "$src" || exit 1
      conversions+=("$src $(dirname "$ckpt") $name")
    else
      echo "$e: $src not found" >&2
      exit 1
    fi
    run="$name$sfx"
  elif [[ "$spec" == *@* ]]; then
    iter="${spec#*@}"
    [[ "$iter" =~ ^(iter_)?[0-9]+$ ]] || { echo "$e: give the step, NAME@16000" >&2; exit 1; }
    iter="$((10#${iter#iter_}))"
    dir="$IMAGINAIRE_OUTPUT_ROOT/cosmos_predict2_action_conditioned/cosmos_predict_v2p5/$name/checkpoints/$(printf iter_%09d "$iter")"
    [ -d "$dir" ] || { echo "$e: no checkpoint $dir" >&2; exit 1; }
    dir="$(readlink -m "$dir")"
    run="${name}_$(printf %06d "$iter")$sfx" ckpt="$dir/model_ema_bf16.pt"
    conversions+=("$dir/model $dir $run")  # into our own checkpoint folder, as on Marvin
  else
    echo "$e: not released:K, NAME@ITER:K or RUN=PATH:K" >&2
    exit 1
  fi
  same_as_before "$base/$run/CHECKPOINT" "$ckpt" || exit 1
  claims+=("$run $ckpt")
  for seed in ${seeds//,/ }; do
    [ -z "${listed[$run $seed]:-}" ] || continue
    listed[$run $seed]=1
    items+=("$run $ckpt $seed")
  done
done
for c in "${conversions[@]}"; do
  read -r src out label <<<"$c"
  convert "$src" "$out" "$label"
done
for c in "${claims[@]}"; do
  read -r run ckpt <<<"$c"
  mkdir -p "$base/$run"
  echo "$ckpt" >"$base/$run/CHECKPOINT"
done

# The episode list, drawn once before the evaluations start (they would otherwise all draw and write it at once).
episodes="$base/${split}_episodes_$n.csv"
if [ ! -f "$episodes" ]; then
  python - "$episodes" "$n" "$split" <<'EOF'
import os, sys

sys.path.insert(0, os.path.join(os.environ["PROJECT_DIR"], "scripts"))
from bridge_eval import episode_list

episode_list(sys.argv[1], os.environ["DATA_DIR"], int(sys.argv[2]), 0, sys.argv[3])
EOF
fi
echo "episodes: $episodes, $(($(wc -l <"$episodes") - 1)) episodes, md5 $(md5sum <"$episodes" | cut -c1-32)"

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

# The evaluations, item i on GPU i mod $gpus; each GPU runs its items one after another.
echo "${#items[@]} evaluation(s) of $n $split episodes on $gpus GPUs, logs in $logs"
failed="$logs/failed"
: >"$failed"
pids=()
for ((g = 0; g < gpus && g < ${#items[@]}; g++)); do
  (
    for ((i = g; i < ${#items[@]}; i += gpus)); do
      read -r run ckpt seed <<<"${items[$i]}"
      log="$logs/$run-seed$seed.log"
      echo "$(date +%T) GPU $g: $run seed $seed ($ckpt)"
      if on_gpu "$g" python "$PROJECT_DIR/scripts/bridge_eval.py" --out "$base/$run" --checkpoint "$ckpt" \
        --split "$split" --episodes "$episodes" --n "$n" --seed "$seed" ${EXTRA:-} >"$log" 2>&1; then
        echo "$(date +%T) GPU $g: $run seed $seed done"
      else
        echo "$(date +%T) GPU $g: $run seed $seed FAILED, end of $log:"
        tail -15 "$log"
        echo "$run seed $seed" >>"$failed"
      fi
    done
  ) &
  pids+=($!)
done
wait "${pids[@]}"  # these only: the monitor runs in the background as well

# Scores, one run per GPU at a time, then the comparisons with the released model.
runs=($(printf '%s\n' "${items[@]}" | cut -d' ' -f1 | awk '!seen[$0]++'))
pids=()
for ((g = 0; g < gpus && g < ${#runs[@]}; g++)); do
  (
    for ((i = g; i < ${#runs[@]}; i += gpus)); do
      run="${runs[$i]}"
      if on_gpu "$g" python "$PROJECT_DIR/scripts/bridge_metrics.py" "$base/$run" >"$logs/$run-metrics.log" 2>&1; then
        echo "scored $run: $base/$run/metrics.md"
      else
        echo "scoring $run FAILED, end of $logs/$run-metrics.log:"
        tail -15 "$logs/$run-metrics.log"
        echo "$run metrics" >>"$failed"
      fi
    done
  ) &
  pids+=($!)
done
wait "${pids[@]}"
ref="released$sfx"
for run in "${runs[@]}"; do
  if [ "$run" != "$ref" ] && [ -f "$base/$ref/metrics_episodes.csv" ] && [ -f "$base/$run/metrics_episodes.csv" ]; then
    python "$PROJECT_DIR/scripts/bridge_metrics.py" --compare "$base/$ref" "$base/$run" || echo "$run compare" >>"$failed"
  fi
done
if [ -s "$failed" ]; then
  echo "failed:"
  cat "$failed"
  exit 1
fi
echo "all evaluations done"
