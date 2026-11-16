#!/bin/bash
#SBATCH --job-name=cl-plantest
#SBATCH --partition=booster
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=288
#SBATCH --gres=gpu:4
#SBATCH --mem=0
#SBATCH --time=10:00:00
# JUPITER: the offline planning test (scripts/plan_test.py: a sampling planner with the model as the world model and
# the distance readout of $HEAD, default $RESULTS_DIR/bridge/planhead/vae, as the cost, on N_CLIPS Bridge test clips)
# for each model of PLANS on one GPU, four at a time on one node, into $RESULTS_DIR/bridge/plantest/<RUN>; then the
# table $RESULTS_DIR/bridge/plantest/table.md over every run there. PLANS as ANGLES of jobs/jupiter_angles.sbatch:
# released, or NAME@ITER of a training run (its EMA weights converted here when not there yet). SAMPLES sequences per
# round and ROUNDS rounds of the planner, PROPOSAL steps (every step drawn on its own) or velocity (one velocity per
# segment, SEGMENTS of them, plus per-step noise), COST path, end or both (what the planner minimises), NUM_STEPS
# sampling steps per generation; PLAN_DIR another folder
# under $RESULTS_DIR/bridge than plantest, to keep settings apart; EXTRA further options of plan_test.py (--init demo
# --init-std 0.3 --noise 0 starts the search at the demonstration, --polish rescores the winner without its per-step
# noise). BATCH sequences are imagined together in one sampling run (cosmos.imagine_batch; 0, the default, is
# NVIDIA's sampler one sequence at a time), NUM_STEPS the sampling steps of every generation; neither changes what
# is planned, only the time (jobs/jupiter_batchcheck.sbatch measures both). Clips already done are skipped, so a job
# that ran out of time is resubmitted as it was. One at a time, about 6 to 7 seconds per generation: 16 x 2
# sequences are 4 minutes per clip, 64 x 3 about 20, 64 x 5 about 35 (give --time=12:00:00).
#   bash jobs/submit.sh --reservation=develbooster --time=00:40:00 jobs/jupiter_plantest.sbatch N_CLIPS=1 SAMPLES=2 ROUNDS=1 NUM_STEPS=5 "PLANS=released 2b_bridge_256_jupiter@20000"
#   bash jobs/submit.sh jobs/jupiter_plantest.sbatch "PLANS=released 2b_bridge_256_jupiter@20000 2b_bridge_256_straightA@20000 2b_bridge_256_straightA01@20000"
#   bash jobs/submit.sh jobs/jupiter_plantest.sbatch PLAN_DIR=plantest_velocity PROPOSAL=velocity COST=both SAMPLES=64 ROUNDS=3 "PLANS=released 2b_bridge_256_jupiter@20000"
#   bash jobs/submit.sh jobs/jupiter_plantest.sbatch PLAN_DIR=plantest_oracle PROPOSAL=velocity COST=both SAMPLES=64 ROUNDS=3 "EXTRA=--init demo --init-std 0.3 --noise 0" "PLANS=released kl_control@8000"
#   bash jobs/submit.sh jobs/jupiter_plantest.sbatch PLAN_DIR=plantest_end1000 PROPOSAL=velocity COST=end SAMPLES=100 ROUNDS=10 BATCH=16 NUM_STEPS=10 "EXTRA=--polish" "PLANS=released"
set -euo pipefail
unset SLURM_EXPORT_ENV
export CL_SYSTEM=jupiter  # also where the node names give no hint
for kv in "$@"; do export "$kv"; done
n="${N_CLIPS:-16}"  # before activate.sh: config.sh gives N_CLIPS the default of the Exp 1 to 3 jobs, 100
steps="${NUM_STEPS:-35}"
echo "$SLURM_JOB_NAME $SLURM_JOB_ID on $(hostname)"
source "$SLURM_SUBMIT_DIR/setup/activate.sh"
[ "$CL_SYSTEM" = jupiter ] || { echo "this job is for JUPITER" >&2; exit 1; }
[ -n "${PLANS:-}" ] || { echo 'set PLANS, for example "PLANS=released 2b_bridge_256_jupiter@20000"' >&2; exit 1; }
refresh_dates
start_monitor
trap stop_monitor EXIT
base="$RESULTS_DIR/bridge/${PLAN_DIR:-plantest}"
head="${HEAD:-$RESULTS_DIR/bridge/planhead/vae}"
[ -f "$head/head.pt" ] || { echo "no head in $head (jobs/jupiter_planhead.sbatch trains it)" >&2; exit 1; }
samples="${SAMPLES:-16}"
rounds="${ROUNDS:-2}"
proposal="${PROPOSAL:-steps}"
segments="${SEGMENTS:-1}"
cost="${COST:-path}"
batch="${BATCH:-0}"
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

# One model per GPU at a time, item i on GPU i mod $gpus.
echo "${#items[@]} model(s), $n clips, $samples x $rounds $proposal sequences ($segments segment(s)), cost $cost, $steps steps, batch $batch${EXTRA:+, $EXTRA}, head $head, on $gpus GPUs, into $base, logs in $logs"
failed="$logs/failed"
: >"$failed"
pids=()
for ((g = 0; g < gpus && g < ${#items[@]}; g++)); do
  (
    for ((i = g; i < ${#items[@]}; i += gpus)); do
      read -r run dir <<<"${items[$i]}"
      log="$logs/$run.log"
      if [ "$dir" = - ]; then weights=(); else weights=(--checkpoint "$dir/model_ema_bf16.pt"); fi
      echo "$(date +%T) GPU $g: $run (${weights[1]:-released}) into $base/$run"
      if on_gpu "$g" python "$PROJECT_DIR/scripts/plan_test.py" --head "$head" "${weights[@]}" --out "$base/$run" \
        --n "$n" --samples "$samples" --rounds "$rounds" --proposal "$proposal" --segments "$segments" --cost "$cost" \
        --num-steps "$steps" --batch "$batch" ${EXTRA:-} >"$log" 2>&1; then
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

# The table over every run in $base with a summary.
rows=()
for d in "$base"/*/; do
  [ -f "$d/summary.json" ] && rows+=("$(basename "$d")=${d%/}")
done
python "$PROJECT_DIR/scripts/plan_test.py" --table "${rows[@]}" --out "$base/table.md"
echo "all plans done"
