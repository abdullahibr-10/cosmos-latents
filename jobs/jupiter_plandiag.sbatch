#!/bin/bash
#SBATCH --job-name=cl-plandiag
#SBATCH --partition=booster
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=288
#SBATCH --gres=gpu:4
#SBATCH --mem=0
#SBATCH --time=00:20:00
# JUPITER: why the planner stops short (scripts/plan_diagnose.py), on the CPU of one node, minutes: the per-clip
# breakdown of every plan_test.py run folder in PLANS (LABEL=FOLDER, or a folder) and the goal check along the real
# clips of the head in $RESULTS_DIR/bridge/planhead/$TAG (default vae), into $RESULTS_DIR/bridge/plantest_diagnose.md.
# The script needs no GPU; it is a job so that the login node stays free of it.
#   bash jobs/submit.sh jobs/jupiter_plandiag.sbatch "PLANS=velocity_released=$RESULTS_DIR/bridge/plantest_velocity/released velocity_baseline=$RESULTS_DIR/bridge/plantest_velocity/2b_bridge_256_jupiter_020000"
set -euo pipefail
unset SLURM_EXPORT_ENV
export CL_SYSTEM=jupiter  # also where the node names give no hint
for kv in "$@"; do export "$kv"; done
tag="${TAG:-vae}"
echo "$SLURM_JOB_NAME $SLURM_JOB_ID on $(hostname)"
source "$SLURM_SUBMIT_DIR/setup/activate.sh"
[ "$CL_SYSTEM" = jupiter ] || { echo "this job is for JUPITER" >&2; exit 1; }
refresh_dates
start_monitor
trap stop_monitor EXIT
head="$RESULTS_DIR/bridge/planhead/$tag"
[ -f "$head/head.pt" ] || { echo "no head in $head" >&2; exit 1; }
plans=()
for p in ${PLANS:-}; do plans+=("$p"); done
python "$PROJECT_DIR/scripts/plan_diagnose.py" --plans "${plans[@]}" --head "$head" ${EXTRA:-} \
  --out "$RESULTS_DIR/bridge/plantest_diagnose.md"
echo "plandiag done"
