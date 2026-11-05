#!/bin/bash
#SBATCH --job-name=cl-planlocal
#SBATCH --partition=booster
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=288
#SBATCH --gres=gpu:4
#SBATCH --mem=0
#SBATCH --time=00:20:00
# JUPITER: is the planning readout linear in the actions within one clip? scripts/plan_head_local.py on the heads
# that jobs/jupiter_planhead.sbatch trained (TAGS, default "vae world"), on the CPU of one node, a few minutes each,
# into $RESULTS_DIR/bridge/planhead/<TAG>/local.md. The script needs no GPU; it is a job so that the login node
# stays free of it.
#   bash jobs/submit.sh jobs/jupiter_planlocal.sbatch
#   bash jobs/submit.sh jobs/jupiter_planlocal.sbatch TAGS=vae
set -euo pipefail
unset SLURM_EXPORT_ENV
export CL_SYSTEM=jupiter  # also where the node names give no hint
for kv in "$@"; do export "$kv"; done
tags="${TAGS:-vae world}"
echo "$SLURM_JOB_NAME $SLURM_JOB_ID on $(hostname)"
source "$SLURM_SUBMIT_DIR/setup/activate.sh"
[ "$CL_SYSTEM" = jupiter ] || { echo "this job is for JUPITER" >&2; exit 1; }
refresh_dates
start_monitor
trap stop_monitor EXIT
base="$RESULTS_DIR/bridge/planhead"
for tag in $tags; do
  [ -f "$base/$tag/head.pt" ] || { echo "no head in $base/$tag" >&2; exit 1; }
done
for tag in $tags; do
  echo "$(date +%T) $tag"
  python "$PROJECT_DIR/scripts/plan_head_local.py" --head "$base/$tag" --sets "held-out real" train ${EXTRA:-}
done
echo "planlocal done"
