#!/bin/bash
#SBATCH --job-name=cl-planaxes
#SBATCH --partition=booster
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=288
#SBATCH --gres=gpu:4
#SBATCH --mem=0
#SBATCH --time=00:40:00
# JUPITER: which motions the planner's cost sees (scripts/plan_axes.py), on the CPU of one node, minutes: per axis
# of the gripper's motion, how well the VAE latent and the readout of the head in $RESULTS_DIR/bridge/planhead/$TAG
# (default vae) read it, and how strongly their distances grow with it, into <head folder>/axes.md. The script needs
# no GPU; it is a job so that the login node stays free of it.
#   bash jobs/submit.sh jobs/jupiter_planaxes.sbatch
set -euo pipefail
unset SLURM_EXPORT_ENV
export CL_SYSTEM=jupiter  # also where the node names give no hint
for kv in "$@"; do export "$kv"; done
echo "$SLURM_JOB_NAME $SLURM_JOB_ID on $(hostname)"
source "$SLURM_SUBMIT_DIR/setup/activate.sh"
[ "$CL_SYSTEM" = jupiter ] || { echo "this job is for JUPITER" >&2; exit 1; }
refresh_dates
start_monitor
trap stop_monitor EXIT
head="$RESULTS_DIR/bridge/planhead/${TAG:-vae}"
[ -f "$head/head.pt" ] || { echo "no head in $head" >&2; exit 1; }
python "$PROJECT_DIR/scripts/plan_axes.py" --head "$head" --out "$head/axes.md" ${EXTRA:-}
echo "planaxes done"
