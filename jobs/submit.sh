#!/bin/bash
# Submit a job with the project's account and log folder. Leading --options go to sbatch, KEY=VALUE pairs are
# exported inside the job.
#   bash jobs/submit.sh [--exclude=node ...] jobs/<name>.sbatch [KEY=VALUE ...]
set -euo pipefail
cd "$(dirname "$0")/.."
source config.sh
[ -n "$WS" ] || { echo "workspace not found; run setup/01_workspace.sh" >&2; exit 1; }
mkdir -p "$LOG_DIR"
opts=()
while [[ $# -gt 0 && "$1" == --* ]]; do opts+=("$1"); shift; done
script=$1
shift
sbatch --parsable --account="$SLURM_ACCOUNT" --export=NONE --output="$LOG_DIR/%x-%j.out" "${opts[@]}" "$script" "$@"
