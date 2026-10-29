#!/bin/bash
# Submit a job with the project's account and log folder. Leading --options go to sbatch, KEY=VALUE pairs are
# exported inside the job.
#   bash jobs/submit.sh [--exclude=node ...] jobs/<name>.sbatch [KEY=VALUE ...]
# The jobs/jupiter_*.sbatch jobs are for JUPITER, the others for Marvin; each cluster accepts only its own.
# Marvin: the job starts with a clean environment (--export=NONE) and builds its own (#!/bin/bash -l). JUPITER's Slurm
# (psslurm) builds no login environment for --export=NONE, so there sbatch runs in a fresh login shell instead, whose
# environment the job takes over, as the group's jobs take over theirs; nothing of the shell this runs in comes along.
set -euo pipefail
cd "$(dirname "$0")/.."
source config.sh
[ -n "$WS" ] || { echo "workspace not found; run setup/01_workspace.sh" >&2; exit 1; }
[ -d "$WS" ] || { echo "$WS does not exist; run setup/jupiter_01_folders.sh first" >&2; exit 1; }
mkdir -p "$LOG_DIR"
opts=()
while [[ $# -gt 0 && "$1" == --* ]]; do opts+=("$1"); shift; done
script=$1
shift
case "$CL_SYSTEM:$(basename "$script")" in
  jupiter:jupiter_*) ;;
  marvin:jupiter_*) echo "$script is a job for JUPITER" >&2; exit 1 ;;
  marvin:*) ;;
  *) echo "$script is a job for Marvin; JUPITER runs jobs/jupiter_*.sbatch" >&2; exit 1 ;;
esac
if [ "$CL_SYSTEM" = jupiter ]; then
  # Only sbatch writes to our output (fd 3): messages of the login profile would spoil the job number of --parsable.
  exec 3>&1
  exec env -i HOME="$HOME" USER="$USER" LOGNAME="${LOGNAME:-$USER}" PATH=/usr/bin:/bin TERM="${TERM:-dumb}" \
    bash -lc 'sbatch --parsable "$@" >&3 3>&-' sbatch --account="$SLURM_ACCOUNT" --output="$LOG_DIR/%x-%j.out" \
    "${opts[@]}" "$script" "$@" >/dev/null
fi
sbatch --parsable --account="$SLURM_ACCOUNT" --export=NONE --output="$LOG_DIR/%x-%j.out" "${opts[@]}" "$script" "$@"
