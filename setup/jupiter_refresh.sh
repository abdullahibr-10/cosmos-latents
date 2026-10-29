#!/bin/bash
# JUPITER: renew the dates of all our files in scratch and fscratch, which delete files that have not been read or
# changed for 90 and 30 days. Jobs do this once a week by themselves (setup/activate.sh); after three weeks or more
# without jobs, run it on a login node. Links get their own dates renewed, never what they point to.
#   bash setup/jupiter_refresh.sh
set -euo pipefail
cd "$(dirname "$0")/.."
export CL_SYSTEM=jupiter
source config.sh
for d in "$FAST" "$WS"; do  # fscratch first: it deletes after 30 days
  [ -d "$d" ] || continue
  # A file that a job deletes meanwhile cannot be touched; the others still are.
  find "$d" -exec touch -h {} + || echo "$d: some files went away while their dates were renewed" >&2
  echo "$d: dates renewed, $(find "$d" | wc -l) files and folders"
done
touch "$WS/.dates_renewed"
