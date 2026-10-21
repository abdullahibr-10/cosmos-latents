#!/bin/bash
# Copies the figures and tables in $RESULTS_DIR into results/ of this repository, in the same folders, and the
# executed notebook. Model outputs and caches stay in $RESULTS_DIR. jobs/run_all.sbatch runs it at the end; alone:
#   source setup/activate.sh && bash "$PROJECT_DIR/jobs/collect_results.sh"               # every folder
#   source setup/activate.sh && bash "$PROJECT_DIR/jobs/collect_results.sh" wall/stages   # some folders
set -euo pipefail
src="${RESULTS_DIR:?source setup/activate.sh first}"
dest="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/results"
# the result folders, with how deep their figures and tables lie
declare -A depth=([bridge/turn_angles]=2 [bridge/pca]=1 [bridge/baseline]=2 [pointmaze/pca]=1 [wall/select]=1
  [wall/pca]=1 [wall/stages]=1)
folders=("$@")
[ ${#folders[@]} -gt 0 ] ||
  folders=(bridge/turn_angles bridge/pca bridge/baseline pointmaze/pca wall/select wall/pca wall/stages)
for f in "${folders[@]}"; do
  [ -n "${depth[$f]:-}" ] || { echo "unknown folder $f; known: ${!depth[*]}" >&2; exit 1; }
  [ -d "$src/$f" ] || { echo "$f: not in $src, skipped"; continue; }
  n=$(cd "$src/$f" && find . -maxdepth "${depth[$f]}" -type f \( -name '*.png' -o -name '*.csv' -o -name '*.md' \) \
    -print -exec install -D -m 644 {} "$dest/$f/{}" \; | wc -l)
  echo "$f: $n files"
done
if [ $# -eq 0 ] && [ -f "$src/pipeline.ipynb" ]; then
  install -m 644 "$src/pipeline.ipynb" "$dest/pipeline.ipynb"
  echo "pipeline.ipynb"
fi
echo "copied into $dest; review with: git -C $(dirname "$dest") status results"
