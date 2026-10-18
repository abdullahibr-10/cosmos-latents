#!/bin/bash -l
#SBATCH --job-name=cl-run-all
#SBATCH --partition=sgpu_short
#SBATCH --gpus=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=08:00:00
# Brings every result up to date in one job and runs the notebook on them:
#   1. Exp 1-3 and the six PCA videos, computing only what is missing or was made with another guidance
#   2. tables and figures (scripts/report.py, scripts/pca_figures.py)
#   3. notebooks/pipeline.ipynb, executed and saved with its outputs to $RESULTS_DIR/pipeline.ipynb
#   4. figures, tables and the executed notebook copied into results/ of this repository, ready to commit
# Exp 2 from scratch needs more than 8 h: run jobs/exp2_base.sbatch in shards first, or resubmit this job.
#   bash jobs/submit.sh jobs/run_all.sbatch
set -euo pipefail
unset SLURM_EXPORT_ENV
for kv in "$@"; do export "$kv"; done
echo "$SLURM_JOB_NAME $SLURM_JOB_ID on $(hostname)"
source "$SLURM_SUBMIT_DIR/setup/activate.sh"
trap 'stop_monitor; rm -rf "${LOCAL_STAGE:-/nonexistent}"' EXIT
start_monitor
step() { echo; echo "== $(date +%T) $*"; }
run() { python "$PROJECT_DIR/scripts/$1" "${@:2}"; }

step "Exp 1: encoder output"
run exp1_encoder.py --out "$RESULTS_DIR/exp1" --n "$N_CLIPS"
step "Exp 2: base denoiser output"
run exp_denoiser.py --model 2B/post-trained --out "$RESULTS_DIR/exp2" --n "$N_CLIPS" --num-steps "$NUM_STEPS"
step "Exp 3: action denoiser output"
run exp_denoiser.py --model robot/action-cond --out "$RESULTS_DIR/exp3" --n "$N_CLIPS" --num-steps "$NUM_STEPS"
for stage in select base action; do
  step "PCA videos: $stage"
  run pca_paths.py "$stage" --out "$RESULTS_DIR/pca"
done

step "Tables and figures"
run report.py "$RESULTS_DIR"
run pca_figures.py "$RESULTS_DIR/pca" --device cuda

step "Notebook"
python -m jupyter nbconvert --to notebook --execute "$PROJECT_DIR/notebooks/pipeline.ipynb" \
  --ExecutePreprocessor.timeout=-1 --output-dir "$RESULTS_DIR" --output pipeline.ipynb

dest="$SLURM_SUBMIT_DIR/results"
step "Copying figures, tables and the executed notebook to $dest"
(cd "$RESULTS_DIR/report" && find . \( -name '*.png' -o -name '*.csv' -o -name '*.md' \) \
  -exec install -D -m 644 {} "$dest/report/{}" \;)
(cd "$RESULTS_DIR/pca" && find . -maxdepth 1 \( -name '*.png' -o -name '*.csv' \) \
  -exec install -D -m 644 {} "$dest/pca/{}" \;)
install -m 644 "$RESULTS_DIR/pipeline.ipynb" "$dest/pipeline.ipynb"
step "done; review the changes with: git status results"
