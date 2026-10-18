#!/bin/bash -l
#SBATCH --job-name=cl-smoke
#SBATCH --partition=sgpu_short
#SBATCH --gpus=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=200G
#SBATCH --time=03:00:00
# NVIDIA's own inference examples, unmodified: robot/action-cond on the bundled Bridge sample, then the base model at
# its native 704x1280. Prints "smoke OK" at the end.
#   bash jobs/submit.sh jobs/smoke.sbatch
set -euo pipefail
unset SLURM_EXPORT_ENV
for kv in "$@"; do export "$kv"; done
source "$SLURM_SUBMIT_DIR/setup/activate.sh"
trap 'stop_monitor; rm -rf "${LOCAL_STAGE:-/nonexistent}"' EXIT
start_monitor
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
out="$RESULTS_DIR/smoke"
python examples/action_conditioned.py -i assets/action_conditioned/basic/inference_params.json -o "$out/action" \
  --disable-guardrails --single-chunk True --end 1
python examples/inference.py -i assets/base/robot_pouring.json -o "$out/base" --inference-type=video2world \
  --model=2B/post-trained --disable-guardrails --num-steps 10 --resolution none --offload-text-encoder
echo "smoke OK"
