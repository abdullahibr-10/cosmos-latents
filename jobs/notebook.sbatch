#!/bin/bash -l
#SBATCH --job-name=cl-notebook
#SBATCH --partition=sgpu_short
#SBATCH --gpus=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=04:00:00
# JupyterLab on an A100 node for notebooks/pipeline.ipynb. The job log prints the SSH tunnel and the URL.
#   bash jobs/submit.sh jobs/notebook.sbatch [PORT=8888]
set -euo pipefail
unset SLURM_EXPORT_ENV
for kv in "$@"; do export "$kv"; done
source "$SLURM_SUBMIT_DIR/setup/activate.sh"
trap 'rm -rf "${LOCAL_STAGE:-/nonexistent}"' EXIT
port="${PORT:-8888}"
node="$(hostname -s)"
token="$(python -c 'import secrets; print(secrets.token_hex(16))')"
echo "laptop:  ssh -N -L $port:$node:$port marvin"
echo "browser: http://localhost:$port/lab/tree/notebooks/pipeline.ipynb?token=$token"
python -m jupyterlab --no-browser --ip="$node" --port="$port" --ServerApp.token="$token" --ServerApp.root_dir="$SLURM_SUBMIT_DIR"
