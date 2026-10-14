# Paths and defaults on the Marvin cluster. Sourced by every setup script and job.

export SLURM_ACCOUNT="ag_ifi_gall"
export WS_NAME="cosmos-latents"
export WS="$(ws_find "$WS_NAME" 2>/dev/null || true)"

export PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export COSMOS_REPO="$WS/code/cosmos-predict2.5"
export COSMOS_TAG="v1.5.1"
export ENV_NAME="${ENV_NAME:-cosmos-cu128}"
export VENV="$WS/envs/$ENV_NAME"

export DATA_DIR="$WS/data"
export MAZE_DIR="${MAZE_DIR:-$DATA_DIR/point_maze}"
export RESULTS_DIR="$WS/results"
export LOG_DIR="$WS/logs"

export HF_HOME="$WS/cache/hf"
export HF_HUB_ENABLE_HF_TRANSFER=0
export TORCH_HOME="$WS/cache/torch"
export UV_CACHE_DIR="$WS/cache/uv"
export IMAGINAIRE_OUTPUT_ROOT="$WS/imaginaire-output"

export N_CLIPS="${N_CLIPS:-100}"
export NUM_STEPS="${NUM_STEPS:-35}"
