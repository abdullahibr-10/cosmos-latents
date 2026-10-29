# Paths and defaults of the cluster this runs on: Marvin (University of Bonn) or JUPITER (Juelich Supercomputing
# Centre). Sourced by every setup script and job. CL_SYSTEM=marvin|jupiter overrides the detection.

if [ -z "${CL_SYSTEM:-}" ]; then  # JSC's system name, or JUPITER's node names (jpbl-... login, jpbo-... booster)
  CL_SYSTEM=marvin
  case "$(cat /etc/FZJ/systemname 2>/dev/null) ${SYSTEMNAME:-} $(uname -n)" in
    *[Jj][Uu][Pp][Ii][Tt][Ee][Rr]* | *" jpbl-"* | *" jpbo-"*) CL_SYSTEM=jupiter ;;
  esac
fi
export CL_SYSTEM
export PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [ "$CL_SYSTEM" = jupiter ]; then
  # Budget and project "home". Everything is in our own folders, as the group keeps its files: code, data, results
  # and checkpoints (few, large files) in scratch, the environment and its caches (many small files) in fscratch,
  # nothing in the project folder, which is full. Scratch deletes files unused for 90 days, fscratch for 30 days, and
  # both delete empty folders after 3 days; the jobs renew the dates of our files (setup/activate.sh).
  export SLURM_ACCOUNT="home"
  export CL_USER_DIR="${CL_USER_DIR:-abdullah}"
  export WS="/e/scratch/home/$CL_USER_DIR"
  export FAST="/e/fscratch/home/$CL_USER_DIR"
  export COSMOS_REPO="$WS/code/cosmos-predict2.5"
  # Same training and inference code as v1.5.1; v1.5.2 has the CUDA 13 packages for ARM (GH200) and cuDNN 9.21.
  export COSMOS_TAG="v1.5.2"
  export CUDA_EXTRA="cu130"
  export ENV_NAME="${ENV_NAME:-cosmos-cu130}"
  export VENV="$FAST/envs/$ENV_NAME"
  # The group's Bridge copy (IRASim split), only read; $DATA_DIR/bridge is a link to it.
  export BRIDGE_SOURCE="${BRIDGE_SOURCE:-/e/scratch/home/yij/datasets/bridge/opensource_robotdata/bridge}"
  # uv (installed into $WS/bin), its cache and its Python; caches that would otherwise go to the home folder.
  export UV_INSTALL_DIR="$WS/bin"
  export UV_CACHE_DIR="$FAST/cache/uv"
  export UV_PYTHON_INSTALL_DIR="$FAST/python" UV_PYTHON_BIN_DIR="$FAST/python/bin"
  export XDG_CACHE_HOME="$WS/cache/xdg"
  export MPLCONFIGDIR="$WS/cache/matplotlib"
  export WANDB_CONFIG_DIR="$WS/cache/wandb" WANDB_CACHE_DIR="$WS/cache/wandb" WANDB_DATA_DIR="$WS/cache/wandb"
  export TRITON_CACHE_DIR="$FAST/cache/triton"
  export CUDA_CACHE_PATH="$FAST/cache/nv"
  export HF_XET_CHUNK_CACHE_SIZE_BYTES=0  # files are fetched once, so no second copy of their chunks
  # FFmpeg 6 libraries for NVIDIA's decord build (setup/jupiter_02_env.sh builds them; the module has FFmpeg 7).
  export FFMPEG6="$FAST/ffmpeg-6.1.1"
  # The modules of the group's working setup (CUDA 13 and FFmpeg next to the environment's packages).
  export JUPITER_MODULES="Stages/2026 Python/3.13.5 CUDA/13 CMake/3.31.8 git Tkinter/3.13.5 FFmpeg/7.1.2"
  # Loads modules once: a task that srun starts inherits them, and its shell may not have the module command.
  cl_load_modules() {
    [ "${CL_MODULES_LOADED:-}" != "$*" ] || return 0
    local nounset=0 rc=0 f
    case $- in *u*) nounset=1 && set +u ;; esac  # the module command reads unset variables
    if ! command -v module >/dev/null 2>&1; then
      for f in "${LMOD_PKG:-/nonexistent}/init/bash" /etc/profile.d/*lmod*.sh /usr/share/lmod/lmod/init/bash; do
        if [ -f "$f" ]; then source "$f" || true; break; fi
      done
    fi
    module load "$@" || rc=$?
    [ "$nounset" = 0 ] || set -u
    [ "$rc" = 0 ] || { echo "module load $* failed" >&2; return 1; }
    export CL_MODULES_LOADED="$*"
  }
else
  export SLURM_ACCOUNT="ag_ifi_gall"
  export WS_NAME="cosmos-latents"
  export WS="$(ws_find "$WS_NAME" 2>/dev/null || true)"
  export COSMOS_REPO="$WS/code/cosmos-predict2.5"
  export COSMOS_TAG="v1.5.1"
  export ENV_NAME="${ENV_NAME:-cosmos-cu128}"
  export VENV="$WS/envs/$ENV_NAME"
  export UV_CACHE_DIR="$WS/cache/uv"
fi

export DATA_DIR="$WS/data"
export MAZE_DIR="${MAZE_DIR:-$DATA_DIR/point_maze}"
export RESULTS_DIR="$WS/results"
export LOG_DIR="$WS/logs"

export HF_HOME="$WS/cache/hf"
export HF_HUB_ENABLE_HF_TRANSFER=0
export TORCH_HOME="$WS/cache/torch"
export IMAGINAIRE_OUTPUT_ROOT="$WS/imaginaire-output"

export N_CLIPS="${N_CLIPS:-100}"
export NUM_STEPS="${NUM_STEPS:-35}"
