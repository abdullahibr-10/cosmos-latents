# Environment for jobs and interactive use:  source setup/activate.sh
#
# Marvin: inside a Slurm job the venv, the Cosmos repo and this project are first copied to the node's local disk: run
# from Lustre, CUDA kernel loading and Python imports stall on small random reads. STAGE_LOCAL=0 disables this.
# JUPITER: the modules of the group's working setup, then our environment in fscratch, which every node reads
# directly (nothing is copied; the nodes' /tmp is in memory). Inside a job everything is offline: the compute nodes
# have no internet, so checkpoints, and the downloader that NVIDIA's code calls (uvx hf), come from our caches.

set +u
source "$(dirname "${BASH_SOURCE[0]}")/../config.sh"

if [ "$CL_SYSTEM" = jupiter ]; then
  export CL_CAN_STAGE=0
  # shellcheck disable=SC2086  # a list of module names
  cl_load_modules $JUPITER_MODULES || return 1
  export VIRTUAL_ENV="$VENV"
  export PATH="$VENV/bin:$UV_INSTALL_DIR:$PATH"
  # FFmpeg 6 for decord. Its libraries have other names (.so.60) than FFmpeg 7's (.so.61), so both can be on the path.
  export LD_LIBRARY_PATH="$FFMPEG6/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
  unset PYTHONHOME
  export PYTHONPATH="$COSMOS_REPO:$PROJECT_DIR/src"  # without the modules' Python paths, so the venv's packages count
  export PYTORCH_ALLOC_CONF="${PYTORCH_ALLOC_CONF:-expandable_segments:True}"
  if [ -n "${SLURM_JOB_ID:-}" ]; then
    export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 UV_OFFLINE=1
  fi
  # The Hugging Face token lives in $HF_HOME, and scratch is readable for the group: keep the folder private.
  if [ -d "$HF_HOME" ] && [ -O "$HF_HOME" ]; then chmod 700 "$HF_HOME"; fi
else
  export CL_CAN_STAGE=1
  if [ -n "${SLURM_JOB_ID:-}" ] && [ "${STAGE_LOCAL:-1}" = "1" ]; then
    export LOCAL_STAGE="/tmp/${USER}_${SLURM_JOB_ID}"
    if mkdir -p "$LOCAL_STAGE" \
      && cp -r "$VENV" "$LOCAL_STAGE/venv" \
      && cp -r "$COSMOS_REPO" "$LOCAL_STAGE/cosmos" \
      && cp -r "$PROJECT_DIR" "$LOCAL_STAGE/project"; then
      export VENV="$LOCAL_STAGE/venv" COSMOS_REPO="$LOCAL_STAGE/cosmos" PROJECT_DIR="$LOCAL_STAGE/project"
      echo "staged to $LOCAL_STAGE ($(du -sh "$LOCAL_STAGE" | cut -f1))"
    else
      echo "staging failed, running from Lustre" >&2
      rm -rf "$LOCAL_STAGE"
    fi
  fi

  export VIRTUAL_ENV="$VENV"
  export PATH="$VENV/bin:$PATH"
  unset PYTHONHOME
  export PYTHONPATH="$COSMOS_REPO:$PROJECT_DIR/src:${PYTHONPATH:-}"
  export PYTORCH_ALLOC_CONF="${PYTORCH_ALLOC_CONF:-expandable_segments:True}"

  # transformer_engine needs libnvrtc; the nodes have no system CUDA, so point it at the pip wheel's copy.
  SITE="$(python -c 'import sysconfig; print(sysconfig.get_path("purelib"))')"
  NVRTC="$(ls "$SITE"/nvidia/*/lib/libnvrtc.so* 2>/dev/null | grep -v builtins | head -1 || true)"
  if [ -n "$NVRTC" ]; then
    export CUDA_HOME="$(dirname "$(dirname "$NVRTC")")"
    export LD_LIBRARY_PATH="$CUDA_HOME/lib:$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"
  else
    echo "no libnvrtc under $SITE/nvidia; set CUDA_HOME" >&2
  fi
  # NVIDIA's distributed setup opens libcudart.so by this unversioned name; the pip wheel has only libcudart.so.12.
  CUDART="$(ls "$SITE"/nvidia/cuda_runtime/lib/libcudart.so.* 2>/dev/null | head -1 || true)"
  if [ -n "$CUDART" ]; then
    mkdir -p "$VENV/lib/cudart" && ln -sfn "$CUDART" "$VENV/lib/cudart/libcudart.so"
    export LD_LIBRARY_PATH="$VENV/lib/cudart:${LD_LIBRARY_PATH:-}"
  fi

  # mediapy calls an ffmpeg executable; use the static binary shipped with imageio-ffmpeg.
  if ! command -v ffmpeg >/dev/null 2>&1; then
    FFMPEG="$(python -c 'import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())' 2>/dev/null || true)"
    if [ -n "$FFMPEG" ]; then
      ln -sf "$FFMPEG" "$VENV/bin/ffmpeg"
    else
      echo "no ffmpeg found" >&2
    fi
  fi
fi

# Every MONITOR_EVERY seconds, append GPU use and the top of the Python stack to the job log.
start_monitor() {
  local every="${MONITOR_EVERY:-600}"
  (
    set +e +o pipefail  # the job's strict mode would end the loop at the first empty pgrep
    while true; do
      sleep "$every"
      local pid
      pid="$(pgrep -u "$USER" -f 'python .*(examples|scripts)/' | head -1)"
      echo "[monitor $(date +%T)] gpu $(nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader 2>/dev/null | head -1)"
      if [ -n "$pid" ] && command -v py-spy >/dev/null 2>&1; then
        py-spy dump --pid "$pid" --nonblocking 2>/dev/null | sed -n 4,9p | sed 's/^/[monitor]   /'
      fi
    done
  ) &
  MONITOR_PID=$!
}
stop_monitor() { [ -n "${MONITOR_PID:-}" ] && kill "$MONITOR_PID" 2>/dev/null; true; }

# JUPITER deletes files in scratch and fscratch that have not been read or changed for 90 and 30 days. Jobs renew the
# dates of all our files once a week, in the background; links get their own dates renewed, never what they point to
# (such as the group's Bridge copy). bash setup/jupiter_refresh.sh does the same from a login node, after a break.
refresh_dates() {
  [ "$CL_SYSTEM" = jupiter ] || return 0
  local stamp="$WS/.dates_renewed"
  if [ -n "$(find "$stamp" -mtime -7 2>/dev/null)" ]; then return 0; fi
  (
    find "$FAST" "$WS" -exec touch -h {} + 2>/dev/null || true
    touch "$stamp"
  ) &
}

cd "$COSMOS_REPO"
