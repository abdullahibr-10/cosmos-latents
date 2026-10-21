# Environment for jobs and interactive use:  source setup/activate.sh
#
# Inside a Slurm job the venv, the Cosmos repo and this project are first copied to the node's local disk: run from
# Lustre, CUDA kernel loading and Python imports stall on small random reads. STAGE_LOCAL=0 disables this.

set +u
source "$(dirname "${BASH_SOURCE[0]}")/../config.sh"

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

cd "$COSMOS_REPO"
