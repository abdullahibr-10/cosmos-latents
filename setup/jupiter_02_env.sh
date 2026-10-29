#!/bin/bash
# JUPITER, setup step 2 (login node, about 45 minutes, mostly downloads and building FFmpeg): uv, NVIDIA's repository at
# $COSMOS_TAG and its environment from NVIDIA's lock file with the CUDA 13 packages for ARM (torch 2.9.1,
# transformer-engine 2.8, flash-attn 2.7.4, natten 0.21.0, cuDNN 9.21), as the group's working environment was built:
# the same uv version and Python 3.13. Then FFmpeg 6 for NVIDIA's decord. Our own copy in our folders; nothing is
# installed into the home folder. Login nodes end the processes of a user who runs more than 20 at a time, so
# downloads, builds and installs run few at a time; run it from a plain SSH terminal (an editor's remote server adds
# processes of its own). Each step is skipped when it is done, so the script can run again after a stop.
#   bash setup/jupiter_02_env.sh
set -euo pipefail
cd "$(dirname "$0")/.."
export CL_SYSTEM=jupiter
source config.sh
[ -z "${SLURM_JOB_ID:-}" ] || { echo "run this on a login node: it downloads, and the compute nodes have no internet" >&2; exit 1; }
[ -d "$WS" ] && [ -d "$FAST" ] || { echo "run setup/jupiter_01_folders.sh first" >&2; exit 1; }
cl_load_modules Stages/2026 git  # git with git-lfs
export UV_CONCURRENT_DOWNLOADS=8 UV_CONCURRENT_BUILDS=2 UV_CONCURRENT_INSTALLS=4
UV_VERSION="${UV_VERSION:-0.12.21}"     # the uv of the group's environment (its pyvenv.cfg)
COSMOS_COMMIT=441b89740d91922737008a61e7f71407d47944e7  # $COSMOS_TAG

# uv into $WS/bin only: an "unmanaged" install changes no shell profile and writes no receipt into the home folder.
mkdir -p "$UV_INSTALL_DIR"
if [ ! -x "$UV_INSTALL_DIR/uv" ]; then
  curl -LsSf "https://astral.sh/uv/$UV_VERSION/install.sh" | env UV_UNMANAGED_INSTALL="$UV_INSTALL_DIR" sh
fi
export PATH="$UV_INSTALL_DIR:$PATH"
uv --version

# Python 3.13 managed by uv (the group's environment has 3.13 from uv as well), into $FAST/python.
uv python install 3.13

if [ ! -d "$COSMOS_REPO/.git" ]; then
  GIT_LFS_SKIP_SMUDGE=1 git clone --depth 1 --branch "$COSMOS_TAG" \
    https://github.com/nvidia-cosmos/cosmos-predict2.5.git "$COSMOS_REPO"
fi
head="$(git -C "$COSMOS_REPO" rev-parse HEAD)"
[ "$head" = "$COSMOS_COMMIT" ] || { echo "$COSMOS_REPO is at $head, not $COSMOS_TAG ($COSMOS_COMMIT)" >&2; exit 1; }
# Git LFS holds only NVIDIA's example assets, which neither training nor evaluation reads.
(cd "$COSMOS_REPO" && git lfs install --local && git lfs pull) || echo "git lfs failed: only example assets are missing" >&2

# The environment exactly as NVIDIA's lock file gives it (--locked stops if the lock would change), with the default
# development group (pytest, ruff), as the group's environment.
(cd "$COSMOS_REPO" && UV_PROJECT_ENVIRONMENT="$VENV" uv sync --locked --extra="$CUDA_EXTRA" --managed-python --python 3.13)

# NVIDIA's decord for ARM (cu130.torch29) was built against FFmpeg 6.1.1, Ubuntu 24.04's (the system of NVIDIA's
# container), and uses functions that FFmpeg 7, the version of JSC's module, no longer has. So our own FFmpeg 6.1.1:
# only its shared libraries, from FFmpeg's own code without external libraries, with the system's compiler, into
# $FFMPEG6, which setup/activate.sh puts on the library path.
if [ ! -f "$FFMPEG6/lib/libavformat.so.60" ]; then
  build="$FAST/build/ffmpeg-6.1.1"
  rm -rf "$build"
  mkdir -p "$build"
  curl -LsSf https://ffmpeg.org/releases/ffmpeg-6.1.1.tar.xz -o "$build.tar.xz"
  echo "ffmpeg-6.1.1.tar.xz sha256 $(sha256sum "$build.tar.xz" | cut -c1-64)"
  tar -xJf "$build.tar.xz" -C "$build" --strip-components=1
  echo "building FFmpeg 6.1.1 with $(gcc --version | head -1) (about 15 minutes)"
  (
    cd "$build"
    ./configure --prefix="$FFMPEG6" --enable-shared --disable-static --disable-programs --disable-doc \
      --disable-autodetect >configure.log 2>&1 || { tail -30 configure.log >&2; exit 1; }
    make -j3 >make.log 2>&1 || { tail -30 make.log >&2; exit 1; }
    make install >install.log 2>&1 || { tail -30 install.log >&2; exit 1; }
  )
  rm -rf "$build" "$build.tar.xz"
fi
echo "FFmpeg 6: $(cd "$FFMPEG6/lib" && ls lib*.so.?? lib*.so.? 2>/dev/null | tr '\n' ' ')"

bash -c 'source setup/activate.sh && python "$PROJECT_DIR/scripts/env_check.py"'
echo "environment: $VENV, $(find "$VENV" | wc -l) files, $(du -sh "$VENV" | cut -f1)"
