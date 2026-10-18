#!/bin/bash
# Clone Cosmos-Predict2.5 at the pinned tag and build its environment with uv, plus this project's extras.
#   bash setup/02_env.sh
# CUDA_EXTRA=cu128 (default) is the build of NVIDIA's Dockerfile: torch 2.7, cuDNN 9.7. The cu130 build
# (torch 2.9, cuDNN 9.13) requests ~70 GiB of workspace in a Wan VAE conv3d at 704x1280.
set -euo pipefail
cd "$(dirname "$0")/.."
source config.sh
[ -n "$WS" ] || { echo "run setup/01_workspace.sh first" >&2; exit 1; }
CUDA_EXTRA="${CUDA_EXTRA:-cu128}"

export PATH="$HOME/.local/bin:$PATH"
command -v uv >/dev/null 2>&1 || curl -LsSf https://astral.sh/uv/install.sh | sh

if [ ! -d "$COSMOS_REPO/.git" ]; then
  git clone --branch "$COSMOS_TAG" https://github.com/nvidia-cosmos/cosmos-predict2.5.git "$COSMOS_REPO"
fi
(cd "$COSMOS_REPO" && git lfs install --skip-repo && git lfs pull)

uv python install 3.10
[ -x "$VENV/bin/python" ] || uv venv --python 3.10 "$VENV"
(cd "$COSMOS_REPO" && VIRTUAL_ENV="$VENV" uv sync --extra="$CUDA_EXTRA" --active --inexact)
uv pip install --python "$VENV/bin/python" matplotlib scipy py-spy jupyterlab ipykernel pytest

bash -c "source setup/activate.sh && python -c \"import torch, transformer_engine; \
print('torch', torch.__version__, 'cuda', torch.version.cuda, 'cudnn', torch.backends.cudnn.version())\""
