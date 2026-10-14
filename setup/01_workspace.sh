#!/bin/bash
# Allocate the Lustre workspace (90 days; extend with `ws_extend cosmos-latents 90`) and create its layout.
#   bash setup/01_workspace.sh
set -euo pipefail
cd "$(dirname "$0")/.."
source config.sh
if [ -z "$WS" ]; then
  ws_allocate "$WS_NAME" 90
  source config.sh
fi
mkdir -p "$WS"/{code,envs,data,results,logs,cache/hf,cache/torch,cache/uv,imaginaire-output}
echo "workspace: $WS"
