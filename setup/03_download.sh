#!/bin/bash
# Download the DiT checkpoints, Bridge (IRASim split) and PointMaze (DINO-WM) on a login node. The VAE and
# text-encoder checkpoints are fetched on the first model load (jobs/smoke.sbatch does this), DINOv2 through torch.hub
# on its first use. Requires `huggingface-cli login` and the accepted license of nvidia/Cosmos-Predict2.5-2B and the
# gated facebook/jepa-wms dataset.
#   bash setup/03_download.sh
set -euo pipefail
cd "$(dirname "$0")/.."
source setup/activate.sh

python - <<'EOF'
from cosmos_oss.checkpoints_predict2 import register_checkpoints
import cosmos_predict2._src.imaginaire.utils.checkpoint_db as db

register_checkpoints()
wanted = {"nvidia/Cosmos-Predict2.5-2B/base/post-trained", "nvidia/Cosmos-Predict2.5-2B/robot/action-cond"}
# NVIDIA's Bridge training recipe (jobs/bridge_train.sbatch) starts from this one, step 10,000 of a text-to-world run
start = "308eb96c-c4c0-4a06-9cc1-103a43beff28"
for cfg in {c.uuid: c for c in db._CHECKPOINTS.values()}.values():
    if cfg.name in wanted or cfg.uuid == start:
        print(cfg.name, "->", cfg.hf.download())
EOF

mkdir -p "$DATA_DIR"
if [ ! -d "$DATA_DIR/bridge/videos" ]; then
  curl -L https://lf-robot-opensource.bytetos.com/obj/lab-robot-public/opensource_IRASim_v1/bridge_train_data.tar.gz \
    | tar -xz -C "$DATA_DIR"
  mv "$DATA_DIR/opensource_robotdata/bridge" "$DATA_DIR/" && rmdir "$DATA_DIR/opensource_robotdata"
fi

if [ ! -f "$MAZE_DIR/states.pth" ]; then
  huggingface-cli download facebook/jepa-wms point_maze/point_maze.zip --repo-type dataset --local-dir "$WS/downloads"
  unzip -q "$WS/downloads/point_maze/point_maze.zip" -d "$WS/downloads/point_maze"
  mv "$(dirname "$(find "$WS/downloads/point_maze" -name states.pth | head -1)")" "$MAZE_DIR"
fi

for split in train val test; do
  echo "bridge $split: $(find "$DATA_DIR/bridge/annotation/$split" -name '*.json' | wc -l) clips"
done
echo "point_maze: $(ls "$MAZE_DIR/obses" | wc -l) episodes"
