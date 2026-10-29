#!/bin/bash
# JUPITER, setup step 3 (login node, about 40 GB): everything the jobs would fetch from the internet, which the compute
# nodes do not have. NVIDIA's checkpoints, through NVIDIA's own downloader (uvx hf) into $HF_HOME: the start checkpoint
# of the Bridge recipe, robot/action-cond (the released model), the Wan2.1 VAE and Cosmos-Reason1-7B (whose tokenizer
# the model loads). Each is then looked up again offline, exactly as a job does. Last, the SDXL VAE and the I3D network
# of the scores (scripts/bridge_metrics.py). Accept the license of nvidia/Cosmos-Predict2.5-2B on huggingface.co and
# log in once before (the token goes to $HF_HOME, which only you can read):
#   (source setup/activate.sh && hf auth login)
#   bash setup/jupiter_03_download.sh
set -euo pipefail
cd "$(dirname "$0")/.."
export CL_SYSTEM=jupiter
source setup/activate.sh
[ -z "${SLURM_JOB_ID:-}" ] || { echo "run this on a login node: the compute nodes have no internet" >&2; exit 1; }
[ -f "$HF_HOME/token" ] || [ -n "${HF_TOKEN:-}" ] || { echo "log in first: (source setup/activate.sh && hf auth login)" >&2; exit 1; }

fetch='
from cosmos_oss.checkpoints_predict2 import register_checkpoints
import cosmos_predict2._src.imaginaire.utils.checkpoint_db as db

register_checkpoints()
uuids = {
    "308eb96c-c4c0-4a06-9cc1-103a43beff28",  # start of the Bridge recipe: step 10,000 of a text-to-world run
    "38c6c645-7d41-4560-8eeb-6f4ddc0e6574",  # robot/action-cond, NVIDIA released Bridge model
    "685afcaa-4de2-42fe-b7b9-69f7a2dee4d8",  # Wan2.1 VAE
    "7219c6c7-f878-4137-bbdb-76842ea85e70",  # Qwen2.5-VL-7B tokenizer (nvidia/Cosmos-Reason1-7B)
}
configs = {c.uuid: c for c in db._CHECKPOINTS.values() if c.uuid in uuids}
assert set(configs) == uuids, sorted(uuids - set(configs))
for c in configs.values():
    print(c.full_name, "->", c.hf.download(), flush=True)
'
python -c "$fetch"
echo "== the same lookups offline, as in a job"
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 UV_OFFLINE=1 python -c "$fetch"

python "$PROJECT_DIR/scripts/bridge_metrics.py" --download
HF_HUB_OFFLINE=1 python -c "
from diffusers import AutoencoderKL
AutoencoderKL.from_pretrained('stabilityai/stable-diffusion-xl-base-1.0', subfolder='vae', local_files_only=True)
print('SDXL VAE: found offline')"
ls -l "$TORCH_HOME/fvd/i3d_torchscript.pt"
du -sh "$HF_HOME" "$TORCH_HOME"
