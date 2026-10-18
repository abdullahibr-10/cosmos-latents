"""Exp 1: VAE encoder output for real Bridge clips.

Per clip: z_clip [Tl, D] (the clip encoded as one video, the space the DiT works in), z_frame [T, D] (every frame
encoded alone), and the robot state per frame.

    python scripts/exp1_encoder.py --out $RESULTS_DIR/exp1 --n 100
"""

import argparse
import json
import logging
import os

import numpy as np

from cosmos_latents.cosmos import encode, encode_frames, flatten, load_pipeline
from cosmos_latents.data import list_bridge
from cosmos_latents.video import read_video, to_model_video, usable_length

log = logging.getLogger("exp1")


def clip_name(annotation: str) -> str:
    return os.path.splitext(os.path.basename(annotation))[0]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=int(os.environ.get("N_CLIPS", 100)))
    ap.add_argument("--split", default="train", choices=["train", "val", "test", "all"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--data", default=os.environ.get("DATA_DIR"))
    ap.add_argument("--model", default="2B/post-trained", help="checkpoint whose tokenizer is used (all share it)")
    ap.add_argument("--resolution", default="256,320", help="H,W")
    ap.add_argument("--max-frames", type=int, default=49)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    res = tuple(int(x) for x in args.resolution.split(","))

    pairs = list_bridge(args.data, args.n, seed=args.seed, split=args.split)
    total = len(pairs)
    pairs = [(v, a) for v, a in pairs if not os.path.exists(os.path.join(args.out, clip_name(a) + ".npz"))]
    log.info("%d of %d clips done; encoding the rest at %s", total - len(pairs), total, res)
    if not pairs:
        return
    model = load_pipeline(args.model).model
    for i, (video_path, ann) in enumerate(pairs, 1):
        name = clip_name(ann)
        out = os.path.join(args.out, f"{name}.npz")
        with open(ann) as fh:
            meta = json.load(fh)
        frames = read_video(video_path)[: args.max_frames]
        T = usable_length(min(len(frames), len(meta["state"])))
        if T < 5:
            log.info("skip %s: %d usable frames", name, T)
            continue
        video = to_model_video(frames[:T], res)
        z_clip = encode(model, video)[0]
        z_frame = encode_frames(model, video)
        os.makedirs(args.out, exist_ok=True)
        np.savez_compressed(
            out,
            z_clip=flatten(z_clip).numpy(),
            z_frame=z_frame.reshape(T, -1).numpy(),
            state=np.asarray(meta["state"])[:T],
            gripper=np.asarray(meta["continuous_gripper_state"])[:T],
            latent_shape=np.array(z_clip.shape),
            n_frames=np.array(T),
        )
        log.info("[%d/%d] %s: %d frames -> %s", i, len(pairs), name, T, tuple(z_clip.shape))


if __name__ == "__main__":
    main()
