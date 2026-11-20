"""Block features of real Bridge clips for the temporal-distance cost (one GPU per model, about half an hour for 2,000
clips): for each clip, the pooled tokens leaving block --block (`cosmos.block_features`, every action zero, the
start frame as the conditioning frame, the clean latent noised to --feature-sigma) of the 4 latent frames of its first
13 frames (the states), and of the goals at latent frames 1, 2 and 3, each embedded as the planner embeds its goal:
the last latent frame of a clip of the start frame and then that frame held still. Tokens are averaged over 2 x 2
cells of the 16 x 20 grid (80 per frame) and stored as float16, with the gripper positions at the latent frames.

    python scripts/td_features.py --clips $RESULTS_DIR/bridge/planhead/real --checkpoint .../model_ema_bf16.pt \\
        --out $RESULTS_DIR/bridge/td/<run>/features
"""

from __future__ import annotations

import argparse
import glob
import json
import logging
import os
import time

import numpy as np
import torch

from cosmos_latents.cosmos import (
    action_video,
    block_features,
    encode,
    load_pipeline,
    make_batch,
    pixel_frames,
    zero_action_condition,
)
from cosmos_latents.data import bridge_video_path, find_annotation
from cosmos_latents.tdcost import pool_tokens
from cosmos_latents.video import read_video, to_model_video

log = logging.getLogger("td_features")
GOAL_INDEX = (1, 2, 3)


def goal_video_frames(frames: np.ndarray, k: int, n_pix: int) -> np.ndarray:
    """The start frame, then pixel frame 4k held for the rest of the clip: [n_pix, H, W, 3]."""
    return np.concatenate([frames[:1], np.repeat(frames[4 * k : 4 * k + 1], n_pix - 1, axis=0)])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--clips", required=True, help="a folder of exp1_encoder.py outputs: which clips to embed")
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="robot/action-cond")
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--experiment", default=None)
    ap.add_argument("--data", default=os.environ.get("DATA_DIR"))
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--block", type=int, default=8)
    ap.add_argument("--feature-sigma", type=float, default=0.3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resolution", default="256,320")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    res = tuple(int(x) for x in args.resolution.split(","))
    names = [os.path.splitext(os.path.basename(f))[0] for f in sorted(glob.glob(os.path.join(args.clips, "*.npz")))]
    names = names[: args.n]
    os.makedirs(args.out, exist_ok=True)
    todo = [n for n in names if not os.path.exists(os.path.join(args.out, n + ".npz"))]
    log.info("%d of %d clips done", len(names) - len(todo), len(names))
    if not todo:
        return
    pipe = load_pipeline(args.model, args.checkpoint, args.experiment)
    model = pipe.model
    n_pix = pixel_frames(model)
    base = None
    t0 = time.time()
    for i, name in enumerate(todo, 1):
        ann = find_annotation(args.data, name)
        if ann is None:
            continue
        with open(ann) as fh:
            meta = json.load(fh)
        frames = read_video(bridge_video_path(os.path.join(args.data, "bridge"), meta))
        if min(len(frames), len(meta["state"])) < n_pix:
            continue
        start = action_video(to_model_video(frames[:1], res)[0, :, 0], n_pix)
        if base is None:
            base = make_batch(pipe, start)  # the text embedding of the empty prompt, computed once
        batch = dict(base, video=start)
        z_real = encode(model, to_model_video(frames[:n_pix], res)).cuda()
        z_goal = torch.cat(
            [encode(model, to_model_video(goal_video_frames(frames, k, n_pix), res)) for k in GOAL_INDEX]
        )
        with torch.no_grad():
            f = block_features(model, zero_action_condition(pipe, batch, 1), z_real, args.block, args.feature_sigma)
            g = block_features(
                model,
                zero_action_condition(pipe, batch, len(GOAL_INDEX)),
                z_goal.cuda(),
                args.block,
                args.feature_sigma,
            )[:, -1]
        pos = np.asarray(meta["state"], np.float64)[:n_pix:4, :3]
        np.savez(
            os.path.join(args.out, name + ".npz"),
            states=pool_tokens(f[0]).cpu().numpy().astype(np.float16),
            goals=pool_tokens(g).cpu().numpy().astype(np.float16),
            goal_index=np.array(GOAL_INDEX),
            pos=pos,
        )
        if i % 50 == 0 or i == len(todo):
            log.info("%d/%d clips, %.1f s per clip", i, len(todo), (time.time() - t0) / i)


if __name__ == "__main__":
    main()
